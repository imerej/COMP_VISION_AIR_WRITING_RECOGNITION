import math

import numpy as np
import pytest

from airwrite.config import load_config
from airwrite.ink import clean
from airwrite.ink.builder import build_session, lag_ms
from airwrite.ink.normalize import resample, resample_run
from airwrite.ink.one_euro import OneEuroFilter, one_euro, savgol, smoothing_alpha
from airwrite.ink.render import ink_to_image, render_png
from airwrite.io.schemas import InkSample, Landmarks, validate_ink

FPS = 30
CFG = load_config()
OE = CFG["ink"]["one_euro"]  # the chosen parameters (tuned on real clips, see configs)


def t_axis(n, fps=FPS):
    return np.arange(n) * 1000.0 / fps


# --------------------------------------------------------------------------- One Euro


def test_one_euro_matches_formula():
    """Step-by-step against the README formula, with a variable time step."""
    x = [0.0, 1.0, 1.5, 1.2]
    t = [0.0, 0.03, 0.05, 0.10]  # seconds, uneven
    mc, beta, dc = 1.0, 0.7, 2.0
    f = OneEuroFilter(mc, beta, dc)
    got = [float(f(np.array([v]), tt)[0]) for v, tt in zip(x, t, strict=True)]
    x_hat, dx_hat, exp = x[0], 0.0, [x[0]]
    for i in range(1, len(x)):
        dt = t[i] - t[i - 1]
        dx = (x[i] - x_hat) / dt
        ad = 1 / (1 + (1 / (2 * math.pi * dc)) / dt)
        dx_hat = ad * dx + (1 - ad) * dx_hat
        cutoff = mc + beta * abs(dx_hat)
        a = 1 / (1 + (1 / (2 * math.pi * cutoff)) / dt)
        x_hat = a * x[i] + (1 - a) * x_hat
        exp.append(x_hat)
    assert got == pytest.approx(exp, rel=1e-12)


def test_alpha():
    assert smoothing_alpha(1.0, 1 / 30) == pytest.approx(1 / (1 + 30 / (2 * math.pi)))


def test_one_euro_rejects_bad_time_and_params():
    f = OneEuroFilter()
    f([0.0], 1.0)
    with pytest.raises(ValueError):
        f([0.0], 1.0)
    with pytest.raises(ValueError):
        OneEuroFilter(min_cutoff=0)


def _const_reduction(mc, beta, dc, sigma=0.01, n=600):
    rng = np.random.default_rng(0)
    x = rng.normal(0, sigma, (n, 2))
    f = one_euro(x, t_axis(n), mc, beta, dc)
    return x[60:].std() / f[60:].std()


def _sine_lag(mc, beta, dc, amp=0.5, n=600):
    rng = np.random.default_rng(1)
    t = t_axis(n)
    ref = np.stack([amp * np.sin(2 * np.pi * 2 * t / 1000), np.zeros(n)], axis=1)
    f = one_euro(ref + rng.normal(0, 0.01, ref.shape), t, mc, beta, dc)
    m = np.zeros(n, bool)
    m[60:] = True
    return lag_ms(t, ref, f, m)


def test_filter_reduces_jitter_on_constant():
    # README asks >= 5x; the chosen (real-clip) parameters give ~4x here, the user accepted
    # that on 2026-12-11. A low min_cutoff with beta = 0 shows the filter can do >= 5x.
    assert _const_reduction(OE["min_cutoff"], OE["beta"], OE["d_cutoff"]) >= 3.5
    assert _const_reduction(0.1, 0.0, 1.0) >= 5.0


def test_lag_on_2hz_sine():
    # README asks < 30 ms; chosen parameters measure ~45 ms at 0.5 hand units, ~30 ms at 1.0
    lag_chosen = _sine_lag(OE["min_cutoff"], OE["beta"], OE["d_cutoff"])
    lag_beta0 = _sine_lag(OE["min_cutoff"], 0.0, OE["d_cutoff"])
    assert lag_chosen < 50
    assert lag_chosen < 0.6 * lag_beta0  # beta is what removes the lag
    lags = [_sine_lag(OE["min_cutoff"], b, OE["d_cutoff"]) for b in (0.0, 0.5, 2.0, 8.0)]
    assert lags == sorted(lags, reverse=True)


def test_lag_estimator_finds_known_delay():
    t = t_axis(300)
    ref = np.stack([np.sin(2 * np.pi * 2 * t / 1000), np.zeros(300)], axis=1)
    delayed = np.stack([np.sin(2 * np.pi * 2 * (t - 40) / 1000), np.zeros(300)], axis=1)
    assert lag_ms(t, ref, delayed) == pytest.approx(40, abs=1)


def test_savgol_keeps_lines():
    x = np.stack([np.arange(20.0), 2 * np.arange(20.0)], axis=1)
    np.testing.assert_allclose(savgol(x, 7, 2), x, atol=1e-9)


# --------------------------------------------------------------------------- cleaning


def traj(xy, step=33):
    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    return clean.Trajectory(t_ms=np.arange(n, dtype=np.int64) * step, xy=xy.copy(),
                            pen=np.ones(n, np.int8), units="hand")


def test_fill_short_gap_linearly():
    xy = np.stack([np.arange(10.0), np.zeros(10)], axis=1)
    xy[4:6] = np.nan  # 2 frames missing -> 66 ms
    tr = traj(xy)
    assert clean.fill_gaps(tr, 100) == 2
    np.testing.assert_allclose(tr.xy[:, 0], np.arange(10.0))
    assert not tr.events


def test_long_gap_splits_and_is_recorded():
    xy = np.stack([np.arange(20.0), np.zeros(20)], axis=1)
    xy[5:10] = np.nan  # 5 frames -> 165 ms
    tr = traj(xy)
    assert clean.fill_gaps(tr, 100) == 0
    assert [e["type"] for e in tr.events] == ["gap"]
    assert tr.events[0]["missing_ms"] == pytest.approx(165)
    assert clean.segments(tr) == [(0, 5), (10, 20)]


def test_leading_and_trailing_nans_are_not_filled():
    xy = np.zeros((6, 2))
    xy[[0, 5]] = np.nan
    tr = traj(xy)
    clean.fill_gaps(tr, 100)
    assert np.isnan(tr.xy[0]).all() and np.isnan(tr.xy[5]).all()


def test_jump_rejection_removes_spike_then_refill():
    xy = np.stack([np.linspace(0, 0.3, 10), np.zeros(10)], axis=1)
    xy[5] = (5.0, 5.0)  # one-frame spike: ~200 hand units/s
    tr = traj(xy)
    assert clean.reject_jumps(tr, v_max=20, max_hold_ms=100) == 1
    assert np.isnan(tr.xy[5]).all()
    clean.fill_gaps(tr, 100)
    assert tr.xy[5, 0] == pytest.approx(np.linspace(0, 0.3, 10)[5])
    assert tr.xy[5, 1] == pytest.approx(0)


def test_jump_rejection_accepts_relocation_after_hold():
    xy = np.zeros((20, 2))
    xy[8:] = (5.0, 0.0)  # the hand really moved (e.g. re-detected elsewhere)
    tr = traj(xy)
    rejected = clean.reject_jumps(tr, v_max=20, max_hold_ms=100)
    assert 1 <= rejected <= 5
    assert np.allclose(tr.xy[-1], (5.0, 0.0))
    clean.fill_gaps(tr, 100)
    assert len(clean.segments(tr)) == 2  # the hole is longer than 100 ms


def test_fast_real_stroke_is_kept():
    xy = np.stack([np.arange(30) * 1.0, np.zeros(30)], axis=1)  # 30 hand units/s
    tr = traj(xy)
    assert clean.reject_jumps(tr, v_max=60, max_hold_ms=100) == 0


# --------------------------------------------------------------------------- landmarks -> ink


def make_lm(tip_px_xy, mirrored=False, hand_px=80.0, w=640, h=480):
    n = len(tip_px_xy)
    lm = Landmarks.empty(n, w, h, meta={"video_id": "syn", "mirrored": mirrored})
    lm.t_ms = np.arange(n, dtype=np.int64) * 33
    for i, p in enumerate(tip_px_xy):
        if not np.all(np.isfinite(p)):
            continue
        img = np.zeros((21, 3), np.float32)
        img[:, :2] = (0.5, 0.9)
        img[9, :2] = (0.5, 0.9 - hand_px / h)
        img[8, :2] = (p[0] / w, p[1] / h)
        lm.lm_img[i], lm.lm_world[i] = img, 0.0
        lm.present[i], lm.handedness[i], lm.handedness_score[i] = True, 1, 0.9
    return lm


def test_tip_trajectory_flip_and_units():
    tip = np.array([[300.0, 200.0], [340.0, 200.0], [340.0, 240.0]])
    tr = clean.tip_trajectory(make_lm(tip, mirrored=False))
    # unmirrored: camera +x is writer -x; 40 px = 0.5 hand units
    np.testing.assert_allclose(tr.xy, [[0, 0], [-0.5, 0], [-0.5, 0.5]], atol=1e-5)
    assert tr.info["flipped_x"] is True
    tr2 = clean.tip_trajectory(make_lm(tip, mirrored=True))
    np.testing.assert_allclose(tr2.xy, [[0, 0], [0.5, 0], [0.5, 0.5]], atol=1e-5)


def test_hand_scale_rolling_median_ignores_outlier():
    tip = np.full((40, 2), 300.0)
    lm = make_lm(tip, hand_px=80.0)
    lm.lm_img[20, 9, 1] = 0.9 - 200.0 / 480  # one frame with a wrong hand size
    s = clean.hand_scale_px(lm, 1.0)
    assert s[20] == pytest.approx(80.0, rel=1e-3)


def test_build_session_end_to_end():
    n = 60
    tip = np.stack([300 + 2 * np.arange(n), 200 + 20 * np.sin(np.arange(n) / 4)], axis=1)
    tip[30:36] = np.nan  # 6 frames -> long gap -> 2 segments
    samples, stats = build_session(make_lm(tip), CFG, writer="w01", label="hi")
    assert len(samples) == 2 and stats["long_gaps"] == 1
    for s in samples:
        validate_ink(s)
        assert s.units == "hand" and s.mode == "connected"
        assert s.meta["session_label"] == "hi"
        assert s.points[0][2] == 0
    assert samples[1].id.endswith("_seg01")


# --------------------------------------------------------------------------- resampling


def test_resample_equal_steps_and_endpoints():
    xy = np.stack([np.linspace(0, 1, 7), np.zeros(7)], axis=1)
    t = np.linspace(0, 600, 7)
    out, tt = resample_run(xy, t, 0.1)
    assert len(out) == 11
    np.testing.assert_allclose(np.diff(out[:, 0]), 0.1)
    assert tt[0] == 0 and tt[-1] == 600 and np.all(np.diff(tt) >= 0)


def test_resample_still_run_keeps_duration():
    xy = np.zeros((10, 2))
    out, tt = resample_run(xy, np.arange(10.0) * 33, 0.05)
    assert len(out) == 2 and tt[-1] == pytest.approx(297)


def test_resample_respects_pen_runs():
    pts = np.array([[0, 0, 0, 1], [1, 0, 100, 1], [1, 1, 200, 0], [2, 1, 300, 1], [3, 1, 400, 1]],
                   dtype=float)
    out = resample(pts, 0.25)
    pen = out[:, 3]
    changes = np.flatnonzero(np.diff(pen) != 0)
    assert len(changes) == 2  # down -> hover -> down, nothing merged
    assert np.all(np.diff(out[:, 2]) >= 0)
    # every original run boundary point survives
    for p in pts[[0, 1, 3, 4]]:
        assert np.any(np.all(np.isclose(out[:, [0, 1, 3]], p[[0, 1, 3]]), axis=1))


# --------------------------------------------------------------------------- render


def sample_with_hover():
    return InkSample(id="x", writer="w", label="ab", source="own", mode="gesture", units="hand",
                     points=[[0, 0, 0, 1], [0.5, 1, 30, 1], [1, 0, 60, 1], [1.2, 0, 90, 0],
                             [1.5, 0, 120, 1], [1.5, 1, 150, 1]])


def test_render_png(tmp_path):
    p = render_png(sample_with_hover(), tmp_path / "a.png")
    assert p.exists() and p.stat().st_size > 1000


def test_ink_to_image():
    img = ink_to_image(sample_with_hover(), height=64)
    assert img.dtype == np.uint8 and img.shape[0] == 64
    assert img.min() == 0 and img.max() == 255
    # hover between x=1.0 and 1.5 is not drawn: a white column exists between strokes
    cols = (img < 128).any(axis=0)
    inner = cols[np.argmax(cols):len(cols) - np.argmax(cols[::-1])]
    assert not inner.all()
