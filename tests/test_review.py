import numpy as np
import pytest

from airwrite.config import load_config
from airwrite.io.schemas import Landmarks
from airwrite.tracking.overlay import needs_flip_for_writer_view, render_overlay, trail_png
from airwrite.tracking.review import (
    handedness_consistency,
    jitter,
    presence_stats,
    runs,
    still_periods,
    tracking_report,
)

W, H = 640, 480


def make_lm(tip_px, present=None, step_ms=33, hand_px=80.0, label=1):
    """Landmarks whose wrist->middle MCP is ``hand_px`` and index tip follows ``tip_px``."""
    n = len(tip_px)
    lm = Landmarks.empty(n, W, H, meta={"video_id": "syn", "mirrored": False})
    lm.t_ms = np.arange(n, dtype=np.int64) * step_ms
    present = np.ones(n, bool) if present is None else np.asarray(present, bool)
    for i in np.flatnonzero(present):
        img = np.zeros((21, 3), np.float32)
        img[:, :2] = (0.5, 0.8)
        img[9, :2] = (0.5, 0.8 - hand_px / H)
        img[8, :2] = (tip_px[i][0] / W, tip_px[i][1] / H)
        lm.lm_img[i] = img
        lm.lm_world[i] = 0.0
        lm.present[i] = True
        lm.handedness[i] = label
        lm.handedness_score[i] = 0.9
    return lm


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1])) == [(1, 3), (4, 5)]
    assert runs(np.array([], bool)) == []


def test_presence_gaps():
    present = np.ones(30, bool)
    present[[0, 1]] = False          # absent at start: 2 frames
    present[10] = False              # 1 dropped frame -> ~33 ms gap
    present[20:25] = False           # 5 frames -> 165 ms gap
    present[-3:] = False             # absent at end
    lm = make_lm(np.full((30, 2), 300.0), present)
    s = presence_stats(lm, flag_gap_ms=100)
    assert s["n_gaps"] == 2
    assert s["longest_gap_ms"] == pytest.approx(165)
    assert s["n_gaps_over_flag"] == 1
    assert s["absent_at_start_ms"] == pytest.approx(66)
    assert s["absent_at_end_ms"] == pytest.approx(99)
    assert s["present_ratio"] == pytest.approx(19 / 30)


def test_presence_all_absent():
    lm = Landmarks.empty(4, W, H)
    lm.t_ms = np.arange(4, dtype=np.int64) * 33
    s = presence_stats(lm, 100)
    assert s["present_ratio"] == 0 and s["n_gaps"] == 0
    assert s["absent_at_start_ms"] == pytest.approx(132)


def test_jitter_matches_known_noise():
    sigma = 1.5  # px per axis
    rng = np.random.default_rng(0)
    tip = 300 + rng.normal(0, sigma, (300, 2))
    lm = make_lm(tip)
    j = jitter(lm, still_speed=5.0, min_ms=300, highpass_k=5)
    # residual of white noise after a 5-point centred mean: sigma^2 * (1 - 1/5) per axis
    expected = sigma * np.sqrt(2 * (1 - 1 / 5))
    assert j["jitter_rms_px"] == pytest.approx(expected, rel=0.1)
    assert j["jitter_pct_hand"] == pytest.approx(100 * expected / 80.0, rel=0.1)
    assert j["n_still_periods"] >= 1


def test_still_periods_ignore_motion():
    t = np.arange(100) * 33
    xy = np.zeros((100, 2))
    xy[:50, 0] = 300.0                       # still for 50 frames
    xy[50:, 0] = 300 + (np.arange(50) * 10)  # then moving 300 px/s ~ 3.75 hand/s
    p = still_periods(xy, t, hand_px=80.0, still_speed=0.5, min_ms=300)
    assert len(p) == 1
    s, e = p[0]
    assert s <= 1 and 45 <= e <= 52  # first frame has no central-difference speed


def test_jitter_without_still_period_is_nan():
    tip = np.stack([np.arange(100) * 10.0, np.full(100, 300.0)], axis=1)
    j = jitter(make_lm(tip), still_speed=0.5, min_ms=300, highpass_k=5)
    assert np.isnan(j["jitter_rms_px"])
    rep = tracking_report(make_lm(tip), load_config()["review"])
    assert any("no still period" in f for f in rep["flags"])


def test_handedness_consistency():
    lm = make_lm(np.full((10, 2), 300.0))
    lm.handedness[[3, 4]] = 0
    h = handedness_consistency(lm)
    assert h["majority"] == "Right"
    assert h["consistency"] == pytest.approx(0.8)
    assert h["n_flips"] == 2


def test_flip_for_writer_view():
    assert needs_flip_for_writer_view({"mirrored": False}) is True
    assert needs_flip_for_writer_view({"mirrored": True}) is False


def test_overlay_and_trail_files(tmp_path):
    import av

    n = 20
    tip = np.stack([np.linspace(200, 400, n), np.full(n, 240.0)], axis=1)
    present = np.ones(n, bool)
    present[5] = False
    lm = make_lm(tip, present)
    frames = ((np.zeros((H, W, 3), np.uint8), int(t)) for t in lm.t_ms)
    stats = render_overlay(lm, frames, tmp_path / "o.mp4", panel_width=200)
    assert stats["frames_written"] == n and stats["frames_unmatched"] == 0
    with av.open(str(tmp_path / "o.mp4")) as c:
        s = c.streams.video[0]
        assert s.codec_context.name == "h264"
        assert (s.width, s.height) == (W + 200, H)
        assert sum(1 for _ in c.decode(s)) == n
    png = trail_png(lm, tmp_path / "t.png")
    assert png.exists() and png.stat().st_size > 1000
