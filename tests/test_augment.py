import numpy as np
import pytest

from airwrite.config import load_config
from airwrite.data import augment as A


def ink(seed=0, n_strokes=3, n=25, step=33.0):
    """Strokes of n points separated by 4 pen-up points, x advancing to the right."""
    rng = np.random.default_rng(seed)
    rows, t, x = [], 0.0, 0.0
    for k in range(n_strokes):
        for i in range(n):
            rows.append([x + 0.02 * i, np.sin(i / 4) + rng.normal(0, 0.01), t, 1])
            t += step
        if k < n_strokes - 1:
            for i in range(4):
                rows.append([x + 0.5 + 0.05 * i, -0.5, t, 0])
                t += step
        x += 1.0
    return np.asarray(rows)


ALL = {
    "hover_paths": A.hover_paths, "jitter": A.jitter, "affine": A.affine, "drift": A.drift,
    "speed": A.speed, "dropout": A.dropout, "stack_strokes": A.stack_strokes,
}


@pytest.mark.parametrize("name", list(ALL))
def test_transform_contract(name):
    pts = ink()
    before = pts.copy()
    out = ALL[name](pts, np.random.default_rng(1))
    np.testing.assert_array_equal(pts, before)        # input untouched
    assert out.ndim == 2 and out.shape[1] == 4 and len(out) > 0
    assert np.isfinite(out).all()                       # no NaNs
    assert set(np.unique(out[:, 3])) <= {0.0, 1.0}      # pen flags kept binary
    assert np.all(np.diff(out[:, 2]) >= 0)              # time non-decreasing
    again = ALL[name](pts, np.random.default_rng(1))
    np.testing.assert_array_equal(out, again)           # deterministic with a seed
    assert len(A.pen_runs(out[:, 3])) == 3              # strokes neither merged nor split


@pytest.mark.parametrize("name", ["jitter", "affine", "drift", "dropout", "stack_strokes"])
def test_pointwise_transforms_keep_pen_and_time(name):
    pts = ink()
    out = ALL[name](pts, np.random.default_rng(2))
    np.testing.assert_array_equal(out[:, 2:], pts[:, 2:])


def test_hover_paths_curve_and_lengthen_short_gaps():
    pts = ink()
    up = np.flatnonzero(pts[:, 3] == 0)
    first_up = up[np.r_[True, np.diff(up) > 1]]
    pts = np.delete(pts, np.setdiff1d(up, first_up), axis=0)  # one pen-up point per gap
    out = A.hover_paths(pts, np.random.default_rng(0), bulge=0.3, min_points=3)
    ups = out[out[:, 3] == 0]
    assert len(ups) >= 6                                   # 2 gaps x >= 3 points
    np.testing.assert_array_equal(out[out[:, 3] == 1][:, :2], pts[pts[:, 3] == 1][:, :2])
    # the path is curved: some pen-up point is off the straight line between strokes
    runs = A.pen_runs(out[:, 3])
    gap = out[runs[0][1]:runs[1][0], :2]
    p0, p1 = out[runs[0][1] - 1, :2], out[runs[1][0], :2]
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    off = np.abs((gap - p0) @ np.array([-d[1], d[0]]))
    assert off.max() > 1e-3


def test_speed_changes_duration_and_rate():
    pts = ink()
    for seed in range(5):
        out = A.speed(pts, np.random.default_rng(seed), change=0.3)
        dur = out[-1, 2] - out[0, 2]
        assert 0.7 * (pts[-1, 2] - pts[0, 2]) / 1.3 - 40 <= dur
        assert dur <= (pts[-1, 2] - pts[0, 2]) / 0.7 + 1
        assert np.round(np.median(np.diff(out[:, 2])), 3) in (33.333, 16.667)


def test_resample_does_not_invent_pen_down_in_gaps():
    pts = ink()
    out = A.resample_time(pts, 60.0)
    assert len(A.pen_runs(out[:, 3])) == 3


def test_ar1_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    true = A.AR1((0.6, -0.2), (0.01, 0.02))
    segs = [true.sample(500, rng) for _ in range(8)]
    m = A.fit_ar1(segs)
    np.testing.assert_allclose(m.phi, true.phi, atol=0.05)
    np.testing.assert_allclose(m.sigma, true.sigma, rtol=0.05)
    assert A.AR1.from_dict(m.to_dict()) == m


def test_stack_strokes_pulls_back():
    pts = ink()
    out = A.stack_strokes(pts, np.random.default_rng(0), amount=(1.0, 1.0))
    starts = [s for s, _ in A.pen_runs(out[:, 3])]
    np.testing.assert_allclose(out[starts, 0], out[starts[0], 0], atol=1e-9)


def test_compose_from_config_is_seeded():
    acfg = load_config()["augment"]
    acfg = {**acfg, "hover_paths": {"p": 1.0}, "stack_strokes": {"p": 0.0}}
    f1, f2 = A.from_config(acfg, seed=5), A.from_config(acfg, seed=5)
    pts = ink()
    outs1 = [f1(pts) for _ in range(5)]
    outs2 = [f2(pts) for _ in range(5)]
    for a, b in zip(outs1, outs2, strict=True):
        np.testing.assert_array_equal(a, b)
        assert np.isfinite(a).all()
    assert not np.array_equal(outs1[0], outs1[1])
    with pytest.raises(ValueError):
        A.jitter(np.zeros((3, 3)), np.random.default_rng(0))


def test_join_strokes_keeps_word_gaps():
    from airwrite.data.augment import join_strokes

    # word 1: two strokes (second goes back left, like an i-dot); then a far word 2
    pts = np.array([[0, 0, 0, 1], [1, 1, 10, 1], [0.8, 0.5, 20, 0], [0.5, -0.2, 30, 1],
                    [2, 0, 40, 0], [4, 0, 50, 1], [5, 1, 60, 1]], float)
    out = join_strokes(pts, np.random.default_rng(0), word_gap=0.25)
    assert out[2, 3] == 1          # inside word 1: joined
    assert out[4, 3] == 0          # gap to word 2: still pen-up
    assert (out[:, :3] == pts[:, :3]).all()


def test_speed_shortens_long_pauses():
    # two strokes 15 min apart (as in IAM-OnDB j01-049-02) must not explode in length
    t = np.r_[np.arange(50) * 10.0, 900_000 + np.arange(50) * 10.0]
    pts = np.column_stack([np.linspace(0, 1, 100), np.zeros(100), t, np.ones(100)])
    out = A.speed(pts, np.random.default_rng(0), change=0.3, rates_hz=[60.0])
    assert len(out) < 200
