"""Air-style augmentation of ink point arrays ``[N, 4]`` = x, y, t_ms, pen (README Prompt 8).

Every transform is ``f(pts, rng) -> pts``: it never changes the input array in place, keeps the
pen column in {0, 1}, and keeps time non-decreasing. ``Compose`` applies each transform with
its probability, using a ``numpy.random.Generator`` so a seed gives the same output.

Units: x and y are in the input's units (hand units for own data). The AR(1) jitter is fitted
in hand units per frame on real recordings; give ``scale`` when the ink uses other units.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Transform = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def _check(pts: np.ndarray) -> np.ndarray:
    a = np.asarray(pts, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 4:
        raise ValueError(f"expected [N, 4] points, got {a.shape}")
    return a.copy()


def pen_runs(pen: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each pen-down run."""
    d = np.diff(np.r_[0, (np.asarray(pen) == 1).astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(),
                    strict=True))


def _step_ms(t: np.ndarray) -> float:
    d = np.diff(t)
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 1000.0 / 30


# --------------------------------------------------------------------------- (a) hover paths


def hover_paths(pts: np.ndarray, rng: np.random.Generator, bulge: float = 0.3,
                min_points: int = 3) -> np.ndarray:
    """Replace whatever lies between consecutive pen-down runs by a curved pen-up path
    (quadratic Bezier bulging sideways by up to ``bulge`` x the gap length), sampled at the
    ink's time step. Mimics connected-mode air ink, where the finger travels between strokes.
    """
    a = _check(pts)
    runs = pen_runs(a[:, 3])
    if len(runs) < 2:
        return a
    step = _step_ms(a[:, 2])
    out = [a[: runs[0][1]].copy()]
    for (_, e0), (s1, e1) in zip(runs[:-1], runs[1:], strict=True):
        p0, p1 = a[e0 - 1, :2], a[s1, :2]
        t0 = a[e0 - 1, 2]
        dt = max(a[s1, 2] - t0, step * (min_points + 1))
        a[s1:, 2] += (t0 + dt) - a[s1, 2]  # later points move when the gap had to grow
        n = max(min_points, int(round(dt / step)) - 1)
        d = p1 - p0
        ctrl = (p0 + p1) / 2 + np.array([-d[1], d[0]]) * rng.uniform(-bulge, bulge)
        u = np.linspace(0, 1, n + 2)[1:-1, None]
        xy = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * ctrl + u ** 2 * p1
        out.append(np.column_stack([xy, t0 + u[:, 0] * dt, np.zeros(n)]))
        out.append(a[s1:e1].copy())
    out.append(a[runs[-1][1]:].copy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- (b) AR(1) jitter


def join_strokes(pts: np.ndarray, rng: np.random.Generator,
                 word_gap: float = 0.25) -> np.ndarray:
    """Gesture-mode look for pen ink: pen-up gaps inside a word become pen-down (the finger
    keeps writing until the hand closes). A gap counts as a word gap when the next stroke
    starts more than ``word_gap`` x the ink height to the right of all ink so far; i-dots
    and t-bars, which go back left, are joined. ``rng`` is unused (deterministic)."""
    a = _check(pts)
    runs = pen_runs(a[:, 3])
    if len(runs) < 2:
        return a
    down = a[a[:, 3] == 1]
    h = float(np.ptp(down[:, 1])) if len(down) > 1 else 1.0
    right = a[runs[0][0]:runs[0][1], 0].max()
    for (_, e0), (s1, e1) in zip(runs[:-1], runs[1:], strict=True):
        nxt = a[s1:e1, 0]
        if nxt.min() - right <= word_gap * h:
            a[e0:s1, 3] = 1
        right = max(right, nxt.max())
    return a


@dataclass
class AR1:
    """x_t = phi x_{t-1} + e_t per axis, e_t ~ N(0, sigma^2). Units per frame."""

    phi: tuple[float, float] = (0.3, 0.3)
    sigma: tuple[float, float] = (0.01, 0.01)
    fps: float = 30.0

    def to_dict(self) -> dict:
        return {"phi": list(self.phi), "sigma": list(self.sigma), "fps": self.fps}

    @classmethod
    def from_dict(cls, d: dict) -> AR1:
        return cls(tuple(d["phi"]), tuple(d["sigma"]), float(d.get("fps", 30.0)))

    @classmethod
    def load(cls, path: str | Path) -> AR1:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        out = np.zeros((n, 2))
        phi, sig = np.asarray(self.phi), np.asarray(self.sigma)
        if n == 0:
            return out
        # start from the stationary distribution
        out[0] = rng.normal(0, sig / np.sqrt(np.maximum(1 - phi ** 2, 1e-6)))
        e = rng.normal(0, sig, (n, 2))
        for i in range(1, n):
            out[i] = phi * out[i - 1] + e[i]
        return out


def fit_ar1(residuals: Sequence[np.ndarray], fps: float = 30.0) -> AR1:
    """Least-squares AR(1) per axis over several residual segments ``[n_i, 2]``."""
    num = np.zeros(2)
    den = np.zeros(2)
    for r in residuals:
        r = np.asarray(r, float)
        if len(r) < 3:
            continue
        num += np.sum(r[1:] * r[:-1], axis=0)
        den += np.sum(r[:-1] ** 2, axis=0)
    if not np.all(den > 0):
        raise ValueError("not enough residual data to fit AR(1)")
    phi = np.clip(num / den, -0.99, 0.99)
    e = [np.asarray(r[1:], float) - phi * np.asarray(r[:-1], float)
         for r in residuals if len(r) >= 3]
    sigma = np.sqrt(np.mean(np.concatenate(e) ** 2, axis=0))
    return AR1(tuple(phi.tolist()), tuple(sigma.tolist()), fps)


def jitter(pts: np.ndarray, rng: np.random.Generator, model: AR1 | None = None,
           scale: float = 1.0, strength: tuple[float, float] = (0.5, 1.5)) -> np.ndarray:
    """Add AR(1) tracker noise to every point; ``strength`` scales sigma at random."""
    a = _check(pts)
    m = model or AR1()
    k = rng.uniform(*strength) * scale
    a[:, :2] += k * m.sample(len(a), rng)
    return a


# --------------------------------------------------------------------------- (c) affine


def affine(pts: np.ndarray, rng: np.random.Generator, rotate_deg: float = 10.0,
           slant_deg: float = 15.0, scale: float = 0.2) -> np.ndarray:
    """Random rotation, slant (shear along x, y pointing down) and scale about the centroid."""
    a = _check(pts)
    if not len(a):
        return a
    th = np.deg2rad(rng.uniform(-rotate_deg, rotate_deg))
    sh = np.tan(np.deg2rad(rng.uniform(-slant_deg, slant_deg)))
    s = rng.uniform(1 - scale, 1 + scale)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    shear = np.array([[1.0, -sh], [0.0, 1.0]])
    c = a[:, :2].mean(0)
    a[:, :2] = (a[:, :2] - c) @ (s * rot @ shear).T + c
    return a


# --------------------------------------------------------------------------- (d) drift


def drift(pts: np.ndarray, rng: np.random.Generator, amplitude: float = 0.3,
          freq_hz: tuple[float, float] = (0.05, 0.3)) -> np.ndarray:
    """Slow sinusoidal drift of the baseline (and a little in x), in input units."""
    a = _check(pts)
    if not len(a):
        return a
    t = (a[:, 2] - a[0, 2]) / 1000.0
    for ax, amp in ((1, amplitude), (0, amplitude / 3)):
        f = rng.uniform(*freq_hz)
        ph = rng.uniform(0, 2 * np.pi)
        a[:, ax] += rng.uniform(0, amp) * (np.sin(2 * np.pi * f * t + ph) - np.sin(ph))
    return a


# --------------------------------------------------------------------------- (e) speed + resample


def resample_time(pts: np.ndarray, rate_hz: float) -> np.ndarray:
    """Uniform-time resampling: x, y interpolated, pen taken from the previous sample, so a
    pen-up gap stays pen-up and no pen-down point is invented inside it."""
    a = _check(pts)
    if len(a) < 2:
        return a
    t = a[:, 2]
    step = 1000.0 / rate_hz
    tt = np.arange(t[0], t[-1] + 1e-9, step)
    if len(tt) < 2:
        return a[[0, -1]]
    x = np.interp(tt, t, a[:, 0])
    y = np.interp(tt, t, a[:, 1])
    idx = np.clip(np.searchsorted(t, tt, side="right") - 1, 0, len(a) - 1)
    return np.column_stack([x, y, tt, a[idx, 3]])


def speed(pts: np.ndarray, rng: np.random.Generator, change: float = 0.3,
          rates_hz: Sequence[float] = (30.0, 60.0), max_gap_ms: float = 1000.0) -> np.ndarray:
    """Play the ink ±``change`` faster or slower, then resample to one of ``rates_hz``.

    Time gaps longer than ``max_gap_ms`` are shortened first: a long pause (IAM-OnDB has a
    line with an 18 min pause) would otherwise become tens of thousands of resampled points.
    Features clip dt at ``features.dt_clip_s`` anyway, so nothing is lost."""
    a = _check(pts)
    if not len(a):
        return a
    d = np.minimum(np.diff(a[:, 2]), max_gap_ms)
    a[1:, 2] = a[0, 2] + np.cumsum(d)
    f = rng.uniform(1 - change, 1 + change)
    a[:, 2] = a[0, 2] + (a[:, 2] - a[0, 2]) / f
    return resample_time(a, float(rng.choice(np.asarray(rates_hz))))


# --------------------------------------------------------------------------- (f) dropout


def dropout(pts: np.ndarray, rng: np.random.Generator, rate: float = 0.02,
            max_gap: int = 4) -> np.ndarray:
    """Lose short runs of points (as a tracker does) and refill them by linear
    interpolation between the neighbours, as ``ink.clean.fill_gaps`` does. Length kept."""
    a = _check(pts)
    n = len(a)
    if n < 3:
        return a
    lost = np.zeros(n, bool)
    starts = np.flatnonzero(rng.random(n) < rate)
    for s in starts:
        lost[s: s + int(rng.integers(1, max_gap + 1))] = True
    lost[0] = lost[-1] = False
    if not lost.any():
        return a
    keep = ~lost
    t = a[:, 2]
    for ax in (0, 1):
        a[lost, ax] = np.interp(t[lost], t[keep], a[keep, ax])
    return a


# --------------------------------------------------------------------------- (g) stacked letters


def stack_strokes(pts: np.ndarray, rng: np.random.Generator,
                  amount: tuple[float, float] = (0.5, 1.0)) -> np.ndarray:
    """Experimental: pull each stroke back toward the start in x (letters written on top of
    one another). Pen-up points between strokes follow the next stroke."""
    a = _check(pts)
    runs = pen_runs(a[:, 3])
    if len(runs) < 2:
        return a
    k = rng.uniform(*amount)
    x0 = a[runs[0][0], 0]
    bounds = [r[0] for r in runs[1:]] + [len(a)]
    prev = runs[0][1]
    for i, (s, _) in enumerate(runs[1:]):
        shift = k * (a[s, 0] - x0)
        a[prev: bounds[i + 1], 0] -= shift
        prev = bounds[i + 1]
    return a


# --------------------------------------------------------------------------- compose


@dataclass
class Step:
    fn: Transform
    p: float = 1.0


class Compose:
    """Apply steps in order, each with probability ``p``. ``__call__(pts, rng=None)`` uses the
    given generator, or this object's own seeded one."""

    def __init__(self, steps: Sequence[Step | Transform], seed: int | None = 0):
        self.steps = [s if isinstance(s, Step) else Step(s) for s in steps]
        self.rng = np.random.default_rng(seed)

    def __call__(self, pts: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        g = rng or self.rng
        a = _check(pts)
        for st in self.steps:
            if g.random() < st.p:
                a = st.fn(a, g)
        return a


def from_config(acfg: dict, ar1: AR1 | None = None, seed: int | None = 0) -> Compose:
    """Build the pipeline from the ``augment`` config section (missing keys use defaults)."""
    from functools import partial

    steps: list[Step] = []
    order = ["join_strokes", "hover_paths", "affine", "speed", "drift", "dropout", "jitter",
             "stack_strokes"]
    fns = {"join_strokes": join_strokes, "hover_paths": hover_paths, "affine": affine,
           "speed": speed, "drift": drift, "dropout": dropout, "jitter": jitter,
           "stack_strokes": stack_strokes}
    for name in order:
        c = dict(acfg.get(name) or {})
        p = float(c.pop("p", 0.0))
        if p <= 0:
            continue
        for k, v in list(c.items()):
            if isinstance(v, list):
                c[k] = tuple(v)
        if name == "jitter":
            c["model"] = ar1
        steps.append(Step(partial(fns[name], **c), p))
    return Compose(steps, seed)
