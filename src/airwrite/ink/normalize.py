"""Arc-length resampling of ink, inside runs of equal pen state."""

from __future__ import annotations

import numpy as np


def resample_run(xy: np.ndarray, t: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample one run at equal arc-length steps, keeping both endpoints.

    Timestamps are interpolated along the arc. A run that does not move keeps its
    first and last point (so its duration is not lost).
    """
    xy = np.asarray(xy, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if len(xy) < 2:
        return xy.copy(), t.copy()
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-12:
        return xy[[0, -1]].copy(), t[[0, -1]].copy()
    n = max(int(np.floor(total / step)), 1)
    targets = np.arange(n + 1) * step
    if total - targets[-1] > 1e-9:
        targets = np.append(targets, total)
    # s may repeat where the tip did not move; np.interp needs increasing x, so drop repeats
    keep = np.concatenate([[True], np.diff(s) > 0])
    sk = s[keep]
    out = np.stack([np.interp(targets, sk, xy[keep, 0]), np.interp(targets, sk, xy[keep, 1])],
                   axis=1)
    tt = np.interp(targets, sk, t[keep])
    tt[0], tt[-1] = t[0], t[-1]
    return out, tt


def resample(points: np.ndarray, step: float) -> np.ndarray:
    """Resample ``[N, 4]`` points ``[x, y, t, pen]`` inside each run of equal pen.

    Neighbouring runs keep their own endpoints, so the junction between a stroke
    and a hover segment is preserved.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return points.copy()
    pen = points[:, 3]
    cut = np.flatnonzero(np.diff(pen) != 0) + 1
    bounds = np.concatenate([[0], cut, [len(points)]])
    out = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        xy, t = resample_run(points[a:b, :2], points[a:b, 2], step)
        out.append(np.column_stack([xy, t, np.full(len(t), pen[a])]))
    res = np.vstack(out)
    # timestamps must not decrease (endpoints are exact, interpolation is monotone)
    res[:, 2] = np.maximum.accumulate(res[:, 2])
    return res
