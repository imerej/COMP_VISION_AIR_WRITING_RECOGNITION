"""Ink sample -> per-point features [T, 5]: dx, dy, dt, pen, stroke_start."""

from __future__ import annotations

import numpy as np

from airwrite.io.schemas import InkSample

N_FEATURES = 5
FEATURE_NAMES = ["dx", "dy", "dt", "pen", "stroke_start"]


def normalize_points(arr: np.ndarray, method: str) -> np.ndarray:
    """Scale x, y. 'hand': unchanged (already hand units). 'bbox_height': divide by the
    height of the pen-down ink (falls back to all points, then to 1)."""
    out = arr.astype(np.float64).copy()
    if method == "hand":
        return out
    if method == "bbox_height":
        down = out[out[:, 3] == 1]
        ref = down if len(down) >= 2 else out
        h = float(np.ptp(ref[:, 1])) if len(ref) >= 2 else 0.0
        out[:, :2] /= h if h > 1e-9 else 1.0
        return out
    raise ValueError(f"unknown norm method {method!r}")


def ink_features(sample: InkSample | np.ndarray, method: str = "hand",
                 dt_clip_s: float = 0.5) -> np.ndarray:
    """float32 [T, 5]. First point: dx = dy = dt = 0. dt in seconds, clipped to
    [0, dt_clip_s]. stroke_start = 1 on the first point of each pen-down run."""
    arr = sample.to_array() if isinstance(sample, InkSample) else np.asarray(sample, float)
    arr = normalize_points(arr, method)
    n = len(arr)
    f = np.zeros((n, N_FEATURES), np.float32)
    if n == 0:
        return f
    f[1:, 0] = np.diff(arr[:, 0])
    f[1:, 1] = np.diff(arr[:, 1])
    f[1:, 2] = np.clip(np.diff(arr[:, 2]) / 1000.0, 0.0, dt_clip_s)
    pen = arr[:, 3] == 1
    f[:, 3] = pen
    f[:, 4] = pen & np.r_[True, ~pen[:-1]]
    return f


def feature_stats(feats: list[np.ndarray]) -> dict:
    """Mean and std per feature over all points (for standardisation; stored in checkpoints).
    pen and stroke_start are binary and left unscaled (mean 0, std 1)."""
    x = np.concatenate(feats, axis=0).astype(np.float64)
    mean = x.mean(0)
    std = x.std(0)
    mean[3:], std[3:] = 0.0, 1.0
    std[std < 1e-8] = 1.0
    return {"mean": mean.astype(np.float32).tolist(), "std": std.astype(np.float32).tolist(),
            "names": FEATURE_NAMES}


def standardize(f: np.ndarray, stats: dict | None) -> np.ndarray:
    if stats is None:
        return f
    return ((f - np.asarray(stats["mean"], np.float32)) /
            np.asarray(stats["std"], np.float32)).astype(np.float32)
