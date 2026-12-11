"""One Euro filter with real timestamps (variable rate), plus an offline Savitzky-Golay option.

Casiez, Roussel and Vogel (2012). With ``tau = 1 / (2 pi cutoff)`` and
``alpha = 1 / (1 + tau / dt)``:

    dx     = (x - previous x_hat) / dt
    dx_hat = lowpass(dx, alpha(d_cutoff))
    cutoff = min_cutoff + beta * |dx_hat|
    x_hat  = lowpass(x, alpha(cutoff))

For 2D points the speed ``|dx_hat|`` is the vector norm, so both axes share one cutoff.
"""

from __future__ import annotations

import math

import numpy as np


def smoothing_alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Streaming One Euro filter over vectors (shape ``(d,)``); timestamps in seconds."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, beta >= 0")
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self.x_hat: np.ndarray | None = None
        self.dx_hat: np.ndarray | None = None
        self.t_prev: float | None = None

    def __call__(self, x, t_s: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.x_hat is None:
            self.x_hat, self.dx_hat, self.t_prev = x.copy(), np.zeros_like(x), t_s
            return self.x_hat.copy()
        dt = t_s - self.t_prev
        if dt <= 0:
            raise ValueError("timestamps must increase strictly")
        self.t_prev = t_s
        dx = (x - self.x_hat) / dt
        a_d = smoothing_alpha(self.d_cutoff, dt)
        self.dx_hat = a_d * dx + (1 - a_d) * self.dx_hat
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx_hat))
        a = smoothing_alpha(cutoff, dt)
        self.x_hat = a * x + (1 - a) * self.x_hat
        return self.x_hat.copy()


def one_euro(xy: np.ndarray, t_ms: np.ndarray, min_cutoff: float, beta: float,
             d_cutoff: float) -> np.ndarray:
    """Filter an [N, d] series (no NaNs) with timestamps in ms."""
    f = OneEuroFilter(min_cutoff, beta, d_cutoff)
    out = np.empty_like(np.asarray(xy, dtype=np.float64))
    for i, (p, t) in enumerate(zip(xy, t_ms, strict=True)):
        out[i] = f(p, float(t) / 1000.0)
    return out


def savgol(xy: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Zero-phase Savitzky-Golay smoothing (offline; assumes near-uniform sampling)."""
    from scipy.signal import savgol_filter

    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    w = min(window, n if n % 2 else n - 1)
    if w <= polyorder:
        return xy.copy()
    return savgol_filter(xy, w, polyorder, axis=0, mode="interp")


def smooth(xy: np.ndarray, t_ms: np.ndarray, ink_cfg: dict) -> np.ndarray:
    method = ink_cfg["smoothing"]
    if method == "one_euro":
        p = ink_cfg["one_euro"]
        return one_euro(xy, t_ms, float(p["min_cutoff"]), float(p["beta"]), float(p["d_cutoff"]))
    if method == "savgol":
        p = ink_cfg["savgol"]
        return savgol(xy, int(p["window"]), int(p["polyorder"]))
    if method == "none":
        return np.asarray(xy, dtype=np.float64).copy()
    raise ValueError(f"unknown smoothing {method!r}")
