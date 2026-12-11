"""Fingertip trajectory from landmarks: writer view, hand units, gap filling, jump rejection."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from airwrite.io.schemas import Landmarks

WRIST, MIDDLE_MCP, INDEX_TIP = 0, 9, 8


@dataclass
class Trajectory:
    """Per-frame track. ``xy`` is NaN where there is no point."""

    t_ms: np.ndarray          # int64 [N]
    xy: np.ndarray            # float64 [N, 2]
    pen: np.ndarray           # int8 [N]
    units: str = "px"
    events: list[dict] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t_ms)

    @property
    def valid(self) -> np.ndarray:
        return np.all(np.isfinite(self.xy), axis=1)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True as half-open ranges [start, end)."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.size:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(),
                    strict=True))


def landmark_px(lm: Landmarks, idx: int) -> np.ndarray:
    return lm.lm_img[:, idx, :2].astype(np.float64) * lm.frame_size.astype(np.float64)


def hand_scale_px(lm: Landmarks, window_s: float = 1.0) -> np.ndarray:
    """[N] wrist -> middle MCP distance in px, smoothed by a centred rolling median
    over ``window_s`` (present frames only); NaN where no hand."""
    raw = np.linalg.norm(landmark_px(lm, WRIST) - landmark_px(lm, MIDDLE_MCP), axis=1)
    t = lm.t_ms.astype(np.float64)
    out = np.full(len(raw), np.nan)
    ok = np.isfinite(raw)
    half = window_s * 500.0
    idx = np.flatnonzero(ok)
    if not idx.size:
        return out
    tt = t[idx]
    lo = np.searchsorted(tt, tt - half, side="left")
    hi = np.searchsorted(tt, tt + half, side="right")
    vals = raw[idx]
    out[idx] = [np.median(vals[a:b]) for a, b in zip(lo, hi, strict=True)]
    return out


def needs_flip(meta: dict) -> bool:
    """Writer view: flip camera x unless the video is already mirrored."""
    return not bool(meta.get("mirrored"))


def tip_trajectory(lm: Landmarks, scale_window_s: float = 1.0,
                   landmark: int = INDEX_TIP, ref: dict | None = None) -> Trajectory:
    """A landmark in writer view and hand units, relative to the first valid point.

    ``ref`` (another trajectory's ``info``) reuses its origin and scale, so several
    landmarks share one coordinate frame.
    """
    xy = landmark_px(lm, landmark)
    fw = float(lm.frame_size[0])
    flip = needs_flip(lm.meta)
    if flip:
        xy[:, 0] = fw - xy[:, 0]
    scale = hand_scale_px(lm, scale_window_s)
    median_scale = float(np.nanmedian(scale)) if np.any(np.isfinite(scale)) else float("nan")
    valid = np.all(np.isfinite(xy), axis=1)
    p0 = xy[np.argmax(valid)] if valid.any() else np.zeros(2)
    if ref is not None:
        p0, median_scale = np.asarray(ref["p0_px"], dtype=np.float64), float(ref["median_scale_px"])
    hu = (xy - p0) / median_scale
    return Trajectory(
        t_ms=lm.t_ms.astype(np.int64).copy(),
        xy=hu,
        pen=np.where(valid, 1, 0).astype(np.int8),
        units="hand",
        info={"median_scale_px": median_scale, "flipped_x": flip, "p0_px": p0.tolist(),
              "scale_px_p05_p95": (np.nanpercentile(scale, [5, 95]).tolist()
                                   if np.any(np.isfinite(scale)) else None)},
    )


def frame_step_ms(t_ms: np.ndarray) -> float:
    return float(np.median(np.diff(t_ms))) if len(t_ms) > 1 else 0.0


def fill_gaps(tr: Trajectory, max_gap_ms: float) -> int:
    """Linearly interpolate NaN runs between valid points when the missing time
    (``t_after - t_before - one frame step``) is at most ``max_gap_ms``. Returns frames filled.

    Longer gaps stay NaN and are recorded as ``gap`` events.
    """
    t = tr.t_ms.astype(np.float64)
    step = frame_step_ms(tr.t_ms)
    ok = tr.valid
    filled = 0
    n = len(tr)
    for s, e in runs(~ok):
        if s == 0 or e == n:
            continue
        missing = t[e] - t[s - 1] - step
        if missing <= max_gap_ms + 1e-9:
            w = (t[s:e] - t[s - 1]) / (t[e] - t[s - 1])
            tr.xy[s:e] = tr.xy[s - 1] + w[:, None] * (tr.xy[e] - tr.xy[s - 1])
            tr.pen[s:e] = tr.pen[s - 1]
            filled += e - s
        else:
            tr.events.append({"type": "gap", "start_ms": int(t[s]), "end_ms": int(t[e]),
                              "missing_ms": float(missing)})
    return filled


def reject_jumps(tr: Trajectory, v_max: float, max_hold_ms: float) -> int:
    """Set to NaN points reached from the last accepted point faster than ``v_max``
    (units per second). If rejections last longer than ``max_hold_ms``, the current
    point is accepted as a new start (the hole then becomes a long gap). Returns count.
    """
    t = tr.t_ms.astype(np.float64)
    step = frame_step_ms(tr.t_ms)
    last = None
    rejected = 0
    for i in np.flatnonzero(tr.valid):
        if last is None:
            last = i
            continue
        dt = (t[i] - t[last]) / 1000.0
        v = float(np.linalg.norm(tr.xy[i] - tr.xy[last])) / dt
        # "missing" is measured as in fill_gaps, so an accepted relocation always leaves a
        # hole that fill_gaps will not bridge (no fake stroke to the new position)
        missing = t[i] - t[last] - step
        if v > v_max and missing <= max_hold_ms + 1e-9:
            tr.xy[i] = np.nan
            rejected += 1
            tr.events.append({"type": "jump", "t_ms": int(t[i]), "speed": v})
        else:
            last = i
    tr.pen[~tr.valid] = 0
    return rejected


def segments(tr: Trajectory) -> list[tuple[int, int]]:
    """Runs of valid points (split at the gaps that were too long to fill)."""
    return runs(tr.valid)
