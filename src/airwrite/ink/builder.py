"""Landmarks -> clean ink samples (Prompt 3 pipeline; the pen gesture comes in Prompt 4).

Order: tip in writer view and hand units -> gap filling -> jump rejection -> gap
filling again -> split at long gaps -> smoothing per segment -> arc-length resampling.
"""

from __future__ import annotations

import numpy as np

from airwrite.ink import clean
from airwrite.ink.normalize import resample
from airwrite.ink.one_euro import savgol, smooth
from airwrite.io.schemas import InkSample, Landmarks


def clean_trajectory(lm: Landmarks, cfg: dict) -> tuple[clean.Trajectory, dict]:
    """Writer-view hand-unit tip with gaps filled and jumps rejected (not smoothed)."""
    ink = cfg["ink"]
    tr = clean.tip_trajectory(lm, float(ink["scale_median_s"]))
    gap = float(ink["gap_fill_ms"])
    filled1 = clean.fill_gaps(tr, gap)
    tr.events = [e for e in tr.events if e["type"] != "gap"]  # recomputed after rejection
    rejected = clean.reject_jumps(tr, float(ink["v_max"]), max_hold_ms=gap)
    filled2 = clean.fill_gaps(tr, gap)
    stats = {"frames": len(tr), "frames_with_hand": int(lm.present.sum()),
             "filled_before_rejection": filled1, "jumps_rejected": rejected,
             "filled_after_rejection": filled2,
             "long_gaps": sum(e["type"] == "gap" for e in tr.events), **tr.info}
    return tr, stats


def smooth_segments(tr: clean.Trajectory, ink_cfg: dict) -> np.ndarray:
    """Smoothed copy of ``tr.xy``; each valid segment is filtered on its own."""
    out = np.full_like(tr.xy, np.nan)
    for s, e in clean.segments(tr):
        out[s:e] = smooth(tr.xy[s:e], tr.t_ms[s:e], ink_cfg)
    return out


def build_session(lm: Landmarks, cfg: dict, writer: str = "unknown",
                  label: str = "") -> tuple[list[InkSample], dict]:
    """One ink sample per continuous segment, ids ``<video_id>_seg<k>``.

    Pen state is not known yet (Prompt 4), so every point has ``pen = 1`` and
    ``mode = "connected"``; ``label`` (the whole clip's text) goes into meta.
    """
    ink = cfg["ink"]
    vid = lm.meta.get("video_id", "video")
    tr, stats = clean_trajectory(lm, cfg)
    sm = smooth_segments(tr, ink)
    step = float(ink["resample_step"])
    samples = []
    for k, (s, e) in enumerate(clean.segments(tr)):
        t = tr.t_ms[s:e].astype(np.float64)
        pts = np.column_stack([sm[s:e], t - t[0], np.ones(e - s)])
        pts = resample(pts, step)
        samples.append(InkSample(
            id=f"{vid}_seg{k:02d}", writer=writer, label="", source="own", mode="connected",
            units="hand",
            points=[[round(float(x), 5), round(float(y), 5), round(float(tt), 2), int(p)]
                    for x, y, tt, p in pts],
            meta={"video_id": vid, "t0_ms": int(tr.t_ms[s]), "t1_ms": int(tr.t_ms[e - 1]),
                  "frames": int(e - s), "session_label": label,
                  "flags": ["pen_unknown"], "smoothing": ink["smoothing"]},
        ))
    stats.update({"n_segments": len(samples),
                  "points_before_resample": int(sum(e - s for s, e in clean.segments(tr))),
                  "points_after_resample": int(sum(x.n_points for x in samples)),
                  "events": tr.events})
    return samples, stats


# --------------------------------------------------------------------------- quality


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), xp]), axis=0)
    return (c[k:] - c[:-k]) / k


def still_mask(tr: clean.Trajectory, still_speed: float, min_ms: float, k: int = 5) -> np.ndarray:
    """Frames inside still periods (smoothed speed < ``still_speed`` units/s for >= min_ms)."""
    mask = np.zeros(len(tr), bool)
    t = tr.t_ms.astype(np.float64)
    for s, e in clean.segments(tr):
        if e - s < max(k, 3):
            continue
        p = moving_average(tr.xy[s:e], k)
        v = np.full(e - s, np.inf)
        v[1:-1] = np.linalg.norm(p[2:] - p[:-2], axis=1) / ((t[s + 2:e] - t[s:e - 2]) / 1000.0)
        for a, b in clean.runs(v < still_speed):
            if t[s + b - 1] - t[s + a] >= min_ms:
                mask[s + a:s + b] = True
    return mask


def jitter_rms(xy: np.ndarray, mask: np.ndarray, k: int = 5) -> float:
    """RMS of ``xy - moving_average(xy)`` over masked frames (edges of runs dropped)."""
    res = []
    for s, e in clean.runs(mask):
        if e - s <= 2 * (k // 2) + 1:
            continue
        seg = xy[s:e]
        r = (seg - moving_average(seg, k))[k // 2:len(seg) - k // 2]
        res.append(r)
    if not res:
        return float("nan")
    r = np.vstack(res)
    return float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))


def lag_ms(t_ms: np.ndarray, ref: np.ndarray, filt: np.ndarray, mask: np.ndarray | None = None,
           max_ms: float = 200.0, step_ms: float = 1.0) -> float:
    """Delay d minimising |filt(t) - ref(t - d)|^2 over masked samples (grid search)."""
    t = t_ms.astype(np.float64)
    m = np.ones(len(t), bool) if mask is None else mask
    m = m & np.all(np.isfinite(ref), axis=1) & np.all(np.isfinite(filt), axis=1)
    if m.sum() < 5:
        return float("nan")
    best, best_d = np.inf, 0.0
    tt = t[m]
    for d in np.arange(-max_ms / 4, max_ms + step_ms, step_ms):
        shifted = np.stack([np.interp(tt - d, t, ref[:, j]) for j in range(ref.shape[1])], axis=1)
        err = float(np.mean(np.sum((filt[m] - shifted) ** 2, axis=1)))
        if err < best:
            best, best_d = err, float(d)
    return best_d


def filter_quality(tr: clean.Trajectory, ink_cfg: dict, review_cfg: dict) -> dict:
    """Jitter in still periods (raw vs smoothed) and lag vs a zero-phase reference
    during fast motion, per segment, in hand units and ms."""
    sm = smooth_segments(tr, ink_cfg)
    still = still_mask(tr, float(review_cfg["still_speed"]), float(review_cfg["still_min_ms"]))
    j_raw = jitter_rms(tr.xy, still)
    j_f = jitter_rms(sm, still)
    lags, weights = [], []
    for s, e in clean.segments(tr):
        if e - s < 15:
            continue
        seg_t = tr.t_ms[s:e]
        ref = savgol(tr.xy[s:e], 9, 3)
        v = np.full(e - s, 0.0)
        tt = seg_t.astype(np.float64) / 1000.0
        v[1:-1] = np.linalg.norm(ref[2:] - ref[:-2], axis=1) / (tt[2:] - tt[:-2])
        fast = v > np.percentile(v, 50)
        d = lag_ms(seg_t, ref, sm[s:e], fast)
        if np.isfinite(d):
            lags.append(d)
            weights.append(int(fast.sum()))
    lag = float(np.average(lags, weights=weights)) if lags else float("nan")
    return {"jitter_raw": j_raw, "jitter_filtered": j_f,
            "jitter_reduction": j_raw / j_f if j_f and np.isfinite(j_f) else float("nan"),
            "still_frames": int(still.sum()), "lag_ms": lag}
