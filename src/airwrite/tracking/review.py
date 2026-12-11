"""Tracking quality metrics from a landmarks file (no drawing here).

Units: pixels of the stored frame, and "hand size" = wrist (0) to middle MCP (9)
distance in pixels, median over the video.
"""

from __future__ import annotations

import numpy as np

from airwrite.io.schemas import Landmarks

WRIST, MIDDLE_MCP, INDEX_TIP = 0, 9, 8


def tip_px(lm: Landmarks, landmark: int = INDEX_TIP) -> np.ndarray:
    """[N, 2] landmark position in pixels (raw camera view), NaN when absent."""
    size = lm.frame_size.astype(np.float64)
    return lm.lm_img[:, landmark, :2].astype(np.float64) * size


def hand_size_px(lm: Landmarks) -> np.ndarray:
    """[N] wrist -> middle MCP distance in pixels, NaN when absent."""
    size = lm.frame_size.astype(np.float64)
    d = (lm.lm_img[:, WRIST, :2] - lm.lm_img[:, MIDDLE_MCP, :2]).astype(np.float64) * size
    return np.linalg.norm(d, axis=1)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True as half-open index ranges [start, end)."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.size:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(),
                    strict=True))


def presence_stats(lm: Landmarks, flag_gap_ms: float) -> dict:
    """Presence ratio and gaps.

    A gap is a run of frames without hand *between* two frames with a hand;
    its length is the time between those two frames minus one median frame step,
    so one dropped frame at 30 fps counts as ~33 ms. Absence at the start or end
    of the video is reported separately.
    """
    p, t = lm.present, lm.t_ms.astype(np.float64)
    n = len(p)
    step = float(np.median(np.diff(t))) if n > 1 else 0.0
    gaps = []
    lead = trail = 0.0
    for s, e in runs(~p):
        if s == 0 and e == n:
            lead = float(t[-1] - t[0] + step)
        elif s == 0:
            lead = float(t[e] - t[0])
        elif e == n:
            trail = float(t[n - 1] - t[s - 1])
        else:
            gaps.append({"start_ms": int(t[s]), "frames": e - s,
                         "ms": float(t[e] - t[s - 1] - step)})
    long = [g for g in gaps if g["ms"] > flag_gap_ms]
    return {
        "frames": int(n),
        "present_ratio": float(p.mean()) if n else 0.0,
        "frame_step_ms": step,
        "n_gaps": len(gaps),
        "longest_gap_ms": max((g["ms"] for g in gaps), default=0.0),
        "n_gaps_over_flag": len(long),
        "gaps_over_flag": long,
        "absent_at_start_ms": float(lead),
        "absent_at_end_ms": float(trail),
    }


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average of [n, d] with odd window ``k``, edges by reflection."""
    if k <= 1:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="reflect") if len(x) > pad else np.pad(
        x, ((pad, pad), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), xp]), axis=0)
    return (c[k:] - c[:-k]) / k


def speed(xy: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    """[N] speed in px/s by central differences (NaN where a neighbour is missing)."""
    t = t_ms.astype(np.float64) / 1000.0
    v = np.full(len(xy), np.nan)
    if len(xy) < 3:
        return v
    d = np.linalg.norm(xy[2:] - xy[:-2], axis=1) / (t[2:] - t[:-2])
    v[1:-1] = d
    return v


def still_periods(
    xy: np.ndarray, t_ms: np.ndarray, hand_px: float, still_speed: float, min_ms: float,
    smooth_k: int = 5,
) -> list[tuple[int, int]]:
    """Runs where the smoothed tip moves slower than ``still_speed`` hand sizes/s for
    at least ``min_ms``, inside runs of continuous presence."""
    out = []
    ok = np.all(np.isfinite(xy), axis=1)
    for s, e in runs(ok):
        seg = moving_average(xy[s:e], smooth_k) if e - s >= smooth_k else xy[s:e]
        v = speed(seg, t_ms[s:e]) / hand_px
        slow = np.nan_to_num(v, nan=np.inf) < still_speed
        for a, b in runs(slow):
            if t_ms[s + b - 1] - t_ms[s + a] >= min_ms:
                out.append((s + a, s + b))
    return out


def jitter(
    lm: Landmarks, still_speed: float, min_ms: float, highpass_k: int,
) -> dict:
    """RMS of the high-pass residual of the tip during still periods.

    Residual = tip - centred moving average over ``highpass_k`` frames. The RMS
    is of the 2D residual vector length, in pixels and in % of hand size.
    """
    xy = tip_px(lm)
    hs = hand_size_px(lm)
    hand_px = float(np.nanmedian(hs)) if np.any(np.isfinite(hs)) else float("nan")
    if not np.isfinite(hand_px) or hand_px <= 0:
        return {"hand_size_px": hand_px, "n_still_periods": 0, "still_ms": 0.0,
                "jitter_rms_px": float("nan"), "jitter_pct_hand": float("nan")}
    periods = still_periods(xy, lm.t_ms, hand_px, still_speed, min_ms)
    res = []
    trim = highpass_k // 2
    for s, e in periods:
        seg = xy[s:e]
        r = seg - moving_average(seg, highpass_k)
        if len(r) > 2 * trim:
            res.append(r[trim:len(r) - trim])  # drop edges where the average is reflected
    still_ms = float(sum(lm.t_ms[e - 1] - lm.t_ms[s] for s, e in periods))
    if not res:
        return {"hand_size_px": hand_px, "n_still_periods": len(periods), "still_ms": still_ms,
                "jitter_rms_px": float("nan"), "jitter_pct_hand": float("nan")}
    r = np.vstack(res)
    rms = float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))
    return {
        "hand_size_px": hand_px,
        "n_still_periods": len(periods),
        "still_ms": still_ms,
        "still_frames_used": int(len(r)),
        "jitter_rms_px": rms,
        "jitter_pct_hand": 100.0 * rms / hand_px,
    }


def handedness_consistency(lm: Landmarks) -> dict:
    h = lm.handedness[lm.present]
    if not h.size:
        return {"majority": None, "consistency": float("nan"), "n_flips": 0}
    counts = np.bincount(h.astype(np.int64), minlength=2)
    maj = int(counts.argmax())
    return {
        "majority": {0: "Left", 1: "Right"}[maj],
        "consistency": float(counts[maj] / h.size),
        "n_flips": int(np.sum(np.diff(h) != 0)),
        "mean_score": float(lm.handedness_score[lm.present].mean()),
    }


def tracking_report(lm: Landmarks, review_cfg: dict) -> dict:
    r = review_cfg
    pres = presence_stats(lm, float(r["flag_gap_ms"]))
    jit = jitter(lm, float(r["still_speed"]), float(r["still_min_ms"]), int(r["highpass_frames"]))
    hand = handedness_consistency(lm)
    flags = []
    if pres["n_gaps_over_flag"]:
        flags.append(f"{pres['n_gaps_over_flag']} gap(s) over {r['flag_gap_ms']} ms "
                     f"(longest {pres['longest_gap_ms']:.0f} ms)")
    if np.isfinite(jit["jitter_pct_hand"]) and jit["jitter_pct_hand"] > r["flag_jitter_pct"]:
        flags.append(f"jitter {jit['jitter_pct_hand']:.2f}% of hand size "
                     f"> {r['flag_jitter_pct']}%")
    if not np.isfinite(jit["jitter_pct_hand"]):
        flags.append("no still period long enough to measure jitter")
    return {"video_id": lm.meta.get("video_id"), "presence": pres, "jitter": jit,
            "handedness": hand, "flags": flags,
            "mirrored": lm.meta.get("mirrored"), "frame_size": lm.frame_size.tolist()}
