"""Propose gesture thresholds (theta_ext, theta_curl) from finger bends.

With cue labels (live calibration) the WRITE / HOVER / PALM frames are known. Without
labels (a recorded clip), index bends are split into two groups by 2-means.

Rules, with W = index bend while writing, H = index bend with the hand closed:
  theta_curl: halfway between W's 99.5th percentile and H's 10th percentile, so writing
              never reads as closed and closing is caught early;
  theta_ext:  halfway between W's 90th percentile and H's 1st percentile, kept at least
              ``min_gap`` below theta_curl (hysteresis band).
A warning is raised when the groups overlap (no safe threshold).
"""

from __future__ import annotations

import numpy as np

from airwrite.ink.gesture import HandState


def two_means(x: np.ndarray, iters: int = 50) -> np.ndarray:
    """Labels 0 (low) / 1 (high) by 1D 2-means; NaN -> -1."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    lab = np.full(len(x), -1)
    if ok.sum() < 2:
        return lab
    v = x[ok]
    c = np.percentile(v, [10, 90]).astype(float)
    for _ in range(iters):
        a = np.abs(v[:, None] - c[None]).argmin(1)
        new = np.array([v[a == k].mean() if np.any(a == k) else c[k] for k in (0, 1)])
        if np.allclose(new, c):
            break
        c = new
    lab[ok] = np.abs(v[:, None] - c[None]).argmin(1)
    if c[0] > c[1]:
        lab[ok] = 1 - lab[ok]
    return lab


def propose(bends: np.ndarray, labels: np.ndarray | None = None, min_gap: float = 15.0) -> dict:
    """``bends`` [N, 4] (index, middle, ring, pinky); ``labels`` HandState per frame or None."""
    idx = bends[:, 0]
    if labels is None:
        g = two_means(idx)
        w, h = idx[g == 0], idx[g == 1]
        source = "2-means on index bend"
        palm = np.empty((0, 4))
    else:
        labels = np.asarray(labels)
        w = idx[labels == HandState.WRITE]
        h = idx[labels == HandState.HOVER]
        palm = bends[labels == HandState.PALM]
        source = "cue labels"
    w, h = w[np.isfinite(w)], h[np.isfinite(h)]
    out: dict = {"source": source, "n_write": int(w.size), "n_hover": int(h.size),
                 "n_palm": int(len(palm)), "warnings": []}
    if w.size < 10 or h.size < 10:
        out["warnings"].append("not enough WRITE or HOVER frames to propose thresholds")
        return out
    wq = np.percentile(w, [50, 90, 99, 99.5, 100])
    hq = np.percentile(h, [0, 1, 10, 50])
    curl = 0.5 * (wq[3] + hq[2])
    ext = min(0.5 * (wq[1] + hq[1]), curl - min_gap)
    out.update({
        "write_index_bend": {"p50": wq[0], "p90": wq[1], "p99": wq[2], "p99.5": wq[3],
                             "max": wq[4]},
        "hover_index_bend": {"min": hq[0], "p1": hq[1], "p10": hq[2], "p50": hq[3]},
        "theta_ext": round(float(ext), 1),
        "theta_curl": round(float(curl), 1),
        "write_frames_above_curl": float(np.mean(w > curl)),
        "hover_frames_below_curl": float(np.mean(h <= curl)),
    })
    if wq[3] >= hq[2]:
        out["warnings"].append("WRITE and HOVER index bends overlap: thresholds are unreliable")
    if len(palm):
        others = palm[:, 1:]
        share = float(np.mean(np.all(others < ext, axis=1)))
        out["palm_frames_all_extended"] = share
        if share < 0.8:
            out["warnings"].append(f"only {share:.0%} of PALM frames have all fingers below "
                                   f"theta_ext; spread the fingers more or raise theta_ext")
    return out
