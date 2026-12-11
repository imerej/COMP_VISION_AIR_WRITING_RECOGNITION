"""Fit the AR(1) tracker-noise model used by augmentation (README Prompt 8, transform b).

Residual = cleaned (unsmoothed) fingertip track minus a zero-phase Savitzky-Golay(9, 3)
reference, in hand units per frame. ``--where still`` (default) keeps only still periods
(review.still_speed / still_min_ms), so the residual is tracker noise; ``--where all`` uses
every valid segment, where the residual also contains fast writing the reference misses.

Usage:
    python scripts/fit_jitter.py data/landmarks/*.npz [--out reports/augment/jitter_ar1.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from airwrite.config import load_config, resolve_path
from airwrite.data.augment import fit_ar1
from airwrite.ink import clean
from airwrite.ink.builder import clean_trajectory, still_mask
from airwrite.io.schemas import load_landmarks


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("npz", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--where", choices=("still", "all"), default="still")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config)
    res, steps, per_file = [], [], {}
    for f in a.npz:
        lm = load_landmarks(f)
        tr, _ = clean_trajectory(lm, cfg)
        n0 = len(res)
        rv = cfg["review"]
        still = still_mask(tr, float(rv["still_speed"]), float(rv["still_min_ms"])) \
            if a.where == "still" else np.ones(len(tr), bool)
        for s, e in clean.segments(tr):
            if e - s < 15:
                continue
            r = tr.xy[s:e] - savgol_filter(tr.xy[s:e], 9, 3, axis=0)
            for s2, e2 in clean.runs(still[s:e]):
                if e2 - s2 >= 5:
                    res.append(r[s2:e2])
                    steps.append(np.diff(tr.t_ms[s + s2:s + e2]))
        if len(res) > n0:
            per_file[f.stem] = fit_ar1(res[n0:]).to_dict()
    if not res:
        print("no usable segments")
        return 1
    fps = 1000.0 / float(np.median(np.concatenate(steps)))
    m = fit_ar1(res, fps)
    out = a.out or resolve_path(cfg["augment"]["ar1_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**m.to_dict(), "where": a.where,
                               "files": [x.name for x in a.npz],
                               "n_points": int(sum(len(r) for r in res)),
                               "per_file": per_file}, indent=2))
    print(f"AR(1): phi {np.round(m.phi, 3).tolist()}, sigma {np.round(m.sigma, 4).tolist()} "
          f"hand units/frame at {fps:.1f} fps, from {sum(len(r) for r in res)} points -> {out}")
    for k, v in per_file.items():
        print(f"  {k}: phi {np.round(v['phi'], 3).tolist()}, "
              f"sigma {np.round(v['sigma'], 4).tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
