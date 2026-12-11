"""Tune the One Euro filter on recorded clips: jitter in still periods vs lag in motion.

Procedure (README Prompt 3): beta = 0, lower min_cutoff until a still finger stops
jittering; then raise beta until fast strokes stop lagging.

Jitter = RMS high-pass residual in still periods (hand units); its reduction is
raw / filtered. Lag = delay of the filtered tip behind a zero-phase Savitzky-Golay
reference during the faster half of the motion (ms).

Usage:
    python scripts/tune_one_euro.py data/landmarks/*.npz [--out reports/ink/one_euro_tuning.png]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.ink.builder import clean_trajectory, filter_quality
from airwrite.io.schemas import load_landmarks

MIN_CUTOFFS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
BETAS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
D_CUTOFFS = [0.5, 1.0, 2.0]


def evaluate(trs, cfg, min_cutoff, beta, d_cutoff=None):
    c = copy.deepcopy(cfg)
    c["ink"]["smoothing"] = "one_euro"
    c["ink"]["one_euro"].update(min_cutoff=min_cutoff, beta=beta)
    if d_cutoff is not None:
        c["ink"]["one_euro"]["d_cutoff"] = d_cutoff
    q = [filter_quality(tr, c["ink"], c["review"]) for tr in trs]
    red = [x["jitter_reduction"] for x in q if np.isfinite(x["jitter_reduction"])]
    lag = [x["lag_ms"] for x in q if np.isfinite(x["lag_ms"])]
    jf = [x["jitter_filtered"] for x in q if np.isfinite(x["jitter_filtered"])]
    return {"min_cutoff": min_cutoff, "beta": beta,
            "d_cutoff": c["ink"]["one_euro"]["d_cutoff"],
            "jitter_reduction": float(np.median(red)) if red else float("nan"),
            "jitter_filtered": float(np.median(jf)) if jf else float("nan"),
            "lag_ms": float(np.median(lag)) if lag else float("nan"),
            "per_clip": q}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="npz files, then key.sub=value overrides")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--target-reduction", type=float, default=5.0)
    parser.add_argument("--target-lag-ms", type=float, default=30.0)
    args = parser.parse_args()
    cfg = load_config(args.config, [a for a in args.inputs if "=" in a])
    files = [Path(a) for a in args.inputs if "=" not in a]
    out = args.out or resolve_path("reports/ink/one_euro_tuning.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    trs = [clean_trajectory(load_landmarks(f), cfg)[0] for f in files]
    d_cut = cfg["ink"]["one_euro"]["d_cutoff"]

    # step 1: beta = 0, sweep min_cutoff
    step1 = [evaluate(trs, cfg, mc, 0.0) for mc in MIN_CUTOFFS]
    print(f"Step 1: beta = 0 (d_cutoff = {d_cut} Hz), median over clips")
    print("| min_cutoff Hz | jitter reduction x | lag ms |")
    print("| --- | --- | --- |")
    for r in step1:
        print(f"| {r['min_cutoff']} | {r['jitter_reduction']:.2f} | {r['lag_ms']:.0f} |")
    ok = [r for r in step1 if r["jitter_reduction"] >= args.target_reduction]
    mc = max(ok, key=lambda r: r["min_cutoff"])["min_cutoff"] if ok else min(MIN_CUTOFFS)
    print(f"-> min_cutoff = {mc} (highest with reduction >= {args.target_reduction}x)")

    # step 2: sweep beta at that min_cutoff
    step2 = [evaluate(trs, cfg, mc, b) for b in BETAS]
    print(f"\nStep 2: min_cutoff = {mc}")
    print("| beta | jitter reduction x | lag ms |")
    print("| --- | --- | --- |")
    for r in step2:
        print(f"| {r['beta']} | {r['jitter_reduction']:.2f} | {r['lag_ms']:.0f} |")
    good = [r for r in step2 if r["lag_ms"] <= args.target_lag_ms]
    pick = min(good, key=lambda r: r["beta"]) if good else min(step2, key=lambda r: r["lag_ms"])
    print(f"-> beta = {pick['beta']}: reduction {pick['jitter_reduction']:.2f}x, "
          f"lag {pick['lag_ms']:.0f} ms"
          + ("" if good else f"  (no beta reached {args.target_lag_ms} ms)"))

    # step 3: the two-step procedure can miss both targets; search the full grid
    grid = [evaluate(trs, cfg, m, b, d) for d in D_CUTOFFS for m in MIN_CUTOFFS[:6]
            for b in BETAS[1:]]
    both = [r for r in grid if r["jitter_reduction"] >= args.target_reduction
            and r["lag_ms"] <= args.target_lag_ms]
    print(f"\nStep 3: full grid ({len(grid)} settings), {len(both)} meet both targets")
    within = sorted([r for r in grid if r["lag_ms"] <= args.target_lag_ms],
                    key=lambda r: -r["jitter_reduction"])
    print("| d_cutoff | min_cutoff | beta | jitter reduction x | lag ms |")
    print("| --- | --- | --- | --- | --- |")
    for r in within[:6]:
        print(f"| {r['d_cutoff']} | {r['min_cutoff']} | {r['beta']} | "
              f"{r['jitter_reduction']:.2f} | {r['lag_ms']:.0f} |")
    if within:
        pick = within[0]
        print(f"-> chosen: d_cutoff {pick['d_cutoff']}, min_cutoff {pick['min_cutoff']}, "
              f"beta {pick['beta']} (most jitter reduction with lag <= {args.target_lag_ms} ms)")

    cur = cfg["ink"]["one_euro"]
    now = evaluate(trs, cfg, cur["min_cutoff"], cur["beta"], cur["d_cutoff"])
    print(f"current config (min_cutoff {cur['min_cutoff']}, beta {cur['beta']}, "
          f"d_cutoff {cur['d_cutoff']}): reduction {now['jitter_reduction']:.2f}x, "
          f"lag {now['lag_ms']:.0f} ms")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), dpi=110)
    ax = axs[0]
    ax.plot([r["min_cutoff"] for r in step1], [r["jitter_reduction"] for r in step1], "o-",
            label="jitter reduction (x)")
    ax.axhline(args.target_reduction, ls=":", c="gray")
    ax.set_xlabel("min_cutoff (Hz), beta = 0")
    ax.set_ylabel("jitter reduction (x)")
    ax2 = ax.twinx()
    ax2.plot([r["min_cutoff"] for r in step1], [r["lag_ms"] for r in step1], "s--", c="C1",
             label="lag (ms)")
    ax2.set_ylabel("lag (ms)", color="C1")
    ax.set_title("Step 1: min_cutoff")
    ax = axs[1]
    ax.plot([r["beta"] for r in step2], [r["jitter_reduction"] for r in step2], "o-")
    ax.axhline(args.target_reduction, ls=":", c="gray")
    ax.set_xlabel(f"beta, min_cutoff = {mc} Hz")
    ax.set_ylabel("jitter reduction (x)")
    ax2 = ax.twinx()
    ax2.plot([r["beta"] for r in step2], [r["lag_ms"] for r in step2], "s--", c="C1")
    ax2.axhline(args.target_lag_ms, ls=":", c="C1")
    ax2.set_ylabel("lag (ms)", color="C1")
    ax.set_title("Step 2: beta")
    fig.suptitle(f"One Euro tuning on {len(files)} clip(s)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

    strip = lambda rows: [{k: v for k, v in r.items() if k != "per_clip"} for r in rows]  # noqa: E731
    result = {
        "files": [str(f) for f in files],
        "chosen": {k: pick[k] for k in ("min_cutoff", "beta", "d_cutoff")},
        "chosen_metrics": {k: pick[k] for k in ("jitter_reduction", "jitter_filtered", "lag_ms")},
        "current_config": {**dict(cur), **{k: now[k] for k in (
            "jitter_reduction", "jitter_filtered", "lag_ms")}},
        "step1": strip(step1), "step2": strip(step2), "grid": strip(grid),
    }
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    dump_config(cfg, out.parent / "tune_one_euro.config.yaml")
    print(f"\nplot: {out}\njson: {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
