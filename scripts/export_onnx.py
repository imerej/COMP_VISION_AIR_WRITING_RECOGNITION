"""Export a checkpoint (or a random-weight model) to ONNX, check parity, benchmark on CPU.

Usage:
    python scripts/export_onnx.py --checkpoint runs/x/best.pt [--out models/inkctc.onnx]
    python scripts/export_onnx.py --random [model.hidden=256 model.layers=3]   # speed only

Writes reports/bench.json (append-style list of runs, each with its model and machine).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from airwrite.config import load_config, resolve_path
from airwrite.recog.export import benchmark, export_onnx, parity
from airwrite.recog.model import InkCTC
from airwrite.utils import seed_all


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", type=Path)
    g.add_argument("--random", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--n-parity", type=int, default=20)
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_all(int(cfg["seed"]))
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        model = InkCTC(**ck["model_config"])
        model.load_state_dict(ck["state_dict"])
        name = a.checkpoint.stem
    else:
        mc = cfg["model"]
        model = InkCTC(n_in=5, hidden=int(mc["hidden"]), layers=int(mc["layers"]),
                       dropout=float(mc["dropout"]), n_classes=len(cfg["charset"]["labels"]))
        name = f"random_{mc['layers']}x{mc['hidden']}"
    model.eval()
    out = a.out or resolve_path(f"models/{name}.onnx")
    export_onnx(model, out)
    rng = np.random.default_rng(0)
    feats = [rng.standard_normal((int(t), 5)).astype(np.float32)
             for t in rng.integers(20, 1500, a.n_parity)]
    err = parity(model, out, feats)
    print(f"exported {out} ({out.stat().st_size / 1e6:.2f} MB), {model.n_params()} parameters; "
          f"parity on {len(feats)} sequences: max |diff| {err:.2e} "
          f"({'OK' if err <= 1e-4 else 'FAIL'} at 1e-4)")
    rows = benchmark(out, reps=a.reps)
    print("| threads | T | median ms | p90 ms |\n| --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['threads']} | {r['T']} | {r['median_ms']:.2f} | {r['p90_ms']:.2f} |")
    bench = resolve_path("reports/bench.json")
    runs = json.loads(bench.read_text()) if bench.exists() else []
    runs.append({"model": name, "config": model.config, "n_params": model.n_params(),
                 "weights": "checkpoint" if a.checkpoint else "random",
                 "parity_max_abs": err, "onnxruntime": onnxruntime.__version__,
                 "torch": torch.__version__, "cpu": cpu_name(), "n_cpus": os.cpu_count(),
                 "results": rows})
    bench.parent.mkdir(parents=True, exist_ok=True)
    bench.write_text(json.dumps(runs, indent=2))
    print(f"-> {bench}")
    return 0 if err <= 1e-4 else 1


if __name__ == "__main__":
    sys.exit(main())
