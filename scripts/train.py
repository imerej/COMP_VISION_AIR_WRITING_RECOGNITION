"""Train or fine-tune the BiLSTM-CTC recognizer (see airwrite.recog.train).

Usage:
    python scripts/train.py [--run-name NAME] [--init runs/pre/best.pt] [--max-samples 1000]
        [train.sources="{iamondb: 0.7, own: 0.3}" train.augment_sources="[iamondb]" ...]

Sanity pass (README Prompt 11): --max-samples 1000 train.epochs=1
Fine-tuning (Prompt 12): --init <pretrained best.pt> train.lr_scale=0.3
    train.sources="{own: 0.6, iamondb: 0.4}"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from airwrite.config import load_config, resolve_path
from airwrite.data.manifest import read_manifest
from airwrite.recog.train import train


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--manifest", type=Path, action="append", default=None,
                   help="repeatable; rows of all manifests are combined")
    p.add_argument("--run-name", default=None)
    p.add_argument("--init", type=Path, default=None)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    if a.threads:
        import torch

        torch.set_num_threads(a.threads)
    rows = [r for m in (a.manifest or [resolve_path(cfg["paths"]["manifest"])])
            for r in read_manifest(m)]
    name = a.run_name or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run = resolve_path(cfg["paths"]["runs"]) / name
    out = train(cfg, rows, run, a.init, a.max_samples)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
