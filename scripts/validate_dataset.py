"""Validate recorded samples (data/raw/rec by default): complete files, metadata, dropped frames.

Usage:
    python scripts/validate_dataset.py [--root data/raw/rec] [--json reports/validate.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from airwrite.config import load_config, resolve_path
from airwrite.data.validate import check_dataset


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config)
    root = a.root or resolve_path(cfg["paths"]["raw"]) / "rec"
    rep = check_dataset(root)
    print(f"{rep['n_samples']} samples in {root}, {rep['n_with_problems']} with problems, "
          f"{len(rep['orphan_videos'])} video(s) without metadata")
    print("| writer | samples | with problems | flagged bad | frames | dropped frames |")
    print("| --- | --- | --- | --- | --- | --- |")
    for w, s in sorted(rep["writers"].items()):
        print(f"| {w} | {s['samples']} | {s['problems']} | {s['bad']} | {s['frames']} | "
              f"{s['dropped']} |")
    for r in rep["samples"]:
        if r["problems"]:
            print(f"  {r['id']}: {'; '.join(r['problems'])}")
    for o in rep["orphan_videos"]:
        print(f"  orphan video: {o}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rep, indent=2, default=float))
    return 1 if rep["n_with_problems"] or rep["orphan_videos"] else 0


if __name__ == "__main__":
    sys.exit(main())
