"""Build clean ink from landmarks: writes a session JSONL, a PNG and a quality report.

Outputs per video id:
    data/ink/sessions/<id>.jsonl   one ink sample per continuous segment
    reports/ink/<id>.png           the session's ink in writer view
    reports/ink/<id>.json          cleaning counts, jitter before/after filtering, lag

Usage:
    python scripts/build_ink.py data/landmarks/*.npz [--writer w01] \
        [--labels data/raw/labels.csv] [--config CFG] [key.sub=value ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.ink.builder import build_session, clean_trajectory, filter_quality
from airwrite.ink.render import render_png
from airwrite.io.schemas import load_landmarks, save_ink


def read_labels(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["video_id"]: r["label"] for r in csv.DictReader(f)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="npz files, then key.sub=value overrides")
    parser.add_argument("--writer", default="unknown")
    parser.add_argument("--labels", type=Path, default=None,
                        help="CSV with video_id,label (default: data/raw/labels.csv)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config, [a for a in args.inputs if "=" in a])
    files = [Path(a) for a in args.inputs if "=" not in a]
    labels = read_labels(args.labels or resolve_path(cfg["paths"]["raw"]) / "labels.csv")
    ink_dir = resolve_path(cfg["paths"]["ink"]) / "sessions"
    rep_dir = resolve_path("reports/ink")
    ink_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, ink_dir / "build_ink.config.yaml")

    print("| video | segments | frames -> points | gaps filled | jumps | long gaps "
          "| jitter raw | jitter filtered | reduction | lag ms |")
    print("| --- " * 10 + "|")
    for f in files:
        lm = load_landmarks(f)
        vid = lm.meta.get("video_id", f.stem)
        samples, stats = build_session(lm, cfg, writer=args.writer, label=labels.get(vid, ""))
        tr, _ = clean_trajectory(lm, cfg)
        q = filter_quality(tr, cfg["ink"], cfg["review"])
        out = save_ink(samples, ink_dir / f"{vid}.jsonl")
        png = render_png(samples, rep_dir / f"{vid}.png",
                         title=f'{vid}  "{labels.get(vid, "")}"  ({cfg["ink"]["smoothing"]})')
        report = {"video_id": vid, "jsonl": str(out), "png": str(png), "stats": stats,
                  "quality": q, "smoothing": cfg["ink"]["smoothing"],
                  "params": cfg["ink"][cfg["ink"]["smoothing"]]
                  if cfg["ink"]["smoothing"] in cfg["ink"] else None}
        with open(rep_dir / f"{vid}.json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"| {vid} | {stats['n_segments']} | {stats['points_before_resample']} -> "
              f"{stats['points_after_resample']} | "
              f"{stats['filled_before_rejection'] + stats['filled_after_rejection']} | "
              f"{stats['jumps_rejected']} | {stats['long_gaps']} | {q['jitter_raw']:.4f} | "
              f"{q['jitter_filtered']:.4f} | {q['jitter_reduction']:.2f}x | {q['lag_ms']:.0f} |")
    print(f"\nink: {ink_dir}\nreports: {rep_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
