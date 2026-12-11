"""Tracking metrics per landmarks file: presence, gaps, jitter, handedness.

Writes reports/tracking/<id>.json and <id>_trail.png, and prints a table.

Usage:
    python scripts/tracking_report.py data/landmarks/*.npz [--config CFG] [key.sub=value ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.io.schemas import load_landmarks
from airwrite.tracking.overlay import trail_png
from airwrite.tracking.review import tracking_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="npz files, then key.sub=value overrides")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    overrides = [a for a in args.inputs if "=" in a]
    files = [Path(a) for a in args.inputs if "=" not in a]
    cfg = load_config(args.config, overrides)
    out_dir = args.out_dir or resolve_path("reports/tracking")
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out_dir / "tracking_report.config.yaml")

    rows = []
    for f in files:
        lm = load_landmarks(f)
        vid = lm.meta.get("video_id", f.stem)
        rep = tracking_report(lm, cfg["review"])
        png = trail_png(lm, out_dir / f"{vid}_trail.png")
        rep["trail_png"] = str(png)
        with open(out_dir / f"{vid}.json", "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2)
        rows.append((vid, rep))

    print("| video | present % | gaps | longest gap ms | gaps > flag | absent start/end ms "
          "| hand px | still s | jitter px | jitter % hand | hand consistency | flips | flags |")
    print("| --- " * 13 + "|")
    for vid, r in rows:
        p, j, h = r["presence"], r["jitter"], r["handedness"]
        print(f"| {vid} | {100 * p['present_ratio']:.1f} | {p['n_gaps']} | "
              f"{p['longest_gap_ms']:.0f} | {p['n_gaps_over_flag']} | "
              f"{p['absent_at_start_ms']:.0f}/{p['absent_at_end_ms']:.0f} | "
              f"{j['hand_size_px']:.1f} | {j['still_ms'] / 1000:.1f} | "
              f"{j['jitter_rms_px']:.2f} | {j['jitter_pct_hand']:.2f} | "
              f"{100 * h['consistency']:.1f}% {h['majority']} | {h['n_flips']} | "
              f"{'; '.join(r['flags']) or 'ok'} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
