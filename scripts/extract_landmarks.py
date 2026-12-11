"""Extract hand landmarks from video files into data/landmarks/<id>.npz.

Usage:
    python scripts/extract_landmarks.py data/raw/clip01.mkv [more videos] \
        [--every-nth N] [--max-seconds S] [--rotate {0,90,180,270}] [--out-dir DIR] \
        [--config CFG] [key.sub=value ...]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from tqdm import tqdm

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.extract import extract_video


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="video files, then key.sub=value overrides")
    parser.add_argument("--config", default=None,
                        help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--every-nth", type=int, default=1)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=None)
    args = parser.parse_args()
    overrides = [a for a in args.inputs if "=" in a]
    videos = [Path(a) for a in args.inputs if "=" not in a]
    cfg = load_config(args.config, overrides)
    if args.rotate is not None:
        cfg["video"]["rotate"] = args.rotate
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    out_dir = args.out_dir or resolve_path(cfg["paths"]["landmarks"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out_dir / "extract_landmarks.config.yaml")

    rows, failed = [], 0
    for video in videos:
        bar = tqdm(desc=video.name, unit="frame", dynamic_ncols=True)
        t0 = time.perf_counter()
        try:
            out, s = extract_video(
                video, cfg, out_dir,
                every_nth=args.every_nth, max_seconds=args.max_seconds,
                progress=bar.update,
            )
        except Exception as e:  # noqa: BLE001 - report and move on to the next video
            bar.close()
            print(f"FAILED {video}: {type(e).__name__}: {e}", file=sys.stderr)
            failed += 1
            continue
        bar.close()
        wall = time.perf_counter() - t0
        rows.append((video.name, s, wall, out))
        print(
            f"{video.name}: {s['frames']} frames, {s['duration_s']:.1f} s, "
            f"measured {s['measured_fps']:.2f} fps, processed at {s['frames'] / wall:.1f} fps, "
            f"hand in {100 * s['hand_ratio']:.1f}% of frames, "
            f"writing hand {s['writing_hand_real']}, mirrored={s['mirrored']} "
            f"({s['mirroring']['reason']}, other-side labels "
            f"{100 * s['mirroring']['frac_labelled_other_side']:.1f}%), "
            f"rotation {s['rotation']} ({s['rotation_source']}), "
            f"timestamps bumped {s['n_ts_bumped']}, retime {s['retime']} -> {out}"
        )
        with open(out.with_suffix(".summary.json"), "w", encoding="utf-8") as f:
            json.dump({**s, "processing_fps": s["frames"] / wall}, f, indent=2)

    if len(rows) > 1:
        print("\n| video | frames | dur s | fps | proc fps | hand % | hand | mirrored |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for name, s, wall, _ in rows:
            print(f"| {name} | {s['frames']} | {s['duration_s']:.1f} | {s['measured_fps']:.2f} | "
                  f"{s['frames'] / wall:.1f} | {100 * s['hand_ratio']:.1f} | "
                  f"{s['writing_hand_real']} | {s['mirrored']} |")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
