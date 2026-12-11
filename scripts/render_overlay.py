"""Draw skeleton, fading fingertip trail and a signal panel on a video.

Usage:
    python scripts/render_overlay.py data/landmarks/<id>.npz data/raw/<id>.mkv \
        [--out reports/overlays/<id>.mp4] [--config CFG] [key.sub=value ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.io.schemas import load_landmarks
from airwrite.tracking.overlay import render_overlay
from airwrite.tracking.video import iter_frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("overrides", nargs="*", help="key.sub=value overrides")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    lm = load_landmarks(args.npz)
    vid = lm.meta.get("video_id", args.npz.stem)
    out = args.out or resolve_path("reports/overlays") / f"{vid}.mp4"
    m = lm.meta
    frames = iter_frames(args.video, rotate=int(m.get("rotation") or 0) or None,
                         max_seconds=m.get("max_seconds"), every_nth=int(m.get("every_nth") or 1),
                         retime=m.get("retime", "none"))
    frames = tqdm(frames, total=len(lm), desc=vid, unit="frame")
    stats = render_overlay(lm, frames, out, trail_ms=float(cfg["review"]["trail_ms"]))
    dump_config(cfg, out.parent / "render_overlay.config.yaml")
    print(f"{vid}: wrote {stats['frames_written']} frames "
          f"({stats['frames_unmatched']} unmatched) {stats['size'][0]}x{stats['size'][1]} "
          f"-> {stats['path']}")
    if stats["frames_written"] != len(lm):
        print(f"WARNING: landmarks have {len(lm)} frames, overlay has {stats['frames_written']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
