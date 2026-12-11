"""Contact sheet: real samples (left) next to augmented copies (right), pen-down ink only.

Usage:
    python scripts/augment_sheet.py [--manifest data/manifest.csv] [--n 30] [--copies 2]
        [--out reports/augment/contact_sheet.png] [augment.jitter.p=1.0 ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from airwrite.config import load_config, resolve_path
from airwrite.data.augment import AR1, from_config
from airwrite.data.datasets import load_samples
from airwrite.data.manifest import read_manifest
from airwrite.ink.render import ink_to_image
from airwrite.io.schemas import InkSample


def tile(img: np.ndarray, w: int, h: int) -> np.ndarray:
    out = np.full((h, w), 255, np.uint8)
    s = min(w / img.shape[1], h / img.shape[0], 1.0)
    im = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                    interpolation=cv2.INTER_AREA)
    out[: im.shape[0], : im.shape[1]] = im
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--copies", type=int, default=2)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    rows = read_manifest(a.manifest or resolve_path(cfg["paths"]["manifest"]))[: a.n]
    samples = load_samples([r["path"] for r in rows], {r["id"] for r in rows})
    ar1_path = resolve_path(cfg["augment"]["ar1_path"])
    ar1 = AR1.load(ar1_path) if ar1_path.exists() else None
    aug = from_config(cfg["augment"], ar1, seed=int(cfg["seed"]))
    W, H = 480, 70
    lines = []
    for r in rows:
        s = samples[r["id"]]
        cells = [tile(ink_to_image(s, H), W, H)]
        for _ in range(a.copies):
            pts = aug(s.to_array())
            s2 = InkSample(id=s.id, writer=s.writer, label=s.label, source=s.source,
                           mode=s.mode, units=s.units, points=pts.tolist(), meta={})
            cells.append(tile(ink_to_image(s2, H), W, H))
        row = np.concatenate([np.pad(c, ((4, 4), (4, 4)), constant_values=200) for c in cells],
                             axis=1)
        lines.append(row)
    sheet = np.concatenate(lines, axis=0)
    out = a.out or resolve_path("reports/augment/contact_sheet.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    print(f"{len(rows)} real sample(s) x {a.copies} augmented copies -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
