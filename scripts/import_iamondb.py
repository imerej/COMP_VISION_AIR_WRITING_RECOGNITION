"""Import IAM-OnDB lines as ink (README Prompt 7; see airwrite.data.iamondb).

Needs paths.iamondb pointing at the user's download folder holding lineStrokes-all.tar.gz,
ascii-all.tar.gz, forms.txt and (optional) task1.tar.gz with the IAM-OnDB-t1 lists. The
archives are unpacked to <folder>/extracted and <folder>/task1 on first use.

Outputs: data/ink/iamondb.jsonl, data/manifest_iamondb.csv (split from IAM-OnDB-t1:
trainset -> train, testset_v + testset_t -> val, testset_f -> test, which stays unused until
the final evaluation), reports/iamondb/import.md and contact_sheet.png (20 random lines).

Usage:
    python scripts/import_iamondb.py [paths.iamondb=data/external/iamondb]
"""

from __future__ import annotations

import argparse
import random
import sys
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.data.iamondb import convert
from airwrite.data.manifest import rel_path, write_manifest
from airwrite.ink.render import ink_to_image
from airwrite.io.schemas import save_ink

EXPECTED_LINES = 13049  # README section 3


def unpack(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        t.extractall(dest, filter="data")  # refuses absolute paths and ..


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--config", default=None)
    p.add_argument("--seed", type=int, default=0, help="contact sheet sample")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    if not cfg["paths"].get("iamondb"):
        print("set paths.iamondb to the IAM-OnDB download folder", file=sys.stderr)
        return 1
    src = resolve_path(cfg["paths"]["iamondb"])
    ext = src / "extracted"
    for name, sub in (("lineStrokes-all.tar.gz", "lineStrokes"), ("ascii-all.tar.gz", "ascii")):
        if not (ext / sub).exists():
            if not (src / name).exists():
                print(f"missing {src / name}", file=sys.stderr)
                return 1
            unpack(src / name, ext)
    forms = src / "forms.txt"
    if not forms.exists():
        print(f"missing {forms}", file=sys.stderr)
        return 1
    (ext / "forms.txt").write_bytes(forms.read_bytes())
    task = src / "task1"
    if not (task / "trainset.txt").exists() and (src / "task1.tar.gz").exists():
        unpack(src / "task1.tar.gz", task)
    task_dir = task if (task / "trainset.txt").exists() else None
    if task_dir is None:
        print("WARNING: no IAM-OnDB-t1 lists; every line gets split ''", file=sys.stderr)

    samples, drops, removed, chars = [], Counter(), 0, 0
    for s, info in convert(ext, task_dir):
        if s is None:
            drops[info["drop"]] += 1
            continue
        samples.append(s)
        removed += info["removed"]
        chars += info["chars"]
    out = resolve_path(cfg["paths"]["ink"]) / "iamondb.jsonl"
    save_ink(samples, out)
    rows = [{"id": s.id, "writer": s.writer, "label": s.label, "source": s.source,
             "mode": s.mode, "n_points": s.n_points, "duration_ms": round(s.duration_ms, 1),
             "split": s.meta["t1_split"] or "", "flags": "", "path": rel_path(out)}
            for s in samples]
    man = write_manifest(rows, resolve_path("data/manifest_iamondb.csv"))

    rep = resolve_path("reports/iamondb")
    rep.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    pick = rng.sample(samples, min(20, len(samples)))
    W, H = 1100, 110
    cells = []
    for s in pick:
        img = ink_to_image(s, H - 26)
        sc = min(W / img.shape[1], 1.0)
        img = cv2.resize(img, (max(1, int(img.shape[1] * sc)), max(1, int(img.shape[0] * sc))))
        cell = np.full((H, W), 255, np.uint8)
        cell[: img.shape[0], : img.shape[1]] = img
        cv2.putText(cell, f"{s.id}: {s.label}", (4, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1)
        cells.append(np.pad(cell, 2, constant_values=180))
    sheet = rep / "contact_sheet.png"
    cv2.imwrite(str(sheet), np.vstack(cells))

    split_n = Counter(r["split"] for r in rows)
    split_w = {k: len({r["writer"] for r in rows if r["split"] == k}) for k in split_n}
    pts = np.array([s.n_points for s in samples])
    lab = np.array([len(s.label) for s in samples])
    lines = [
        "# IAM-OnDB import", "",
        f"Converted lines: {len(samples)} (README expects {EXPECTED_LINES}; the download "
        f"holds {len(samples) + sum(drops.values())} stroke lines).", "",
        "| dropped because | lines |", "| --- | --- |",
        *[f"| {k} | {v} |" for k, v in drops.most_common()], "",
        f"Characters removed from kept labels (punctuation, marks): {removed} of {chars} "
        f"({100 * removed / max(chars, 1):.1f}%).", "",
        "| split | lines | writers |", "| --- | --- | --- |",
        *[f"| {k or '(none)'} | {split_n[k]} | {split_w[k]} |" for k in sorted(split_n)], "",
        f"Points per line: median {np.median(pts):.0f}; per label character: median "
        f"{np.median(pts / lab):.1f}.", "",
        f"Contact sheet (20 random lines with labels): `{rel_path(sheet)}`", "",
    ]
    (rep / "import.md").write_text("\n".join(lines), encoding="utf-8")
    dump_config(cfg, rep / "import_iamondb.config.yaml")
    print("\n".join(lines))
    print(f"ink: {out}\nmanifest: {man}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
