"""Synthetic air-style ink from UJI Pen Characters v2 (see airwrite.data.synth).

Writes data/ink/synth_uji.jsonl and data/manifest_synth.csv (source "synthetic"; split
"train" for the 40 UJI training writers, "val" for the 20 UJI test writers), plus a contact
sheet in reports/synth/. Combine with own data at training time:
    python scripts/train.py --manifest data/manifest.csv --manifest data/manifest_synth.csv ...

Usage:
    python scripts/make_synth.py [--sheet-only] [synth.n_train=20000 ...]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields

import cv2
import numpy as np

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.data.manifest import rel_path, write_manifest
from airwrite.data.prompts import read_list
from airwrite.data.synth import LETTERS, SynthConfig, TextSampler, make_sample
from airwrite.data.uji import by_writer, parse_uji
from airwrite.ink.render import ink_to_image
from airwrite.io.schemas import save_ink


def synth_config(c: dict) -> SynthConfig:
    kw = {}
    for f in fields(SynthConfig):
        if f.name in c:
            v = c[f.name]
            kw[f.name] = tuple(v) if isinstance(v, list) else v
    return SynthConfig(**kw)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--config", default=None)
    p.add_argument("--sheet-only", action="store_true", help="only render 40 samples")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    sc = cfg["synth"]
    scfg = synth_config(sc)
    uji = resolve_path(sc["uji"])
    if not uji.exists():
        print(f"missing {uji} (UCI dataset 177, UJI Pen Characters v2)", file=sys.stderr)
        return 1
    glyphs = parse_uji(uji, chars=LETTERS + "'")
    writers = by_writer(glyphs)
    split_of = {g.writer: g.split for g in glyphs}
    trn = sorted(w for w in writers if split_of[w] == "trn")
    tst = sorted(w for w in writers if split_of[w] == "tst")
    missing = {w: set(LETTERS + "'") - set(writers[w]) for w in writers}
    if any(missing.values()):
        print(f"writers with missing letters: { {w: m for w, m in missing.items() if m} }")
        return 1
    prompts_dir = resolve_path("prompts")
    words = read_list(prompts_dir / "source_words.txt")
    banned = set(words)
    for f in prompts_dir.glob("*.txt"):
        for line in read_list(f):
            banned.update(line.split())
    texts = TextSampler(words, banned, scfg)
    seed = int(cfg["seed"])
    print(f"UJI: {len(glyphs)} glyphs, {len(trn)} train writers, {len(tst)} val writers; "
          f"{len(banned)} prompt words banned from labels")

    rep = resolve_path("reports/synth")
    rep.mkdir(parents=True, exist_ok=True)
    n_tr, n_va = (40, 0) if a.sheet_only else (int(sc["n_train"]), int(sc["n_val"]))
    samples = [make_sample(i, seed, writers, trn, texts, scfg) for i in range(n_tr)]
    samples += [make_sample(n_tr + i, seed, writers, tst, texts, scfg) for i in range(n_va)]

    W, H = 520, 90
    cells = []
    for s in samples[:40]:
        img = ink_to_image(s, H - 20)
        sc_ = min(W / img.shape[1], 1.0)
        img = cv2.resize(img, (max(1, int(img.shape[1] * sc_)), max(1, int(img.shape[0] * sc_))))
        cell = np.full((H, W), 255, np.uint8)
        cell[: img.shape[0], : img.shape[1]] = img
        cv2.putText(cell, s.label, (4, H - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1)
        cells.append(np.pad(cell, 2, constant_values=180))
    rows = [np.hstack(cells[i:i + 4]) for i in range(0, len(cells) - len(cells) % 4, 4)]
    sheet = rep / "synth_sheet.png"
    cv2.imwrite(str(sheet), np.vstack(rows))
    print(f"contact sheet: {sheet}")
    if a.sheet_only:
        return 0

    out = resolve_path(sc["out"])
    save_ink(samples, out)
    split = {w: "train" for w in trn} | {w: "val" for w in tst}
    mrows = [{"id": s.id, "writer": s.writer, "label": s.label, "source": s.source,
              "mode": s.mode, "n_points": s.n_points, "duration_ms": round(s.duration_ms, 1),
              "split": split[s.writer], "flags": "", "path": rel_path(out)} for s in samples]
    man = write_manifest(mrows, resolve_path(sc["manifest"]))
    dump_config(cfg, rep / "make_synth.config.yaml")
    npts = np.array([s.n_points for s in samples])
    nchar = np.array([len(s.label) for s in samples])
    print(f"{len(samples)} samples ({n_tr} train, {n_va} val) -> {out}\nmanifest: {man}\n"
          f"points per char: median {np.median(npts / nchar):.1f}; "
          f"duration median {np.median([s.duration_ms for s in samples]) / 1000:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
