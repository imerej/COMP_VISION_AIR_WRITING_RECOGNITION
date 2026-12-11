"""Assemble own data: landmarks (cached by file hash) -> ink samples -> manifest, writer
splits and datasheet.

Inputs: record.py recordings in data/raw/rec/<writer>/, plus (optional) the clips listed in
data/raw/labels.csv, attributed to --legacy-writer.

Outputs:
    data/ink/own_<writer>.jsonl, data/manifest.csv, data/splits.json (frozen once written),
    reports/datasheet.md

Usage:
    python scripts/build_dataset.py [--legacy-writer w00] [--force] [key.sub=value ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.data.build import (
    build_samples,
    datasheet,
    recordings_from_labels,
    recordings_from_rec,
)
from airwrite.data.manifest import (
    load_splits,
    manifest_rows,
    read_manifest,
    update_splits,
    write_manifest,
)
from airwrite.io.schemas import iter_ink, save_ink


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--rec", type=Path, default=None)
    p.add_argument("--legacy-writer", default=None,
                   help="also include clips from data/raw/labels.csv as this writer")
    p.add_argument("--force", action="store_true", help="re-extract landmarks")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    raw = resolve_path(cfg["paths"]["raw"])
    lm_dir = resolve_path(cfg["paths"]["landmarks"])
    ink_dir = resolve_path(cfg["paths"]["ink"])
    recs = recordings_from_rec(a.rec or raw / "rec")
    if a.legacy_writer:
        recs += recordings_from_labels(raw / "labels.csv", raw, a.legacy_writer)
    if not recs:
        print("no recordings found")
        return 1
    print(f"{len(recs)} recording(s)")
    samples, issues = build_samples(recs, cfg, lm_dir, a.force)

    by_writer: dict[str, list] = {}
    for s in samples:
        by_writer.setdefault(s.writer, []).append(s)
    pairs = []
    for w, ss in sorted(by_writer.items()):
        path = save_ink(ss, ink_dir / f"own_{w}.jsonl")
        pairs += [(s, path) for s in ss]

    splits_path = resolve_path(cfg["paths"]["splits"])
    old = load_splits(splits_path)
    splits, new = update_splits(old, list(by_writer), seed=int(cfg["seed"]))
    if splits.get("provisional"):
        print(f"NOTE: only {len(by_writer)} writer(s): splits are provisional and will be "
              "recomputed until there are at least 3 writers")
    elif old is not None and not old.get("provisional") and new:
        print(f"NOTE: new writers {new} added to train; splits.json kept frozen otherwise")
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits_path.write_text(json.dumps(splits, indent=2))

    # keep manifest rows of other sources (e.g. iamondb) and replace own rows
    man_path = resolve_path(cfg["paths"]["manifest"])
    others = [r for r in read_manifest(man_path) if r["source"] != "own"] \
        if man_path.exists() else []
    rows = others + manifest_rows(pairs, splits)
    write_manifest(rows, man_path)
    own_rows = [r for r in rows if r["source"] == "own"]
    all_s = {s.id: s for s in samples}
    for f in sorted(ink_dir.glob("own_*.jsonl")):
        for s in iter_ink(f):
            all_s.setdefault(s.id, s)
    ds = resolve_path("reports/datasheet.md")
    ds.write_text(datasheet(own_rows, all_s, splits), encoding="utf-8")
    dump_config(cfg, ink_dir / "build_dataset.config.yaml")
    print(f"{len(samples)} sample(s), {len(issues)} issue(s); writers per split: "
          + ", ".join(f"{k} {len(splits[k])}" for k in ("train", "val", "test")))
    print(f"manifest: {man_path}\nsplits: {splits_path}\ndatasheet: {ds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
