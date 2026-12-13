"""Evaluate a system on a manifest split and append a row to reports/results.csv.

Systems:
    hyps      hypotheses from a CSV file (``--hyps id,hyp``), e.g. an external OCR run
    empty     always "" (sanity floor: CER = 1)
    dollar_p  $P on single-letter samples, templates from the train split's single letters
    greedy    BiLSTM-CTC checkpoint (``--checkpoint``), greedy decoding
    beam      checkpoint + CTC beam search with the KenLM word LM (``decode.*`` in the config)
    beam_nolm checkpoint + CTC beam search without an LM

Usage:
    python -m airwrite.eval.run_eval --system dollar_p --split test [--manifest data/manifest.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from airwrite.config import config_hash, dump_config, load_config, resolve_path
from airwrite.data.datasets import load_samples
from airwrite.data.manifest import read_manifest
from airwrite.eval.metrics import append_result, evaluate, write_sample_rows


def rows_for(manifest: Path, split: str, keep_bad: bool = False) -> list[dict]:
    rows = [r for r in read_manifest(manifest) if r["split"] == split and r["label"]]
    if not keep_bad:
        rows = [r for r in rows if "bad" not in (r.get("flags") or "").split("|")]
    return rows


def system_hyps(system: str, rows: list[dict], manifest: Path, args, cfg) -> dict[str, str]:
    samples = load_samples([r["path"] for r in rows], {r["id"] for r in rows})
    if system == "empty":
        return dict.fromkeys(samples, "")
    if system == "hyps":
        with open(args.hyps, newline="", encoding="utf-8") as f:
            return {r["id"]: r["hyp"] for r in csv.DictReader(f)}
    if system == "dollar_p":
        from airwrite.eval.dollar_p import DollarP

        train = [r for r in read_manifest(manifest)
                 if r["split"] == "train" and len(r["label"]) == 1]
        rec = DollarP()
        for s in load_samples([r["path"] for r in train], {r["id"] for r in train}).values():
            rec.add_sample(s)
        if not rec.templates:
            raise SystemExit("dollar_p: no single-letter samples in the train split")
        return {i: rec.recognize_sample(s) for i, s in samples.items() if len(s.label) == 1}
    if system == "greedy":
        from airwrite.recog.infer import Recognizer

        rec = Recognizer.from_checkpoint(args.checkpoint)
        return {i: rec.greedy(s) for i, s in samples.items()}
    if system in ("beam", "beam_nolm"):
        from airwrite.decode.beam import BeamDecoder
        from airwrite.recog.infer import Recognizer

        rec = Recognizer.from_checkpoint(args.checkpoint)
        dec = BeamDecoder.from_config(cfg, use_lm=system == "beam")
        return {i: dec.best(rec.log_probs(s)) if s.n_points else ""
                for i, s in samples.items()}
    raise SystemExit(f"unknown system {system!r}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--system", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--hyps", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--notes", default="")
    p.add_argument("--tag", default="", help="suffix for the per-sample output files")
    p.add_argument("--no-append", action="store_true")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    manifest = a.manifest or resolve_path(cfg["paths"]["manifest"])
    rows = rows_for(manifest, a.split)
    if a.system == "dollar_p":
        rows = [r for r in rows if len(r["label"]) == 1]
    if not rows:
        print(f"no labelled samples in split {a.split!r}")
        return 1
    hyps = system_hyps(a.system, rows, manifest, a, cfg)
    refs = {r["id"]: (r["writer"], r["label"]) for r in rows}
    norm = {k: cfg["eval"][k] for k in ("lowercase", "collapse_spaces")}
    res = evaluate(refs, hyps, **norm)
    out = resolve_path("reports/eval")
    stem = f"{a.system}_{a.split}" + (f"_{a.tag}" if a.tag else "")
    write_sample_rows(out / f"{stem}.csv", res["scores"])
    dump_config(cfg, out / f"{stem}.config.yaml")
    print(f"{a.system} on {a.split}: CER {res['cer']:.4f} {res['cer_ci']}, "
          f"WER {res['wer']:.4f} {res['wer_ci']}, {res['n_samples']} samples, "
          f"{res['n_writers']} writers, {len(res['missing'])} without hypothesis")
    if not a.no_append:
        row = append_result(resolve_path(cfg["paths"]["results"]), a.system, a.split, res,
                            config_hash(cfg), a.notes)
        print("results.csv:", json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
