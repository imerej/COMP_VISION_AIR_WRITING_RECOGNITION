"""Tune the beam search LM weights on own validation data (README Prompt 13, step 4).

Grid: alpha in [0, 2], beta in [0, 3], beam width in {10, 25, 50}. The network runs once per
sample; only the decoder is repeated. Writes reports/decode/tune.csv and tune.json (best
setting by CER, then WER, with mean decode time per sample and per word).

Usage:
    python scripts/tune_decoder.py --checkpoint runs/<run>/best.pt \
        --manifest runs/w01_smoke/manifest.csv [--split val]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.data.datasets import load_samples
from airwrite.data.manifest import read_manifest
from airwrite.decode.beam import BeamDecoder
from airwrite.eval.metrics import evaluate
from airwrite.recog.infer import Recognizer


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--alphas", type=float, nargs="*", default=[0, 0.25, 0.5, 0.75, 1, 1.5, 2])
    p.add_argument("--betas", type=float, nargs="*", default=[0, 0.5, 1, 1.5, 2, 3])
    p.add_argument("--beams", type=int, nargs="*", default=[10, 25, 50])
    p.add_argument("--out", type=Path, default=resolve_path("reports/decode"))
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    rows = [r for r in read_manifest(a.manifest)
            if r["split"] == a.split and r["source"] == "own" and r["label"]]
    samples = load_samples([r["path"] for r in rows], {r["id"] for r in rows})
    refs = {r["id"]: (r["writer"], r["label"]) for r in rows if r["id"] in samples}
    rec = Recognizer.from_checkpoint(a.checkpoint)
    lps = {i: rec.log_probs(samples[i]) for i in refs}
    n_words = sum(len(r.split()) for _, r in refs.values())
    norm = {k: cfg["eval"][k] for k in ("lowercase", "collapse_spaces")}
    greedy = evaluate(refs, {i: rec.greedy(samples[i]) for i in refs}, **norm)
    print(f"{len(refs)} samples, {n_words} words; greedy CER {greedy['cer']:.4f} "
          f"WER {greedy['wer']:.4f}")

    dec = BeamDecoder.from_config(cfg)
    nolm = BeamDecoder.from_config(cfg, use_lm=False)
    table = []
    for bw in a.beams:
        t0 = time.perf_counter()
        hyps = {i: nolm.best(lp, bw) for i, lp in lps.items()}
        dt = time.perf_counter() - t0
        r = evaluate(refs, hyps, **norm)
        table.append({"lm": 0, "alpha": "", "beta": "", "beam": bw, "cer": r["cer"],
                      "wer": r["wer"], "ms_per_sample": 1000 * dt / len(lps),
                      "ms_per_word": 1000 * dt / n_words})
    for al, be, bw in itertools.product(a.alphas, a.betas, a.beams):
        dec.reset_params(alpha=al, beta=be)
        t0 = time.perf_counter()
        hyps = {i: dec.best(lp, bw) for i, lp in lps.items()}
        dt = time.perf_counter() - t0
        r = evaluate(refs, hyps, **norm)
        table.append({"lm": 1, "alpha": al, "beta": be, "beam": bw, "cer": r["cer"],
                      "wer": r["wer"], "ms_per_sample": 1000 * dt / len(lps),
                      "ms_per_word": 1000 * dt / n_words})
        print(f"alpha {al} beta {be} beam {bw}: CER {r['cer']:.4f} WER {r['wer']:.4f} "
              f"({1000 * dt / n_words:.1f} ms/word)", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "tune.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    lm_rows = [t for t in table if t["lm"]]
    # best by WER (the LM's job), ties broken by CER, then by speed
    best = min(lm_rows, key=lambda t: (round(t["wer"], 6), round(t["cer"], 6), t["beam"]))
    summary = {"checkpoint": str(a.checkpoint), "manifest": str(a.manifest), "split": a.split,
               "n_samples": len(refs), "n_words": n_words,
               "greedy": {"cer": greedy["cer"], "wer": greedy["wer"]},
               "no_lm": [t for t in table if not t["lm"]], "best": best,
               "median_ms_per_word_at_best_beam": float(np.median(
                   [t["ms_per_word"] for t in lm_rows if t["beam"] == best["beam"]]))}
    (a.out / "tune.json").write_text(json.dumps(summary, indent=2))
    dump_config(cfg, a.out / "tune_decoder.config.yaml")
    print("best:", json.dumps(best))
    return 0


if __name__ == "__main__":
    sys.exit(main())
