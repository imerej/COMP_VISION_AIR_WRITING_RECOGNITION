"""Prompt 14 measurements: GPT-2 N-best rescoring and (optionally) LLM review.

1. N-best lists from the beam decoder with the LM (``decode.*``; tuned values from
   reports/decode/tune.json when present).
2. Rescoring: lambda tuned on own val (grid), then applied to the test manifest.
3. LLM review (only with --llm): guardrailed, decisions logged to reports/llm_decisions.jsonl;
   WER before/after, over-correction and acceptance rates.

Appends rows to reports/results.csv: system "rescore_gpt2" (and "llm_review") on the test
split. Writes reports/decode/rescore.json.

Usage:
    python scripts/eval_rescore.py --checkpoint runs/<run>/best.pt \
        --val-manifest runs/w01_smoke/manifest.csv --test-manifest data/manifest_w01t_test.csv \
        [--llm anthropic|local]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from airwrite.config import config_hash, dump_config, load_config, resolve_path
from airwrite.data.datasets import load_samples
from airwrite.data.manifest import read_manifest
from airwrite.decode.beam import BeamDecoder, read_unigrams
from airwrite.decode.rescore import CausalLMScorer, rescore
from airwrite.eval.metrics import append_result, evaluate
from airwrite.recog.infer import Recognizer


def load_split(manifest: Path, split: str) -> tuple[dict, dict]:
    rows = [r for r in read_manifest(manifest)
            if r["split"] == split and r["source"] == "own" and r["label"]]
    samples = load_samples([r["path"] for r in rows], {r["id"] for r in rows})
    refs = {r["id"]: (r["writer"], r["label"]) for r in rows if r["id"] in samples}
    return refs, samples


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, required=True)
    p.add_argument("--test-manifest", type=Path, required=True)
    p.add_argument("--lambdas", type=float, nargs="*",
                   default=[0, 0.25, 0.5, 1, 2, 3, 4, 6, 8])
    p.add_argument("--llm", choices=["anthropic", "local"], default=None)
    p.add_argument("--notes", default="")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    tune = resolve_path("reports/decode/tune.json")
    over = {}
    if tune.exists():
        b = json.loads(tune.read_text())["best"]
        over = {"alpha": b["alpha"], "beta": b["beta"], "beam_width": b["beam"]}
        cfg["decode"].update(over)
    norm = {k: cfg["eval"][k] for k in ("lowercase", "collapse_spaces")}
    rec = Recognizer.from_checkpoint(a.checkpoint)
    dec = BeamDecoder.from_config(cfg)
    n = int(cfg["decode"]["nbest"])
    scorer = CausalLMScorer("gpt2")

    def nbests(refs, samples):
        return {i: dec.nbest(rec.log_probs(samples[i]), n) for i in refs}

    val_refs, val_s = load_split(a.val_manifest, "val")
    test_refs, test_s = load_split(a.test_manifest, "test")
    val_nb, test_nb = nbests(val_refs, val_s), nbests(test_refs, test_s)

    def pick(nb, lam):
        return {i: (rescore(v, scorer, lam)[0][0] if v else "") for i, v in nb.items()}

    grid = []
    for lam in a.lambdas:
        r = evaluate(val_refs, pick(val_nb, lam), **norm)
        grid.append({"lambda": lam, "cer": r["cer"], "wer": r["wer"]})
        print(f"val lambda {lam}: CER {r['cer']:.4f} WER {r['wer']:.4f}", flush=True)
    best = min(grid, key=lambda g: (round(g["wer"], 6), round(g["cer"], 6), g["lambda"]))
    beam_test = {i: (v[0][0] if v else "") for i, v in test_nb.items()}
    res_beam = evaluate(test_refs, beam_test, **norm)
    res_rs = evaluate(test_refs, pick(test_nb, best["lambda"]), **norm)
    out = {"checkpoint": str(a.checkpoint), "decode": cfg["decode"], "val_grid": grid,
           "lambda": best["lambda"],
           "test_beam": {"cer": res_beam["cer"], "wer": res_beam["wer"]},
           "test_rescore": {"cer": res_rs["cer"], "wer": res_rs["wer"],
                            "n_samples": res_rs["n_samples"]}}
    results = resolve_path(cfg["paths"]["results"])
    append_result(results, "rescore_gpt2", "test", res_rs, config_hash(cfg),
                  f"lambda {best['lambda']}; {a.notes}")
    print(f"test: beam CER {res_beam['cer']:.4f} WER {res_beam['wer']:.4f}; rescored "
          f"CER {res_rs['cer']:.4f} WER {res_rs['wer']:.4f} (lambda {best['lambda']})")

    if a.llm:
        from airwrite.decode.llm_review import (
            AnthropicProvider,
            LLMReviewer,
            LocalProvider,
            over_correction,
        )

        lc = cfg["llm_review"]
        prov = AnthropicProvider(lc["model"]) if a.llm == "anthropic" else \
            LocalProvider(lc.get("local_model", "llama3.2"))
        reviewer = LLMReviewer(prov, set(read_unigrams(resolve_path(
            cfg["decode"]["unigrams_path"]))), float(lc["max_edit_ratio"]),
            float(lc["timeout_s"]), resolve_path("reports/llm_decisions.jsonl"))
        for name, refs, nb in (("val", val_refs, val_nb), ("test", test_refs, test_nb)):
            before = pick(nb, best["lambda"])
            ranked = {i: rescore(v, scorer, best["lambda"]) for i, v in nb.items()}
            ds = {i: reviewer.review(ranked[i], "", i) for i in refs}
            after = {i: d.final for i, d in ds.items()}
            r0, r1 = evaluate(refs, before, **norm), evaluate(refs, after, **norm)
            oc = over_correction({i: r for i, (_, r) in refs.items()}, before, after)
            acc = sum(d.accepted for d in ds.values()) / max(len(ds), 1)
            out[f"llm_{name}"] = {"wer_before": r0["wer"], "wer_after": r1["wer"],
                                  "cer_after": r1["cer"], "over_correction": oc,
                                  "acceptance": acc}
            print(f"LLM {name}: WER {r0['wer']:.4f} -> {r1['wer']:.4f}, over-correction "
                  f"{oc['rate']:.3f}, accepted {acc:.2f}")
            if name == "test":
                append_result(results, "llm_review", "test", r1, config_hash(cfg),
                              f"{a.llm}; over-correction {oc['rate']:.3f}; {a.notes}")

    d = resolve_path("reports/decode")
    d.mkdir(parents=True, exist_ok=True)
    (d / "rescore.json").write_text(json.dumps(out, indent=2))
    dump_config(cfg, d / "eval_rescore.config.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
