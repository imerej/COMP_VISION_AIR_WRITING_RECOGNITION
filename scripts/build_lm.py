"""Build the word n-gram LM for beam search (README Prompt 13).

Corpus: Tatoeba English sentences (https://tatoeba.org, CC BY 2.0 FR), chosen because the
user will mostly write chat-style messages. Download once:
    curl -L -o data/external/tatoeba/eng_sentences.tsv.bz2 \
        https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2

Sentences are lowercased and mapped to the character set with the same rules as the
IAM-OnDB labels (lines with digits dropped, in-word apostrophes kept, other marks removed).
Then KenLM: lmplz -o <order> --prune 0 1 1 1, build_binary, and the top words by count go
to unigrams.txt.

Usage:
    python scripts/build_lm.py [--kenlm-bin third_party/kenlm-master/build/bin] [--order 4]
"""

from __future__ import annotations

import argparse
import bz2
import collections
import json
import subprocess
import sys
from pathlib import Path

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.data.iamondb import normalize_label


def corpus_lines(path: Path):
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            text = parts[2].replace("’", "'").replace("‘", "'")
            label, _ = normalize_label(text)
            if label:
                yield label


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--corpus", type=Path,
                   default=resolve_path("data/external/tatoeba/eng_sentences.tsv.bz2"))
    p.add_argument("--kenlm-bin", type=Path,
                   default=resolve_path("third_party/kenlm-master/build/bin"))
    p.add_argument("--order", type=int, default=4)
    p.add_argument("--n-unigrams", type=int, default=100_000)
    p.add_argument("--exclude", type=Path, action="append", default=[],
                   help="manifest(s) whose labels must not appear as whole sentences")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    lm_path = resolve_path(cfg["decode"]["lm_path"])
    uni_path = resolve_path(cfg["decode"]["unigrams_path"])
    out = lm_path.parent
    out.mkdir(parents=True, exist_ok=True)

    banned: set[str] = set()
    if a.exclude:
        from airwrite.data.manifest import read_manifest

        for m in a.exclude:
            banned |= {r["label"] for r in read_manifest(m) if " " in r["label"]}

    text = out / "corpus.txt"
    counts: collections.Counter = collections.Counter()
    n = dropped = 0
    with open(text, "w", encoding="utf-8") as f:
        seen = set()
        for s in corpus_lines(a.corpus):
            if s in seen:
                continue
            seen.add(s)
            if s in banned:   # never let an evaluation sentence sit verbatim in the LM
                dropped += 1
                continue
            f.write(s + "\n")
            counts.update(s.split())
            n += 1
    print(f"{n} sentences, {sum(counts.values())} words, {len(counts)} distinct; "
          f"{dropped} evaluation sentence(s) removed")

    arpa = out / "lm.arpa"
    with open(text, "rb") as fin, open(arpa, "wb") as fout:
        subprocess.run([str(a.kenlm_bin / "lmplz"), "-o", str(a.order), "--prune", "0",
                        *(["1"] * (a.order - 1)), "-S", "20%", "--discount_fallback"],
                       stdin=fin, stdout=fout, check=True)
    subprocess.run([str(a.kenlm_bin / "build_binary"), str(arpa), str(lm_path)], check=True)
    arpa.unlink()
    uni_path.write_text("\n".join(w for w, _ in counts.most_common(a.n_unigrams)) + "\n",
                        encoding="utf-8")
    info = {"corpus": str(a.corpus), "license": "CC BY 2.0 FR (Tatoeba)", "sentences": n,
            "words": sum(counts.values()), "vocab": len(counts), "order": a.order,
            "unigrams": min(a.n_unigrams, len(counts)), "removed_eval_sentences": dropped}
    (out / "lm_info.json").write_text(json.dumps(info, indent=2))
    dump_config(cfg, out / "build_lm.config.yaml")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
