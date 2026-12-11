"""Build the recording prompt list (letter and letter-pair coverage, ~20% sentences).

Writes prompts/words_v1.txt (+ a coverage JSON) and, with --writers, one shuffled copy per
writer (prompts/words_v1_<writer>.txt, seeded by the writer id).

Sources default to prompts/source_words.txt and prompts/source_sentences.txt, written for
this project (no third-party list). To use another list, check its licence first.

Usage:
    python scripts/make_prompts.py [--writers w01 w02] [--min-letter 20]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from airwrite.config import resolve_path
from airwrite.data.prompts import build_prompts, read_list, shuffle_for_writer


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--words", type=Path, default=resolve_path("prompts/source_words.txt"))
    p.add_argument("--sentences", type=Path, default=resolve_path("prompts/source_sentences.txt"))
    p.add_argument("--out", type=Path, default=resolve_path("prompts/words_v1.txt"))
    p.add_argument("--writers", nargs="*", default=[])
    p.add_argument("--min-letter", type=int, default=20)
    p.add_argument("--n-bigrams", type=int, default=40)
    p.add_argument("--min-bigram", type=int, default=3)
    p.add_argument("--sentence-share", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    items, stats = build_prompts(read_list(a.words), read_list(a.sentences), a.min_letter,
                                 a.n_bigrams, a.min_bigram, a.sentence_share, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(items) + "\n", encoding="utf-8")
    stats["sources"] = [str(a.words), str(a.sentences)]
    a.out.with_suffix(".json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    for w in a.writers:
        path = a.out.with_name(f"{a.out.stem}_{w}.txt")
        path.write_text("\n".join(shuffle_for_writer(items, w, a.seed)) + "\n", encoding="utf-8")
        print(f"{w}: {path}")
    lc = stats["letter_counts"]
    print(f"{stats['n_items']} items ({stats['n_words']} words, {stats['n_sentences']} sentences)"
          f" -> {a.out}")
    print(f"rarest letters: {sorted(lc.items(), key=lambda kv: kv[1])[:5]}")
    print(f"letters below {a.min_letter}: {stats['letters_below_min'] or 'none'}; "
          f"bigrams below {a.min_bigram}: {stats['bigrams_below_min'] or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
