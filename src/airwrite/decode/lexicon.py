"""Dictionary check after the beam search.

1. Among the n-best hypotheses, take the first whose words are all in the lexicon (the
   ``top_n`` most frequent LM words: the full LM vocabulary contains corpus typos).
2. Replace each remaining unknown word by the closest lexicon word, if it is at most
   ``max(1, len(word) * max_ratio)`` edits away; ties go to the more frequent word.
Otherwise the word is kept as decoded (names, rare words).
"""

from __future__ import annotations

from pathlib import Path


def bounded_edit_distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, or ``limit + 1`` as soon as it must exceed ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


class LexiconCorrector:
    def __init__(self, words: list[str], top_n: int = 20000, max_ratio: float = 1 / 3):
        self.words = [w for w in words if w][:top_n]          # most frequent first
        self.vocab = set(self.words)
        self.rank = {w: i for i, w in enumerate(self.words)}
        self.max_ratio = max_ratio
        self.by_len: dict[int, list[str]] = {}
        for w in self.words:
            self.by_len.setdefault(len(w), []).append(w)

    @classmethod
    def from_config(cls, cfg: dict) -> LexiconCorrector:
        from airwrite.config import resolve_path

        lc = cfg["decode"]["lexicon"]
        words = Path(resolve_path(cfg["decode"]["unigrams_path"])).read_text(
            encoding="utf-8").split("\n")
        return cls(words, int(lc["top_n"]), float(lc["max_ratio"]))

    def known(self, text: str) -> bool:
        return all(w in self.vocab for w in text.split())

    def snap(self, word: str) -> str:
        if not word or word in self.vocab:
            return word
        limit = max(1, int(len(word) * self.max_ratio))
        best, best_d = word, limit + 1
        for n in range(len(word) - limit, len(word) + limit + 1):
            for w in self.by_len.get(n, ()):
                d = bounded_edit_distance(word, w, best_d)
                if d < best_d or (d == best_d and self.rank[w] < self.rank.get(best, 1 << 30)):
                    best, best_d = w, d
        return best if best_d <= limit else word

    def correct(self, nbest: list[tuple[str, float]]) -> str:
        if not nbest:
            return ""
        text = next((t for t, _ in nbest if t and self.known(t)), nbest[0][0])
        return " ".join(self.snap(w) for w in text.split())
