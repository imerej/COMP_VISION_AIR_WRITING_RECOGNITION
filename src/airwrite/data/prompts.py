"""Build recording prompt lists with letter and letter-pair coverage."""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from pathlib import Path

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
VALID = re.compile(r"^[a-z' ]+$")


def read_list(path: str | Path) -> list[str]:
    """Non-empty, non-comment lines, lowercased, deduplicated in order; invalid lines raise."""
    out, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        s = " ".join(line.strip().lower().split())
        if not s or s.startswith("#"):
            continue
        if not VALID.match(s):
            raise ValueError(f"{path}:{n}: {s!r} has characters outside a-z, space, apostrophe")
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def letters(text: str) -> Counter:
    return Counter(c for c in text if c in ALPHABET)


def bigrams(text: str) -> Counter:
    c: Counter = Counter()
    for w in text.split():
        w = w.replace("'", "")
        c.update(w[i:i + 2] for i in range(len(w) - 1))
    return c


def top_bigrams(words: list[str], n: int) -> list[str]:
    total: Counter = Counter()
    for w in words:
        total.update(bigrams(w))
    return [b for b, _ in total.most_common(n)]


def build_prompts(
    words: list[str],
    sentences: list[str],
    min_letter: int = 20,
    n_bigrams: int = 40,
    min_bigram: int = 3,
    sentence_share: float = 0.2,
    max_words: int = 400,
    seed: int = 0,
) -> tuple[list[str], dict]:
    """Greedy word choice until every letter appears ``min_letter`` times and each of the
    ``n_bigrams`` most frequent pairs ``min_bigram`` times; then add sentences so they make
    about ``sentence_share`` of the items. Returns (items in order, coverage stats)."""
    rng = random.Random(seed)
    pool = list(words)
    rng.shuffle(pool)  # ties are broken randomly but reproducibly
    targets_b = top_bigrams(words, n_bigrams)
    have_l: Counter = Counter()
    have_b: Counter = Counter()
    chosen: list[str] = []

    def gain(w: str) -> float:
        g = sum(min(k, max(0, min_letter - have_l[c])) for c, k in letters(w).items())
        bw = bigrams(w)
        g += 2 * sum(min(k, max(0, min_bigram - have_b[b])) for b, k in bw.items()
                     if b in targets_b)
        return g / (1 + 0.1 * len(w))  # mild preference for short words

    def done() -> bool:
        return (all(have_l[c] >= min_letter for c in ALPHABET)
                and all(have_b[b] >= min_bigram for b in targets_b))

    while not done() and len(chosen) < max_words:
        cands = [w for w in pool if w not in chosen and gain(w) > 0]
        if not cands:
            # rare letters (q, j, x) may need a word twice once all such words are used
            cands = pool
        best = max(cands, key=gain)
        if gain(best) <= 0:
            break
        chosen.append(best)
        have_l.update(letters(best))
        have_b.update(bigrams(best))
    n_sent = min(len(sentences), round(len(chosen) * sentence_share / (1 - sentence_share)))
    sent = rng.sample(sentences, n_sent) if n_sent else []
    for s in sent:
        have_l.update(letters(s))
        have_b.update(bigrams(s))
    items = chosen + sent
    stats = {
        "n_items": len(items), "n_words": len(chosen), "n_sentences": len(sent),
        "letter_counts": {c: have_l[c] for c in ALPHABET},
        "letters_below_min": [c for c in ALPHABET if have_l[c] < min_letter],
        "bigrams_target": targets_b,
        "bigrams_below_min": [b for b in targets_b if have_b[b] < min_bigram],
        "min_letter": min_letter, "min_bigram": min_bigram,
    }
    return items, stats


def writer_seed(writer: str, base_seed: int = 0) -> int:
    h = hashlib.sha256(f"{base_seed}:{writer}".encode()).hexdigest()
    return int(h[:8], 16)


def shuffle_for_writer(items: list[str], writer: str, base_seed: int = 0) -> list[str]:
    out = list(items)
    random.Random(writer_seed(writer, base_seed)).shuffle(out)
    return out
