"""Use the words already committed as context for the next word (live demo).

The beam search scores each word as if it started a sentence. Here each n-best candidate gets
the difference between its KenLM score after the previous words and its score at a sentence
start, with the decoder's own LM weight (pyctcdecode: alpha * ln(10) * log10 prob), times
``weight``. No change to the recognizer or to the beam search itself.
"""

from __future__ import annotations

import math
from pathlib import Path


class ContextRescorer:
    def __init__(self, lm_path: str | Path, alpha: float, weight: float = 1.0,
                 max_context: int = 3):
        import kenlm

        self.lm = kenlm.Model(str(lm_path))
        self.k = alpha * weight * math.log(10.0)
        self.max_context = max_context

    @classmethod
    def from_config(cls, cfg: dict) -> ContextRescorer:
        from airwrite.config import resolve_path

        d = cfg["decode"]
        return cls(resolve_path(d["lm_path"]), float(d["alpha"]),
                   float(d["context"]["weight"]), int(d["context"]["max_words"]))

    def gain(self, text: str, context: list[str]) -> float:
        """log10 P(text | context) - log10 P(text | sentence start), in decoder units."""
        if not text or not context:
            return 0.0
        ctx = " ".join(context[-self.max_context:])
        with_ctx = self.lm.score(f"{ctx} {text}", bos=True, eos=False) - \
            self.lm.score(ctx, bos=True, eos=False)
        alone = self.lm.score(text, bos=True, eos=False)
        return self.k * (with_ctx - alone)

    def rerank(self, nbest: list[tuple[str, float]],
               context: list[str]) -> list[tuple[str, float]]:
        if not context:
            return list(nbest)
        scored = [(t, s + self.gain(t, context)) for t, s in nbest]
        return sorted(scored, key=lambda x: -x[1])
