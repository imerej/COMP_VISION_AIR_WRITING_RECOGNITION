"""N-best rescoring with a small causal LM (README Prompt 14, step 1).

score = beam score + lambda * (length-normalised GPT-2 log-probability of the text, given
the previously committed text). GPT-2 runs on the CPU through transformers.
"""

from __future__ import annotations

import math

import numpy as np


class CausalLMScorer:
    def __init__(self, model_name: str = "gpt2", device: str = "cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.cache: dict[tuple[str, str], float] = {}

    def score(self, text: str, context: str = "") -> float:
        """Mean log-probability per token of ``text`` after ``context`` (or after BOS)."""
        key = (context, text)
        if key in self.cache:
            return self.cache[key]
        if not text.strip():
            return -math.inf
        bos = self.tok.bos_token_id
        ctx = [bos] + (self.tok.encode(context.strip()) if context.strip() else [])
        ids = self.tok.encode(" " + text.strip())  # GPT-2 words carry a leading space
        x = self.torch.tensor([ctx + ids], device=self.device)
        with self.torch.no_grad():
            logits = self.model(x).logits[0, :-1]
        lp = self.torch.log_softmax(logits.float(), -1)
        tgt = x[0, 1:]
        tok_lp = lp[self.torch.arange(len(tgt)), tgt][len(ctx) - 1:]
        s = float(tok_lp.mean())
        self.cache[key] = s
        return s


def rescore(nbest: list[tuple[str, float]], scorer: CausalLMScorer, lam: float,
            context: str = "") -> list[tuple[str, float]]:
    """Re-rank ``(text, beam_score)`` pairs; returns ``(text, combined)`` best first."""
    if not nbest:
        return []
    out = [(t, s + lam * scorer.score(t, context)) for t, s in nbest]
    out = [(t, s if np.isfinite(s) else -1e9) for t, s in out]
    return sorted(out, key=lambda p: -p[1])
