"""CTC beam search with a KenLM word n-gram (pyctcdecode), with an N-best list.

pyctcdecode 0.5.0 ``decode_beams`` returns ``(text, lm_state, word_frames, logit_score,
combined_score)`` with combined = logit + alpha * LM + beta * words; ``nbest`` returns
``(text, combined_score)`` pairs sorted best first.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from airwrite.config import resolve_path


def read_unigrams(path: str | Path) -> list[str]:
    return [w for w in Path(path).read_text(encoding="utf-8").split("\n") if w]


class BeamDecoder:
    def __init__(self, labels: list[str], lm_path: str | Path | None = None,
                 unigrams: list[str] | None = None, alpha: float = 0.5, beta: float = 1.5,
                 beam_width: int = 10, unk_score_offset: float = -10.0):
        from pyctcdecode import build_ctcdecoder

        if labels[0] != "" or " " not in labels:
            raise ValueError("labels need the blank '' first and a space")
        self.labels, self.beam_width = list(labels), int(beam_width)
        self.decoder = build_ctcdecoder(self.labels, str(lm_path) if lm_path else None,
                                        unigrams, alpha=alpha, beta=beta,
                                        unk_score_offset=unk_score_offset)

    @classmethod
    def from_config(cls, cfg: dict, use_lm: bool = True, **override) -> BeamDecoder:
        d = {**cfg["decode"], **override}
        lm = resolve_path(d["lm_path"]) if use_lm else None
        uni = read_unigrams(resolve_path(d["unigrams_path"])) if use_lm else None
        return cls(cfg["charset"]["labels"], lm, uni, float(d["alpha"]), float(d["beta"]),
                   int(d["beam_width"]), float(d.get("unk_score_offset", -10.0)))

    def reset_params(self, alpha: float, beta: float) -> None:
        """Change LM weights without reloading the model."""
        self.decoder.reset_params(alpha=float(alpha), beta=float(beta))

    def _beams(self, log_probs: np.ndarray, beam_width: int | None = None):
        lp = np.ascontiguousarray(log_probs, dtype=np.float32)
        if lp.ndim != 2 or lp.shape[1] != len(self.labels):
            raise ValueError(f"log_probs must be [T, {len(self.labels)}], got {lp.shape}")
        return self.decoder.decode_beams(lp, beam_width=beam_width or self.beam_width)

    def best(self, log_probs: np.ndarray, beam_width: int | None = None) -> str:
        beams = self._beams(log_probs, beam_width)
        return beams[0][0] if beams else ""

    def nbest(self, log_probs: np.ndarray, n: int = 10,
              beam_width: int | None = None) -> list[tuple[str, float]]:
        beams = self._beams(log_probs, beam_width)
        return [(b[0], float(b[4])) for b in beams[:n]]
