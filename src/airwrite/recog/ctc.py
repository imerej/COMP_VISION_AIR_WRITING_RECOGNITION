"""CTC utilities: labels, greedy decoding, loss, and the length check."""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch import nn

from airwrite.data.datasets import CharEncoder

log = logging.getLogger(__name__)

__all__ = ["CharEncoder", "ctc_loss", "greedy_decode", "greedy_ids", "min_frames",
           "fits_ctc"]


def ctc_loss() -> nn.CTCLoss:
    return nn.CTCLoss(blank=0, zero_infinity=True)


def greedy_ids(log_probs: np.ndarray | torch.Tensor) -> list[int]:
    """[T, C] -> argmax path, repeats collapsed, blanks dropped."""
    lp = log_probs.detach().cpu().numpy() if isinstance(log_probs, torch.Tensor) else log_probs
    best = np.asarray(lp).argmax(-1)
    out, prev = [], -1
    for k in best:
        if k != prev and k != 0:
            out.append(int(k))
        prev = k
    return out


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor,
                  encoder: CharEncoder) -> list[str]:
    """[T, B, C] batch -> strings."""
    return [encoder.decode(greedy_ids(log_probs[: int(lengths[b]), b]))
            for b in range(log_probs.shape[1])]


def min_frames(target: str | list[int]) -> int:
    """README rule: a sample needs at least 2 x len(label) + 1 points."""
    return 2 * len(target) + 1


def fits_ctc(n_points: int, label: str) -> bool:
    return n_points >= min_frames(label)
