"""BiLSTM + CTC recognizer over ink points (Carbune et al. 2020)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class InkCTC(nn.Module):
    """A ``layers``-deep bidirectional LSTM of ``hidden`` units (dropout between layers and
    before the output), then a linear layer to ``n_classes``.
    Returns log-probabilities [T, B, C]."""

    def __init__(self, n_in: int = 5, hidden: int = 64, layers: int = 5, dropout: float = 0.5,
                 n_classes: int = 29):
        super().__init__()
        self.config = {"n_in": n_in, "hidden": hidden, "layers": layers, "dropout": dropout,
                       "n_classes": n_classes}
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """``x`` [B, T, F] padded, ``lengths`` [B] (CPU int64)."""
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        logits = self.out(self.drop(h))           # [B, T, C]
        return logits.log_softmax(-1).transpose(0, 1)  # [T, B, C]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
