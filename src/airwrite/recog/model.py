"""BiLSTM + CTC recognizer over ink points (Carbune et al. 2020)."""

from __future__ import annotations

import re

import torch
from torch import nn


def reverse_within_length(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse each sequence of ``x`` [B, T, F] over its first ``lengths[b]`` steps; padding
    stays at the end. Its own inverse."""
    T = x.shape[1]
    t = torch.arange(T, device=x.device)[None, :]
    L = lengths.to(x.device)[:, None]
    idx = torch.where(t < L, L - 1 - t, t)
    return torch.gather(x, 1, idx[:, :, None].expand(-1, -1, x.shape[2]))


class InkCTC(nn.Module):
    """A ``layers``-deep bidirectional LSTM of ``hidden`` units (dropout between layers and
    before the output), then a linear layer to ``n_classes``.
    Returns log-probabilities [T, B, C].

    Each direction of each layer is its own 1-layer LSTM run on the padded batch; the
    backward direction reads each sequence reversed within its length, so padding never
    reaches valid steps. Same result as a packed ``nn.LSTM(bidirectional=True)``, without
    packed sequences, whose CPU backward is ~7x slower when lengths differ in a batch."""

    def __init__(self, n_in: int = 5, hidden: int = 64, layers: int = 5, dropout: float = 0.5,
                 n_classes: int = 29):
        super().__init__()
        self.config = {"n_in": n_in, "hidden": hidden, "layers": layers, "dropout": dropout,
                       "n_classes": n_classes}
        self.fwd = nn.ModuleList()
        self.bwd = nn.ModuleList()
        for i in range(layers):
            d_in = n_in if i == 0 else 2 * hidden
            self.fwd.append(nn.LSTM(d_in, hidden, batch_first=True))
            self.bwd.append(nn.LSTM(d_in, hidden, batch_first=True))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, n_classes)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """[B, T, 2 * hidden]; ``lengths`` None means every sequence fills T."""
        h = x
        for i, (f, b) in enumerate(zip(self.fwd, self.bwd, strict=True)):
            if i:
                h = self.drop(h)
            hf, _ = f(h)
            if lengths is None:
                hb, _ = b(torch.flip(h, [1]))
                hb = torch.flip(hb, [1])
            else:
                hb, _ = b(reverse_within_length(h, lengths))
                hb = reverse_within_length(hb, lengths)
            h = torch.cat([hf, hb], -1)
        return h

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """``x`` [B, T, F] padded, ``lengths`` [B] (int64)."""
        h = self.encode(x, lengths)
        logits = self.out(self.drop(h))           # [B, T, C]
        return logits.log_softmax(-1).transpose(0, 1)  # [T, B, C]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Also accepts checkpoints of the earlier single ``nn.LSTM(bidirectional=True)``
        layout (keys ``lstm.weight_ih_l{k}[_reverse]``)."""
        sd = {}
        for k, v in state_dict.items():
            m = re.fullmatch(r"lstm\.(weight|bias)_(ih|hh)_l(\d+)(_reverse)?", k)
            if m:
                k = (f"{'bwd' if m.group(4) else 'fwd'}.{m.group(3)}."
                     f"{m.group(1)}_{m.group(2)}_l0")
            sd[k] = v
        return super().load_state_dict(sd, strict=strict, assign=assign)
