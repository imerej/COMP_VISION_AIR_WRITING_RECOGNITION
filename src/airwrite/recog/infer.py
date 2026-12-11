"""Checkpoint save / load and single-sample recognition."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from airwrite.data.datasets import CharEncoder
from airwrite.io.schemas import InkSample
from airwrite.recog.ctc import greedy_ids
from airwrite.recog.features import ink_features, standardize
from airwrite.recog.model import InkCTC

CKPT_VERSION = 1


def save_checkpoint(path: str | Path, model: InkCTC, labels: list[str], stats: dict,
                    norm: str, dt_clip_s: float, extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": CKPT_VERSION, "model_config": model.config,
                "state_dict": model.state_dict(), "labels": labels, "feature_stats": stats,
                "norm": norm, "dt_clip_s": dt_clip_s, **(extra or {})}, path)
    return path


class Recognizer:
    def __init__(self, model: InkCTC, labels: list[str], stats: dict | None, norm: str = "hand",
                 dt_clip_s: float = 0.5):
        self.model = model.eval()
        self.enc = CharEncoder(labels)
        self.stats, self.norm, self.dt_clip = stats, norm, dt_clip_s

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> Recognizer:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = InkCTC(**ck["model_config"])
        m.load_state_dict(ck["state_dict"])
        return cls(m, ck["labels"], ck["feature_stats"], ck["norm"], ck["dt_clip_s"])

    def features(self, sample: InkSample | np.ndarray) -> np.ndarray:
        return standardize(ink_features(sample, self.norm, self.dt_clip), self.stats)

    @torch.no_grad()
    def log_probs(self, sample: InkSample | np.ndarray) -> np.ndarray:
        f = torch.from_numpy(self.features(sample))[None]
        return self.model(f, torch.tensor([f.shape[1]]))[:, 0].numpy()

    def greedy(self, sample: InkSample | np.ndarray) -> str:
        if (sample.n_points if isinstance(sample, InkSample) else len(sample)) == 0:
            return ""
        return self.enc.decode(greedy_ids(self.log_probs(sample)))
