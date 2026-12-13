"""PyTorch dataset over ink JSONL files listed in the manifest, and a padding collate."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from airwrite.data.manifest import read_manifest
from airwrite.io.schemas import InkSample, iter_ink
from airwrite.recog.features import ink_features, standardize

log = logging.getLogger(__name__)


class CharEncoder:
    """CTC labels: index 0 is the blank ''. Unknown characters raise."""

    def __init__(self, labels: list[str]):
        if labels[0] != "":
            raise ValueError("labels[0] must be the blank ''")
        self.labels = list(labels)
        self.index = {c: i for i, c in enumerate(labels) if c}

    def encode(self, text: str) -> list[int]:
        try:
            return [self.index[c] for c in text]
        except KeyError as e:
            raise ValueError(f"character {e.args[0]!r} not in the label set") from e

    def decode(self, ids) -> str:
        return "".join(self.labels[i] for i in ids if i > 0)


def load_samples(paths: list[str | Path], ids: set[str] | None = None,
                 compact: bool = True) -> dict[str, InkSample]:
    """Samples by id. With ``compact`` the points become a float32 [N, 4] array instead of
    nested Python lists (about 15x less memory; ``to_array`` and ``n_points`` still work)."""
    from airwrite.config import resolve_path

    out: dict[str, InkSample] = {}
    for p in dict.fromkeys(str(resolve_path(x)) for x in paths):
        for s in iter_ink(p):
            if ids is None or s.id in ids:
                if compact:
                    s.points = np.asarray(s.points, dtype=np.float32).reshape(-1, 4)
                out[s.id] = s
    return out


class InkDataset(Dataset):
    """Items: dict(features float32 [T, 5], target int64 [L], label str, id str, writer str).

    ``rows`` come from the manifest; samples flagged 'bad' are skipped unless ``keep_bad``.
    ``transform`` (an augmentation on the [N, 4] points array) runs before featurisation.
    """

    def __init__(self, rows: list[dict], encoder: CharEncoder, norm: str = "hand",
                 dt_clip_s: float = 0.5, stats: dict | None = None,
                 transform: Callable[[np.ndarray], np.ndarray] | None = None,
                 keep_bad: bool = False):
        rows = [r for r in rows if keep_bad or "bad" not in (r.get("flags") or "").split("|")]
        rows = [r for r in rows if r.get("label")]
        samples = load_samples([r["path"] for r in rows], {r["id"] for r in rows})
        items = [samples[r["id"]] for r in rows if r["id"] in samples]
        # CTC needs at least 2 x len(label) + 1 frames (README Prompt 10)
        self.dropped = [s.id for s in items if s.n_points < 2 * len(s.label) + 1]
        for i in self.dropped:
            log.warning("dropping %s: too few points for its label under CTC", i)
        self.items = [s for s in items if s.id not in set(self.dropped)]
        self.encoder, self.norm, self.dt_clip, self.stats = encoder, norm, dt_clip_s, stats
        self.transform = transform

    @classmethod
    def from_manifest(cls, manifest: str | Path, split: str | None, encoder: CharEncoder,
                      **kw) -> InkDataset:
        rows = read_manifest(manifest)
        if split is not None:
            rows = [r for r in rows if r["split"] == split]
        return cls(rows, encoder, **kw)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        s = self.items[i]
        pts = s.to_array()
        if self.transform is not None:
            pts = self.transform(pts)
        f = standardize(ink_features(pts, self.norm, self.dt_clip), self.stats)
        return {"features": torch.from_numpy(f),
                "target": torch.tensor(self.encoder.encode(s.label), dtype=torch.long),
                "label": s.label, "id": s.id, "writer": s.writer}


def pad_collate(batch: list[dict]) -> dict:
    """Pads features to [B, T_max, F]; targets concatenated as CTC expects."""
    lengths = torch.tensor([b["features"].shape[0] for b in batch], dtype=torch.long)
    t_max = int(lengths.max()) if len(batch) else 0
    f = batch[0]["features"].shape[1] if batch else 0
    x = torch.zeros(len(batch), t_max, f, dtype=torch.float32)
    for i, b in enumerate(batch):
        x[i, :b["features"].shape[0]] = b["features"]
    tl = torch.tensor([len(b["target"]) for b in batch], dtype=torch.long)
    targets = torch.cat([b["target"] for b in batch]) if batch else torch.zeros(0, dtype=torch.long)
    return {"features": x, "lengths": lengths, "targets": targets, "target_lengths": tl,
            "labels": [b["label"] for b in batch], "ids": [b["id"] for b in batch],
            "writers": [b["writer"] for b in batch]}
