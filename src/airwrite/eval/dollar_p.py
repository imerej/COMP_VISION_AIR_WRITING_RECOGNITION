"""$P point-cloud recognizer (Vatavu, Anthony and Wobbrock, 2012) for single letters.

Pen-down points only; strokes are ignored apart from being part of one cloud, so stroke
order and direction do not matter. Templates come from the user's own recorded letters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from airwrite.io.schemas import InkSample

N_POINTS = 32


def _path_resample(strokes: list[np.ndarray], n: int) -> np.ndarray:
    """Resample the concatenated strokes to ``n`` points equally spaced along the ink
    (no interpolation across stroke gaps)."""
    strokes = [s for s in strokes if len(s) > 0]
    if not strokes:
        return np.zeros((n, 2))
    lengths = [np.linalg.norm(np.diff(s, axis=0), axis=1) if len(s) > 1 else np.zeros(0)
               for s in strokes]
    total = sum(float(x.sum()) for x in lengths)
    if total < 1e-12:
        return np.repeat(strokes[0][:1], n, axis=0)
    targets = np.linspace(0.0, total, n)
    out = []
    offset = 0.0
    for s, seg in zip(strokes, lengths, strict=True):
        cum = np.r_[0.0, np.cumsum(seg)] + offset
        end = cum[-1]
        sel = targets[(targets >= offset - 1e-12) & (targets <= end + 1e-12)]
        if len(s) == 1:
            out += [s[0]] * len(sel)
        else:
            out += list(np.stack([np.interp(sel, cum, s[:, 0]), np.interp(sel, cum, s[:, 1])], 1))
        targets = targets[targets > end + 1e-12]
        offset = end
    out += [strokes[-1][-1]] * len(targets)
    return np.asarray(out[:n], dtype=np.float64)


def normalize_cloud(strokes: list[np.ndarray], n: int = N_POINTS) -> np.ndarray:
    p = _path_resample([np.asarray(s, float)[:, :2] for s in strokes], n)
    span = np.ptp(p, axis=0).max()
    p = (p - p.min(0)) / (span if span > 1e-12 else 1.0)
    return p - p.mean(0)


def cloud_distance(a: np.ndarray, b: np.ndarray, start: int) -> float:
    n = len(a)
    matched = np.zeros(n, bool)
    total = 0.0
    i = start
    d_all = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    for k in range(n):
        d = np.where(matched, np.inf, d_all[i])
        j = int(np.argmin(d))
        matched[j] = True
        total += (1.0 - k / n) * float(d[j])
        i = (i + 1) % n
    return total


def greedy_cloud_match(a: np.ndarray, b: np.ndarray, eps: float = 0.5) -> float:
    n = len(a)
    step = max(1, int(math.floor(n ** (1 - eps))))
    return min(min(cloud_distance(a, b, i), cloud_distance(b, a, i)) for i in range(0, n, step))


@dataclass
class Template:
    label: str
    cloud: np.ndarray


class DollarP:
    def __init__(self, n: int = N_POINTS):
        self.n = n
        self.templates: list[Template] = []

    def add(self, label: str, strokes: list[np.ndarray]) -> None:
        self.templates.append(Template(label, normalize_cloud(strokes, self.n)))

    def add_sample(self, s: InkSample) -> bool:
        st = s.strokes()
        if not st:
            return False
        self.add(s.label, st)
        return True

    def recognize(self, strokes: list[np.ndarray]) -> tuple[str, float]:
        if not self.templates:
            raise ValueError("no templates")
        c = normalize_cloud(strokes, self.n)
        best = min(self.templates, key=lambda t: greedy_cloud_match(c, t.cloud))
        return best.label, greedy_cloud_match(c, best.cloud)

    def recognize_sample(self, s: InkSample) -> str:
        st = s.strokes()
        return self.recognize(st)[0] if st else ""
