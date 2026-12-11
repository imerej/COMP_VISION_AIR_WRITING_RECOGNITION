"""Ink rendering: PNG for people, small images for the OCR baseline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from airwrite.io.schemas import InkSample


def _pen_runs(arr: np.ndarray) -> list[tuple[int, int, int]]:
    """(start, end, pen) for maximal runs of equal pen, end exclusive."""
    pen = arr[:, 3].astype(int)
    cut = np.flatnonzero(np.diff(pen) != 0) + 1
    b = np.concatenate([[0], cut, [len(arr)]])
    return [(int(s), int(e), int(pen[s])) for s, e in zip(b[:-1], b[1:], strict=True)]


def render_png(sample: InkSample | Sequence[InkSample], path: str | Path,
               title: str | None = None) -> Path:
    """Pen-down ink solid, hover faint; several samples are drawn in one figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = [sample] if isinstance(sample, InkSample) else list(sample)
    allp = np.vstack([s.to_array() for s in samples])
    span = np.ptp(allp[:, :2], axis=0) + 1e-6
    w = 10.0
    h = float(np.clip(w * span[1] / span[0], 2.0, 8.0))
    fig, ax = plt.subplots(figsize=(w, h + 0.6), dpi=110)
    colors = plt.cm.tab10.colors
    for k, s in enumerate(samples):
        arr = s.to_array()
        c = colors[k % len(colors)]
        for a, b, pen in _pen_runs(arr):
            # hover joins the strokes on both sides; strokes are drawn exactly
            seg = arr[a:b] if pen else arr[max(a - 1, 0):min(b + 1, len(arr))]
            if pen:
                ax.plot(seg[:, 0], seg[:, 1], "-", color=c, lw=2.0, solid_capstyle="round")
            else:
                ax.plot(seg[:, 0], seg[:, 1], ":", color=c, lw=0.8, alpha=0.4)
        ax.plot(arr[0, 0], arr[0, 1], "o", color=c, ms=4)
    ax.set_aspect("equal")
    ax.invert_yaxis()  # y down
    units = samples[0].units
    ax.set_xlabel(f"x ({units})")
    ax.set_ylabel(f"y ({units})")
    if title is None:
        labels = {s.label for s in samples if s.label}
        title = samples[0].id if len(samples) == 1 else f"{len(samples)} samples"
        if labels:
            title += f'  "{" / ".join(sorted(labels))}"'
    ax.set_title(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def ink_to_image(sample: InkSample, height: int = 64, pad: int = 4,
                 thickness: int | None = None) -> np.ndarray:
    """Pen-down strokes as a uint8 image (white background, black ink), aspect kept."""
    import cv2

    arr = sample.to_array()
    down = arr[arr[:, 3] == 1]
    if not len(down):
        return np.full((height, height), 255, np.uint8)
    lo = down[:, :2].min(0)
    span = down[:, :2].max(0) - lo
    inner = height - 2 * pad
    scale = inner / max(span[1], span[0] * 0.25, 1e-6)
    width = int(np.ceil(span[0] * scale)) + 2 * pad
    img = np.full((height, max(width, height // 2)), 255, np.uint8)
    th = thickness or max(1, height // 24)
    for a, b, pen in _pen_runs(arr):
        if not pen:
            continue
        seg = arr[a:b]
        p = np.round((seg[:, :2] - lo) * scale + pad).astype(np.int32)
        p[:, 1] += (inner - int(round(span[1] * scale))) // 2  # centre vertically
        if len(p) == 1:
            cv2.circle(img, tuple(p[0]), th, 0, -1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [p], False, 0, th, cv2.LINE_AA)
    return img
