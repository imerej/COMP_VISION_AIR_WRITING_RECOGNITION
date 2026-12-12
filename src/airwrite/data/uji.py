"""Parser for UJI Pen Characters (Version 2), UCI dataset 177, CC BY 4.0.

Citation: Prat, F., Castro, M., Llorens, D., Marzal, A., & Vilar, J. (2008).
UJI Pen Characters (Version 2) [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5FG8S

File format (ujipenchars2.txt): ``WORD <char> <session>`` (e.g. ``trn_UJI_W03-01``), then
``NUMSTROKES n``, then one ``POINTS k # x1 y1 x2 y2 ...`` line per stroke. Coordinates are
integer tablet units, x right, y down; no timing. Lines starting with ``//`` are comments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SESSION = re.compile(r"^(trn|tst)_(UJI|UPV)_W(\d+)-(\d+)$")


@dataclass
class Glyph:
    char: str
    writer: str            # e.g. "uji_W03"
    split: str             # "trn" or "tst" (the dataset's own writer split)
    strokes: list[np.ndarray] = field(default_factory=list)  # each float64 [n, 2]


def _dedup(a: np.ndarray) -> np.ndarray:
    """Drop consecutive repeated points (the files repeat many)."""
    if len(a) < 2:
        return a
    keep = np.r_[True, np.any(np.diff(a, axis=0) != 0, axis=1)]
    return a[keep]


def parse_uji(path: str | Path, chars: str | None = None) -> list[Glyph]:
    """All glyphs in the file, optionally only those whose char is in ``chars``."""
    out: list[Glyph] = []
    cur: Glyph | None = None
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("WORD "):
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"{path}:{n}: bad WORD line {line!r}")
            m = SESSION.match(parts[2])
            if not m:
                raise ValueError(f"{path}:{n}: bad session id {parts[2]!r}")
            cur = Glyph(char=parts[1], writer=f"uji_W{int(m.group(3)):02d}", split=m.group(1))
            if chars is None or cur.char in chars:
                out.append(cur)
        elif line.startswith("NUMSTROKES"):
            continue
        elif line.startswith("POINTS"):
            if cur is None:
                raise ValueError(f"{path}:{n}: POINTS before WORD")
            head, _, nums = line.partition("#")
            k = int(head.split()[1])
            v = np.array(nums.split(), dtype=np.float64)
            if len(v) != 2 * k:
                raise ValueError(f"{path}:{n}: expected {2 * k} numbers, got {len(v)}")
            cur.strokes.append(_dedup(v.reshape(k, 2)))
        else:
            raise ValueError(f"{path}:{n}: unexpected line {line!r}")
    return out


def by_writer(glyphs: list[Glyph]) -> dict[str, dict[str, list[Glyph]]]:
    """writer -> char -> glyphs."""
    out: dict[str, dict[str, list[Glyph]]] = {}
    for g in glyphs:
        out.setdefault(g.writer, {}).setdefault(g.char, []).append(g)
    return out
