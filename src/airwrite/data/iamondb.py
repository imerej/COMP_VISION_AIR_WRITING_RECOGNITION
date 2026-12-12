"""IAM-OnDB import (README Prompt 7): stroke XML lines -> ink samples.

IAM On-Line Handwriting Database (Liwicki & Bunke 2005), free for non-commercial research;
the user's own download lives in ``paths.iamondb``. Layout used here (checked on the real
files): ``lineStrokes/<a01>/<a01-000>/<a01-000u-01>.xml`` with ``<Stroke>`` elements of
``<Point x y time>`` (whiteboard units, y down, time in seconds), ``ascii/.../<form>.txt``
with the line transcriptions after ``CSR:``, ``forms.txt`` (form -> writer) and the
IAM-OnDB-t1 task lists (``trainset.txt``, ``testset_v.txt``, ``testset_t.txt``,
``testset_f.txt``: form ids; writer-disjoint).

Labels: lowercased; lines with digits or ``#`` (marks unreadable words) are dropped;
contractions split by the transcription (``we 'll``) are joined; an apostrophe is kept only
between letters; every other mark is deleted.
Coordinates: scaled per line so the robust ink height (1st-99th percentile of y) is
``LINE_HEIGHT`` units (own words are ~1.15 hand units tall), stored as ``units: norm`` with
the factor in ``meta.px_scale``. Pen-up gaps are replaced by straight hover points
(``pen = 0``) at the line's median pen speed, sampled at its median time step.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from airwrite.io.schemas import InkSample

LINE_HEIGHT = 1.3
T1_SPLITS = {"trainset": "train", "testset_v": "val", "testset_t": "val", "testset_f": "test"}


def parse_strokes(path: str | Path) -> list[np.ndarray]:
    """Strokes as float64 [n, 3] (x, y, t seconds); empty strokes dropped."""
    root = ET.parse(path).getroot()
    out = []
    for s in root.iter("Stroke"):
        pts = [(float(p.get("x")), float(p.get("y")), float(p.get("time")))
               for p in s.iter("Point")]
        if pts:
            out.append(np.asarray(pts, dtype=np.float64))
    return out


def read_csr(path: str | Path) -> list[str]:
    """Non-empty transcription lines after ``CSR:``."""
    text = Path(path).read_text(encoding="latin-1")
    if "CSR:" not in text:
        return []
    return [ln.strip() for ln in text.split("CSR:", 1)[1].splitlines() if ln.strip()]


def read_forms(path: str | Path) -> dict[str, str]:
    """form id -> writer id."""
    out = {}
    for ln in Path(path).read_text(encoding="latin-1").splitlines():
        if ln.strip() and not ln.startswith("#"):
            f = ln.split()
            out[f[0]] = f[1]
    return out


def read_t1(task_dir: str | Path) -> dict[str, str]:
    """form id -> train / val / test from the IAM-OnDB-t1 lists."""
    out = {}
    for name, split in T1_SPLITS.items():
        p = Path(task_dir) / f"{name}.txt"
        for ln in p.read_text(encoding="latin-1").splitlines():
            if ln.strip():
                out[ln.strip()] = split
    return out


def normalize_label(text: str) -> tuple[str | None, int]:
    """(label or None if the line is dropped, number of characters removed)."""
    if re.search(r"[0-9#]", text):
        return None, 0
    t = text.lower()
    # the transcriptions split contractions ("we 'll", "it 's", "do n't"); the ink does not
    t = re.sub(r"(?<=[a-z]) '(?=(ll|s|t|re|ve|d|m)\b)", "'", t)
    t = re.sub(r"(?<=[a-z]) (?=n't\b)", "", t)
    t = re.sub(r"(?<=[a-z])'(?=[a-z])", "\x00", t)   # protect in-word apostrophes
    kept = re.sub(r"[^a-z\x00 ]", "", t)
    removed = sum(1 for ch in t if ch not in "abcdefghijklmnopqrstuvwxyz\x00 ")
    label = " ".join(kept.replace("\x00", "'").split())
    return (label or None), removed


def strokes_to_points(strokes: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """[N, 4] (x, y, t_ms, pen) with hover points between strokes, and the px scale."""
    allp = np.vstack(strokes)
    y1, y99 = np.percentile(allp[:, 1], [1, 99])
    scale = LINE_HEIGHT / max(y99 - y1, 1e-6)
    steps, speeds = [], []
    for s in strokes:
        if len(s) > 1:
            d = np.diff(s, axis=0)
            ok = d[:, 2] > 0
            steps.extend(d[ok, 2])
            speeds.extend(np.hypot(d[ok, 0], d[ok, 1]) / d[ok, 2])
    dt = float(np.median(steps)) if steps else 0.02
    v = float(np.median(speeds)) if speeds else 1.0
    out, t = [], 0.0
    for i, s in enumerate(strokes):
        if i:
            p0, p1 = out[-1][-1][:2], s[0, :2]
            n = int(np.hypot(*(p1 - p0)) / max(v * dt, 1e-9))
            if n > 0:
                u = np.arange(1, n + 1)[:, None] / (n + 1)
                h = p0 + u * (p1 - p0)
                out.append(np.c_[h, t + dt * np.arange(1, n + 1), np.zeros(n)])
                t += dt * n
            t += dt
        rel = s[:, 2] - s[0, 2]
        rel = np.maximum.accumulate(rel)               # no decreasing timestamps
        out.append(np.c_[s[:, :2], t + rel, np.ones(len(s))])
        t += float(rel[-1])
    a = np.vstack(out)
    a[:, :2] = (a[:, :2] - a[0, :2]) * scale
    a[:, 2] = (a[:, 2] - a[0, 2]) * 1000.0
    return a, scale


def convert(root: str | Path, task_dir: str | Path | None = None):
    """Yield (InkSample | None, info dict) for every stroke line under ``root`` (holding
    ``lineStrokes/``, ``ascii/``, ``forms.txt``). ``info['drop']`` names the reason."""
    root = Path(root)
    writers = read_forms(root / "forms.txt")
    t1 = read_t1(task_dir) if task_dir else {}
    csr_cache: dict[str, list[str]] = {}
    for xml in sorted((root / "lineStrokes").rglob("*.xml")):
        line_id = xml.stem
        form = re.sub(r"-\d+$", "", line_id)
        k = int(line_id.rsplit("-", 1)[1])
        info = {"id": line_id, "form": form, "drop": None, "removed": 0, "chars": 0}
        if form not in csr_cache:
            asc = root / "ascii" / form[:3] / form[:7] / f"{form}.txt"
            csr_cache[form] = read_csr(asc) if asc.exists() else []
        lines = csr_cache[form]
        if k < 1 or k > len(lines):
            info["drop"] = "no transcription line"
            yield None, info
            continue
        raw = lines[k - 1]
        label, removed = normalize_label(raw)
        info.update(raw=raw, removed=removed, chars=len(raw))
        if label is None:
            info["drop"] = "digits or # in text" if re.search(r"[0-9#]", raw) else "empty label"
            yield None, info
            continue
        split = t1.get(form) if t1 else None
        if t1 and split is None:
            info["drop"] = "form not in IAM-OnDB-t1 lists"
            yield None, info
            continue
        strokes = parse_strokes(xml)
        if not strokes:
            info["drop"] = "no strokes"
            yield None, info
            continue
        pts, scale = strokes_to_points(strokes)
        s = InkSample(id=f"iam_{line_id}", writer=f"iam_{writers.get(form, 'unknown')}",
                      label=label, source="iamondb", mode="connected", units="norm",
                      points=pts.tolist(),
                      meta={"form": form, "px_scale": scale, "raw_label": raw,
                            "t1_split": split, "flags": []})
        info["split"] = split
        yield s, info
