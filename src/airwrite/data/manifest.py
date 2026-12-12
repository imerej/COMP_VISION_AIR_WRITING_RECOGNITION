"""Manifest and writer-level splits (README 4.2).

Splits are by writer, never by sample, and frozen in data/splits.json once written: existing
writers keep their split; new writers are only added to 'train' unless asked otherwise
(changing test writers needs the user's approval).
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from airwrite.io.schemas import MANIFEST_COLUMNS, InkSample

SPLITS = ("train", "val", "test")
MIN_FROZEN = 3  # splits are frozen once at least this many writers exist


def split_counts(n: int) -> dict[str, int]:
    """About 70 / 15 / 15 by writer, with at least 5 test writers when there are 20 or more
    writers and never fewer than 1 train writer."""
    if n <= 0:
        return {"train": 0, "val": 0, "test": 0}
    if n == 1:
        return {"train": 1, "val": 0, "test": 0}
    if n == 2:
        return {"train": 1, "val": 0, "test": 1}
    test = max(1, round(0.15 * n))
    if n >= 20:
        test = max(test, 5)
    val = max(1, round(0.15 * n))
    return {"train": n - test - val, "val": val, "test": test}


def make_splits(writers: list[str], seed: int = 0) -> dict[str, list[str]]:
    w = sorted(set(writers))
    random.Random(seed).shuffle(w)
    c = split_counts(len(w))
    out = {"test": sorted(w[:c["test"]]), "val": sorted(w[c["test"]:c["test"] + c["val"]])}
    out["train"] = sorted(w[c["test"] + c["val"]:])
    return {k: out[k] for k in SPLITS}


def load_splits(path: str | Path) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def update_splits(existing: dict | None, writers: list[str], seed: int = 0,
                  new_to: str = "train") -> tuple[dict, list[str]]:
    """Freeze: keep every writer already assigned; put new writers in ``new_to``.
    Returns (splits, new writers)."""
    known_n = len({w for k in SPLITS for w in (existing or {}).get(k, [])})
    # a file with fewer than MIN_FROZEN writers (e.g. written before the "provisional" key
    # existed) never had a real test set: recompute it instead of freezing it
    if existing is None or existing.get("provisional") or known_n < MIN_FROZEN:
        s = make_splits(writers, seed)
        n = len(set(writers))
        # with fewer than MIN_FROZEN writers there is no real test set yet: recompute next time
        return ({**s, "seed": seed, "version": 1, "provisional": n < MIN_FROZEN},
                sorted(set(writers)))
    known = {w for k in SPLITS for w in existing.get(k, [])}
    new = sorted(set(writers) - known)
    out = {k: list(existing.get(k, [])) for k in SPLITS}
    out[new_to] = sorted(out[new_to] + new)
    return {**out, "seed": existing.get("seed", seed), "version": existing.get("version", 1),
            "provisional": False}, new


def writer_split(splits: dict) -> dict[str, str]:
    m: dict[str, str] = {}
    for k in SPLITS:
        for w in splits.get(k, []):
            if w in m:
                raise ValueError(f"writer {w} is in both {m[w]} and {k}")
            m[w] = k
    return m


def manifest_rows(samples: list[tuple[InkSample, str]], splits: dict) -> list[dict]:
    """``samples``: (sample, jsonl path) pairs."""
    ws = writer_split(splits)
    rows = []
    for s, path in samples:
        rows.append({
            "id": s.id, "writer": s.writer, "label": s.label, "source": s.source,
            "mode": s.mode, "n_points": s.n_points, "duration_ms": round(s.duration_ms, 1),
            "split": ws.get(s.writer, ""), "flags": "|".join(s.meta.get("flags", [])),
            "path": rel_path(path),
        })
    return rows


def rel_path(path: str | Path) -> str:
    """Path relative to the project root when inside it (portable manifest)."""
    from airwrite.config import PROJECT_ROOT

    p = Path(path).resolve()
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def write_manifest(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
