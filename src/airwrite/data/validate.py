"""Check recorded samples: files complete, metadata valid, video decodable, dropped frames."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from airwrite.data.recorder import META_KEYS


def video_timestamps(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        ts = [float(p.pts * p.time_base) * 1000.0 for p in c.demux(s) if p.pts is not None]
    return np.sort(np.asarray(ts))


def dropped_frames(t_ms: np.ndarray, factor: float = 1.5) -> tuple[int, float]:
    """Estimated dropped frames from steps longer than ``factor`` x the median step,
    and the longest step in ms."""
    if len(t_ms) < 3:
        return 0, 0.0
    d = np.diff(t_ms)
    med = float(np.median(d))
    long = d[d > factor * med]
    return int(np.sum(np.round(long / med) - 1)), float(d.max())


def check_sample(meta_path: Path) -> dict:
    r = {"id": meta_path.stem, "problems": []}
    try:
        m = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        r["problems"].append(f"bad metadata: {e}")
        return r
    r["writer"], r["label"], r["flags"] = m.get("writer"), m.get("label"), m.get("flags", [])
    missing = [k for k in META_KEYS if k not in m]
    if missing:
        r["problems"].append(f"metadata missing {missing}")
    vid = meta_path.with_name(m.get("video", meta_path.stem + ".mkv"))
    if not vid.exists():
        r["problems"].append(f"video missing: {vid.name}")
        return r
    try:
        t = video_timestamps(vid)
    except Exception as e:  # noqa: BLE001 - any decode error is a problem to report
        r["problems"].append(f"video unreadable: {type(e).__name__}: {e}")
        return r
    r["n_frames"] = len(t)
    if not len(t):
        r["problems"].append("video has no frames")
        return r
    if m.get("n_frames") is not None and abs(len(t) - int(m["n_frames"])) > 1:
        r["problems"].append(f"frame count {len(t)} != metadata {m['n_frames']}")
    r["dropped"], r["max_step_ms"] = dropped_frames(t)
    r["duration_ms"] = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    r["fps"] = (len(t) - 1) * 1000.0 / r["duration_ms"] if r["duration_ms"] > 0 else float("nan")
    if not m.get("label"):
        r["problems"].append("empty label")
    return r


def check_dataset(root: str | Path) -> dict:
    root = Path(root)
    rows = [check_sample(p) for p in sorted(root.glob("*/*.json"))
            if not p.name.endswith(".config.json")]
    # videos without metadata
    orphans = [str(v) for v in sorted(root.glob("*/*.mkv")) if not v.with_suffix(".json").exists()]
    writers: dict[str, dict] = {}
    for r in rows:
        w = writers.setdefault(r.get("writer") or "?", {"samples": 0, "problems": 0, "bad": 0,
                                                       "dropped": 0, "frames": 0})
        w["samples"] += 1
        w["problems"] += bool(r["problems"])
        w["bad"] += "bad" in (r.get("flags") or [])
        w["dropped"] += r.get("dropped", 0)
        w["frames"] += r.get("n_frames", 0)
    return {"root": str(root), "n_samples": len(rows), "orphan_videos": orphans,
            "n_with_problems": sum(bool(r["problems"]) for r in rows), "writers": writers,
            "samples": rows}
