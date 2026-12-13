"""Data contracts (README_for_Claude.md section 4.2), version 1.

Changing a contract needs the user's approval and a bump of ``SCHEMA_VERSION``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
N_LANDMARKS = 21

INK_SOURCES = {"own", "iamondb", "synthetic", "wita"}
INK_MODES = {"gesture", "connected"}
INK_UNITS = {"hand", "px", "norm"}

MANIFEST_COLUMNS = [
    "id", "writer", "label", "source", "mode", "n_points", "duration_ms", "split", "flags", "path",
]
RESULTS_COLUMNS = [
    "date", "git_commit", "system", "split", "cer", "wer", "n_samples", "n_writers",
    "config_hash", "notes",
]


class SchemaError(ValueError):
    """Raised when data breaks a contract."""


# --------------------------------------------------------------------------- landmarks


@dataclass
class Landmarks:
    """Per-video hand landmarks: ``data/landmarks/<video_id>.npz``."""

    t_ms: np.ndarray              # int64 [N], strictly increasing
    present: np.ndarray           # bool [N]
    handedness: np.ndarray        # int8 [N]: 0 Left, 1 Right, -1 none
    handedness_score: np.ndarray  # float32 [N]
    lm_img: np.ndarray            # float32 [N, 21, 3], NaN when absent
    lm_world: np.ndarray          # float32 [N, 21, 3], NaN when absent
    frame_size: np.ndarray        # int32 [2]: width, height
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.t_ms.shape[0])

    @classmethod
    def empty(cls, n: int, width: int, height: int, meta: dict | None = None) -> Landmarks:
        """N frames with no hand, timestamps 0..N-1 ms (caller should set t_ms)."""
        return cls(
            t_ms=np.arange(n, dtype=np.int64),
            present=np.zeros(n, dtype=bool),
            handedness=np.full(n, -1, dtype=np.int8),
            handedness_score=np.zeros(n, dtype=np.float32),
            lm_img=np.full((n, N_LANDMARKS, 3), np.nan, dtype=np.float32),
            lm_world=np.full((n, N_LANDMARKS, 3), np.nan, dtype=np.float32),
            frame_size=np.array([width, height], dtype=np.int32),
            meta=dict(meta or {}),
        )


_LM_DTYPES = {
    "t_ms": np.int64,
    "present": np.bool_,
    "handedness": np.int8,
    "handedness_score": np.float32,
    "lm_img": np.float32,
    "lm_world": np.float32,
    "frame_size": np.int32,
}


def validate_landmarks(lm: Landmarks) -> None:
    """Raise ``SchemaError`` if ``lm`` breaks the landmarks contract."""
    n = len(lm)
    for key, dtype in _LM_DTYPES.items():
        arr = getattr(lm, key)
        if not isinstance(arr, np.ndarray):
            raise SchemaError(f"{key}: expected ndarray, got {type(arr).__name__}")
        if arr.dtype != dtype:
            raise SchemaError(f"{key}: expected dtype {np.dtype(dtype)}, got {arr.dtype}")
    for key in ("t_ms", "present", "handedness", "handedness_score"):
        if getattr(lm, key).shape != (n,):
            raise SchemaError(f"{key}: expected shape ({n},), got {getattr(lm, key).shape}")
    for key in ("lm_img", "lm_world"):
        if getattr(lm, key).shape != (n, N_LANDMARKS, 3):
            raise SchemaError(f"{key}: expected shape ({n}, 21, 3), got {getattr(lm, key).shape}")
    if lm.frame_size.shape != (2,) or np.any(lm.frame_size <= 0):
        raise SchemaError(f"frame_size: expected 2 positive ints, got {lm.frame_size}")
    if n > 1 and np.any(np.diff(lm.t_ms) <= 0):
        raise SchemaError("t_ms must be strictly increasing")
    if not np.all(np.isin(lm.handedness, (-1, 0, 1))):
        raise SchemaError("handedness must be -1, 0 or 1")
    if np.any(lm.handedness[~lm.present] != -1):
        raise SchemaError("handedness must be -1 where present is False")
    if np.any(lm.handedness[lm.present] == -1):
        raise SchemaError("handedness must be 0 or 1 where present is True")
    for key in ("lm_img", "lm_world"):
        arr = getattr(lm, key)
        if not np.all(np.isnan(arr[~lm.present])):
            raise SchemaError(f"{key} must be NaN where present is False")
        if np.any(np.isnan(arr[lm.present])):
            raise SchemaError(f"{key} must be finite where present is True")
    if not isinstance(lm.meta, dict):
        raise SchemaError("meta must be a dict")


def save_landmarks(lm: Landmarks, path: str | Path) -> Path:
    """Validate and write an npz. ``meta`` is stored as a JSON string."""
    validate_landmarks(lm)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"schema_version": SCHEMA_VERSION, **lm.meta}
    np.savez_compressed(
        path,
        **{k: getattr(lm, k) for k in _LM_DTYPES},
        meta=np.array(json.dumps(meta)),
    )
    return path


def load_landmarks(path: str | Path, validate: bool = True) -> Landmarks:
    with np.load(path, allow_pickle=False) as z:
        lm = Landmarks(
            **{k: z[k] for k in _LM_DTYPES},
            meta=json.loads(str(z["meta"])),
        )
    if validate:
        validate_landmarks(lm)
    return lm


# --------------------------------------------------------------------------- ink


@dataclass
class InkSample:
    """One ink sample: one JSON object per line in ``data/ink/*.jsonl``.

    ``points`` are ``[x, y, t_ms, pen]`` in writer view (x right, y down),
    ``t_ms`` counted from the first point, ``pen`` 1 = ink, 0 = hover.
    """

    id: str
    writer: str
    label: str
    source: str
    mode: str
    units: str
    points: list[list[float]]
    meta: dict = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def duration_ms(self) -> float:
        return float(self.points[-1][2]) if len(self.points) else 0.0

    def to_array(self) -> np.ndarray:
        """Points as float64 ``[N, 4]``."""
        return np.asarray(self.points, dtype=np.float64).reshape(-1, 4)

    def strokes(self) -> list[np.ndarray]:
        """Maximal runs of pen-down points, each ``[n, 4]``."""
        arr = self.to_array()
        down = arr[:, 3] == 1
        out, start = [], None
        for i, d in enumerate(down):
            if d and start is None:
                start = i
            elif not d and start is not None:
                out.append(arr[start:i])
                start = None
        if start is not None:
            out.append(arr[start:])
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> InkSample:
        keys = {"id", "writer", "label", "source", "mode", "units", "points", "meta"}
        missing = keys - {"meta"} - d.keys()
        if missing:
            raise SchemaError(f"ink sample missing keys: {sorted(missing)}")
        extra = d.keys() - keys
        if extra:
            raise SchemaError(f"ink sample has unknown keys: {sorted(extra)}")
        return cls(**{k: d[k] for k in keys if k in d})


def validate_ink(s: InkSample) -> None:
    """Raise ``SchemaError`` if ``s`` breaks the ink contract."""
    for key in ("id", "writer", "label", "source", "mode", "units"):
        if not isinstance(getattr(s, key), str):
            raise SchemaError(f"{key} must be a string")
    if not s.id or not s.writer:
        raise SchemaError("id and writer must be non-empty")
    if s.source not in INK_SOURCES:
        raise SchemaError(f"source must be one of {sorted(INK_SOURCES)}, got {s.source!r}")
    if s.mode not in INK_MODES:
        raise SchemaError(f"mode must be one of {sorted(INK_MODES)}, got {s.mode!r}")
    if s.units not in INK_UNITS:
        raise SchemaError(f"units must be one of {sorted(INK_UNITS)}, got {s.units!r}")
    if not isinstance(s.meta, dict):
        raise SchemaError("meta must be a dict")
    if not isinstance(s.points, list) or not s.points:
        raise SchemaError("points must be a non-empty list")
    for i, p in enumerate(s.points):
        if not isinstance(p, (list, tuple)) or len(p) != 4:
            raise SchemaError(f"point {i} must be [x, y, t_ms, pen]")
    arr = s.to_array()
    if not np.all(np.isfinite(arr)):
        raise SchemaError("points must be finite")
    if arr[0, 2] != 0:
        raise SchemaError("t_ms must start at 0")
    if np.any(np.diff(arr[:, 2]) < 0):
        raise SchemaError("t_ms must not decrease")
    if not np.all(np.isin(arr[:, 3], (0, 1))):
        raise SchemaError("pen must be 0 or 1")


def save_ink(samples: Iterable[InkSample], path: str | Path, append: bool = False) -> Path:
    """Validate and write samples as JSON lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for s in samples:
            validate_ink(s)
            f.write(json.dumps(s.to_dict(), separators=(",", ":")) + "\n")
    return path


def iter_ink(path: str | Path, validate: bool = True) -> Iterator[InkSample]:
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                s = InkSample.from_dict(json.loads(line))
                if validate:
                    validate_ink(s)
            except (SchemaError, json.JSONDecodeError) as e:
                raise SchemaError(f"{path}:{lineno}: {e}") from e
            yield s


def load_ink(path: str | Path, validate: bool = True) -> list[InkSample]:
    return list(iter_ink(path, validate=validate))
