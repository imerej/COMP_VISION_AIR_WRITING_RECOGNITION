"""Pen gesture from finger bend: WRITE (index extended), HOVER (index curled), PALM, NONE.

Bend of a finger = angle(MCP->PIP, PIP->DIP) + angle(PIP->DIP, DIP->TIP) in degrees from
world landmarks, 0 = straight. Extended below ``theta_ext``, curled above ``theta_curl``,
unchanged in between (hysteresis). A new hand state must hold ``min_hold_ms`` to take effect.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from airwrite.io.schemas import Landmarks

FINGER_MCP = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
FINGERS = list(FINGER_MCP)


class HandState(IntEnum):
    NONE = 0
    WRITE = 1
    HOVER = 2
    PALM = 3


def _angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.sum(u * v, axis=-1) / (nu * nv)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def finger_bends(world: np.ndarray) -> np.ndarray:
    """[N, 4] bend in degrees for index, middle, ring, pinky from [N, 21, 3] landmarks."""
    w = np.asarray(world, dtype=np.float64)
    out = []
    for m in FINGER_MCP.values():
        a, b, c, d = (w[:, m + k] for k in range(4))
        out.append(_angle(b - a, c - b) + _angle(c - b, d - c))
    return np.stack(out, axis=1)


def extended_flags(bends: np.ndarray, theta_ext: float, theta_curl: float) -> np.ndarray:
    """[N, 4] bool 'extended' with hysteresis; NaN frames keep the previous value.

    The first defined value is decided by the midpoint of the two thresholds.
    """
    n, f = bends.shape
    out = np.zeros((n, f), bool)
    mid = 0.5 * (theta_ext + theta_curl)
    for j in range(f):
        cur = None
        for i in range(n):
            b = bends[i, j]
            if np.isfinite(b):
                if cur is None:
                    cur = bool(b < mid)
                elif b < theta_ext:
                    cur = True
                elif b > theta_curl:
                    cur = False
            out[i, j] = bool(cur) if cur is not None else False
    return out


def raw_states(present: np.ndarray, ext: np.ndarray) -> np.ndarray:
    """Per-frame state before the hold time; -1 means 'ambiguous, keep the previous'."""
    idx, mid = ext[:, 0], ext[:, 1]
    s = np.full(len(present), -1, np.int8)
    s[~idx] = HandState.HOVER
    s[idx & ~mid] = HandState.WRITE
    s[ext.all(axis=1)] = HandState.PALM
    s[~np.asarray(present, bool)] = HandState.NONE
    return s


def debounce(raw: np.ndarray, t_ms: np.ndarray, min_hold_ms: float) -> np.ndarray:
    """A new state takes effect once it has held ``min_hold_ms``, from its first frame
    (so the switch is placed where it really started). NONE takes effect at once."""
    n = len(raw)
    out = np.zeros(n, np.int8)
    cur = HandState.NONE
    cand, cand_start = None, 0
    i = 0
    while i < n:
        r = raw[i]
        if r == HandState.NONE:
            cur, cand = HandState.NONE, None
            out[i] = cur
            i += 1
            continue
        if r < 0 or r == cur:
            cand = None
            out[i] = cur
            i += 1
            continue
        if cand != r:
            cand, cand_start = int(r), i
        if t_ms[i] - t_ms[cand_start] >= min_hold_ms or cur == HandState.NONE:
            cur = HandState(cand)
            out[cand_start:i + 1] = cur  # back-date the switch to where it began
            cand = None
        else:
            out[i] = cur
        i += 1
    return out


def hand_states(lm: Landmarks, gesture_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Debounced per-frame HandState and the [N, 4] bends."""
    bends = finger_bends(lm.lm_world)
    ext = extended_flags(bends, float(gesture_cfg["theta_ext"]), float(gesture_cfg["theta_curl"]))
    raw = raw_states(lm.present, ext)
    states = debounce(raw, lm.t_ms, float(gesture_cfg["min_hold_ms"]))
    return states, bends
