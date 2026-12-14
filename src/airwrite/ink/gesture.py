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


def closing_onset(index_bend: np.ndarray, t_ms: np.ndarray, k: int, max_ms: float,
                  tol_deg: float = 2.0) -> int:
    """First frame of the index-finger closing that ends at frame ``k`` (the first non-WRITE
    frame): the frame after the last one, within ``max_ms`` before ``k``, where the bend was
    still within ``tol_deg`` of its smallest value in that window (finger most extended)."""
    win = np.flatnonzero((t_ms < t_ms[k]) & (t_ms >= t_ms[k] - max_ms))
    win = win[np.isfinite(index_bend[win])]
    if not win.size:
        return k
    low = index_bend[win].min() + tol_deg
    return int(win[index_bend[win] <= low][-1]) + 1


def backdate_pen_up(states: np.ndarray, bends: np.ndarray, t_ms: np.ndarray, max_ms: float,
                    tol_deg: float = 2.0) -> np.ndarray:
    """Move each WRITE -> HOVER switch back to where the index finger started to close.

    Closing the hand takes ~200 ms before the bend crosses ``theta_curl``; meanwhile the tip
    moves (median 0.37 hand units in the w01 recordings) and would be drawn as ink."""
    out = states.copy()
    if max_ms <= 0:
        return out
    for k in np.flatnonzero((states[:-1] == HandState.WRITE) & (states[1:] == HandState.HOVER)) + 1:
        on = closing_onset(bends[:, 0], t_ms, k, max_ms, tol_deg)
        out[on:k] = HandState.HOVER
    return out


def hand_states(lm: Landmarks, gesture_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Debounced per-frame HandState and the [N, 4] bends."""
    bends = finger_bends(lm.lm_world)
    ext = extended_flags(bends, float(gesture_cfg["theta_ext"]), float(gesture_cfg["theta_curl"]))
    raw = raw_states(lm.present, ext)
    states = debounce(raw, lm.t_ms, float(gesture_cfg["min_hold_ms"]))
    states = backdate_pen_up(states, bends, lm.t_ms,
                             float(gesture_cfg.get("backdate_close_ms", 0.0)),
                             float(gesture_cfg.get("backdate_tol_deg", 2.0)))
    return states, bends


class GestureTracker:
    """Frame-by-frame version of ``hand_states`` for live use (recorder preview, live demo).

    Same hysteresis and hold time, but a switch can only be reported once the new state has
    held ``min_hold_ms``: it cannot be back-dated, so live output lags the offline result by
    up to ``min_hold_ms`` around each switch. NONE still takes effect at once.
    """

    def __init__(self, gesture_cfg: dict):
        self.theta_ext = float(gesture_cfg["theta_ext"])
        self.theta_curl = float(gesture_cfg["theta_curl"])
        self.min_hold = float(gesture_cfg["min_hold_ms"])
        self.ext: list[bool | None] = [None] * 4
        self.state = HandState.NONE
        self.cand: int | None = None
        self.cand_t = 0.0
        self.bends = np.full(4, np.nan)

    def update(self, world: np.ndarray | None, t_ms: float) -> HandState:
        """``world``: [21, 3] world landmarks, or None when no hand is detected."""
        if world is None:
            self.state, self.cand = HandState.NONE, None
            return self.state
        self.bends = finger_bends(np.asarray(world, float)[None])[0]
        mid = 0.5 * (self.theta_ext + self.theta_curl)
        for j, b in enumerate(self.bends):
            if not np.isfinite(b):
                continue
            if self.ext[j] is None:
                self.ext[j] = bool(b < mid)
            elif b < self.theta_ext:
                self.ext[j] = True
            elif b > self.theta_curl:
                self.ext[j] = False
        ext = np.array([[bool(e) for e in self.ext]])
        r = int(raw_states(np.array([True]), ext)[0])
        if r < 0 or r == self.state:
            self.cand = None
            return self.state
        if self.cand != r:
            self.cand, self.cand_t = r, t_ms
        if t_ms - self.cand_t >= self.min_hold or self.state == HandState.NONE:
            self.state, self.cand = HandState(r), None
        return self.state
