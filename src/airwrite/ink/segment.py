"""Pen state, hover tracking and word / line segmentation (Prompt 4).

gesture mode: pen = 1 in WRITE. Points within ``switch_drop_ms`` of a WRITE/HOVER switch
are dropped (the curl moves the tip toward the palm). During HOVER the index knuckle
(landmark 5) is tracked, shifted by the tip-minus-knuckle offset at the last pen-down frame.

A word ends on:
  * a pause: pen not in WRITE and speed below ``v_pause`` for ``word_pause_s``;
  * a hover held for ``word_hover_s`` (the hand stays closed while it moves to the next word);
  * PALM, or the hand absent for ``word_pause_s``.
A line ends on PALM held ``line_palm_s`` or the hand absent ``line_absent_s``.
connected mode: pen = 1 whenever the hand is present; only pauses and absence segment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from airwrite.ink import clean
from airwrite.ink.gesture import HandState, hand_states
from airwrite.ink.normalize import resample
from airwrite.ink.one_euro import smooth
from airwrite.io.schemas import InkSample, Landmarks

KNUCKLE = 5


@dataclass
class PenTrack:
    t_ms: np.ndarray
    xy: np.ndarray        # [N, 2] tracked point (tip in WRITE, shifted knuckle otherwise)
    pen: np.ndarray       # [N] 1 = ink
    keep: np.ndarray      # [N] False for dropped frames (switch windows, no data)
    state: np.ndarray     # [N] HandState
    speed: np.ndarray     # [N] hand units / s of the tracked point
    info: dict = field(default_factory=dict)


def _cleaned(lm: Landmarks, cfg: dict, landmark: int, ref: dict | None) -> clean.Trajectory:
    """Gap-filled, jump-rejected landmark track (not smoothed)."""
    ink = cfg["ink"]
    tr = clean.tip_trajectory(lm, float(ink["scale_median_s"]), landmark=landmark, ref=ref)
    gap = float(ink["gap_fill_ms"])
    clean.fill_gaps(tr, gap)
    tr.events = []
    clean.reject_jumps(tr, float(ink["v_max"]), max_hold_ms=gap)
    clean.fill_gaps(tr, gap)
    return tr


def _smooth_runs(xy: np.ndarray, t_ms: np.ndarray, keep: np.ndarray, pen: np.ndarray,
                 ink_cfg: dict) -> np.ndarray:
    """Smooth each run of kept frames with one pen state on its own (filter reset at every
    pen change and drop), so the curl never leaks into the ink."""
    out = np.full_like(xy, np.nan)
    cut = np.r_[False, np.diff(pen.astype(np.int8)) != 0]
    k = keep & np.all(np.isfinite(xy), axis=1)
    run_id = np.cumsum(cut | np.r_[True, ~k[:-1]])
    for s, e in clean.runs(k):
        for r in np.unique(run_id[s:e]):
            idx = np.arange(s, e)[run_id[s:e] == r]
            out[idx] = smooth(xy[idx], t_ms[idx], ink_cfg)
    return out


def _speed(xy: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    t = t_ms.astype(np.float64) / 1000.0
    v = np.full(len(xy), np.nan)
    if len(xy) >= 3:
        v[1:-1] = np.linalg.norm(xy[2:] - xy[:-2], axis=1) / (t[2:] - t[:-2])
        v[0], v[-1] = v[1], v[-2]
    return v


def pen_track(lm: Landmarks, cfg: dict) -> PenTrack:
    mode = cfg["ink"]["mode"]
    g = cfg["gesture"]
    tip = _cleaned(lm, cfg, clean.INDEX_TIP, None)
    t = lm.t_ms.astype(np.int64)
    n = len(t)
    valid_tip = tip.valid

    if mode == "connected":
        state = np.where(lm.present, HandState.WRITE, HandState.NONE).astype(np.int8)
        pen = ((state == HandState.WRITE) & valid_tip).astype(np.int8)
        xy = _smooth_runs(tip.xy, t, valid_tip, pen, cfg["ink"])
        return PenTrack(t, xy, pen, valid_tip.copy(), state, _speed(xy, t),
                        {"mode": mode, **tip.info})

    state, bends = hand_states(lm, g)
    knuckle = _cleaned(lm, cfg, int(g.get("hover_landmark", KNUCKLE)), tip.info)

    writing = state == HandState.WRITE
    # offset tip - knuckle at the last pen-down frame before each non-WRITE run
    xy = np.full((n, 2), np.nan)
    xy[writing] = tip.xy[writing]
    both = valid_tip & knuckle.valid & writing
    default_off = (np.nanmedian(tip.xy[both] - knuckle.xy[both], axis=0) if both.any()
                   else np.zeros(2))
    drop_ms = float(g["switch_drop_ms"])
    last_off = default_off
    for s, e in clean.runs(~writing):
        before = np.flatnonzero(both[:s] & (t[:s] <= t[s] - drop_ms))
        off = (tip.xy[before[-1]] - knuckle.xy[before[-1]]) if before.size else last_off
        last_off = off
        xy[s:e] = knuckle.xy[s:e] + off

    # drop frames around WRITE <-> HOVER switches
    keep = np.all(np.isfinite(xy), axis=1) & (state != HandState.NONE)
    switches = np.flatnonzero(np.diff(writing.astype(np.int8)) != 0) + 1
    for k in switches:
        if {int(state[k - 1]), int(state[k])} <= {HandState.WRITE, HandState.HOVER}:
            keep &= np.abs(t - t[k]) > drop_ms
    pen = (writing & keep).astype(np.int8)
    xy = _smooth_runs(xy, t, keep, pen, cfg["ink"])
    return PenTrack(t, xy, pen, keep, state, _speed(xy, t),
                    {"mode": mode, "n_switches": int(len(switches)), **tip.info,
                     "bend_median_write": np.nanmedian(bends[writing], axis=0).tolist()
                     if writing.any() else None,
                     "bend_median_hover": np.nanmedian(bends[state == HandState.HOVER],
                                                       axis=0).tolist()
                     if (state == HandState.HOVER).any() else None})


def _long_runs(mask: np.ndarray, t: np.ndarray, min_ms: float) -> list[tuple[int, int]]:
    """Runs of ``mask`` lasting at least ``min_ms`` (first to last frame plus one step)."""
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    return [(s, e) for s, e in clean.runs(mask) if t[e - 1] - t[s] + step >= min_ms]


def boundaries(pt: PenTrack, cfg: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-frame masks: word boundary, line boundary; and counts per cause."""
    sg = cfg["segment"]
    t = pt.t_ms.astype(np.float64)
    st = pt.state
    word = np.zeros(len(t), bool)
    line = np.zeros(len(t), bool)
    causes = {"pause": 0, "hover": 0, "palm": 0, "absent": 0}
    connected = pt.info.get("mode") == "connected"
    # gesture mode: a pause counts only with the pen up; connected mode has no pen up
    lifted = (st != HandState.NONE) if connected else (st != HandState.WRITE)
    slow = np.nan_to_num(pt.speed, nan=0.0) < float(sg["v_pause"])
    for s, e in _long_runs(lifted & slow, t, float(sg["word_pause_s"]) * 1000):
        word[s:e] = True
        causes["pause"] += 1
    if not connected:
        for s, e in _long_runs(st == HandState.HOVER, t, float(sg["word_hover_s"]) * 1000):
            word[s:e] = True
            causes["hover"] += 1
        for s, e in clean.runs(st == HandState.PALM):
            word[s:e] = True
            causes["palm"] += 1
        for s, e in _long_runs(st == HandState.PALM, t, float(sg["line_palm_s"]) * 1000):
            line[s:e] = True
    for s, e in _long_runs(st == HandState.NONE, t, float(sg["word_pause_s"]) * 1000):
        word[s:e] = True
        causes["absent"] += 1
    for s, e in _long_runs(st == HandState.NONE, t, float(sg["line_absent_s"]) * 1000):
        line[s:e] = True
    return word | line, line, causes


def segment_words(lm: Landmarks, cfg: dict, writer: str = "unknown",
                  label: str = "") -> tuple[list[InkSample], dict]:
    """One ink sample per word, trimmed from its first to its last pen-down point."""
    pt = pen_track(lm, cfg)
    word_b, line_b, causes = boundaries(pt, cfg)
    sg = cfg["segment"]
    vid = lm.meta.get("video_id", "video")
    step = float(cfg["ink"]["resample_step"])
    min_pen = int(sg.get("min_word_pen_points", 5))
    words, dropped = [], 0
    line_no = 0
    prev_end = 0
    for s, e in clean.runs(~word_b):
        line_no += int(bool(words) and line_b[prev_end:s].any())
        prev_end = e
        idx = np.arange(s, e)
        idx = idx[pt.keep[idx]]
        down = idx[pt.pen[idx] == 1]
        if len(down) < min_pen:
            dropped += int(len(down) > 0)
            continue
        idx = idx[(idx >= down[0]) & (idx <= down[-1])]
        t0 = float(pt.t_ms[idx[0]])
        pts = np.column_stack([pt.xy[idx], pt.t_ms[idx] - t0, pt.pen[idx]]).astype(np.float64)
        pts = resample(pts, step)
        words.append((idx, line_no, pts))

    label_words = label.split()
    match = len(label_words) == len(words)
    samples = []
    for k, (idx, line_no, pts) in enumerate(words):
        flags = [] if match or not label else ["label_count_mismatch"]
        samples.append(InkSample(
            id=f"{vid}_w{k:02d}", writer=writer, label=label_words[k] if match else "",
            source="own", mode=cfg["ink"]["mode"], units="hand",
            points=[[round(float(x), 5), round(float(y), 5), round(float(tt), 2), int(p)]
                    for x, y, tt, p in pts],
            meta={"video_id": vid, "t0_ms": int(pt.t_ms[idx[0]]), "t1_ms": int(pt.t_ms[idx[-1]]),
                  "line": line_no, "word": k, "session_label": label, "flags": flags},
        ))
    stats = {
        "video_id": vid, "mode": cfg["ink"]["mode"], "n_words": len(samples),
        "n_expected": len(label_words) if label else None, "label_match": match if label
        else None, "n_lines": (line_no + 1) if samples else 0,
        "boundary_causes": causes, "dropped_fragments": dropped,
        "state_share": {s.name: float(np.mean(pt.state == s)) for s in HandState},
        "words": [{"id": x.id, "label": x.label, "t0_s": (x.meta["t0_ms"] - pt.t_ms[0]) / 1000,
                   "t1_s": (x.meta["t1_ms"] - pt.t_ms[0]) / 1000, "points": x.n_points,
                   "strokes": len(x.strokes())} for x in samples],
        "track": pt.info,
    }
    return samples, stats


def edge_pen_down(pen: np.ndarray, min_run: int) -> tuple[int, int]:
    """First and last pen-down frame, ignoring pen-down runs shorter than ``min_run`` points
    at either end (a one-frame WRITE blip as the hand drops after the word would otherwise
    stretch the sample to it)."""
    runs = clean.runs(pen == 1)
    while min_run > 0 and len(runs) > 1 and runs[0][1] - runs[0][0] < min_run:
        runs = runs[1:]
    while min_run > 0 and len(runs) > 1 and runs[-1][1] - runs[-1][0] < min_run:
        runs = runs[:-1]
    return runs[0][0], runs[-1][1] - 1


def trim_sample(lm: Landmarks, cfg: dict, sample_id: str, writer: str, label: str,
                source: str = "own", meta: dict | None = None) -> InkSample | None:
    """A recorded sample is one ink sample labelled with its prompt: segmentation only trims
    it to its first and last pen-down point (word breaks inside are kept as hover)."""
    pt = pen_track(lm, cfg)
    idx = np.flatnonzero(pt.keep)
    down = idx[pt.pen[idx] == 1]
    if len(down) < int(cfg["segment"].get("min_word_pen_points", 5)):
        return None
    first, last = edge_pen_down(pt.pen, int(cfg["segment"].get("min_edge_run_points", 0)))
    idx = idx[(idx >= first) & (idx <= last)]
    t0 = float(pt.t_ms[idx[0]])
    pts = np.column_stack([pt.xy[idx], pt.t_ms[idx] - t0, pt.pen[idx]]).astype(np.float64)
    pts = resample(pts, float(cfg["ink"]["resample_step"]))
    return InkSample(
        id=sample_id, writer=writer, label=label, source=source, mode=cfg["ink"]["mode"],
        units="hand",
        points=[[round(float(x), 5), round(float(y), 5), round(float(tt), 2), int(p)]
                for x, y, tt, p in pts],
        meta={"video_id": lm.meta.get("video_id"), "t0_ms": int(pt.t_ms[idx[0]]),
              "t1_ms": int(pt.t_ms[idx[-1]]), "flags": [], **(meta or {})},
    )
