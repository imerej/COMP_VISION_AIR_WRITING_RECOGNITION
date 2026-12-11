"""MediaPipe Hand Landmarker wrapper (Tasks API, VIDEO mode).

Pass 1 runs the detector and keeps every hand per frame. Pass 2 links hands
across frames into tracks (nearest wrist), picks the writing hand per frame
(furthest index-tip travel over the last ``writing_hand_window_s``, with the
configured hand as fallback) and decides mirroring.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from airwrite.io.schemas import N_LANDMARKS, Landmarks

WRIST, INDEX_TIP, MIDDLE_MCP = 0, 8, 9
LABEL_TO_INT = {"Left": 0, "Right": 1}
INT_TO_LABEL = {0: "Left", 1: "Right"}


@dataclass
class HandObs:
    """One detected hand in one frame."""

    lm_img: np.ndarray    # [21, 3] normalized
    lm_world: np.ndarray  # [21, 3] metres
    label: int            # 0 Left, 1 Right (MediaPipe, unmirrored convention)
    score: float
    track: int = -1


@dataclass
class Detections:
    t_ms: np.ndarray
    hands: list[list[HandObs]]
    width: int
    height: int
    meta: dict = field(default_factory=dict)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_landmarker(model_path: str | Path, tracker_cfg: dict):
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=int(tracker_cfg["num_hands"]),
        min_hand_detection_confidence=float(tracker_cfg["min_hand_detection_confidence"]),
        min_hand_presence_confidence=float(tracker_cfg["min_hand_presence_confidence"]),
        min_tracking_confidence=float(tracker_cfg["min_tracking_confidence"]),
    )
    return vision.HandLandmarker.create_from_options(options)


def detect(frames: Iterable[tuple[np.ndarray, int]], landmarker) -> Detections:
    """Pass 1: run the landmarker on ``(rgb, t_ms)`` frames, keep all hands."""
    import mediapipe as mp

    ts, hands = [], []
    width = height = 0
    for rgb, t_ms in frames:
        height, width = rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = landmarker.detect_for_video(image, int(t_ms))
        obs = []
        for img, world, hd in zip(
            res.hand_landmarks, res.hand_world_landmarks, res.handedness, strict=True
        ):
            obs.append(HandObs(
                lm_img=np.array([[p.x, p.y, p.z] for p in img], dtype=np.float32),
                lm_world=np.array([[p.x, p.y, p.z] for p in world], dtype=np.float32),
                label=LABEL_TO_INT.get(hd[0].category_name, -1),
                score=float(hd[0].score),
            ))
        ts.append(int(t_ms))
        hands.append(obs)
    return Detections(np.asarray(ts, dtype=np.int64), hands, width, height)


# --------------------------------------------------------------------------- pass 2


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of the 2D bounding boxes of two [21, 3] landmark sets."""
    a0, a1 = a[:, :2].min(0), a[:, :2].max(0)
    b0, b1 = b[:, :2].min(0), b[:, :2].max(0)
    inter = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None).prod()
    union = (a1 - a0).prod() + (b1 - b0).prod() - inter
    return float(inter / union) if union > 0 else 0.0


def _continuity_cost(o: HandObs, prev: list[HandObs]) -> float:
    if not prev:
        return -o.score
    return min(float(np.abs(o.lm_img[:, :2] - p.lm_img[:, :2]).mean()) for p in prev)


def is_duplicate(a: HandObs, b: HandObs, size: np.ndarray, iou_threshold: float,
                 wrist_threshold: float) -> bool:
    """Same hand seen twice: boxes overlap, or wrists closer than ``wrist_threshold`` hand sizes.

    ``size`` is (width, height) in pixels; hand size is the wrist -> middle MCP distance.
    """
    if bbox_iou(a.lm_img, b.lm_img) > iou_threshold:
        return True
    hand = max(np.linalg.norm((h.lm_img[WRIST, :2] - h.lm_img[MIDDLE_MCP, :2]) * size)
               for h in (a, b))
    wrist = np.linalg.norm((a.lm_img[WRIST, :2] - b.lm_img[WRIST, :2]) * size)
    return bool(hand > 0 and wrist / hand < wrist_threshold)


def dedupe_hands(det: Detections, iou_threshold: float, wrist_threshold: float = 0.5) -> int:
    """Drop duplicate detections of one hand (see ``is_duplicate``). Returns the count dropped.

    Of a duplicate pair, keep the hand whose landmarks are closest to a hand kept
    in the previous frame; with no previous hand, keep the higher handedness score.
    """
    dropped = 0
    size = np.array([det.width, det.height], dtype=np.float64)
    prev: list[HandObs] = []
    for f, obs in enumerate(det.hands):
        if len(obs) > 1:
            keep: list[HandObs] = []
            for o in sorted(obs, key=lambda o, prev=prev: _continuity_cost(o, prev)):
                if not any(is_duplicate(o, k, size, iou_threshold, wrist_threshold)
                           for k in keep):
                    keep.append(o)
                else:
                    dropped += 1
            det.hands[f] = keep
            obs = keep
        if obs:
            prev = obs
    return dropped


def link_tracks(
    det: Detections, max_jump: float = 0.25, max_gap_ms: int = 500
) -> int:
    """Give each hand a track id by nearest wrist to the tracks' last positions.

    ``max_jump`` is in normalized image units (fraction of the frame width).
    Returns the number of tracks.
    """
    aspect = det.height / det.width if det.width else 1.0
    last: dict[int, tuple[np.ndarray, int]] = {}  # track -> (wrist xy, t_ms)
    next_id = 0
    for t, obs in zip(det.t_ms, det.hands, strict=True):
        alive = {k: v for k, v in last.items() if t - v[1] <= max_gap_ms}
        pairs = []
        for i, o in enumerate(obs):
            w = o.lm_img[WRIST, :2] * (1.0, aspect)
            for k, (p, _) in alive.items():
                pairs.append((float(np.linalg.norm(w - p)), i, k))
        pairs.sort()
        used_o, used_k = set(), set()
        for d, i, k in pairs:
            if d > max_jump or i in used_o or k in used_k:
                continue
            obs[i].track = k
            used_o.add(i)
            used_k.add(k)
        for o in obs:
            if o.track < 0:
                o.track = next_id
                next_id += 1
            last[o.track] = (o.lm_img[WRIST, :2] * (1.0, aspect), int(t))
    return next_id


def tip_travel(det: Detections, window_ms: float) -> list[dict[int, float]]:
    """Per frame: track -> index-tip path length (pixels) over the last ``window_ms``."""
    scale = np.array([det.width, det.height], dtype=np.float64)
    hist: dict[int, list[tuple[int, np.ndarray]]] = {}
    out = []
    for t, obs in zip(det.t_ms, det.hands, strict=True):
        cur = {}
        for o in obs:
            h = hist.setdefault(o.track, [])
            h.append((int(t), o.lm_img[INDEX_TIP, :2].astype(np.float64) * scale))
            while h and t - h[0][0] > window_ms:
                h.pop(0)
            pts = np.array([p for _, p in h])
            cur[o.track] = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(
                pts) > 1 else 0.0
        out.append(cur)
    return out


def choose_writing_hand(
    det: Detections,
    window_ms: float,
    fallback_label: int,
    min_travel_px: float = 5.0,
    switch_ratio: float = 1.5,
) -> list[int]:
    """Index into ``det.hands[i]`` of the writing hand per frame, or -1.

    One hand: that hand. Several: the one whose tip travelled furthest in the
    window. A switch away from the current writing track needs ``switch_ratio``
    times its travel. When no hand moved more than ``min_travel_px``, keep the
    current track if visible, else take the hand labelled ``fallback_label``.
    """
    travel = tip_travel(det, window_ms)
    chosen, current = [], None
    for obs, trav in zip(det.hands, travel, strict=True):
        if not obs:
            chosen.append(-1)
            continue
        if len(obs) == 1:
            idx = 0
        else:
            by_track = {o.track: i for i, o in enumerate(obs)}
            best = max(obs, key=lambda o: trav[o.track])
            if trav[best.track] < min_travel_px:
                if current in by_track:
                    idx = by_track[current]
                else:
                    labelled = [i for i, o in enumerate(obs) if o.label == fallback_label]
                    idx = labelled[0] if labelled else int(np.argmax([o.score for o in obs]))
            elif current in by_track and best.track != current and (
                trav[best.track] < switch_ratio * trav[current]
            ):
                idx = by_track[current]
            else:
                idx = by_track[best.track]
        current = obs[idx].track
        chosen.append(idx)
    return chosen


def decide_mirroring(
    labels: np.ndarray, dominant_hand: str, setting, threshold: float
) -> tuple[bool, dict]:
    """``setting`` is 'auto', True or False. ``labels`` are the writing-hand labels."""
    labels = np.asarray(labels)
    valid = labels[labels >= 0]
    dom = LABEL_TO_INT[dominant_hand]
    other_frac = float(np.mean(valid != dom)) if valid.size else float("nan")
    info = {"setting": setting, "dominant_hand": dominant_hand,
            "frac_labelled_other_side": other_frac, "threshold": threshold}
    if isinstance(setting, bool):
        info["reason"] = "forced by config"
        return setting, info
    if str(setting).lower() in ("true", "false"):
        info["reason"] = "forced by config"
        return str(setting).lower() == "true", info
    if not valid.size:
        info["reason"] = "auto: no hand found, assumed not mirrored"
        return False, info
    mirrored = other_frac > threshold
    info["reason"] = "auto"
    return mirrored, info


def build_landmarks(
    det: Detections, chosen: list[int], meta: dict
) -> Landmarks:
    n = len(det.t_ms)
    lm = Landmarks.empty(n, det.width, det.height, meta=meta)
    lm.t_ms = det.t_ms.astype(np.int64)
    for i, (obs, idx) in enumerate(zip(det.hands, chosen, strict=True)):
        if idx < 0:
            continue
        o = obs[idx]
        if o.label < 0 or not (np.all(np.isfinite(o.lm_img)) and np.all(np.isfinite(o.lm_world))):
            continue
        lm.present[i] = True
        lm.handedness[i] = o.label
        lm.handedness_score[i] = o.score
        lm.lm_img[i] = o.lm_img.reshape(N_LANDMARKS, 3)
        lm.lm_world[i] = o.lm_world.reshape(N_LANDMARKS, 3)
    return lm


def select_and_build(det: Detections, cfg: dict, meta: dict) -> tuple[Landmarks, dict]:
    """Pass 2: tracks, writing hand, mirroring. Returns landmarks and a summary."""
    t, v = cfg["tracker"], cfg["video"]
    n_dupes = dedupe_hands(det, float(t["dedupe_iou"]), float(t["dedupe_wrist"]))
    n_tracks = link_tracks(det)
    window = float(t["writing_hand_window_s"]) * 1000.0
    dom = LABEL_TO_INT[t["dominant_hand"]]
    setting = v["mirrored"]

    # Fallback label depends on mirroring; when 'auto', decide from a first choice, then redo.
    forced = setting if isinstance(setting, bool) else (
        str(setting).lower() == "true" if str(setting).lower() in ("true", "false") else None
    )
    fb = (1 - dom) if forced else dom
    chosen = choose_writing_hand(det, window, fb)
    labels = np.array([obs[i].label if i >= 0 else -1 for obs, i in zip(det.hands, chosen,
                                                                       strict=True)])
    mirrored, minfo = decide_mirroring(labels, t["dominant_hand"], setting,
                                       float(v["mirror_auto_threshold"]))
    if forced is None and mirrored:
        chosen = choose_writing_hand(det, window, 1 - dom)
        labels = np.array([obs[i].label if i >= 0 else -1 for obs, i in zip(det.hands, chosen,
                                                                           strict=True)])
        minfo["frac_labelled_other_side"] = float(np.mean(labels[labels >= 0] != dom))

    n = len(det.t_ms)
    multi = sum(len(o) > 1 for o in det.hands)
    chosen_tracks = [obs[i].track for obs, i in zip(det.hands, chosen, strict=True) if i >= 0]
    valid = labels[labels >= 0]
    summary = {
        "frames": n,
        "frames_with_hand": int((labels >= 0).sum()),
        "hand_ratio": float((labels >= 0).mean()) if n else 0.0,
        "frames_with_2plus_hands": int(multi),
        "duplicates_dropped": int(n_dupes),
        "n_tracks": int(n_tracks),
        "n_writing_track_switches": int(np.sum(np.diff(chosen_tracks) != 0)) if chosen_tracks
        else 0,
        "writing_hand_label_counts": {INT_TO_LABEL[k]: int((valid == k).sum()) for k in (0, 1)},
        "writing_hand_real": (
            None if not valid.size else
            INT_TO_LABEL[int(np.bincount(valid, minlength=2).argmax()) ^ int(mirrored)]
        ),
        "mirrored": bool(mirrored),
        "mirroring": minfo,
    }
    meta = {**meta, "mirrored": bool(mirrored), "mirroring": minfo, "selection": {
        k: summary[k] for k in ("n_tracks", "n_writing_track_switches", "frames_with_2plus_hands",
                                "duplicates_dropped", "writing_hand_real")
    }}
    return build_landmarks(det, chosen, meta), summary
