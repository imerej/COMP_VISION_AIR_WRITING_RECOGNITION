"""Video reading: RGB frames with container timestamps in ms.

PyAV is the main backend (``frame.pts * stream.time_base``); OpenCV
(``CAP_PROP_POS_MSEC``) is the fallback. Timestamps are forced to increase
strictly, and frames are rotated upright from container metadata or a flag.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

VALID_ROTATIONS = (0, 90, 180, 270)
RETIME_MODES = ("none", "nominal", "auto")
# Recorders known to write synthetic, evenly spaced timestamps at the wrong rate.
# guvcview: 29.7 ms steps (33.67 fps) on a 30 fps camera, checked 2026-12-11.
BAD_CLOCK_ENCODERS = ("guvcview",)


def resolve_retime(mode: str, encoder: str) -> str:
    """'auto' becomes 'nominal' for known bad-clock recorders, else 'none'."""
    if mode not in RETIME_MODES:
        raise ValueError(f"retime must be one of {RETIME_MODES}, got {mode!r}")
    if mode == "auto":
        return "nominal" if any(b in encoder.lower() for b in BAD_CLOCK_ENCODERS) else "none"
    return mode


@dataclass
class VideoInfo:
    path: str
    backend: str = ""
    width: int = 0              # after rotation
    height: int = 0
    nominal_fps: float = 0.0
    duration_s: float = 0.0
    est_frames: int = 0
    rotation: int = 0           # clockwise degrees applied to make frames upright
    rotation_source: str = "none"
    n_decoded: int = 0
    n_yielded: int = 0
    n_ts_bumped: int = 0
    first_t_ms: int | None = None
    last_t_ms: int | None = None
    retime: str = "none"        # what was applied: none | nominal
    encoder: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def measured_fps(self) -> float:
        """Rate of decoded frames, from container timestamps (not the nominal rate)."""
        if self.n_decoded < 2 or self.first_t_ms is None or self.last_t_ms is None:
            return float("nan")
        span = self.last_t_ms - self.first_t_ms
        return (self.n_decoded - 1) * 1000.0 / span if span > 0 else float("nan")


class MonotonicClock:
    """Forces timestamps to increase strictly by bumping repeats by 1 ms."""

    def __init__(self) -> None:
        self.last: int | None = None
        self.n_bumped = 0

    def __call__(self, t_ms: int) -> int:
        t_ms = int(t_ms)
        if self.last is not None and t_ms <= self.last:
            t_ms = self.last + 1
            self.n_bumped += 1
        self.last = t_ms
        return t_ms


def rotate_frame(rgb: np.ndarray, rotation: int) -> np.ndarray:
    """Rotate an HxWx3 image clockwise by ``rotation`` degrees."""
    if rotation not in VALID_ROTATIONS:
        raise ValueError(f"rotation must be one of {VALID_ROTATIONS}, got {rotation}")
    k = {0: 0, 90: -1, 180: 2, 270: 1}[rotation]  # np.rot90 turns counter-clockwise
    return np.ascontiguousarray(np.rot90(rgb, k)) if k else rgb


def _normalize_rotation(deg: float) -> int:
    r = int(round(deg / 90.0)) * 90 % 360
    return r


def _pyav_rotation(stream, first_frame) -> tuple[int, str]:
    """Clockwise rotation needed to show the frame upright."""
    rot = getattr(first_frame, "rotation", 0) or 0
    if rot:
        # PyAV reports the display-matrix angle counter-clockwise; upright needs clockwise of it
        return _normalize_rotation(-rot), "display_matrix"
    tag = (stream.metadata or {}).get("rotate")
    if tag:
        return _normalize_rotation(float(tag)), "rotate_tag"
    return 0, "none"


def iter_frames(
    path: str | Path,
    rotate: int | None = None,
    max_seconds: float | None = None,
    every_nth: int = 1,
    backend: str = "auto",
    info: VideoInfo | None = None,
    retime: str = "none",
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield ``(rgb uint8 HxWx3, t_ms)`` with ``t_ms`` strictly increasing.

    ``rotate``: None or 0 uses container metadata; 90/180/270 forces a clockwise rotation.
    ``retime``: 'nominal' replaces container timestamps by frame index x 1000 / nominal fps
    (for recorders with a wrong clock); 'auto' does so only for known bad-clock encoders.
    ``max_seconds`` counts from the first frame. ``info`` is filled in while iterating.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if every_nth < 1:
        raise ValueError("every_nth must be >= 1")
    info = info if info is not None else VideoInfo(path=str(path))
    info.path = str(path)
    if backend in ("auto", "pyav"):
        try:
            yield from _iter_pyav(path, rotate, max_seconds, every_nth, info, retime)
            return
        except ImportError:
            if backend == "pyav":
                raise
        except Exception as e:  # noqa: BLE001 - any decode failure falls back to OpenCV
            if backend == "pyav" or info.n_yielded > 0:
                raise
            log.warning("PyAV failed on %s (%s); falling back to OpenCV", path, e)
            info.notes.append(f"pyav failed: {type(e).__name__}: {e}")
    yield from _iter_opencv(path, rotate, max_seconds, every_nth, info, retime)


def _accept(t_ms: int, i: int, info: VideoInfo, max_seconds, every_nth) -> bool | None:
    """Shared bookkeeping. Returns None to stop, False to skip, True to yield."""
    if info.first_t_ms is None:
        info.first_t_ms = t_ms
    if max_seconds is not None and t_ms - info.first_t_ms > max_seconds * 1000.0:
        return None
    info.n_decoded += 1
    info.last_t_ms = t_ms
    return i % every_nth == 0


def _iter_pyav(path, rotate, max_seconds, every_nth, info, retime="none"):
    import av

    clock = MonotonicClock()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        info.backend = "pyav"
        info.nominal_fps = float(stream.average_rate or stream.guessed_rate or 0)
        if container.duration:
            info.duration_s = container.duration / 1e6
        elif stream.duration and stream.time_base:
            info.duration_s = float(stream.duration * stream.time_base)
        info.est_frames = stream.frames or int(round(info.duration_s * info.nominal_fps))
        meta = {k.lower(): v for k, v in (container.metadata or {}).items()}
        info.encoder = meta.get("encoder", "")
        info.retime = resolve_retime(retime, info.encoder)
        if info.retime == "nominal" and info.nominal_fps <= 0:
            raise ValueError(f"{path}: retime=nominal needs a nominal frame rate")
        rotation = None
        for i, frame in enumerate(container.decode(stream)):
            if rotation is None:
                if rotate:
                    rotation, info.rotation_source = int(rotate), "flag"
                else:
                    rotation, info.rotation_source = _pyav_rotation(stream, frame)
                info.rotation = rotation
            if info.retime == "nominal":
                t_ms = int(round(i * 1000.0 / info.nominal_fps))
            elif frame.pts is not None:
                t_ms = int(round(float(frame.pts * frame.time_base) * 1000.0))
            else:
                t_ms = int(round((frame.time or 0.0) * 1000.0))
            t_ms = clock(t_ms)
            ok = _accept(t_ms, i, info, max_seconds, every_nth)
            if ok is None:
                break
            if not ok:
                continue
            rgb = rotate_frame(frame.to_ndarray(format="rgb24"), rotation)
            info.height, info.width = rgb.shape[:2]
            info.n_yielded += 1
            info.n_ts_bumped = clock.n_bumped
            yield rgb, t_ms
    info.n_ts_bumped = clock.n_bumped
    if info.n_ts_bumped:
        log.warning("%s: %d timestamps bumped to keep them increasing", path, info.n_ts_bumped)


def _iter_opencv(path, rotate, max_seconds, every_nth, info, retime="none"):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    clock = MonotonicClock()
    try:
        info.backend = "opencv"
        info.nominal_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        info.est_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        # OpenCV does not expose the encoder tag; 'auto' cannot detect bad clocks here
        info.retime = "nominal" if retime == "nominal" else "none"
        if retime == "auto":
            info.notes.append("retime=auto not available with OpenCV; timestamps kept")
        if info.nominal_fps > 0:
            info.duration_s = info.est_frames / info.nominal_fps
        if rotate:
            info.rotation, info.rotation_source = int(rotate), "flag"
        else:
            # OpenCV applies container rotation itself when this property is on (default)
            info.rotation, info.rotation_source = 0, "opencv_auto"
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if info.retime == "nominal" and info.nominal_fps > 0:
                t_ms = clock(int(round(i * 1000.0 / info.nominal_fps)))
            else:
                t_ms = clock(int(round(cap.get(cv2.CAP_PROP_POS_MSEC))))
            acc = _accept(t_ms, i, info, max_seconds, every_nth)
            i += 1
            if acc is None:
                break
            if not acc:
                continue
            rgb = rotate_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), info.rotation)
            info.height, info.width = rgb.shape[:2]
            info.n_yielded += 1
            info.n_ts_bumped = clock.n_bumped
            yield rgb, t_ms
    finally:
        cap.release()
    info.n_ts_bumped = clock.n_bumped
