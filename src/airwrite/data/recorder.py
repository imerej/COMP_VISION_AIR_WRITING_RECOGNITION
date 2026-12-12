"""Recorder support: per-sample video writer, metadata, and the key-driven session logic.

Layout: ``data/raw/rec/<writer>/<writer>_<NNNN>.mkv`` + ``.json`` per sample. Landmarks are
extracted offline later with the Prompt 1 code, so there is a single code path.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

META_KEYS = ("id", "writer", "label", "mode", "camera", "resolution", "measured_fps",
             "n_frames", "duration_ms", "dominant_hand", "flags", "consent_id", "prompt_index",
             "started_at", "video", "recorder_version")
RECORDER_VERSION = 1


class SampleWriter:
    """H.264 (CRF 18) MKV with millisecond timestamps taken at capture (VFR)."""

    def __init__(self, path: str | Path, width: int, height: int, crf: int = 18):
        import av

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.c = av.open(str(self.path), "w")
        s = self.c.add_stream("libx264", rate=60)
        s.width, s.height, s.pix_fmt = width, height, "yuv420p"
        s.time_base = Fraction(1, 1000)
        s.codec_context.time_base = Fraction(1, 1000)
        s.options = {"crf": str(crf), "preset": "veryfast", "bf": "0"}
        self.s = s
        self.t: list[int] = []

    def write(self, rgb: np.ndarray, t_ms: int) -> None:
        import av

        if self.t and t_ms <= self.t[-1]:
            t_ms = self.t[-1] + 1
        t0 = self.t[0] if self.t else t_ms
        fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        fr.pts = int(t_ms - t0)
        fr.time_base = Fraction(1, 1000)
        for p in self.s.encode(fr):
            self.c.mux(p)
        self.t.append(int(t_ms))

    def close(self) -> dict:
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()
        t = np.asarray(self.t, dtype=np.float64)
        n = len(t)
        dur = float(t[-1] - t[0]) if n > 1 else 0.0
        return {"n_frames": n, "duration_ms": dur,
                "measured_fps": (n - 1) * 1000.0 / dur if dur > 0 else float("nan")}

    def abort(self) -> None:
        try:
            self.c.close()
        finally:
            self.path.unlink(missing_ok=True)


def sample_paths(root: str | Path, writer: str, index: int) -> tuple[Path, Path]:
    base = Path(root) / writer / f"{writer}_{index:04d}"
    return base.with_suffix(".mkv"), base.with_suffix(".json")


def next_index(root: str | Path, writer: str) -> int:
    d = Path(root) / writer
    idx = [int(p.stem.rsplit("_", 1)[1]) for p in d.glob(f"{writer}_*.json")] if d.exists() else []
    return max(idx) + 1 if idx else 0


def write_meta(path: str | Path, meta: dict) -> None:
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"metadata missing {missing}")
    Path(path).write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- session logic


@dataclass
class Session:
    """Key handling, independent of the camera. Times in ms.

    States: idle -> countdown (``countdown_ms``) -> recording -> idle.
    Keys: ' ' start / stop, 'r' redo last, 'x' flag last bad, 'n' skip prompt, 'q' quit.
    R, X and N during a countdown cancel it first (this pauses the automatic flow).
    Returned actions are tuples the caller executes:
      ('start',), ('stop',), ('delete_last',), ('flag_last', 'bad'), ('quit',)

    Automatic stop (``auto_stop_ms`` > 0): ``observe(now, active)`` is called every frame.
    Once the writer has been active for ``min_active_ms`` in total, ``auto_stop_ms``
    (``auto_stop_sentence_ms`` for prompts with a space) without activity stops and saves
    the sample; with ``auto_next`` the countdown for the next prompt starts at once.
    """

    prompts: list[str]
    index: int = 0
    countdown_ms: int = 3000
    auto_stop_ms: float = 0.0
    auto_stop_sentence_ms: float = 3000.0
    min_active_ms: float = 300.0
    auto_next: bool = True
    state: str = "idle"
    t_state: float = 0.0
    saved: list[int] = field(default_factory=list)   # prompt index of each saved sample
    skipped: list[int] = field(default_factory=list)
    active_ms: float = 0.0
    last_active: float | None = None
    last_obs: float | None = None

    def stop_timeout_ms(self) -> float:
        p = self.prompt or ""
        return self.auto_stop_sentence_ms if " " in p.strip() else self.auto_stop_ms

    def idle_ms(self, now: float) -> float:
        """Time since the last activity in the current recording (0 before any)."""
        if self.state != "recording" or self.last_active is None:
            return 0.0
        return now - self.last_active

    def observe(self, now: float, active: bool) -> list[tuple]:
        if self.state != "recording" or self.auto_stop_ms <= 0:
            self.last_obs = now
            return []
        if active:
            if self.last_obs is not None:
                self.active_ms += now - self.last_obs
            self.last_active = now
        self.last_obs = now
        if (self.active_ms >= self.min_active_ms and self.last_active is not None
                and now - self.last_active >= self.stop_timeout_ms()):
            self._saved_current()
            if self.auto_next and not self.finished:
                self.state, self.t_state = "countdown", now
            else:
                self.state = "idle"
            return [("stop",)]
        return []

    def _reset_activity(self) -> None:
        self.active_ms, self.last_active, self.last_obs = 0.0, None, None

    @property
    def prompt(self) -> str | None:
        return self.prompts[self.index] if self.index < len(self.prompts) else None

    @property
    def finished(self) -> bool:
        return self.index >= len(self.prompts)

    def countdown_left(self, now: float) -> float:
        return max(0.0, self.countdown_ms - (now - self.t_state)) if self.state == "countdown" \
            else 0.0

    def tick(self, now: float) -> list[tuple]:
        if self.state == "countdown" and now - self.t_state >= self.countdown_ms:
            self.state, self.t_state = "recording", now
            self._reset_activity()
            return [("start",)]
        return []

    def key(self, k: str, now: float) -> list[tuple]:
        acts: list[tuple] = []
        if k == "q":
            if self.state == "recording":
                acts.append(("stop",))
                self._saved_current()
            self.state = "idle"
            return acts + [("quit",)]
        if k == " ":
            if self.state == "idle" and not self.finished:
                self.state, self.t_state = "countdown", now
            elif self.state == "countdown":
                self.state = "idle"  # cancel
            elif self.state == "recording":
                self.state = "idle"
                self._saved_current()
                acts.append(("stop",))
            return acts
        if self.state == "countdown" and k in ("r", "x", "n"):
            self.state = "idle"  # pause the automatic flow, then act
        if self.state != "idle":
            return acts
        if k == "r" and self.saved:
            self.index = self.saved.pop()
            acts.append(("delete_last",))
        elif k == "x" and self.saved:
            acts.append(("flag_last", "bad"))
        elif k == "n" and not self.finished:
            self.skipped.append(self.index)
            self.index += 1
        return acts

    def _saved_current(self) -> None:
        self.saved.append(self.index)
        self.index += 1
