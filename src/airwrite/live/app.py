"""Live air-writing demo (README Prompt 15).

Stages, one thread each where it helps:
- capture: OpenCV, newest frame only, timestamps from ``time.monotonic_ns()``;
- tracker: MediaPipe LIVE_STREAM ``detect_async`` with a callback, strictly increasing times;
- ink builder: ``WordBuffer`` keeps the raw detections of the current word and builds ink
  with the *offline* code (``select_and_build`` + ``trim_sample``), so live ink equals the
  ink the model was trained on;
- recognizer: every 200 ms while writing, greedy ONNX on the current word (grey, tentative);
  at word end (no pen-down for ``live.word_end_s``), beam search with the LM, then commit;
- corrector: the LLM review is off unless ``llm_review.enabled`` (not run here);
- UI (main thread, ``cv2.imshow``).

Keys: q quit, c clear, u undo last word, m toggle mirroring, d debug overlay.
"""

from __future__ import annotations

import copy
import csv
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from airwrite.ink.gesture import GestureTracker, HandState, closing_onset
from airwrite.ink.segment import trim_sample
from airwrite.io.schemas import InkSample
from airwrite.tracking.hands import LABEL_TO_INT, Detections, HandObs, select_and_build


def now_ms() -> float:
    return time.monotonic_ns() / 1e6


# --------------------------------------------------------------------------- ink builder


class WordBuffer:
    """Raw detections of the current word (plus a short pre-roll), turned into ink by the
    offline functions on demand. ``sample()`` on the full stream of a recording gives the
    same ink as ``trim_sample`` on its offline landmarks."""

    def __init__(self, cfg: dict, width: int, height: int, meta: dict | None = None,
                 preroll_ms: float = 1000.0):
        self.cfg, self.width, self.height = cfg, width, height
        self.meta = dict(meta or {})
        self.preroll_ms = preroll_ms
        self.t: list[int] = []
        self.hands: list[list[HandObs]] = []
        self.started = False

    def add(self, t_ms: int, obs: list[HandObs]) -> None:
        self.t.append(int(t_ms))
        self.hands.append(obs)
        if not self.started:  # keep only the pre-roll until the word starts
            while self.t and self.t[-1] - self.t[0] > self.preroll_ms:
                self.t.pop(0)
                self.hands.pop(0)

    def start(self) -> None:
        self.started = True

    def reset(self) -> None:
        self.t, self.hands, self.started = [], [], False

    def detections(self) -> Detections:
        return Detections(np.asarray(self.t, dtype=np.int64), copy.deepcopy(self.hands),
                          self.width, self.height, dict(self.meta))

    def sample(self, sample_id: str = "live") -> InkSample | None:
        if len(self.t) < 3:
            return None
        lm, _ = select_and_build(self.detections(), self.cfg, dict(self.meta))
        return trim_sample(lm, self.cfg, sample_id, "live", "")


@dataclass
class WordSegmenter:
    """Word end = no pen-down for ``stop_ms`` after at least ``min_active_ms`` of writing
    (the recorder's auto-stop rule; ink is trimmed to the last pen-down point either way)."""

    stop_ms: float = 1000.0
    min_active_ms: float = 300.0
    active_ms: float = 0.0
    last_active: float | None = None
    last_obs: float | None = None
    in_word: bool = False

    def observe(self, t: float, active: bool) -> str | None:
        """Returns 'start', 'end' or None."""
        ev = None
        if active:
            if not self.in_word:
                self.in_word, self.active_ms, ev = True, 0.0, "start"
            elif self.last_obs is not None:
                self.active_ms += t - self.last_obs
            self.last_active = t
        self.last_obs = t
        if (self.in_word and self.last_active is not None and self.active_ms >= self.min_active_ms
                and t - self.last_active >= self.stop_ms):
            self.in_word = False
            ev = "end"
        elif self.in_word and self.last_active is not None and \
                t - self.last_active >= self.stop_ms:   # too short: a false start
            self.in_word = False
            ev = "cancel"
        return ev


# --------------------------------------------------------------------------- recognizer


class OnnxRecognizer:
    """Features as in training (checkpoint stats), log-probs from ONNX Runtime."""

    def __init__(self, checkpoint: str | Path, onnx_path: str | Path, cfg: dict,
                 threads: int = 1, use_lm: bool = True):
        import onnxruntime

        from airwrite.data.datasets import CharEncoder
        from airwrite.decode.beam import BeamDecoder
        from airwrite.recog.ctc import greedy_ids
        from airwrite.recog.infer import Recognizer

        self.rec = Recognizer.from_checkpoint(checkpoint)
        so = onnxruntime.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = onnxruntime.InferenceSession(str(onnx_path), so,
                                                 providers=["CPUExecutionProvider"])
        self.enc = CharEncoder(self.rec.enc.labels)
        self.greedy_ids = greedy_ids
        self.beam = BeamDecoder.from_config(cfg, use_lm=use_lm)
        lx = cfg["decode"].get("lexicon", {})
        self.lexicon = None
        if use_lm and lx.get("enabled"):
            from airwrite.decode.lexicon import LexiconCorrector

            self.lexicon = LexiconCorrector.from_config(cfg)
        self.nbest_n = int(lx.get("nbest", 10))
        cx = cfg["decode"].get("context", {})
        self.context = None
        if use_lm and cx.get("enabled"):
            from airwrite.decode.context import ContextRescorer

            self.context = ContextRescorer.from_config(cfg)

    def log_probs(self, s: InkSample) -> np.ndarray:
        f = self.rec.features(s)[None].astype(np.float32)
        out = self.sess.run(None, {"features": f})[0]   # [T, 1, C]
        return out[:, 0] if out.ndim == 3 else out

    def greedy(self, s: InkSample) -> str:
        return self.enc.decode(self.greedy_ids(self.log_probs(s)))

    def commit(self, s: InkSample, context: list[str] | None = None
               ) -> tuple[str, list[tuple[str, float]]]:
        nb = self.beam.nbest(self.log_probs(s), self.nbest_n)
        if self.context is not None and context:
            nb = self.context.rerank(nb, context)
        if self.lexicon is not None:
            return self.lexicon.correct(nb), nb
        return (nb[0][0] if nb else ""), nb


def backdate_trace(trace, max_ms: float, tol_deg: float) -> None:
    """Display version of ``gesture.backdate_pen_up``: once the hand is seen closed, turn the
    trailing WRITE points drawn while the index finger was closing into hover."""
    if max_ms <= 0 or len(trace) < 2:
        return
    tr = list(trace)
    k = len(tr)  # the switch is after the last point
    while k > 0 and tr[k - 1][2] != HandState.WRITE:
        k -= 1
    if k == 0:
        return
    t = np.array([p[3] for p in tr[:k]] + [tr[k - 1][3] + 1.0])
    bend = np.array([p[4] for p in tr[:k]] + [np.nan])
    on = closing_onset(bend, t, k, max_ms, tol_deg)
    for p in tr[on:k]:
        p[2] = int(HandState.HOVER)


class TipContinuity:
    """Continuity of the displayed fingertip (streaming counterpart of ``clean.reject_jumps``).

    - hand choice: the detected hand whose index tip is closest to the last accepted point
      (no previous point: the dominant hand, else the most confident one);
    - point check: a tip that moved faster than ``v_max`` hand units/s since the last accepted
      point is ignored (the pen stays where it was); after ``hold_ms`` of ignored points the
      new position is accepted as a new start, without a line to it.
    Hand units = wrist-to-middle-knuckle length, median over the last second."""

    def __init__(self, v_max: float, hold_ms: float, dominant: int = 1):
        self.v_max, self.hold_ms, self.dominant = v_max, hold_ms, dominant
        self.last: tuple[np.ndarray, float] | None = None
        self.scales: deque = deque()
        self.rejected = 0

    @staticmethod
    def _px(o: HandObs, idx: int, size: tuple[int, int]) -> np.ndarray:
        return o.lm_img[idx, :2].astype(np.float64) * np.asarray(size, np.float64)

    def pick(self, obs: list[HandObs], size: tuple[int, int]) -> HandObs | None:
        if not obs:
            return None
        if self.last is not None:
            return min(obs, key=lambda o: np.linalg.norm(self._px(o, 8, size) - self.last[0]))
        dom = [o for o in obs if o.label == self.dominant]
        return max(dom or obs, key=lambda o: o.score)

    def accept(self, h: HandObs, t_ms: float, size: tuple[int, int]) -> str:
        """'ok', 'reject' (ignore this point) or 'restart' (accept, no line from before)."""
        tip = self._px(h, 8, size)
        self.scales.append((t_ms, float(np.linalg.norm(self._px(h, 0, size)
                                                       - self._px(h, 9, size)))))
        while self.scales and t_ms - self.scales[0][0] > 1000:
            self.scales.popleft()
        scale = max(float(np.median([v for _, v in self.scales])), 1.0)
        if self.last is None:
            self.last = (tip, t_ms)
            return "restart"
        p0, t0 = self.last
        dt = max(t_ms - t0, 1.0) / 1000.0
        v = float(np.linalg.norm(tip - p0)) / scale / dt
        if v > self.v_max and t_ms - t0 <= self.hold_ms:
            self.rejected += 1
            return "reject"
        self.last = (tip, t_ms)
        return "restart" if v > self.v_max else "ok"

    def reset(self) -> None:
        self.last = None


# --------------------------------------------------------------------------- app state


@dataclass
class LiveState:
    committed: list[str] = field(default_factory=list)
    tentative: str = ""
    hand_state: int = 0
    hand_present: bool = False
    trace: deque = field(default_factory=lambda: deque(maxlen=400))  # [x,y,state,t,bend,restart]
    fps: float = 0.0
    lat: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


class LiveApp:
    def __init__(self, cfg: dict, recognizer: OnnxRecognizer, width: int, height: int,
                 log_dir: Path, dominant: str = "Right", mirror_view: bool = True):
        from mediapipe.tasks.python import BaseOptions, vision

        from airwrite.config import resolve_path

        self.cfg, self.recog = cfg, recognizer
        self.state = LiveState()
        self.gesture = GestureTracker(cfg["gesture"])
        lc = cfg["live"]
        self.seg = WordSegmenter(float(lc["word_end_s"]) * 1000, float(lc["min_active_s"]) * 1000)
        meta = {"video_id": "live", "camera": "live"}
        self.buf = WordBuffer(cfg, width, height, meta)
        self.dom = LABEL_TO_INT[dominant]
        self.mirror_view = mirror_view
        self.jobs: queue.Queue = queue.Queue()
        self.last_tentative = 0.0
        self.capture_t: dict[int, float] = {}
        self.word_no = 0
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = log_dir
        self.frame_log = open(log_dir / "latency.csv", "w", newline="")
        self.fw = csv.writer(self.frame_log)
        self.fw.writerow(["kind", "t_ms", "capture_to_landmarks_ms", "landmarks_to_ink_ms",
                          "recognition_ms", "pause_to_commit_ms", "text"])
        t = cfg["tracker"]
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolve_path(t["model_path"]))),
            running_mode=vision.RunningMode.LIVE_STREAM, num_hands=int(t["num_hands"]),
            min_hand_detection_confidence=t["min_hand_detection_confidence"],
            min_hand_presence_confidence=t["min_hand_presence_confidence"],
            min_tracking_confidence=t["min_tracking_confidence"],
            result_callback=self._on_result)
        self.lmk = vision.HandLandmarker.create_from_options(opts)
        self.last_ts = -1
        lc = cfg["live"]
        self.size = (width, height)
        self.tip = TipContinuity(float(lc["tip_v_max"]), float(lc["tip_hold_ms"]), self.dom)
        self.prev_state = HandState.NONE
        self.backdate_ms = float(cfg["live"].get("display_backdate_ms", 0.0))
        self.backdate_tol = float(cfg["gesture"].get("backdate_tol_deg", 2.0))
        self.worker = threading.Thread(target=self._recognize_loop, daemon=True)
        self.worker.start()

    # ---- tracker
    def feed(self, rgb: np.ndarray, t_ms: float) -> None:
        import mediapipe as mp

        ts = max(int(t_ms), self.last_ts + 1)
        self.last_ts = ts
        self.capture_t[ts] = now_ms()
        self.lmk.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB,
                                       data=np.ascontiguousarray(rgb)), ts)

    def _on_result(self, result, image, ts: int) -> None:
        t_cb = now_ms()
        obs = [HandObs(np.array([[p.x, p.y, p.z] for p in img], np.float32),
                       np.array([[p.x, p.y, p.z] for p in w], np.float32),
                       LABEL_TO_INT.get(hd[0].category_name, -1), float(hd[0].score))
               for img, w, hd in zip(result.hand_landmarks, result.hand_world_landmarks,
                                     result.handedness, strict=True)]
        h = self.tip.pick(obs, self.size)
        tip_ok = self.tip.accept(h, float(ts), self.size) if h is not None else "reject"
        st = self.gesture.update(h.lm_world if h is not None else None, ts)
        ev = self.seg.observe(ts, st == HandState.WRITE)
        if ev == "start":
            self.buf.start()
        self.buf.add(ts, obs)
        cap = self.capture_t.pop(ts, None)
        with self.state.lock:
            self.state.hand_state, self.state.hand_present = int(st), h is not None
            if h is not None and self.buf.started and tip_ok != "reject":
                self.state.trace.append([float(h.lm_img[8, 0]), float(h.lm_img[8, 1]), int(st),
                                         float(ts), float(self.gesture.bends[0]),
                                         tip_ok == "restart"])
            if self.prev_state == HandState.WRITE and st == HandState.HOVER:
                backdate_trace(self.state.trace, self.backdate_ms, self.backdate_tol)
            if cap is not None:
                self.state.lat["capture_to_landmarks_ms"] = t_cb - cap
        self.prev_state = st
        if cap is not None:
            self.fw.writerow(["frame", ts, round(t_cb - cap, 2), "", "", "", ""])
        if ev == "end":
            snap = copy.copy(self.buf)
            snap.t, snap.hands = list(self.buf.t), list(self.buf.hands)
            self.jobs.put(("commit", snap, self.seg.last_active))
            self.buf.reset()
            with self.state.lock:
                self.state.trace.clear()
        elif ev == "cancel":
            self.buf.reset()
            with self.state.lock:
                self.state.trace.clear()
                self.state.tentative = ""
        elif self.buf.started and t_cb - self.last_tentative >= 200 and self.jobs.empty():
            self.last_tentative = t_cb
            snap = copy.copy(self.buf)
            snap.t, snap.hands = list(self.buf.t), list(self.buf.hands)
            self.jobs.put(("tentative", snap, None))

    # ---- recognizer thread
    def _recognize_loop(self) -> None:
        while True:
            kind, buf, pause_t = self.jobs.get()
            if kind == "stop":
                return
            t0 = now_ms()
            s = buf.sample()
            t1 = now_ms()
            if s is None:
                if kind == "commit":
                    with self.state.lock:
                        self.state.tentative = ""
                continue
            if kind == "tentative":
                txt = self.recog.greedy(s)
                with self.state.lock:
                    self.state.tentative = txt
                continue
            with self.state.lock:
                ctx = " ".join(self.state.committed).split()
            txt, nb = self.recog.commit(s, ctx)
            t2 = now_ms()
            # pause onset = last pen-down frame time (tracker clock = capture clock, in ms)
            p2c = t2 - pause_t if pause_t is not None else float("nan")
            with self.state.lock:
                if txt:
                    self.state.committed.append(txt)
                self.state.tentative = ""
                self.state.lat.update({"landmarks_to_ink_ms": t1 - t0,
                                       "recognition_ms": t2 - t1, "pause_to_commit_ms": p2c})
            self.word_no += 1
            self.fw.writerow(["word", int(t2), "", round(t1 - t0, 2), round(t2 - t1, 2),
                              round(p2c, 1), txt])
            self.frame_log.flush()

    def flush(self) -> None:
        """End of input: commit the word in progress."""
        if self.buf.started:
            self.jobs.put(("commit", self.buf, self.seg.last_active))
        self.jobs.put(("stop", None, None))
        self.worker.join(timeout=10)

    def close(self) -> None:
        self.lmk.close()
        self.frame_log.close()

    # ---- keys
    def key(self, k: str) -> bool:
        with self.state.lock:
            if k == "c":
                self.state.committed.clear()
            elif k == "u" and self.state.committed:
                self.state.committed.pop()
            elif k == "m":
                self.mirror_view = not self.mirror_view
        return k != "q"


# --------------------------------------------------------------------------- UI

BADGES = {0: ("NO HAND", (80, 80, 80)), 1: ("WRITE", (40, 40, 220)),
          2: ("HOVER", (200, 140, 40)), 3: ("PALM", (40, 170, 40))}


def draw(frame: np.ndarray, st: LiveState, mirror: bool, debug: bool) -> np.ndarray:
    view = cv2.flip(frame, 1) if mirror else frame.copy()
    h, w = view.shape[:2]
    with st.lock:
        trace = list(st.trace)
        committed, tentative = " ".join(st.committed), st.tentative
        hs, present, fps, lat = st.hand_state, st.hand_present, st.fps, dict(st.lat)
    for (x0, y0, *_), (x1, y1, s1, _t, _b, restart) in zip(trace, trace[1:], strict=False):
        if restart:   # continuity: no line to a relocated tip
            continue
        if mirror:
            x0, x1 = 1 - x0, 1 - x1
        down = s1 == HandState.WRITE
        cv2.line(view, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)),
                 (40, 40, 220) if down else (170, 170, 170), 4 if down else 1, cv2.LINE_AA)
    text, col = BADGES.get(hs, ("?", (80, 80, 80)))
    cv2.rectangle(view, (15, 15), (205, 60), col, -1)
    cv2.putText(view, text, (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    band = np.full((90, w, 3), 255, np.uint8)
    cv2.putText(band, committed[-60:], (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    (tw, _), _ = cv2.getTextSize(committed[-60:] + " ", cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
    cv2.putText(band, tentative, (15 + tw, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                (150, 150, 150), 3)
    view = np.vstack([view, band])
    if not present:
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), (0, 0, 220), 8)
    if debug:
        lines = [f"fps {fps:.1f}"] + [f"{k} {v:.1f}" for k, v in lat.items()]
        for i, s in enumerate(lines):
            cv2.putText(view, s, (w - 420, 40 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2)
    return view


class Capture(threading.Thread):
    """Newest frame only. A file source is played at its own timestamps (for testing)."""

    def __init__(self, source, cfg: dict):
        super().__init__(daemon=True)
        self.is_file = not str(source).isdigit()
        self.cap = cv2.VideoCapture(str(source)) if self.is_file else \
            cv2.VideoCapture(int(source), cv2.CAP_V4L2)
        if not self.is_file:
            c = cfg["camera"]
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
            self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.lock = threading.Lock()
        self.frame: tuple[np.ndarray, float, int] | None = None
        self.n = 0
        self.done = False

    def run(self) -> None:
        t_start = now_ms()
        while not self.done:
            ok, f = self.cap.read()
            if not ok:
                self.done = True
                break
            t = now_ms()
            if self.is_file:  # real-time playback
                pos = self.cap.get(cv2.CAP_PROP_POS_MSEC)
                wait = t_start + pos - t
                if wait > 0:
                    time.sleep(wait / 1000)
                t = now_ms()
            self.n += 1
            with self.lock:
                self.frame = (f, t, self.n)

    def latest(self):
        with self.lock:
            return self.frame
