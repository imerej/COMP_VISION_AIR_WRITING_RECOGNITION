"""Record labelled air-writing samples from the webcam.

A mirrored preview shows the live fingertip trace, the prompt, a 3-2-1 countdown and a
counter. In gesture mode a badge shows the pen state (PEN DOWN / PEN UP when the hand is
closed / PALM / NO HAND) and pen-up travel is drawn thin and grey. The badge uses the same
thresholds as the offline segmenter but cannot back-date a switch, so it lags by up to
gesture.min_hold_ms.

Automatic flow (record.auto_stop_s): after 1 s without writing (3 s for sentences) the
sample is saved and the countdown for the next word starts; an orange bar under the prompt
fills while nothing is written. SPACE still stops a sample by hand; R / X / N during a
countdown pause the flow (SPACE resumes). --no-auto turns it off.

Keys: SPACE start / stop a sample, R redo the last one, X flag the last one bad,
N skip the prompt, Q quit. Each sample is saved as H.264 MKV with capture timestamps plus a
metadata JSON in data/raw/rec/<writer>/. Recording resumes where the writer stopped.

Usage:
    python scripts/record.py --writer w01 --prompts prompts/words_v1_w01.txt \
        --mode gesture --consent-id C001 [--camera 0] [--dominant-hand Right]

Testing without a camera or window:
    python scripts/record.py --writer t01 --prompts prompts/words_v1.txt --consent-id TEST \
        --camera data/raw/test_chrono.mkv --headless --auto-seconds 2 --limit 3
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.data.prompts import read_list
from airwrite.data.recorder import (
    RECORDER_VERSION,
    SampleWriter,
    Session,
    next_index,
    now_iso,
    sample_paths,
    write_meta,
)


class LiveTrace:
    """MediaPipe LIVE_STREAM tracker; keeps the last tip positions for the preview."""

    def __init__(self, cfg, maxlen=90):
        from mediapipe.tasks.python import BaseOptions, vision

        from airwrite.ink.gesture import GestureTracker, HandState

        self.pts = deque(maxlen=maxlen)       # (x, y, HandState) in normalised image coords
        self.lock = threading.Lock()
        self.gesture = GestureTracker(cfg["gesture"])
        self.state = HandState.NONE
        t = cfg["tracker"]
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolve_path(t["model_path"]))),
            running_mode=vision.RunningMode.LIVE_STREAM, num_hands=1,
            min_hand_detection_confidence=t["min_hand_detection_confidence"],
            min_hand_presence_confidence=t["min_hand_presence_confidence"],
            min_tracking_confidence=t["min_tracking_confidence"],
            result_callback=self._cb)
        self.lmk = vision.HandLandmarker.create_from_options(opts)
        self.last_ts = -1
        self.present = False
        # activity for the automatic stop: gesture mode = pen down; connected mode =
        # fingertip moving faster than segment.v_pause (hand units / s)
        self.v_pause = float(cfg["segment"]["v_pause"])
        self.speed = 0.0
        self._prev = None  # (t_ms, tip_px, hand_px)

    def _cb(self, result, image, ts):
        with self.lock:
            if result.hand_landmarks:
                w = np.array([[q.x, q.y, q.z] for q in result.hand_world_landmarks[0]])
                self.state = self.gesture.update(w, ts)
                lm = result.hand_landmarks[0]
                p = lm[8]
                self.pts.append((p.x, p.y, self.state))
                self.present = True
                wh = np.array([image.width, image.height], float)
                tip = np.array([p.x, p.y]) * wh
                hand = np.linalg.norm((np.array([lm[0].x, lm[0].y]) -
                                       np.array([lm[9].x, lm[9].y])) * wh)
                if self._prev is not None and ts > self._prev[0] and hand > 1:
                    v = np.linalg.norm(tip - self._prev[1]) / hand / ((ts - self._prev[0]) / 1000)
                    self.speed = 0.7 * self.speed + 0.3 * v  # light smoothing
                self._prev = (ts, tip, hand)
            else:
                self.state = self.gesture.update(None, ts)
                self.present = False
                self._prev, self.speed = None, 0.0

    def active(self, gesture_mode: bool) -> bool:
        from airwrite.ink.gesture import HandState

        with self.lock:
            if gesture_mode:
                return self.state == HandState.WRITE
            return self.present and self.speed > self.v_pause

    def feed(self, rgb, t_ms):
        import mediapipe as mp

        ts = max(int(t_ms), self.last_ts + 1)
        self.last_ts = ts
        self.lmk.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

    def close(self):
        self.lmk.close()


PEN_BADGES = {  # HandState value -> (text, BGR colour)
    0: ("NO HAND", (80, 80, 80)),
    1: ("PEN DOWN", (40, 40, 220)),
    2: ("PEN UP (hand closed)", (200, 140, 40)),
    3: ("PALM: end of line", (40, 170, 40)),
}


def draw_pen_badge(view, state: int) -> None:
    text, col = PEN_BADGES.get(state, ("?", (80, 80, 80)))
    h = view.shape[0]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    x0, y0 = 20, h - 90
    cv2.rectangle(view, (x0 - 10, y0 - th - 14), (x0 + tw + 10, y0 + 12), col, -1)
    cv2.putText(view, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                cv2.LINE_AA)


def draw(view, sess, trace, n_done, n_total, now, recording, flags_last,
         gesture_mode=True):
    h, w = view.shape[:2]
    if trace is not None:
        with trace.lock:
            pts = list(trace.pts)
            present, state = trace.present, trace.state
        for (a, b) in zip(pts[:-1], pts[1:], strict=False):
            pa = (int((1 - a[0]) * w), int(a[1] * h))  # mirrored view
            pb = (int((1 - b[0]) * w), int(b[1] * h))
            if gesture_mode and b[2] != 1:  # pen up: thin grey
                cv2.line(view, pa, pb, (170, 170, 170), 1, cv2.LINE_AA)
            else:
                cv2.line(view, pa, pb, (60, 60, 255), 3, cv2.LINE_AA)
        if not present:
            cv2.rectangle(view, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)
        if gesture_mode:
            draw_pen_badge(view, int(state))
    prompt = sess.prompt or "(done)"
    cv2.rectangle(view, (0, 0), (w, 70), (30, 30, 30), -1)
    cv2.putText(view, prompt, (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3,
                cv2.LINE_AA)
    cv2.putText(view, f"{n_done}/{n_total}", (w - 160, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (200, 200, 200), 2, cv2.LINE_AA)
    if sess.state == "countdown":
        left = int(np.ceil(sess.countdown_left(now) / 1000))
        cv2.putText(view, str(left), (w // 2 - 40, h // 2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 4,
                    (0, 220, 255), 8, cv2.LINE_AA)
    if recording:
        cv2.circle(view, (w - 40, 110), 15, (0, 0, 255), -1)
        if sess.auto_stop_ms > 0 and sess.active_ms >= sess.min_active_ms:
            frac = min(1.0, sess.idle_ms(now) / sess.stop_timeout_ms())
            if frac > 0.05:  # bar fills while nothing is written; full = next word
                cv2.rectangle(view, (0, 70), (int(w * frac), 78), (0, 200, 255), -1)
    help_ = "SPACE start/stop  R redo  X flag bad  N skip  Q quit"
    if flags_last:
        help_ += f"   last: {','.join(flags_last)}"
    cv2.putText(view, help_, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                cv2.LINE_AA)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--writer", required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--mode", choices=("gesture", "connected"), default="gesture")
    p.add_argument("--consent-id", required=True)
    p.add_argument("--dominant-hand", choices=("Right", "Left"), default=None)
    p.add_argument("--camera", default="0", help="camera index, or a video file for testing")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--headless", action="store_true", help="no window (testing)")
    p.add_argument("--auto-seconds", type=float, default=0.0,
                   help="testing: start each sample at once and stop after this long")
    p.add_argument("--limit", type=int, default=0, help="stop after this many samples")
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--no-auto", action="store_true",
                   help="no automatic stop: SPACE ends every sample")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    root = a.out or resolve_path(cfg["paths"]["raw"]) / "rec"
    prompts = read_list(a.prompts)
    dom = a.dominant_hand or cfg["tracker"]["dominant_hand"]

    is_file = not a.camera.isdigit()
    cap = cv2.VideoCapture(a.camera if is_file else int(a.camera))
    if not cap.isOpened():
        print(f"cannot open camera {a.camera}", file=sys.stderr)
        return 1
    if not is_file:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
        cap.set(cv2.CAP_PROP_FPS, cfg["camera"]["fps_request"])
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nominal = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    cam_name = a.camera if is_file else f"/dev/video{a.camera}"
    print(f"camera {cam_name}: {width}x{height}, nominal {nominal:.1f} fps")

    start_idx = next_index(root, a.writer)
    rc = cfg["record"]
    auto = 0.0 if (a.no_auto or a.no_trace) else float(rc["auto_stop_s"]) * 1000
    sess = Session(prompts, index=min(start_idx, len(prompts)),
                   countdown_ms=int(float(rc["countdown_s"]) * 1000), auto_stop_ms=auto,
                   auto_stop_sentence_ms=float(rc["auto_stop_sentence_s"]) * 1000,
                   min_active_ms=float(rc["min_active_s"]) * 1000,
                   auto_next=bool(rc["auto_next"]))
    if auto:
        print(f"automatic stop after {rc['auto_stop_s']} s without writing "
              f"({rc['auto_stop_sentence_s']} s for sentences); --no-auto to turn off")
    if a.auto_seconds:
        sess.countdown_ms = 0
    trace = None if a.no_trace else LiveTrace(cfg)
    dump_config(cfg, root / a.writer / "record.config.yaml")
    writer, meta_cur, last_files, t_rec0 = None, None, [], 0.0
    sample_no = start_idx
    n_new = 0
    fps_log = deque(maxlen=60)
    t_start = time.monotonic()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            now = (cap.get(cv2.CAP_PROP_POS_MSEC) if is_file
                   else (time.monotonic() - t_start) * 1000.0)
            fps_log.append(now)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if trace is not None:
                trace.feed(rgb, now)
            acts = sess.tick(now)
            if trace is not None and not a.auto_seconds:
                acts += sess.observe(now, trace.active(a.mode == "gesture"))
            if a.auto_seconds:
                if sess.state == "idle" and not sess.finished:
                    acts += sess.key(" ", now) + sess.tick(now)
                elif sess.state == "recording" and now - t_rec0 >= a.auto_seconds * 1000:
                    acts += sess.key(" ", now)
            if not a.headless:
                view = cv2.flip(bgr, 1)
                draw(view, sess, trace, len(sess.saved), len(prompts), now, writer is not None,
                     json.loads(last_files[-1][1].read_text())["flags"] if last_files else [],
                     gesture_mode=a.mode == "gesture")
                cv2.imshow("record", view)
                k = cv2.waitKey(1) & 0xFF
                if k != 255:
                    acts += sess.key(chr(k).lower(), now)
            for act in acts:
                if act[0] == "start":
                    vid, js = sample_paths(root, a.writer, sample_no)
                    writer = SampleWriter(vid, width, height)
                    t_rec0 = now
                    meta_cur = {
                        "id": vid.stem, "writer": a.writer, "label": sess.prompt,
                        "mode": a.mode, "camera": cam_name, "resolution": [width, height],
                        "dominant_hand": dom, "flags": [], "consent_id": a.consent_id,
                        "prompt_index": sess.index, "started_at": now_iso(),
                        "video": vid.name, "recorder_version": RECORDER_VERSION,
                        "nominal_fps": nominal,
                    }
                elif act[0] == "stop" and writer is not None:
                    st = writer.close()
                    meta_cur.update(st)
                    vid, js = sample_paths(root, a.writer, sample_no)
                    write_meta(js, meta_cur)
                    last_files.append((vid, js))
                    print(f"saved {vid.name}: \"{meta_cur['label']}\" {st['n_frames']} frames, "
                          f"{st['measured_fps']:.1f} fps")
                    writer, sample_no, n_new = None, sample_no + 1, n_new + 1
                elif act[0] == "delete_last" and last_files:
                    vid, js = last_files.pop()
                    vid.unlink(missing_ok=True)
                    js.unlink(missing_ok=True)
                    sample_no -= 1
                    print(f"deleted {vid.name} (redo)")
                elif act[0] == "flag_last" and last_files:
                    js = last_files[-1][1]
                    m = json.loads(js.read_text())
                    m["flags"] = sorted(set(m["flags"]) | {act[1]})
                    js.write_text(json.dumps(m, indent=2))
                    print(f"flagged {js.stem}: {m['flags']}")
                elif act[0] == "quit":
                    raise KeyboardInterrupt
            if writer is not None:
                writer.write(rgb, int(now))
            if (a.limit and n_new >= a.limit) or (sess.finished and sess.state == "idle"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.abort()
            print("unfinished sample discarded")
        cap.release()
        if trace is not None:
            trace.close()
        if not a.headless:
            cv2.destroyAllWindows()
    if len(fps_log) > 1:
        print(f"preview loop rate (last frames): "
              f"{(len(fps_log) - 1) * 1000 / (fps_log[-1] - fps_log[0]):.1f} fps")
    print(f"{n_new} new sample(s) in {root / a.writer}; skipped prompts: {sess.skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
