"""Live air-writing demo (README Prompt 15). See airwrite.live.app.

Usage:
    python scripts/live.py [--camera 0] [--dominant-hand Right]
    python scripts/live.py --camera data/raw/rec/w01/w01_0005.mkv --headless   # replay test

Keys: q quit, c clear, u undo last word, m mirror, d debug overlay (fps, latencies).
Timings go to runs/live/<timestamp>/latency.csv.
"""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import time

import cv2

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.live.app import Capture, LiveApp, OnnxRecognizer, draw, now_ms


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--camera", default="0")
    p.add_argument("--dominant-hand", choices=("Right", "Left"), default=None)
    p.add_argument("--headless", action="store_true", help="no window; print committed words")
    p.add_argument("--no-lm", action="store_true")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    lc = cfg["live"]
    if a.camera.isdigit():  # low light otherwise drops the webcam to ~20 fps (README notes)
        subprocess.run(["v4l2-ctl", "-d", f"/dev/video{a.camera}", "-c",
                        "exposure_dynamic_framerate=0"], capture_output=True, check=False)
    run_dir = resolve_path("runs/live") / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")
    rec = OnnxRecognizer(resolve_path(lc["checkpoint"]), resolve_path(lc["onnx_path"]), cfg,
                         int(lc["onnx_threads"]), use_lm=not a.no_lm)
    cap = Capture(a.camera, cfg)
    if not cap.cap.isOpened():
        print(f"cannot open camera {a.camera}")
        return 1
    app = LiveApp(cfg, rec, cap.width, cap.height, run_dir,
                  a.dominant_hand or cfg["tracker"]["dominant_hand"], mirror_view=True)
    cap.start()
    debug, last_n, shown, t_fps = False, 0, 0, now_ms()
    printed = 0
    try:
        while True:
            item = cap.latest()
            if item is None:
                if cap.done:
                    break
                time.sleep(0.002)
                continue
            frame, t, n = item
            if n != last_n:
                last_n = n
                app.feed(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t)
                shown += 1
                if now_ms() - t_fps >= 1000:
                    with app.state.lock:
                        app.state.fps = shown * 1000 / (now_ms() - t_fps)
                    shown, t_fps = 0, now_ms()
            if a.headless:
                with app.state.lock:
                    words = list(app.state.committed)
                for w in words[printed:]:
                    print("committed:", w, flush=True)
                printed = len(words)
                if cap.done:
                    break
                time.sleep(0.003)
                continue
            cv2.imshow("airwrite live", draw(frame, app.state, app.mirror_view, debug))
            k = cv2.waitKey(1) & 0xFF
            if k == 255:
                continue
            ch = chr(k)
            if ch == "d":
                debug = not debug
            elif not app.key(ch):
                break
    finally:
        cap.done = True
        time.sleep(0.3)  # let the last tracker callbacks arrive
        app.flush()
        with app.state.lock:
            words = list(app.state.committed)
        for w in words[printed:]:
            print("committed:", w, flush=True)
        app.close()
        cv2.destroyAllWindows()
        print("text:", " ".join(words))
        print("latency log:", run_dir / "latency.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
