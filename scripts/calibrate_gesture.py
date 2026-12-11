"""Propose pen-gesture thresholds.

Live (default): the webcam shows cues WRITE / HOVER / PALM in turn for ``--seconds``;
hold the cued gesture (WRITE = index extended, HOVER = hand closed, PALM = open hand) and
move the hand around as when writing. Bends are recorded with the cue as label (the first
``--settle`` seconds of each cue are ignored).

Offline: ``--npz data/landmarks/<id>.npz`` uses a recorded clip with no labels (2-means).

Writes reports/calibration/<name>.json and .png with the bend histograms and thresholds.
The config is NOT changed: copy the proposed values into configs/default.yaml if they look
right.

Usage:
    python scripts/calibrate_gesture.py [--seconds 30] [--camera 0]
    python scripts/calibrate_gesture.py --npz data/landmarks/test_chrono.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.ink.calibrate import propose
from airwrite.ink.gesture import HandState, finger_bends

CUES = [HandState.WRITE, HandState.HOVER, HandState.PALM]


def live(cfg: dict, seconds: float, camera: int, cue_s: float, settle_s: float):
    import cv2
    import mediapipe as mp

    from airwrite.tracking.hands import make_landmarker

    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
    cap.set(cv2.CAP_PROP_FPS, cfg["camera"]["fps_request"])
    if not cap.isOpened():
        raise OSError(f"cannot open camera {camera}")
    tcfg = dict(cfg["tracker"], num_hands=1)
    bends, labels = [], []
    t0 = time.monotonic()
    last_ts = -1
    with make_landmarker(resolve_path(cfg["tracker"]["model_path"]), tcfg) as lmk:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            el = time.monotonic() - t0
            if el > seconds:
                break
            k = int(el // cue_s)
            cue = CUES[k % len(CUES)]
            in_settle = (el - k * cue_s) < settle_s
            ts = max(int(el * 1000), last_ts + 1)
            last_ts = ts
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            if res.hand_world_landmarks:
                w = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]])
                if not in_settle:
                    bends.append(finger_bends(w[None])[0])
                    labels.append(int(cue))
            view = cv2.flip(bgr, 1)
            txt = {HandState.WRITE: "WRITE: index out", HandState.HOVER: "HOVER: close hand",
                   HandState.PALM: "PALM: open hand"}[cue]
            col = (0, 200, 0) if not in_settle else (0, 200, 255)
            cv2.putText(view, f"{txt}  ({seconds - el:4.1f} s)", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3, cv2.LINE_AA)
            if not res.hand_world_landmarks:
                cv2.putText(view, "no hand", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow("calibrate_gesture (q to stop)", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()
    return np.array(bends).reshape(-1, 4), np.array(labels)


def plot(bends, labels, prop, cfg, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(12, 4), dpi=100)
    bins = np.linspace(0, 200, 81)
    ax = axs[0]
    if labels is None:
        ax.hist(bends[:, 0][np.isfinite(bends[:, 0])], bins, color="C0", alpha=0.7,
                label="index (all frames)")
    else:
        for s, c in [(HandState.WRITE, "C2"), (HandState.HOVER, "C1"), (HandState.PALM, "C4")]:
            ax.hist(bends[labels == s, 0], bins, color=c, alpha=0.6, label=f"index, {s.name}")
    for name, v, ls in [("theta_ext", prop.get("theta_ext"), ":"),
                        ("theta_curl", prop.get("theta_curl"), "--")]:
        if v is not None:
            ax.axvline(v, c="k", ls=ls, label=f"proposed {name} {v}")
    g = cfg["gesture"]
    for key, ls in (("theta_curl", "--"), ("theta_ext", ":")):
        ax.axvline(g[key], c="r", ls=ls, lw=0.8, label=f"config {key} {g[key]}")
    ax.set_xlabel("index bend (deg)")
    ax.legend(fontsize=7)
    ax = axs[1]
    for j, n in enumerate(["middle", "ring", "pinky"], start=1):
        ax.hist(bends[:, j][np.isfinite(bends[:, j])], bins, alpha=0.5, label=n)
    ax.set_xlabel("other fingers bend (deg)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--npz", type=Path, default=None)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--cue-seconds", type=float, default=3.0)
    parser.add_argument("--settle", type=float, default=0.7)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    if args.npz:
        from airwrite.io.schemas import load_landmarks

        lm = load_landmarks(args.npz)
        bends = finger_bends(lm.lm_world)
        labels = None
        name = lm.meta.get("video_id", args.npz.stem)
    else:
        bends, labels = live(cfg, args.seconds, args.camera, args.cue_seconds, args.settle)
        name = time.strftime("live_%Y%m%d_%H%M%S")
    prop = propose(bends, labels)
    out = resolve_path("reports/calibration")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(prop, f, indent=2, default=float)
    plot(bends, labels, prop, cfg, out / f"{name}.png")
    dump_config(cfg, out / "calibrate_gesture.config.yaml")
    print(json.dumps(prop, indent=2, default=float))
    print(f"\ncurrent config: theta_ext {cfg['gesture']['theta_ext']}, "
          f"theta_curl {cfg['gesture']['theta_curl']}")
    print(f"report: {out / (name + '.json')}\nplot: {out / (name + '.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
