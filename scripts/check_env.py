"""Print library versions, verify the hand model file and run the Hand Landmarker once."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import platform
import sys
from pathlib import Path

from airwrite.config import add_config_args, load_config, resolve_path

EXPECTED_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
EXPECTED_SIZE = 7_819_105
MODEL_URL = (
    "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/"
    "resolve/main/hand_landmarker.task"
)


def version(name: str) -> str:
    try:
        return getattr(importlib.import_module(name), "__version__", "?")
    except Exception as e:  # noqa: BLE001 - report any import failure
        return f"MISSING ({type(e).__name__}: {e})"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    print(f"python       {platform.python_version()} ({sys.executable})")
    for name in ("numpy", "mediapipe", "cv2", "torch", "onnxruntime"):
        print(f"{name:<12} {version(name)}")
    try:
        import torch

        print(f"torch cuda   {torch.cuda.is_available()}")
    except ImportError:
        pass

    model = resolve_path(cfg["tracker"]["model_path"])
    if not model.exists():
        print(f"MISSING {model}. Download with:\n  curl -L -o {model} {MODEL_URL}")
        return 1
    digest, size = sha256(model), model.stat().st_size
    print(f"model        {model} {size} bytes sha256={digest}")
    if digest != EXPECTED_SHA256 or size != EXPECTED_SIZE:
        print(f"MODEL MISMATCH: expected {EXPECTED_SIZE} bytes sha256={EXPECTED_SHA256}")
        return 1

    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    t = cfg["tracker"]
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=t["num_hands"],
        min_hand_detection_confidence=t["min_hand_detection_confidence"],
        min_hand_presence_confidence=t["min_hand_presence_confidence"],
        min_tracking_confidence=t["min_tracking_confidence"],
    )
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((480, 640, 3), np.uint8))
        result = landmarker.detect_for_video(image, 0)
    n = len(result.hand_landmarks)
    print(f"black 640x480 frame: {n} hand(s) detected (expected 0)")
    if n != 0:
        print("HandLandmarker FAILED: found a hand in a black frame")
        return 1
    print("HandLandmarker OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
