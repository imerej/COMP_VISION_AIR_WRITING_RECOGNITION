"""Video file -> landmarks npz (logic behind scripts/extract_landmarks.py)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from airwrite.config import resolve_path
from airwrite.io.schemas import save_landmarks
from airwrite.tracking.hands import detect, file_sha256, make_landmarker, select_and_build
from airwrite.tracking.video import VideoInfo, iter_frames


def video_id(path: str | Path) -> str:
    return Path(path).stem


def extract_video(
    video: str | Path,
    cfg: dict,
    out_dir: str | Path,
    every_nth: int = 1,
    max_seconds: float | None = None,
    progress: Callable[[int], object] | None = None,
) -> tuple[Path, dict]:
    """Run the Hand Landmarker over a video and save ``<out_dir>/<id>.npz``."""
    import mediapipe as mp

    video = Path(video)
    model = resolve_path(cfg["tracker"]["model_path"])
    info = VideoInfo(path=str(video))
    rotate = int(cfg["video"].get("rotate") or 0) or None

    def frames():
        for item in iter_frames(video, rotate=rotate, max_seconds=max_seconds,
                                every_nth=every_nth, info=info,
                                retime=str(cfg["video"].get("retime", "none"))):
            if progress:
                progress(1)
            yield item

    with make_landmarker(model, cfg["tracker"]) as landmarker:
        det = detect(frames(), landmarker)
    if not len(det.t_ms):
        raise ValueError(f"no frames decoded from {video}")

    meta = {
        "source": str(video.resolve()),
        "source_sha256": file_sha256(video),
        "video_id": video_id(video),
        "backend": info.backend,
        "measured_fps": info.measured_fps,
        "nominal_fps": info.nominal_fps,
        "every_nth": every_nth,
        "max_seconds": max_seconds,
        "n_ts_bumped": info.n_ts_bumped,
        "rotation": info.rotation,
        "rotation_source": info.rotation_source,
        "retime": info.retime,
        "encoder": info.encoder,
        "mediapipe_version": mp.__version__,
        "model_path": str(model),
        "model_sha256": file_sha256(model),
        "options": {k: cfg["tracker"][k] for k in (
            "num_hands", "min_hand_detection_confidence", "min_hand_presence_confidence",
            "min_tracking_confidence", "writing_hand_window_s", "dominant_hand", "dedupe_iou",
            "dedupe_wrist")},
        "video_cfg": dict(cfg["video"]),
        "notes": info.notes,
    }
    lm, summary = select_and_build(det, cfg, meta)
    out = save_landmarks(lm, Path(out_dir) / f"{video_id(video)}.npz")
    summary.update({
        "video": str(video),
        "duration_s": (det.t_ms[-1] - det.t_ms[0]) / 1000.0 if len(det.t_ms) > 1 else 0.0,
        "measured_fps": info.measured_fps,
        "nominal_fps": info.nominal_fps,
        "frame_size": [det.width, det.height],
        "rotation": info.rotation,
        "rotation_source": info.rotation_source,
        "n_ts_bumped": info.n_ts_bumped,
        "backend": info.backend,
        "retime": info.retime,
        "encoder": info.encoder,
    })
    return out, summary
