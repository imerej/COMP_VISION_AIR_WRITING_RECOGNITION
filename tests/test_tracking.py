import shutil
import subprocess
from fractions import Fraction

import numpy as np
import pytest

from airwrite.config import load_config, resolve_path
from airwrite.io.schemas import load_landmarks, validate_landmarks
from airwrite.tracking.hands import (
    Detections,
    HandObs,
    choose_writing_hand,
    decide_mirroring,
    link_tracks,
    select_and_build,
)
from airwrite.tracking.video import MonotonicClock, VideoInfo, iter_frames, rotate_frame

MODEL = resolve_path("models/hand_landmarker.task")


def write_video(path, n=20, fps=30, size=(160, 120), pts=None):
    """Write a small mpeg4 video with PyAV. ``pts`` in ms overrides regular timing."""
    import av

    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height = size
        s.pix_fmt = "yuv420p"
        s.time_base = Fraction(1, 1000)
        s.codec_context.time_base = Fraction(1, 1000)  # keep ms pts exactly as given
        rng = np.random.default_rng(0)
        for i in range(n):
            img = (rng.random((size[1], size[0], 3)) * 40).astype(np.uint8)  # dark noise
            fr = av.VideoFrame.from_ndarray(img, format="rgb24")
            fr.pts = pts[i] if pts is not None else int(i * 1000 / fps)
            fr.time_base = Fraction(1, 1000)
            for p in s.encode(fr):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


# --------------------------------------------------------------------------- video


def test_monotonic_clock():
    c = MonotonicClock()
    assert [c(t) for t in [0, 33, 33, 33, 100, 90]] == [0, 33, 34, 35, 100, 101]
    assert c.n_bumped == 3


@pytest.mark.parametrize("rot, shape", [(0, (2, 3)), (90, (3, 2)), (180, (2, 3)), (270, (3, 2))])
def test_rotate_frame(rot, shape):
    img = np.arange(6).reshape(2, 3)[..., None].repeat(3, axis=2)
    out = rotate_frame(img, rot)
    assert out.shape[:2] == shape
    if rot == 90:  # clockwise: top-left goes to top-right
        assert out[0, -1, 0] == img[0, 0, 0]
    if rot == 270:
        assert out[-1, 0, 0] == img[0, 0, 0]


def test_rotate_frame_rejects_bad_angle():
    with pytest.raises(ValueError):
        rotate_frame(np.zeros((2, 2, 3)), 45)


def test_iter_frames_basic(tmp_path):
    path = tmp_path / "v.mkv"
    write_video(path, n=30, fps=30)
    info = VideoInfo(path="")
    frames = list(iter_frames(path, info=info))
    assert len(frames) == 30 and info.backend == "pyav"
    t = np.array([t for _, t in frames])
    assert np.all(np.diff(t) > 0)
    assert frames[0][0].shape == (120, 160, 3) and frames[0][0].dtype == np.uint8
    assert abs(info.measured_fps - 30) < 1.0


def test_iter_frames_every_nth_and_max_seconds(tmp_path):
    path = tmp_path / "v.mkv"
    write_video(path, n=60, fps=30)
    assert len(list(iter_frames(path, every_nth=3))) == 20
    info = VideoInfo(path="")
    frames = list(iter_frames(path, max_seconds=1.0, info=info))
    assert frames[-1][1] - frames[0][1] <= 1000
    assert 29 <= len(frames) <= 31


def test_iter_frames_opencv_fallback(tmp_path):
    path = tmp_path / "v.mkv"
    write_video(path, n=10)
    info = VideoInfo(path="")
    frames = list(iter_frames(path, backend="opencv", info=info))
    assert len(frames) == 10 and info.backend == "opencv"
    assert np.all(np.diff([t for _, t in frames]) > 0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_rotation_from_display_matrix(tmp_path):
    base, rot = tmp_path / "b.mp4", tmp_path / "r.mp4"
    write_video(base, n=3, size=(160, 120))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(base),
                    "-c", "copy", str(rot)], check=True)
    info = VideoInfo(path="")
    rgb, _ = next(iter_frames(rot, info=info))
    assert info.rotation == 270 and info.rotation_source == "display_matrix"
    assert rgb.shape == (160, 120, 3)
    info2 = VideoInfo(path="")
    rgb2, _ = next(iter_frames(rot, rotate=180, info=info2))
    assert info2.rotation == 180 and rgb2.shape == (120, 160, 3)


# --------------------------------------------------------------------------- hand choice


def hand(tip_xy, wrist_xy, label, score=0.9):
    img = np.zeros((21, 3), np.float32)
    img[:, :2] = wrist_xy
    img[8, :2] = tip_xy
    return HandObs(lm_img=img, lm_world=np.zeros((21, 3), np.float32), label=label, score=score)


def two_hand_sequence(n=30, mover_label=1):
    """Right hand on the right side writes (tip moves), left hand on the left stays still."""
    ts = np.arange(n, dtype=np.int64) * 33
    hands = []
    for i in range(n):
        writer = hand((0.7 + 0.01 * np.sin(i), 0.5 + 0.01 * i), (0.7, 0.8), mover_label)
        still = hand((0.3, 0.5), (0.3, 0.8), 1 - mover_label)
        hands.append([still, writer] if i % 2 else [writer, still])  # order changes per frame
    return Detections(ts, hands, 640, 480)


def test_link_tracks_follows_position():
    det = two_hand_sequence()
    assert link_tracks(det) == 2
    for obs in det.hands:
        by_side = {o.lm_img[0, 0] > 0.5: o.track for o in obs}
        assert by_side[True] != by_side[False]
    first = {o.lm_img[0, 0] > 0.5: o.track for o in det.hands[0]}
    assert all({o.lm_img[0, 0] > 0.5: o.track for o in obs} == first for obs in det.hands)


def test_choose_moving_hand_not_label():
    det = two_hand_sequence(mover_label=0)  # writer labelled Left, fallback says Right
    link_tracks(det)
    chosen = choose_writing_hand(det, window_ms=500, fallback_label=1)
    picked = [obs[i] for obs, i in zip(det.hands, chosen, strict=True)]
    assert all(o.lm_img[0, 0] > 0.5 for o in picked[3:])  # after a few frames of motion


def test_fallback_label_when_still():
    ts = np.arange(5, dtype=np.int64) * 33
    hands = [[hand((0.3, 0.5), (0.3, 0.8), 0), hand((0.7, 0.5), (0.7, 0.8), 1)] for _ in ts]
    det = Detections(ts, hands, 640, 480)
    link_tracks(det)
    assert choose_writing_hand(det, 500, fallback_label=1) == [1] * 5
    det2 = Detections(ts, [list(h) for h in hands], 640, 480)
    link_tracks(det2)
    assert choose_writing_hand(det2, 500, fallback_label=0) == [0] * 5


def test_no_hand_gives_minus_one():
    det = Detections(np.arange(3, dtype=np.int64), [[], [], []], 640, 480)
    link_tracks(det)
    assert choose_writing_hand(det, 500, 1) == [-1, -1, -1]


@pytest.mark.parametrize(
    "labels, setting, expected",
    [
        ([1] * 10, "auto", False),
        ([0] * 10, "auto", True),
        ([0] * 8 + [1] * 2, "auto", False),   # 80% is not > 80%
        ([0] * 9 + [1] * 1, "auto", True),
        ([-1] * 5, "auto", False),
        ([1] * 10, True, True),
        ([0] * 10, False, False),
        ([0] * 10, "false", False),
    ],
)
def test_decide_mirroring(labels, setting, expected):
    mirrored, info = decide_mirroring(np.array(labels), "Right", setting, 0.8)
    assert mirrored is expected
    assert "reason" in info


def test_select_and_build_mirrored_left_label():
    det = two_hand_sequence(mover_label=0)
    cfg = load_config()
    lm, summary = select_and_build(det, cfg, {"source": "synthetic"})
    validate_landmarks(lm)
    assert summary["mirrored"] is True
    assert summary["writing_hand_real"] == "Right"
    assert lm.meta["mirrored"] is True
    assert lm.present.all()


# --------------------------------------------------------------------------- end to end


@pytest.mark.skipif(not MODEL.exists(), reason="needs models/hand_landmarker.task")
def test_extract_synthetic_video_without_hand(tmp_path):
    from airwrite.extract import extract_video

    path = tmp_path / "nohand.mkv"
    write_video(path, n=10)  # repeated timestamps are covered by test_monotonic_clock
    cfg = load_config()
    out, summary = extract_video(path, cfg, tmp_path / "lm")
    lm = load_landmarks(out)
    assert out.name == "nohand.npz"
    assert len(lm) == summary["frames"] == 10
    assert not lm.present.any()
    assert np.all(np.diff(lm.t_ms) > 0)
    assert np.all(lm.handedness == -1)
    assert lm.meta["mirrored"] is False
    assert lm.meta["mediapipe_version"] == "0.10.32"
    assert len(lm.meta["model_sha256"]) == 64
    assert list(lm.frame_size) == [160, 120]


def test_dedupe_drops_overlapping_duplicate():
    from airwrite.tracking.hands import dedupe_hands

    def box_hand(x0, label, score):
        img = np.zeros((21, 3), np.float32)
        img[:, 0] = np.linspace(x0, x0 + 0.2, 21)
        img[:, 1] = np.linspace(0.5, 0.8, 21)
        return HandObs(lm_img=img, lm_world=np.zeros((21, 3), np.float32), label=label,
                       score=score)

    ts = np.arange(3, dtype=np.int64) * 33
    det = Detections(ts, [
        [box_hand(0.40, 1, 0.99)],
        [box_hand(0.41, 0, 0.99), box_hand(0.402, 1, 0.80)],  # duplicate; 2nd is closer to prev
        [box_hand(0.40, 1, 0.99), box_hand(0.70, 0, 0.99)],   # two real hands, no overlap
    ], 640, 480)
    assert dedupe_hands(det, 0.5) == 1
    assert [len(h) for h in det.hands] == [1, 1, 2]
    assert det.hands[1][0].label == 1  # kept the one continuing the previous hand


def test_dedupe_by_wrist_distance_but_keeps_two_real_hands():
    from airwrite.tracking.hands import dedupe_hands

    def h(wx, tipx, label):
        img = np.zeros((21, 3), np.float32)
        img[:, :2] = (wx, 0.8)
        img[9, :2] = (wx, 0.6)          # hand size 0.2 * 480 = 96 px
        img[8, :2] = (tipx, 0.3)        # boxes differ a lot (low IoU)
        return HandObs(lm_img=img, lm_world=np.zeros((21, 3), np.float32), label=label, score=0.9)

    ts = np.arange(2, dtype=np.int64)
    det = Detections(ts, [
        [h(0.50, 0.40, 1), h(0.52, 0.65, 0)],   # wrists 12.8 px apart -> one hand
        [h(0.30, 0.25, 0), h(0.70, 0.75, 1)],   # wrists 256 px apart -> two hands
    ], 640, 480)
    assert dedupe_hands(det, iou_threshold=0.5, wrist_threshold=0.5) == 1
    assert [len(x) for x in det.hands] == [1, 2]


def test_retime_nominal_and_auto(tmp_path):
    from airwrite.tracking.video import resolve_retime

    path = tmp_path / "v.mkv"
    write_video(path, n=10, fps=30, pts=[int(i * 29.7) for i in range(10)])  # fast clock
    info = VideoInfo(path="")
    t = [t for _, t in iter_frames(path, retime="nominal", info=info)]
    assert t == [round(i * 1000 / 30) for i in range(10)] and info.retime == "nominal"
    info = VideoInfo(path="")
    t = [t for _, t in iter_frames(path, retime="auto", info=info)]
    assert info.retime == "none" and t[1] - t[0] in (29, 30)  # not a known bad encoder
    assert resolve_retime("auto", "Guvcview Muxer-2014.04") == "nominal"
    assert resolve_retime("auto", "Lavf63.1.102") == "none"
    with pytest.raises(ValueError):
        resolve_retime("sometimes", "")
