import json

import numpy as np
import pytest

from airwrite.io.schemas import (
    InkSample,
    Landmarks,
    SchemaError,
    load_ink,
    load_landmarks,
    save_ink,
    save_landmarks,
    validate_ink,
    validate_landmarks,
)


def make_landmarks(n=10, hand_frames=(2, 3, 4)):
    lm = Landmarks.empty(n, 1280, 720, meta={"source": "x.mp4", "mirrored": False})
    lm.t_ms = np.arange(n, dtype=np.int64) * 33
    rng = np.random.default_rng(0)
    for i in hand_frames:
        lm.present[i] = True
        lm.handedness[i] = 1
        lm.handedness_score[i] = 0.97
        lm.lm_img[i] = rng.random((21, 3), dtype=np.float32)
        lm.lm_world[i] = rng.random((21, 3), dtype=np.float32) * 0.1
    return lm


def make_ink():
    return InkSample(
        id="w03_0042", writer="w03", label="hello", source="own", mode="gesture", units="hand",
        points=[[0.0, 0.0, 0, 1], [0.04, 0.01, 33, 1], [0.21, -0.3, 400, 0]],
        meta={"video_id": "w03_s012", "t0_ms": 120345, "flags": []},
    )


# ------------------------------------------------------------------ landmarks


def test_landmarks_roundtrip(tmp_path):
    lm = make_landmarks()
    path = save_landmarks(lm, tmp_path / "v.npz")
    back = load_landmarks(path)
    for key in ("t_ms", "present", "handedness", "handedness_score", "frame_size"):
        np.testing.assert_array_equal(getattr(back, key), getattr(lm, key))
        assert getattr(back, key).dtype == getattr(lm, key).dtype
    np.testing.assert_array_equal(back.lm_img, lm.lm_img)  # NaNs compare equal here
    np.testing.assert_array_equal(back.lm_world, lm.lm_world)
    assert back.meta["source"] == "x.mp4"
    assert back.meta["schema_version"] == 1


def test_landmarks_empty_is_valid():
    validate_landmarks(Landmarks.empty(5, 640, 480))


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda lm: setattr(lm, "t_ms", np.array([0, 33, 33, 99, 132, 165, 198, 231, 264, 297])),
         "strictly increasing"),
        (lambda lm: setattr(lm, "t_ms", lm.t_ms.astype(np.int32)), "dtype"),
        (lambda lm: lm.lm_img.__setitem__((0, 0, 0), 0.5), "NaN where present is False"),
        (lambda lm: lm.lm_world.__setitem__((2, 0, 0), np.nan), "finite where present"),
        (lambda lm: lm.handedness.__setitem__(0, 1), "-1 where present is False"),
        (lambda lm: lm.handedness.__setitem__(2, -1), "0 or 1 where present"),
        (lambda lm: setattr(lm, "lm_img", lm.lm_img[:, :20]), "shape"),
        (lambda lm: setattr(lm, "frame_size", np.array([0, 720], dtype=np.int32)), "frame_size"),
    ],
)
def test_landmarks_invalid(mutate, msg):
    lm = make_landmarks()
    mutate(lm)
    with pytest.raises(SchemaError, match=msg):
        validate_landmarks(lm)


# ------------------------------------------------------------------ ink


def test_ink_roundtrip(tmp_path):
    a, b = make_ink(), make_ink()
    b.id = "w03_0043"
    path = save_ink([a, b], tmp_path / "s.jsonl")
    back = load_ink(path)
    assert [s.to_dict() for s in back] == [a.to_dict(), b.to_dict()]
    # one compact JSON object per line
    lines = path.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["label"] == "hello"


def test_ink_append(tmp_path):
    path = tmp_path / "s.jsonl"
    save_ink([make_ink()], path)
    save_ink([make_ink()], path, append=True)
    assert len(load_ink(path)) == 2


def test_ink_properties():
    s = make_ink()
    assert s.n_points == 3
    assert s.duration_ms == 400
    strokes = s.strokes()
    assert len(strokes) == 1 and strokes[0].shape == (2, 4)


def test_strokes_split_on_hover():
    s = make_ink()
    s.points = [[0, 0, 0, 1], [1, 0, 10, 1], [2, 0, 20, 0], [3, 0, 30, 1], [4, 0, 40, 1]]
    assert [len(x) for x in s.strokes()] == [2, 2]


@pytest.mark.parametrize(
    "field, value, msg",
    [
        ("source", "camera", "source"),
        ("mode", "pen", "mode"),
        ("units", "cm", "units"),
        ("points", [], "non-empty"),
        ("points", [[0, 0, 0]], r"\[x, y, t_ms, pen\]"),
        ("points", [[0, 0, 5, 1]], "start at 0"),
        ("points", [[0, 0, 0, 1], [1, 1, -1, 1]], "decrease"),
        ("points", [[0, 0, 0, 2]], "pen"),
        ("points", [[0, float("nan"), 0, 1]], "finite"),
    ],
)
def test_ink_invalid(field, value, msg):
    s = make_ink()
    setattr(s, field, value)
    with pytest.raises(SchemaError, match=msg):
        validate_ink(s)


def test_ink_bad_line_reports_location(tmp_path):
    path = tmp_path / "bad.jsonl"
    d = make_ink().to_dict()
    d["source"] = "nope"
    path.write_text(json.dumps(d) + "\n")
    with pytest.raises(SchemaError, match="bad.jsonl:1"):
        load_ink(path)


def test_ink_unknown_key():
    d = make_ink().to_dict()
    d["extra"] = 1
    with pytest.raises(SchemaError, match="unknown keys"):
        InkSample.from_dict(d)
