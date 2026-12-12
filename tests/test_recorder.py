import json

import numpy as np
import pytest

from airwrite.config import resolve_path
from airwrite.data.prompts import build_prompts, read_list, shuffle_for_writer
from airwrite.data.recorder import (
    META_KEYS,
    SampleWriter,
    Session,
    next_index,
    sample_paths,
    write_meta,
)
from airwrite.data.validate import check_dataset, dropped_frames

# --------------------------------------------------------------------------- prompts


def test_source_lists_are_valid():
    w = read_list(resolve_path("prompts/source_words.txt"))
    s = read_list(resolve_path("prompts/source_sentences.txt"))
    assert len(w) > 200 and len(s) >= 20


def test_read_list_rejects_bad_chars(tmp_path):
    p = tmp_path / "w.txt"
    p.write_text("# c\nhello\nHello\nbad1\n")
    with pytest.raises(ValueError, match="bad1"):
        read_list(p)


def test_build_prompts_coverage():
    w = read_list(resolve_path("prompts/source_words.txt"))
    s = read_list(resolve_path("prompts/source_sentences.txt"))
    items, st = build_prompts(w, s, min_letter=20, seed=0)
    assert not st["letters_below_min"] and not st["bigrams_below_min"]
    assert 0.1 <= st["n_sentences"] / st["n_items"] <= 0.25
    assert build_prompts(w, s, seed=0)[0] == items  # deterministic


def test_shuffle_per_writer():
    items = [str(i) for i in range(50)]
    a, b = shuffle_for_writer(items, "w01"), shuffle_for_writer(items, "w02")
    assert sorted(a) == sorted(items) and a != b and a == shuffle_for_writer(items, "w01")


# --------------------------------------------------------------------------- session keys


def test_session_flow():
    s = Session(["a", "b", "c"], countdown_ms=3000)
    assert s.key(" ", 0) == [] and s.state == "countdown"
    assert s.tick(2999) == []
    assert s.tick(3000) == [("start",)] and s.state == "recording"
    assert s.key("n", 3500) == []           # ignored while recording
    assert s.key(" ", 5000) == [("stop",)]  # saved "a"
    assert s.prompt == "b" and s.saved == [0]
    assert s.key("x", 5100) == [("flag_last", "bad")]
    assert s.key("r", 5200) == [("delete_last",)] and s.prompt == "a"
    assert s.key("n", 5300) == [] and s.prompt == "b" and s.skipped == [0]
    s.key(" ", 6000)
    assert s.key(" ", 6100) == [] and s.state == "idle"  # cancel countdown
    s.key(" ", 7000)
    s.tick(10000)
    assert s.key("q", 11000) == [("stop",), ("quit",)]
    assert s.saved == [1]


# --------------------------------------------------------------------------- files


def _meta(vid, n):
    return {"id": vid.stem, "writer": "t01", "label": "hi", "mode": "gesture", "camera": "x",
            "resolution": [64, 48], "measured_fps": 30.0, "n_frames": n, "duration_ms": 1.0,
            "dominant_hand": "Right", "flags": [], "consent_id": "T", "prompt_index": 0,
            "started_at": "now", "video": vid.name, "recorder_version": 1}


def test_writer_validator_roundtrip(tmp_path):
    root = tmp_path / "rec"
    assert next_index(root, "t01") == 0
    gap = np.r_[np.arange(10) * 33, 400 + np.arange(20) * 33]
    for i, ts in enumerate([np.arange(30) * 33, gap]):
        vid, js = sample_paths(root, "t01", i)
        w = SampleWriter(vid, 64, 48)
        for t in ts:
            w.write(np.zeros((48, 64, 3), np.uint8), int(t))
        st = w.close()
        assert st["n_frames"] == 30
        write_meta(js, _meta(vid, 30))
    assert next_index(root, "t01") == 2
    (root / "t01" / "t01_0009.mkv").write_bytes(b"")  # orphan
    rep = check_dataset(root)
    assert rep["n_samples"] == 2 and rep["n_with_problems"] == 0
    assert rep["orphan_videos"]
    dropped = {r["id"]: r["dropped"] for r in rep["samples"]}
    assert dropped["t01_0000"] == 0 and dropped["t01_0001"] == 2  # 400 - 297 = 103 ms ~ 3 steps


def test_validator_reports_missing_video_and_keys(tmp_path):
    d = tmp_path / "rec" / "t01"
    d.mkdir(parents=True)
    (d / "t01_0000.json").write_text(json.dumps({"writer": "t01", "video": "t01_0000.mkv"}))
    rep = check_dataset(tmp_path / "rec")
    probs = rep["samples"][0]["problems"]
    assert any("missing" in p for p in probs) and any("video missing" in p for p in probs)


def test_write_meta_requires_keys(tmp_path):
    with pytest.raises(ValueError):
        write_meta(tmp_path / "m.json", {"id": "x"})
    assert set(META_KEYS) <= set(_meta(tmp_path / "a.mkv", 1))


def test_dropped_frames():
    assert dropped_frames(np.arange(10) * 33.0) == (0, 33.0)
    n, mx = dropped_frames(np.r_[0, 33, 66, 165, 198, 231.0])
    assert n == 2 and mx == 99


def _run(s, timeline, step=33):
    """timeline: list of (duration_ms, active). Returns [(time, action)]."""
    out, now = [], 0.0
    for dur, active in timeline:
        end = now + dur
        while now < end:
            for act in s.tick(now) + s.observe(now, active):
                out.append((now, act[0]))
            now += step
    return out


def test_auto_stop_after_idle_and_next_countdown():
    s = Session(["cat", "dog", "hi you"], countdown_ms=1000, auto_stop_ms=1000,
                auto_stop_sentence_ms=3000, min_active_ms=300)
    s.key(" ", 0)
    acts = _run(s, [(1000, False), (800, True), (200, False), (300, True), (1200, False)])
    names = [a for _, a in acts]
    assert names == ["start", "stop"]          # 0.2 s letter lift does not stop it
    t_stop = acts[1][0]
    assert 3300 - 100 <= t_stop <= 3300 + 100  # ~1 s after the last activity (~2.3 s)
    assert s.saved == [0] and s.state == "countdown" and s.prompt == "dog"


def test_auto_stop_needs_some_writing_first():
    s = Session(["cat"], countdown_ms=0, auto_stop_ms=1000, min_active_ms=300)
    s.key(" ", 0)
    acts = _run(s, [(5000, False), (100, True), (2000, False)])
    assert [a for _, a in acts] == ["start"]   # idle start and a 0.1 s blip never stop it
    assert s.state == "recording"


def test_sentence_prompt_waits_longer():
    s = Session(["hi you"], countdown_ms=0, auto_stop_ms=1000, auto_stop_sentence_ms=3000)
    s.key(" ", 0)
    acts = _run(s, [(600, True), (2000, False), (600, True), (3200, False)])
    assert [a for _, a in acts] == ["start", "stop"]  # the 2 s word gap does not stop it
    assert s.finished and s.state == "idle"           # last prompt: no next countdown


def test_keys_during_countdown_pause_auto_flow():
    s = Session(["a", "b", "c"], countdown_ms=1000, auto_stop_ms=1000)
    s.key(" ", 0)
    _run(s, [(1000, False), (500, True), (1100, False)])
    assert s.state == "countdown" and s.saved == [0]
    assert s.key("r", 3000) == [("delete_last",)]
    assert s.state == "idle" and s.prompt == "a"
    assert s.tick(10000) == []                 # stays paused until SPACE


def test_auto_stop_off_by_default():
    s = Session(["a"], countdown_ms=0)
    s.key(" ", 0)
    assert [a for _, a in _run(s, [(500, True), (5000, False)])] == ["start"]
