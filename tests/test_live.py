from pathlib import Path

import numpy as np
import pytest

from airwrite.config import load_config, resolve_path
from airwrite.ink.segment import trim_sample
from airwrite.io.schemas import load_landmarks
from airwrite.live.app import WordBuffer, WordSegmenter
from airwrite.tracking.hands import HandObs

NPZ = sorted(Path(resolve_path("data/landmarks")).glob("w01_00[0-9][0-9].npz"))[:5]


@pytest.mark.skipif(not NPZ, reason="no recorded landmarks on this machine")
@pytest.mark.parametrize("npz", NPZ, ids=lambda p: p.stem)
def test_streaming_builder_matches_offline(npz):
    cfg = load_config()
    lm = load_landmarks(npz)
    offline = trim_sample(lm, cfg, "x", "w", "")
    buf = WordBuffer(cfg, int(lm.frame_size[0]), int(lm.frame_size[1]), dict(lm.meta))
    buf.start()
    for i in range(len(lm)):   # frame by frame, as the live tracker callback does
        obs = [HandObs(lm.lm_img[i], lm.lm_world[i], int(lm.handedness[i]),
                       float(lm.handedness_score[i]))] if lm.present[i] else []
        buf.add(int(lm.t_ms[i]), obs)
    live = buf.sample("x")
    if offline is None:
        assert live is None
        return
    np.testing.assert_allclose(np.asarray(live.points), np.asarray(offline.points), atol=1e-4)


def test_word_segmenter():
    seg = WordSegmenter(stop_ms=700, min_active_ms=300)
    evs = [seg.observe(t, 100 <= t < 600) for t in range(0, 1500, 50)]
    assert evs.count("start") == 1 and evs.count("end") == 1
    assert evs.index("end") * 50 >= 550 + 700
    seg = WordSegmenter(stop_ms=700, min_active_ms=300)
    evs = [seg.observe(t, 100 <= t < 200) for t in range(0, 1200, 50)]   # too short
    assert "cancel" in evs and "end" not in evs


def test_word_buffer_preroll():
    cfg = load_config()
    buf = WordBuffer(cfg, 1280, 720, preroll_ms=500)
    for t in range(0, 2000, 50):
        buf.add(t, [])
    assert buf.t[-1] - buf.t[0] <= 500
    buf.start()
    for t in range(2000, 3000, 50):
        buf.add(t, [])
    assert buf.t[0] >= 1450 and buf.t[-1] == 2950


def test_backdate_trace():
    from airwrite.ink.gesture import HandState
    from airwrite.live.app import backdate_trace

    W, H = int(HandState.WRITE), int(HandState.HOVER)
    bends = [30] * 8 + [40, 60, 80, 100]
    tr = [[0.0, 0.0, W, 50.0 * i, b] for i, b in enumerate(bends)] + [[0.0, 0.0, H, 600.0, 120]]
    backdate_trace(tr, 400, 2.0)
    assert [p[2] for p in tr] == [W] * 8 + [H] * 5
