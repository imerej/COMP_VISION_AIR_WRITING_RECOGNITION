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
    tr = [[0.0, 0.0, W, 50.0 * i, b, False] for i, b in enumerate(bends)]
    tr.append([0.0, 0.0, H, 600.0, 120, False])
    backdate_trace(tr, 400, 2.0)
    assert [p[2] for p in tr] == [W] * 8 + [H] * 5


def _hand(x, y, label=1, score=0.9):
    img = np.zeros((21, 3), np.float32)
    img[:, 0], img[:, 1] = x, y
    img[9, 1] = y - 0.1          # wrist -> middle knuckle = 0.1 of the frame height
    return HandObs(img, np.zeros((21, 3), np.float32), label, score)


def test_tip_continuity_picks_nearest_hand_and_rejects_jumps():
    from airwrite.live.app import TipContinuity

    size = (1000, 1000)            # hand length = 100 px
    tc = TipContinuity(v_max=20.0, hold_ms=100.0, dominant=1)
    a, far = _hand(0.5, 0.5), _hand(0.9, 0.9, label=0, score=0.99)
    assert tc.pick([far, a], size) is a                     # no history: dominant hand
    assert tc.accept(a, 0.0, size) == "restart"
    near = _hand(0.51, 0.5)
    assert tc.pick([far, near], size) is near                # closest to the last point
    assert tc.accept(near, 33.0, size) == "ok"               # 0.1 hand / 33 ms = 3 hu/s
    assert tc.accept(_hand(0.8, 0.5), 66.0, size) == "reject"   # 3 hands in 33 ms
    assert tc.accept(_hand(0.95, 0.5), 200.0, size) == "restart"  # held too long: restart
