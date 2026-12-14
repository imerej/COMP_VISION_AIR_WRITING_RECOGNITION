import copy

import numpy as np
import pytest

from airwrite.config import load_config
from airwrite.ink.gesture import (
    HandState,
    debounce,
    extended_flags,
    finger_bends,
    raw_states,
)
from airwrite.ink.segment import pen_track, segment_words
from airwrite.io.schemas import Landmarks, validate_ink

CFG = load_config()
W_PX, H_PX = 1280, 720
STEP = 33


def finger_chain(bend_deg, base, direction=(0.0, -1.0), seg=0.025):
    """4 points MCP, PIP, DIP, TIP in the x-y plane with total bend ``bend_deg``."""
    pts = [np.asarray(base, dtype=float)]
    ang = np.arctan2(direction[1], direction[0])
    for k in range(3):
        if k > 0:
            ang += np.radians(bend_deg / 2)
        pts.append(pts[-1] + seg * np.array([np.cos(ang), np.sin(ang)]))
    return np.array([[p[0], p[1], 0.0] for p in pts])


def world_hand(bends):
    """[21, 3] world landmarks with bends (index, middle, ring, pinky)."""
    w = np.zeros((21, 3))
    w[0] = (0.0, 0.08, 0.0)
    for j, m in enumerate((5, 9, 13, 17)):
        w[m:m + 4] = finger_chain(bends[j], base=(-0.03 + 0.02 * j, 0.0))
    w[1:5] = finger_chain(30, base=(-0.05, 0.05), direction=(-1.0, -1.0))
    return w


def make_lm(index_bends, tip_px=None, knuckle_px=(640, 400), others=150.0, present=None):
    """Hand with a fixed knuckle; the index tip moves to ``tip_px`` per frame (image)."""
    n = len(index_bends)
    lm = Landmarks.empty(n, W_PX, H_PX, meta={"video_id": "syn", "mirrored": True})
    lm.t_ms = np.arange(n, dtype=np.int64) * STEP
    present = np.ones(n, bool) if present is None else present
    for i in range(n):
        if not present[i]:
            continue
        o = others[i] if np.ndim(others) else others
        lm.lm_world[i] = world_hand([index_bends[i], o, o, o])
        img = np.zeros((21, 3))
        img[:, :2] = (knuckle_px[0] / W_PX, 0.75)
        img[0, :2] = (knuckle_px[0] / W_PX, (knuckle_px[1] + 100) / H_PX)  # wrist
        img[9, :2] = (knuckle_px[0] / W_PX, knuckle_px[1] / H_PX)          # hand size 100 px
        img[5, :2] = (knuckle_px[0] / W_PX, knuckle_px[1] / H_PX)
        tp = tip_px[i] if tip_px is not None else (knuckle_px[0], knuckle_px[1] - 80)
        img[8, :2] = (tp[0] / W_PX, tp[1] / H_PX)
        lm.lm_img[i] = img
        lm.present[i], lm.handedness[i], lm.handedness_score[i] = True, 1, 0.9
    return lm


# --------------------------------------------------------------------------- bends, states


def test_finger_bends_measures_chain():
    w = world_hand([0, 45, 90, 160])[None]
    np.testing.assert_allclose(finger_bends(w)[0], [0, 45, 90, 160], atol=1e-6)


def test_hysteresis():
    b = np.array([[20], [60], [79], [85], [60], [41], [39], [60]], dtype=float)
    ext = extended_flags(b, 40, 80)[:, 0]
    # starts extended (20 < mid); stays through 60, 79; curls at 85; stays curled to 41;
    # extends at 39; stays at 60
    assert ext.tolist() == [True, True, True, False, False, False, True, True]


def test_hysteresis_nan_keeps_previous():
    b = np.array([[20], [np.nan], [np.nan], [90], [np.nan]], dtype=float)
    assert extended_flags(b, 40, 80)[:, 0].tolist() == [True, True, True, False, False]


def test_raw_states():
    ext = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], bool)
    present = np.array([1, 1, 1, 1, 0], bool)
    s = raw_states(present, ext)
    assert s.tolist() == [HandState.WRITE, HandState.HOVER, HandState.PALM, -1, HandState.NONE]


def test_debounce_hold_time():
    W, H = HandState.WRITE, HandState.HOVER
    raw = np.array([W] * 5 + [H] * 2 + [W] * 5 + [H] * 4 + [W] * 3, dtype=np.int8)
    t = np.arange(len(raw)) * 33
    out = debounce(raw, t, 80)
    # 2-frame HOVER blip (33 ms apart) is ignored; 4-frame HOVER (99 ms) is taken and
    # back-dated to its first frame
    assert (out[:12] == W).all()
    assert (out[12:16] == H).all()
    assert (out[16:] == W).all() or (out[16:] == H).all()  # 3-frame W at the end: 66 ms < 80
    assert (out[16:] == H).all()


def test_debounce_none_is_immediate():
    W = HandState.WRITE
    raw = np.array([W, W, HandState.NONE, W, W, W], dtype=np.int8)
    out = debounce(raw, np.arange(6) * 33, 80)
    assert out[2] == HandState.NONE and out[3] == W  # re-entry from NONE is immediate


# --------------------------------------------------------------------------- pen track


def test_curl_without_moving_hand_makes_no_stroke():
    """Write in place, curl (tip drops toward the palm), re-extend: no spurious ink."""
    n = 90
    bends = np.r_[np.full(30, 20.0), np.full(30, 150.0), np.full(30, 20.0)]
    tip = np.array([(640, 320)] * n, dtype=float)
    tip[30:60] = (640, 390)  # curled tip sits near the palm
    tip[28:32] = [(640, 330), (640, 350), (640, 370), (640, 385)]  # the curl motion itself
    tip[58:62] = [(640, 385), (640, 370), (640, 350), (640, 330)]
    lm = make_lm(bends, tip)
    pt = pen_track(lm, CFG)
    ink = pt.xy[(pt.pen == 1) & pt.keep]
    hover = pt.xy[(pt.pen == 0) & pt.keep]
    # hand units: 100 px; ink stays at the written point, hover follows the knuckle + offset
    assert np.ptp(ink, axis=0).max() < 0.05
    assert np.ptp(hover, axis=0).max() < 0.05
    assert np.linalg.norm(hover.mean(0) - ink.mean(0)) < 0.05
    # frames around both switches are dropped
    assert not pt.keep[30] and not pt.keep[60]


def test_hover_follows_knuckle_with_offset():
    n = 60
    bends = np.r_[np.full(20, 20.0), np.full(40, 150.0)]
    knuckle = 640.0
    lm = make_lm(bends, None, knuckle_px=(knuckle, 400))
    # move the whole hand right by 2 px per frame during hover
    for i in range(20, n):
        lm.lm_img[i, :, 0] += 2.0 * (i - 20) / W_PX
    pt = pen_track(lm, CFG)
    hov = np.flatnonzero((pt.pen == 0) & pt.keep)
    dx = np.diff(pt.xy[hov, 0])
    assert np.all(dx > 0)  # hover moves with the hand (writer view, mirrored video)


# --------------------------------------------------------------------------- segmentation


def words_cfg(**seg):
    c = copy.deepcopy(CFG)
    c["segment"].update(seg)
    return c


def test_hover_held_ends_word_even_while_moving():
    # word, 1.2 s closed hand moving fast to the right, word
    n_w, n_h = 40, 36
    bends = np.r_[np.full(n_w, 20.0), np.full(n_h, 150.0), np.full(n_w, 20.0)]
    n = len(bends)
    x = np.r_[640 + 3 * np.sin(np.arange(n_w) / 3) * 10, np.linspace(640, 900, n_h),
              900 + 3 * np.sin(np.arange(n_w) / 3) * 10]
    tip = np.stack([x, np.full(n, 320.0)], axis=1)
    lm = make_lm(bends, tip, knuckle_px=(640, 400))
    for i in range(n):
        lm.lm_img[i, :, 0] += (x[i] - 640) / W_PX  # the whole hand moves with the tip
        lm.lm_img[i, 8, 0] = x[i] / W_PX
    samples, stats = segment_words(lm, CFG, label="ab cd")
    assert stats["n_words"] == 2 and stats["boundary_causes"]["hover"] >= 1
    assert [s.label for s in samples] == ["ab", "cd"]
    # a short hover (a letter lift) does not end the word
    samples2, stats2 = segment_words(lm, words_cfg(word_hover_s=2.0))
    assert stats2["n_words"] == 1


def test_pause_ends_word_in_connected_mode():
    n = 120
    x = np.r_[np.linspace(600, 700, 40), np.full(40, 700.0), np.linspace(700, 800, 40)]
    tip = np.stack([x, 320 + 20 * np.sin(np.arange(n) / 2)], axis=1)
    tip[40:80, 1] = 320.0  # still
    c = words_cfg()
    c["ink"]["mode"] = "connected"
    samples, stats = segment_words(make_lm(np.full(n, 20.0), tip), c)
    assert stats["n_words"] == 2 and stats["boundary_causes"]["pause"] >= 1
    for s in samples:
        assert all(p[3] == 1 for p in s.points)


def test_trimming_keeps_pen_flags_and_valid_samples():
    bends = np.r_[np.full(10, 150.0), np.full(40, 20.0), np.full(8, 150.0), np.full(40, 20.0),
                  np.full(10, 150.0)]
    n = len(bends)
    tip = np.stack([np.linspace(500, 800, n), 320 + 30 * np.sin(np.arange(n) / 3)], axis=1)
    lm = make_lm(bends, tip)
    for i in range(n):
        lm.lm_img[i, :, 0] += (tip[i, 0] - 640) / W_PX
        lm.lm_img[i, 8, :2] = tip[i] / (W_PX, H_PX)
    samples, stats = segment_words(lm, CFG)
    assert stats["n_words"] == 1  # the 8-frame lift (~260 ms) is a letter lift, not a word end
    s = samples[0]
    validate_ink(s)
    pen = [p[3] for p in s.points]
    assert pen[0] == 1 and pen[-1] == 1          # trimmed to first/last pen-down point
    assert 0 in pen                              # the inner lift is kept as hover
    assert len(s.strokes()) == 2


def test_line_break_on_absence():
    n = 100
    present = np.ones(n, bool)
    present[40:75] = False  # 35 frames ~ 1.15 s absent
    bends = np.full(n, 20.0)
    tip = np.stack([np.linspace(500, 800, n), 320 + 30 * np.sin(np.arange(n) / 3)], axis=1)
    samples, stats = segment_words(make_lm(bends, tip, present=present), CFG)
    assert stats["n_words"] == 2
    assert [s.meta["line"] for s in samples] == [0, 1]


@pytest.mark.parametrize("label, n_words, expect_labels", [("one", 1, ["one"]),
                                                          ("one two", 1, [""])])
def test_labels_only_when_counts_match(label, n_words, expect_labels):
    n = 40
    tip = np.stack([np.linspace(500, 700, n), 320 + 30 * np.sin(np.arange(n) / 3)], axis=1)
    samples, stats = segment_words(make_lm(np.full(n, 20.0), tip), CFG, label=label)
    assert [s.label for s in samples] == expect_labels
    if expect_labels == [""]:
        assert "label_count_mismatch" in samples[0].meta["flags"]


def test_streaming_tracker_matches_offline_up_to_hold_lag():
    from airwrite.ink.gesture import GestureTracker, HandState, hand_states
    from airwrite.io.schemas import Landmarks

    rng = np.random.default_rng(3)
    # alternate WRITE (index straight) and HOVER (index curled) with noisy bends, gaps of NONE
    plan = [("w", 40), ("h", 25), ("w", 3), ("h", 20), ("none", 5), ("w", 30), ("p", 15)]
    worlds, present = [], []
    for kind, n in plan:
        for _ in range(n):
            if kind == "none":
                worlds.append(np.zeros((21, 3)))
                present.append(False)
                continue
            curl = {"w": [0, 1, 1, 1], "h": [1, 1, 1, 1], "p": [0, 0, 0, 0]}[kind]
            bends = [150.0 if c else 35.0 for c in curl] + rng.normal(0, 12, 4)
            worlds.append(world_hand(bends))
            present.append(True)
    n = len(worlds)
    t = np.arange(n) * 33
    lm = Landmarks.empty(n, 1280, 720)
    lm.t_ms[:] = t
    lm.present[:] = present
    lm.lm_world[:] = np.asarray(worlds, np.float32)
    cfg = {"theta_ext": 71.6, "theta_curl": 106.7, "min_hold_ms": 80}
    offline, _ = hand_states(lm, cfg)
    tr = GestureTracker(cfg)
    live = np.array([tr.update(w if p else None, ti) for w, p, ti in zip(worlds, present, t,
                                                                           strict=True)])
    assert set(np.unique(live)) <= {s.value for s in HandState}
    diff = np.flatnonzero(live != offline)
    # every disagreement is a not-yet-confirmed switch: live catches up within the hold time
    for i in diff:
        later = np.flatnonzero((t > t[i]) & (t <= t[i] + 80 + 33) & (live == offline[i]))
        assert len(later), f"frame {i}: live {live[i]} offline {offline[i]}"
    assert len(diff) < 0.15 * n


def test_backdate_pen_up_moves_switch_to_closing_onset():
    import numpy as np

    from airwrite.ink.gesture import HandState, backdate_pen_up

    t = np.arange(20) * 50.0
    st = np.array([HandState.WRITE] * 12 + [HandState.HOVER] * 8, np.int8)
    bends = np.zeros((20, 4))
    bends[:, 0] = [30] * 8 + [40, 60, 80, 100] + [120] * 8   # closing starts after frame 7
    out = backdate_pen_up(st, bends, t, max_ms=400)
    assert list(out[:8]) == [HandState.WRITE] * 8 and (out[8:] == HandState.HOVER).all()
    assert (backdate_pen_up(st, bends, t, max_ms=0) == st).all()
    short = backdate_pen_up(st, bends, t, max_ms=100)   # window: only the last 100 ms
    assert (short[:11] == HandState.WRITE).all() and (short[11:] == HandState.HOVER).all()


def test_edge_pen_down_ignores_blips():
    import numpy as np

    from airwrite.ink.segment import edge_pen_down

    pen = np.array([1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0])
    assert edge_pen_down(pen, 3) == (3, 10)
    assert edge_pen_down(pen, 0) == (0, 13)
    assert edge_pen_down(np.array([0, 1, 0]), 3) == (1, 1)   # a lone run is kept
