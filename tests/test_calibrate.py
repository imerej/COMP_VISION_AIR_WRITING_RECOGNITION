import numpy as np

from airwrite.ink.calibrate import propose, two_means
from airwrite.ink.gesture import HandState


def test_two_means_splits_bimodal():
    x = np.r_[np.full(50, 30.0), np.full(30, 150.0), np.nan]
    lab = two_means(x)
    assert (lab[:50] == 0).all() and (lab[50:80] == 1).all() and lab[80] == -1


def test_propose_with_labels_separates_groups():
    rng = np.random.default_rng(0)
    w = rng.normal(35, 10, 300)
    h = rng.normal(150, 10, 200)
    bends = np.zeros((500, 4))
    bends[:, 0] = np.r_[w, h]
    bends[:, 1:] = 150
    labels = np.r_[np.full(300, HandState.WRITE), np.full(200, HandState.HOVER)]
    p = propose(bends, labels)
    assert w.max() < p["theta_curl"] < np.percentile(h, 10)
    assert p["theta_ext"] <= p["theta_curl"] - 15
    assert p["write_frames_above_curl"] == 0
    assert not p["warnings"]


def test_propose_warns_on_overlap_and_palm():
    rng = np.random.default_rng(1)
    bends = np.zeros((300, 4))
    bends[:, 0] = np.r_[rng.normal(60, 20, 150), rng.normal(80, 20, 100), np.full(50, 20.0)]
    bends[:, 1:] = 150
    labels = np.r_[np.full(150, HandState.WRITE), np.full(100, HandState.HOVER),
                   np.full(50, HandState.PALM)]
    p = propose(bends, labels)
    assert any("overlap" in w for w in p["warnings"])
    assert any("PALM" in w for w in p["warnings"])


def test_propose_without_labels():
    bends = np.zeros((100, 4))
    bends[:, 0] = np.r_[np.linspace(20, 60, 70), np.linspace(130, 170, 30)]
    p = propose(bends, None)
    assert p["source"].startswith("2-means")
    assert 60 < p["theta_curl"] < 135
