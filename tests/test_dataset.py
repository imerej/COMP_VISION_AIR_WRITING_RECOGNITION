import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from airwrite.config import load_config
from airwrite.data.build import datasheet
from airwrite.data.datasets import CharEncoder, InkDataset, load_samples, pad_collate
from airwrite.data.manifest import (
    make_splits,
    manifest_rows,
    read_manifest,
    split_counts,
    update_splits,
    write_manifest,
    writer_split,
)
from airwrite.io.schemas import InkSample, save_ink
from airwrite.recog.features import feature_stats, ink_features, standardize

LABELS = load_config()["charset"]["labels"]


def sample(i, writer, label="ab", n=20):
    t = np.arange(n) * 30.0
    pen = (np.arange(n) % 7 != 3).astype(int)
    pts = np.stack([np.linspace(0, 1, n), np.sin(np.arange(n)), t, pen], 1)
    return InkSample(id=f"{writer}_{i}", writer=writer, label=label, source="own",
                     mode="gesture", units="hand", points=pts.tolist(), meta={"flags": []})


# --------------------------------------------------------------------------- splits


@pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 20, 40])
def test_split_counts(n):
    c = split_counts(n)
    assert sum(c.values()) == n and c["train"] >= 1
    if n >= 20:
        assert c["test"] >= 5


def test_no_writer_in_two_splits():
    writers = [f"w{i:02d}" for i in range(23)]
    s = make_splits(writers, seed=3)
    seen = [w for k in ("train", "val", "test") for w in s[k]]
    assert sorted(seen) == sorted(writers) and len(seen) == len(set(seen))
    writer_split(s)  # raises on overlap
    with pytest.raises(ValueError):
        writer_split({"train": ["a"], "val": [], "test": ["a"]})


def test_splits_freeze_and_provisional():
    s1, _ = update_splits(None, ["w1"], seed=0)
    assert s1["provisional"]
    s2, _ = update_splits(s1, ["w1", "w2", "w3", "w4"], seed=0)
    assert not s2["provisional"]
    s3, new = update_splits(s2, ["w1", "w2", "w3", "w4", "w5"], seed=0)
    assert new == ["w5"] and "w5" in s3["train"]
    assert s3["test"] == s2["test"] and s3["val"] == s2["val"]  # frozen


def test_old_small_splits_file_is_not_frozen():
    old = {"train": ["w00"], "val": [], "test": []}  # pre-"provisional" file, 1 writer
    s, _ = update_splits(old, ["w00", "w01"], seed=0)
    assert s["provisional"]
    s2, _ = update_splits(s, ["w00", "w01", "w02"], seed=0)
    assert not s2["provisional"] and len(s2["test"]) >= 1


# --------------------------------------------------------------------------- features


def test_features_shape_and_values():
    s = sample(0, "w1")
    f = ink_features(s)
    a = s.to_array()
    assert f.shape == (20, 5) and f.dtype == np.float32
    assert (f[0] [:3] == 0).all()
    np.testing.assert_allclose(f[1:, 0], np.diff(a[:, 0]), rtol=1e-6)
    np.testing.assert_allclose(f[1:, 2], 0.03, rtol=1e-6)
    assert f[0, 4] == 1 and f[4, 4] == 1 and f[1, 4] == 0  # stroke starts at 0 and after lift
    assert f[3, 3] == 0


def test_features_dt_clip_and_bbox_norm():
    pts = np.array([[0, 0, 0, 1], [0, 2, 2000, 1], [1, 4, 2100, 1]], float)
    f = ink_features(pts, "bbox_height", dt_clip_s=0.5)
    assert f[1, 2] == 0.5
    np.testing.assert_allclose(f[1, 1], 0.5)  # 2 / height 4


def test_feature_stats_and_standardize():
    feats = [ink_features(sample(i, "w")) for i in range(3)]
    st = feature_stats(feats)
    z = standardize(np.concatenate(feats), st)
    np.testing.assert_allclose(z[:, :3].mean(0), 0, atol=1e-5)
    np.testing.assert_array_equal(z[:, 3:], np.concatenate(feats)[:, 3:])


# --------------------------------------------------------------------------- loader


def test_encoder():
    e = CharEncoder(LABELS)
    assert e.encode("a b'") == [2, 1, 3, 28] and e.decode([2, 1, 3, 28]) == "a b'"
    with pytest.raises(ValueError):
        e.encode("A")


def test_dataset_and_collate(tmp_path):
    ss = [sample(i, "w1", "hi", 10 + i) for i in range(3)] + [sample(9, "w2", "yo")]
    ss[1].meta["flags"] = ["bad"]
    path = save_ink(ss, tmp_path / "own.jsonl")
    splits = {"train": ["w1"], "val": [], "test": ["w2"]}
    man = write_manifest(manifest_rows([(s, path) for s in ss], splits), tmp_path / "m.csv")
    rows = read_manifest(man)
    assert {r["split"] for r in rows} == {"train", "test"}
    ds = InkDataset.from_manifest(man, "train", CharEncoder(LABELS))
    assert len(ds) == 2  # the 'bad' sample is skipped
    b = next(iter(DataLoader(ds, batch_size=2, collate_fn=pad_collate)))
    assert b["features"].shape == (2, 12, 5)
    assert b["lengths"].tolist() == [10, 12]
    assert b["target_lengths"].tolist() == [2, 2] and b["targets"].dtype == torch.long
    assert torch.all(b["features"][0, 10:] == 0)


def test_datasheet_mentions_counts():
    ss = [sample(i, "w1", "hello") for i in range(2)]
    rows = manifest_rows([(s, "x") for s in ss], {"train": ["w1"], "val": [], "test": []})
    md = datasheet(rows, {s.id: s for s in ss}, {"train": ["w1"], "val": [], "test": []})
    assert "| w1 | train | 2 |" in md and "Letters never written" in md


def test_load_samples_compact_matches_lists(tmp_path):
    s = sample(0, "w01")
    save_ink([s], tmp_path / "a.jsonl")
    full = load_samples([tmp_path / "a.jsonl"], compact=False)["w01_0"]
    comp = load_samples([tmp_path / "a.jsonl"])["w01_0"]
    assert isinstance(comp.points, np.ndarray) and comp.points.dtype == np.float32
    assert comp.n_points == full.n_points and comp.duration_ms == full.duration_ms
    np.testing.assert_allclose(ink_features(comp), ink_features(full), atol=1e-5)
