import time

import numpy as np
import pytest
import torch

from airwrite.config import load_config
from airwrite.data.datasets import CharEncoder, pad_collate
from airwrite.recog.ctc import ctc_loss, fits_ctc, greedy_decode, greedy_ids, min_frames
from airwrite.recog.features import feature_stats, ink_features, standardize
from airwrite.recog.model import InkCTC
from airwrite.utils import seed_all

LABELS = load_config()["charset"]["labels"]
ENC = CharEncoder(LABELS)


def test_model_shapes_and_padding_invariance():
    seed_all(0)
    m = InkCTC().eval()
    assert m.n_params() < 600_000  # ~0.44 M per README section 3
    x = torch.randn(3, 50, 5)
    lengths = torch.tensor([50, 30, 10])
    y = m(x, lengths)
    assert y.shape == (50, 3, 29)
    np.testing.assert_allclose(y.exp().sum(-1).detach().numpy(), 1.0, rtol=1e-5)
    # the padded tail does not change the valid part
    y_short = m(x[1:2, :30], torch.tensor([30]))
    torch.testing.assert_close(y[:30, 1], y_short[:, 0], rtol=1e-5, atol=1e-5)


def test_greedy_decoding_on_hand_made_posteriors():
    # path: a a _ a b b _ _ -> "aab" (blank between the two a's keeps them apart)
    path = [2, 2, 0, 2, 3, 3, 0, 0]
    lp = np.full((len(path), 29), -10.0)
    lp[np.arange(len(path)), path] = 0.0
    assert greedy_ids(lp) == [2, 2, 3]
    lpt = torch.tensor(lp, dtype=torch.float32)[:, None, :].repeat(1, 2, 1)
    assert greedy_decode(lpt, torch.tensor([8, 3]), ENC) == ["aab", "a"]


def test_length_rule():
    assert min_frames("abc") == 7 and fits_ctc(7, "abc") and not fits_ctc(6, "abc")


def synthetic_ink(label: str, rng) -> np.ndarray:
    """Each character is a fixed little shape (seeded by the character); spaces are hovers."""
    pts, x, t = [], 0.0, 0.0
    for c in label:
        if c == " ":
            for k in range(4):
                pts.append([x + 0.1 * k, 0.0, t, 0])
                t += 30
            x += 0.4
            continue
        g = np.random.default_rng(ord(c))
        shape = np.cumsum(g.normal(0, 0.15, (10, 2)), 0)
        for p in shape:
            pts.append([x + p[0] + rng.normal(0, 0.01), p[1] + rng.normal(0, 0.01), t, 1])
            t += 30
        x += 0.6
    return np.asarray(pts)


def test_overfit_tiny_set():
    """16 samples, 300 steps: loss < 0.1 and >= 15/16 decoded exactly, on CPU in < 2 min.

    Uses 3 layers for speed. Measured 2026-12-11: the default 5-layer model needs ~800 steps
    at lr 3e-3 (loss 0.06, 16/16, 113 s); at lr 1e-2 it is still at loss 0.52 after 300 steps.
    Unstandardised features stayed on the CTC plateau (loss 2.2 after 300 steps)."""
    seed_all(0)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    rng = np.random.default_rng(0)
    words = ["cat", "dog", "sun", "hi you", "map", "zen", "quiz", "jam", "fox", "it's",
             "red", "blue", "go", "we", "ok no", "vex"]
    feats = [ink_features(synthetic_ink(w, rng)) for w in words]
    st = feature_stats(feats)
    batch = pad_collate([{
        "features": torch.from_numpy(standardize(f, st)),
        "target": torch.tensor(ENC.encode(w)), "label": w, "id": w, "writer": "s"}
        for f, w in zip(feats, words, strict=True)])
    m = InkCTC(layers=3, dropout=0.0)  # dropout off: this checks fitting, not regularisation
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    loss_fn = ctc_loss()
    t0 = time.perf_counter()
    for _ in range(300):
        opt.zero_grad()
        lp = m(batch["features"], batch["lengths"])
        loss = loss_fn(lp, batch["targets"], batch["lengths"], batch["target_lengths"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
    elapsed = time.perf_counter() - t0
    m.eval()
    with torch.no_grad():
        lp = m(batch["features"], batch["lengths"])
        final = float(loss_fn(lp, batch["targets"], batch["lengths"], batch["target_lengths"]))
    hyps = greedy_decode(lp, batch["lengths"], ENC)
    exact = sum(h == w for h, w in zip(hyps, words, strict=True))
    print(f"overfit: loss {final:.4f}, {exact}/16 exact, {elapsed:.1f} s")
    assert final < 0.1
    assert exact >= 15
    assert elapsed < 120


@pytest.mark.parametrize("bad", ["A", "1"])
def test_encoder_rejects_outside_charset(bad):
    with pytest.raises(ValueError):
        ENC.encode(bad)


def test_checkpoint_roundtrip_and_short_sample_drop(tmp_path, caplog):
    from airwrite.data.datasets import InkDataset
    from airwrite.data.manifest import manifest_rows
    from airwrite.io.schemas import InkSample, save_ink
    from airwrite.recog.infer import Recognizer, save_checkpoint

    seed_all(0)
    m = InkCTC(layers=2)
    rng = np.random.default_rng(0)
    pts = synthetic_ink("hi", rng)
    st = feature_stats([ink_features(pts)])
    ck = save_checkpoint(tmp_path / "m.pt", m, LABELS, st, "hand", 0.5)
    r = Recognizer.from_checkpoint(ck)
    m.eval()
    with torch.no_grad():
        f = torch.from_numpy(standardize(ink_features(pts), st))[None]
        ref = m(f, torch.tensor([f.shape[1]]))[:, 0].numpy()
    np.testing.assert_allclose(r.log_probs(pts), ref, atol=1e-6)
    assert isinstance(r.greedy(pts), str)

    ok = InkSample(id="ok", writer="w", label="hi", source="own", mode="gesture", units="hand",
                   points=pts.tolist(), meta={})
    short = InkSample(id="short", writer="w", label="hello", source="own", mode="gesture",
                      units="hand", points=pts[:10].tolist(), meta={})
    path = save_ink([ok, short], tmp_path / "s.jsonl")
    rows = manifest_rows([(ok, path), (short, path)], {"train": ["w"], "val": [], "test": []})
    with caplog.at_level("WARNING"):
        ds = InkDataset(rows, ENC)
    assert len(ds) == 1 and ds.dropped == ["short"] and "short" in caplog.text


def test_mixing_and_bucket_sampler():
    from airwrite.recog.train import MixedBucketSampler, mixing_weights

    src = ["a"] * 90 + ["b"] * 10
    p = mixing_weights(src, {"a": 0.5, "b": 0.5})
    assert p[:90].sum() == pytest.approx(0.5) and p[90:].sum() == pytest.approx(0.5)
    assert mixing_weights(src, {"a": 1.0})[90:].sum() == 0
    with pytest.raises(ValueError):
        mixing_weights(src, {"c": 1.0})
    lengths = list(range(100))
    s = MixedBucketSampler(lengths, p, batch_size=8, n_per_epoch=400, bucket=5, seed=0)
    batches = list(s)
    assert len(batches) == len(s) == 50 and sum(map(len, batches)) == 400
    drawn = np.concatenate(batches)
    assert 0.4 < np.mean(drawn >= 90) < 0.6       # mixing respected
    spread = np.mean([max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches])
    assert spread < 40                              # batches are length-bucketed


def test_train_loop_smoke(tmp_path):
    from airwrite.data.manifest import manifest_rows
    from airwrite.io.schemas import InkSample, save_ink
    from airwrite.recog.infer import Recognizer
    from airwrite.recog.train import train

    cfg = load_config()
    cfg["model"].update(hidden=16, layers=1, dropout=0.0)
    cfg["train"].update(epochs=3, batch_size=4, lr=1e-2, patience=1, augment_sources=["own"])
    rng = np.random.default_rng(0)
    words = ["cat", "dog", "sun", "map", "zen", "jam"]
    ss = [InkSample(id=f"{w}{k}", writer=f"w{k}", label=w, source="own", mode="gesture",
                    units="hand", points=synthetic_ink(w, rng).tolist(), meta={})
          for k in range(2) for w in words]
    path = save_ink(ss, tmp_path / "own.jsonl")
    rows = manifest_rows([(s, path) for s in ss], {"train": ["w0"], "val": ["w1"], "test": []})
    out = train(cfg, rows, tmp_path / "run", log_fn=lambda *_: None)
    assert out["stopped_on"] == "own" and 1 <= out["epochs_run"] <= 3
    assert (tmp_path / "run" / "best.pt").exists() and (tmp_path / "run" / "log.csv").exists()
    ck = torch.load(tmp_path / "run" / "best.pt", weights_only=False)
    assert {"config", "git_commit", "feature_stats", "labels", "epoch"} <= set(ck)
    assert isinstance(Recognizer.from_checkpoint(tmp_path / "run" / "best.pt").greedy(ss[0]), str)
    # fine-tuning from the checkpoint keeps its feature statistics
    out2 = train(cfg, rows, tmp_path / "ft", init=tmp_path / "run" / "best.pt",
                 log_fn=lambda *_: None)
    ck2 = torch.load(tmp_path / "ft" / "last.pt", weights_only=False)
    assert ck2["feature_stats"] == ck["feature_stats"] and out2["epochs_run"] >= 1
