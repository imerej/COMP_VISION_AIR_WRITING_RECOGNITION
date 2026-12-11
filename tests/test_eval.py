import csv

import numpy as np
import pytest

from airwrite.eval.dollar_p import DollarP, normalize_cloud
from airwrite.eval.metrics import (
    append_result,
    bootstrap_writers,
    corpus_rates,
    evaluate,
    normalize,
    score_sample,
)


def test_identical_strings_score_zero():
    s = score_sample("a", "w", "hello world", "Hello   world ")
    assert s.cer == 0 and s.wer == 0


@pytest.mark.parametrize("ref, hyp, cer, wer", [
    ("abcd", "abed", 0.25, 1.0),             # 1 substitution
    ("hello world", "helo world", 1 / 11, 0.5),
    ("a b", "", 1.0, 1.0),                     # everything deleted
    ("ab", "abcd", 1.0, 1.0),                  # 2 insertions over 2 chars
])
def test_known_values(ref, hyp, cer, wer):
    s = score_sample("x", "w", ref, hyp)
    assert s.cer == pytest.approx(cer) and s.wer == pytest.approx(wer)


def test_normalize():
    assert normalize("  Hi  THERE ") == "hi there"


def test_corpus_rate_is_pooled_not_mean():
    a = score_sample("1", "w", "a", "b")           # 1/1
    b = score_sample("2", "w", "abcdefghij", "abcdefghij")  # 0/10
    cer, _ = corpus_rates([a, b])
    assert cer == pytest.approx(1 / 11)


def test_bootstrap_by_writer():
    sc = [score_sample(str(i), f"w{i % 4}", "abcd", "abcd" if i % 4 else "xxxx")
          for i in range(40)]
    b = bootstrap_writers(sc, n_boot=500, seed=1)
    lo, hi = b["cer_ci"]
    assert 0 <= lo <= 0.25 <= hi <= 1.0
    assert "note" in bootstrap_writers(sc[:1])


def test_evaluate_and_results_csv(tmp_path):
    refs = {"a": ("w1", "hi"), "b": ("w2", "yo")}
    res = evaluate(refs, {"a": "hi"})
    assert res["missing"] == ["b"] and res["cer"] == pytest.approx(0.5)
    p = tmp_path / "results.csv"
    append_result(p, "test", "val", res, "abc", "note")
    append_result(p, "test", "val", res, "abc")
    rows = list(csv.DictReader(open(p)))
    assert len(rows) == 2 and rows[0]["system"] == "test" and rows[0]["cer"] == "0.5000"


# --------------------------------------------------------------------------- $P


def circle(n=40, r=1.0, c=(0, 0)):
    a = np.linspace(0, 2 * np.pi, n)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def test_normalize_cloud_is_scale_and_translation_invariant():
    a = normalize_cloud([circle()])
    b = normalize_cloud([circle(r=5, c=(10, -3))])
    np.testing.assert_allclose(a, b, atol=1e-9)
    assert a.shape == (32, 2)


def test_dollar_p_recognizes_shapes():
    rec = DollarP()
    rec.add("o", [circle()])
    rec.add("l", [np.stack([np.zeros(20), np.linspace(0, 1, 20)], 1)])
    rec.add("x", [np.stack([np.linspace(0, 1, 20)] * 2, 1),
                  np.stack([np.linspace(0, 1, 20), np.linspace(1, 0, 20)], 1)])
    rng = np.random.default_rng(0)
    noisy_o = circle(r=2, c=(3, 3)) + rng.normal(0, 0.05, (40, 2))
    assert rec.recognize([noisy_o])[0] == "o"
    # stroke order and direction do not matter for $P
    x_rev = [np.stack([np.linspace(1, 0, 20), np.linspace(0, 1, 20)], 1),
             np.stack([np.linspace(1, 0, 20)] * 2, 1)]
    assert rec.recognize(x_rev)[0] == "x"
    assert rec.recognize([np.stack([np.full(15, 2.0), np.linspace(0, 3, 15)], 1)])[0] == "l"
