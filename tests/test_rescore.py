import pytest

pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def scorer():
    from airwrite.decode.rescore import CausalLMScorer

    try:
        return CausalLMScorer("gpt2")
    except OSError:
        pytest.skip("gpt2 weights not available offline")


def test_rescore_prefers_fluent_text(scorer):
    from airwrite.decode.rescore import rescore

    assert scorer.score("i will come home") > scorer.score("i wall come home")
    out = rescore([("cone home", -5.0), ("come home", -5.5)], scorer, lam=1.0)
    assert out[0][0] == "come home"
    assert rescore([("cone home", -5.0), ("come home", -5.5)], scorer, lam=0.0)[0][0] == \
        "cone home"
