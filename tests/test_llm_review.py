import json

import pytest

from airwrite.decode.llm_review import (
    LLMReviewer,
    check,
    edit_distance,
    over_correction,
    parse_answer,
)

NBEST = [("i will cone home", -10.0), ("i will come home", -10.5), ("i wall come home", -12.0)]
VOCAB = {"i", "will", "come", "home", "go"}


class Fake:
    def __init__(self, reply=None, exc=None):
        self.reply, self.exc = reply, exc

    def complete(self, system, user, timeout_s):
        assert "Candidates:" in user and "1. (score -10.0)" in user
        if self.exc:
            raise self.exc
        return self.reply


def test_edit_distance_and_parse():
    assert edit_distance("kitten", "sitting") == 3
    assert parse_answer('Sure: {"text": "I  will Come home"}') == "i will come home"
    assert parse_answer("no json") is None


def test_guardrails():
    assert check("i will come home", NBEST, VOCAB) == ""
    assert "unknown" in check("i will cone homer", NBEST, VOCAB)
    assert "far" in check("we shall go home now", NBEST, VOCAB | {"we", "shall", "now"})
    assert "characters" in check("i will come home!", NBEST, VOCAB)


def test_reviewer_accepts_rejects_and_logs(tmp_path):
    log = tmp_path / "d.jsonl"
    ok = LLMReviewer(Fake('{"text": "i will come home"}'), VOCAB, log_path=log).review(NBEST)
    assert ok.accepted and ok.final == "i will come home"
    bad = LLMReviewer(Fake('{"text": "i will cone homer"}'), VOCAB, log_path=log).review(NBEST)
    assert not bad.accepted and bad.final == "i will cone home"
    err = LLMReviewer(Fake(exc=TimeoutError()), VOCAB, log_path=log).review(NBEST)
    assert not err.accepted and err.final == "i will cone home" and "Timeout" in err.reason
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [x["accepted"] for x in lines] == [True, False, False]


def test_over_correction():
    refs = {"a": "come home", "b": "go"}
    before = {"a": "come hame", "b": "go"}
    after = {"a": "come home", "b": "so"}
    r = over_correction(refs, before, after)
    assert r == {"right_before": 2, "broken": 1, "rate": pytest.approx(0.5)}
