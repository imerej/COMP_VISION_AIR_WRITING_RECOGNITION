import pytest
import yaml

from airwrite.config import (
    DEFAULT_CONFIG,
    apply_overrides,
    config_hash,
    dump_config,
    load_config,
)


def test_default_config_loads():
    cfg = load_config()
    assert DEFAULT_CONFIG.exists()
    labels = cfg["charset"]["labels"]
    assert len(labels) == 29 and labels[0] == "" and labels[1] == " " and labels[-1] == "'"
    assert labels[2:28] == [chr(c) for c in range(ord("a"), ord("z") + 1)]
    assert cfg["model"]["n_classes"] == len(labels)
    assert cfg["tracker"]["num_hands"] == 2
    assert cfg["ink"]["one_euro"] == {"min_cutoff": 1.0, "beta": 0.0, "d_cutoff": 1.0}


def test_overrides_types():
    cfg = load_config(overrides=[
        "ink.one_euro.min_cutoff=0.8", "gesture.min_hold_ms=100", "llm_review.enabled=true",
        "video.mirrored=auto", "paths.iamondb=/data/iam",
    ])
    assert cfg["ink"]["one_euro"]["min_cutoff"] == 0.8
    assert cfg["gesture"]["min_hold_ms"] == 100
    assert cfg["llm_review"]["enabled"] is True
    assert cfg["video"]["mirrored"] == "auto"
    assert cfg["paths"]["iamondb"] == "/data/iam"


def test_override_does_not_mutate_input():
    base = {"a": {"b": 1}}
    out = apply_overrides(base, ["a.b=2"])
    assert base["a"]["b"] == 1 and out["a"]["b"] == 2


def test_override_value_with_equals():
    out = apply_overrides({"a": "x"}, ["a=k=v"])
    assert out["a"] == "k=v"


@pytest.mark.parametrize("bad", ["ink.one_euro.typo=1", "nope=1", "ink.mode.x=1"])
def test_unknown_key_raises(bad):
    with pytest.raises(KeyError):
        load_config(overrides=[bad])


def test_malformed_override():
    with pytest.raises(ValueError):
        apply_overrides({"a": 1}, ["a"])


def test_dump_roundtrip_and_hash(tmp_path):
    cfg = load_config(overrides=["seed=7"])
    path = dump_config(cfg, tmp_path / "run" / "config.yaml")
    back = yaml.safe_load(path.read_text())
    assert back == cfg
    assert config_hash(back) == config_hash(cfg)
    assert config_hash(load_config()) != config_hash(cfg)


def test_resolve_path():
    from airwrite.config import PROJECT_ROOT, resolve_path

    assert resolve_path("models/x.task") == PROJECT_ROOT / "models" / "x.task"
    assert str(resolve_path("/abs/x")) == "/abs/x"
