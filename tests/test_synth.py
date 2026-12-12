import numpy as np
import pytest

from airwrite.data.synth import SynthConfig, TextSampler, compose, make_sample
from airwrite.data.uji import Glyph, by_writer, parse_uji
from airwrite.io.schemas import validate_ink

UJI_TEXT = """// comment
WORD a trn_UJI_W01-01
  NUMSTROKES 1
  POINTS 4 # 0 0 0 0 10 10 20 0
WORD i trn_UJI_W01-01
  NUMSTROKES 2
  POINTS 2 # 0 0 0 10
  POINTS 1 # 0 -5
"""


def test_parse_uji(tmp_path):
    f = tmp_path / "u.txt"
    f.write_text(UJI_TEXT)
    gs = parse_uji(f)
    assert [g.char for g in gs] == ["a", "i"]
    assert gs[0].writer == "uji_W01" and gs[0].split == "trn"
    assert len(gs[0].strokes[0]) == 3  # repeated point dropped
    assert len(gs[1].strokes) == 2
    assert set(by_writer(gs)["uji_W01"]) == {"a", "i"}
    f.write_text("WORD a trn_UJI_W01-01\n  POINTS 2 # 1 2 3\n")
    with pytest.raises(ValueError):
        parse_uji(f)


def fake_writer(rng):
    out = {}
    for c in "abcdefghijklmnopqrstuvwxyz'":
        h = 100.0 if c not in "bdfhklt" else 200.0
        st = [np.c_[np.linspace(0, 60, 8), np.linspace(0, h, 8)]]
        if c in "ij":
            st.append(np.array([[30.0, -40.0]]))
        out[c] = [Glyph(c, "uji_W01", "trn", st)]
    return out


def test_compose_shapes_pen_and_timing():
    rng = np.random.default_rng(0)
    g = fake_writer(rng)
    cfg = SynthConfig(dt_ms=(25.0,))
    pts = compose("hi there", g, rng, cfg)
    assert pts.shape[1] == 4 and np.isfinite(pts).all()
    assert pts[0, 2] == 0 and (np.diff(pts[:, 2]) > 0).all()
    assert pts[0, 3] == 1 and pts[-1, 3] == 1
    pen = pts[:, 3]
    runs = np.sum(np.diff(pen) == 1)  # pen-up -> pen-down transitions
    assert runs == 1  # one hover between the two words, words written connected
    hover_ms = np.sum(pen == 0) * 25
    assert 700 <= hover_ms <= 2100
    single = compose("hello", g, np.random.default_rng(1), cfg)
    assert (single[:, 3] == 1).all()


def test_make_sample_deterministic_and_valid():
    g = {"uji_W01": fake_writer(np.random.default_rng(0))}
    cfg = SynthConfig()
    ts = TextSampler(["hello", "world", "don't"], {"hello", "world"}, cfg)
    a = make_sample(3, 7, g, ["uji_W01"], ts, cfg)
    b = make_sample(3, 7, g, ["uji_W01"], ts, cfg)
    assert a.points == b.points and a.label == b.label
    validate_ink(a)
    assert a.source == "synthetic" and a.units == "hand"
    rng = np.random.default_rng(0)
    for _ in range(200):
        w = ts.pseudo_word(rng)
        assert w not in {"hello", "world"} and set(w) <= set("abcdefghijklmnopqrstuvwxyz'")
