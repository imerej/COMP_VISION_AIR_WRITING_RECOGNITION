import numpy as np
import pytest

pytest.importorskip("pyctcdecode")

from airwrite.config import load_config  # noqa: E402
from airwrite.decode.beam import BeamDecoder  # noqa: E402

LABELS = load_config()["charset"]["labels"]


def log_probs(path: list[dict[str, float]]) -> np.ndarray:
    """One frame per dict: label -> probability, the rest spread over the other labels."""
    out = np.full((len(path), len(LABELS)), 1e-4, np.float32)
    for t, d in enumerate(path):
        for ch, p in d.items():
            out[t, LABELS.index(ch)] = p
    out /= out.sum(1, keepdims=True)
    return np.log(out)


def test_no_lm_decodes_clear_input():
    dec = BeamDecoder(LABELS, beam_width=10)
    lp = log_probs([{"h": 0.9}, {"": 0.9}, {"i": 0.9}, {" ": 0.9}, {"y": 0.9}, {"o": 0.9}])
    assert dec.best(lp) == "hi yo"
    nb = dec.nbest(lp, n=3)
    assert nb[0][0] == "hi yo" and all(nb[i][1] >= nb[i + 1][1] for i in range(len(nb) - 1))


def test_lm_prefers_known_word(tmp_path):
    arpa = tmp_path / "lm.arpa"
    arpa.write_text("\\data\\\nngram 1=4\nngram 2=1\n\n\\1-grams:\n"
                    "-1.0\t<s>\t-0.3\n-1.0\t</s>\n-1.0\t<unk>\n-0.3\tcat\t-0.3\n\n"
                    "\\2-grams:\n-0.2\t<s> cat\n\n\\end\\\n")
    # acoustically "cot" is slightly ahead of "cat"
    lp = log_probs([{"c": 0.95}, {"o": 0.5, "a": 0.45}, {"t": 0.95}])
    assert BeamDecoder(LABELS).best(lp) == "cot"
    dec = BeamDecoder(LABELS, arpa, ["cat"], alpha=1.0, beta=0.0)
    assert dec.best(lp) == "cat"
