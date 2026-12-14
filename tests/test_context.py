import pytest

pytest.importorskip("kenlm")

from airwrite.decode.context import ContextRescorer  # noqa: E402

ARPA = """\\data\\
ngram 1=6
ngram 2=2

\\1-grams:
-1.0\t<s>\t-0.3
-1.0\t</s>
-2.0\t<unk>
-0.7\tsea\t-0.3
-0.7\tcalm\t-0.3
-0.7\tclam\t-0.3

\\2-grams:
-0.1\tsea calm
-2.0\tsea clam

\\end\\
"""


def test_context_prefers_likely_continuation(tmp_path):
    p = tmp_path / "lm.arpa"
    p.write_text(ARPA)
    r = ContextRescorer(p, alpha=1.0)
    nb = [("clam", -1.0), ("calm", -1.2)]
    assert r.rerank(nb, [])[0][0] == "clam"              # no context: beam order kept
    assert r.rerank(nb, ["sea"])[0][0] == "calm"
    assert r.gain("calm", []) == 0.0
