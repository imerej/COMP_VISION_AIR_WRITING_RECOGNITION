from airwrite.decode.lexicon import LexiconCorrector, bounded_edit_distance

WORDS = ["the", "which", "something", "thought", "judge", "fudge", "is", "calm"]


def test_bounded_edit_distance():
    assert bounded_edit_distance("hich", "which", 2) == 1
    assert bounded_edit_distance("abc", "xyzuvw", 2) == 3


def test_snap_and_nbest():
    lex = LexiconCorrector(WORDS, top_n=100)
    assert lex.snap("hich") == "which"
    assert lex.snap("thorght") == "thought"
    assert lex.snap("zzzzzz") == "zzzzzz"          # too far: kept as decoded
    assert lex.snap("judhe") == "judge"            # tie judge/fudge? no: judge is 1 edit
    assert lex.correct([("fudge", -1.0), ("judge", -2.0)]) == "fudge"   # first known wins
    assert lex.correct([("the calmm", -1.0), ("xx", -2.0)]) == "the calm"
    assert lex.correct([]) == ""


def test_tie_goes_to_more_frequent():
    lex = LexiconCorrector(["judge", "fudge"], top_n=10)
    assert lex.snap("udge") == "judge"
    lex = LexiconCorrector(["fudge", "judge"], top_n=10)
    assert lex.snap("udge") == "fudge"
