import numpy as np

from airwrite.data.iamondb import normalize_label, parse_strokes, strokes_to_points


def test_normalize_label():
    assert normalize_label('yessir. "" We \'ll watch the stage out')[0] == \
        "yessir we'll watch the stage out"
    assert normalize_label("It 's a man's, \"prop up\" do n't")[0] == "it's a man's prop up don't"
    assert normalize_label("the Germans' claim - well-known")[0] == "the germans claim wellknown"
    assert normalize_label("in 1961 the")[0] is None
    assert normalize_label("that it # impaired")[0] is None
    assert normalize_label(". , ;")[0] is None
    assert normalize_label("Mr . Foot")[1] == 1


def test_parse_and_points(tmp_path):
    f = tmp_path / "l.xml"
    f.write_text('<?xml version="1.0"?><WhiteboardCaptureSession><StrokeSet>'
                 '<Stroke><Point x="0" y="0" time="10.00"/><Point x="10" y="100" time="10.02"/>'
                 '<Point x="20" y="0" time="10.04"/></Stroke>'
                 '<Stroke><Point x="1000" y="0" time="11.00"/>'
                 '<Point x="1000" y="100" time="11.02"/>'
                 '</Stroke></StrokeSet></WhiteboardCaptureSession>')
    st = parse_strokes(f)
    assert [len(s) for s in st] == [3, 2]
    pts, scale = strokes_to_points(st)
    assert pts[0, 2] == 0 and (np.diff(pts[:, 2]) > 0).all()
    assert pts[0, 3] == 1 and pts[-1, 3] == 1 and (pts[:, 3] == 0).sum() > 0
    assert np.allclose(pts[0, :2], 0)
    # hover replaces the real 1 s gap: duration follows the median pen speed instead
    assert pts[-1, 2] < 500
    assert np.isclose(np.ptp(pts[:, 1]), 1.3, rtol=0.05)
