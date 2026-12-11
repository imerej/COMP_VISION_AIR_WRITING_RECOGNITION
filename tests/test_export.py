import json

import numpy as np

from airwrite.recog.export import benchmark, export_onnx, ort_session, parity
from airwrite.recog.model import InkCTC
from airwrite.utils import seed_all


def test_onnx_export_parity_and_dynamic_time(tmp_path):
    import onnx

    seed_all(0)
    m = InkCTC(hidden=16, layers=2).eval()
    path = export_onnx(m, tmp_path / "m.onnx")
    model = onnx.load(str(path))
    assert model.ir_version <= 9
    assert model.opset_import[0].version == 17
    rng = np.random.default_rng(0)
    feats = [rng.standard_normal((t, 5)).astype(np.float32) for t in (3, 50, 333, 1000)]
    assert parity(m, path, feats) < 1e-4
    out = ort_session(path).run(None, {"features": feats[2][None]})[0]
    assert out.shape == (333, 1, 29)
    rows = benchmark(path, lengths=(20,), threads=(1,), reps=3, warmup=1)
    assert rows[0]["T"] == 20 and rows[0]["median_ms"] > 0
    json.dumps(rows)
