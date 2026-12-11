"""ONNX export of InkCTC (opset 17, dynamic time axis), parity check and CPU benchmark.

The exported graph takes one unpadded sequence ``features [1, T, 5]`` and returns
``log_probs [T, 1, C]``. Packing is only needed for padded batches, so the wrapper runs the
LSTM directly; parity against the packed PyTorch model is checked on real lengths.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from airwrite.recog.model import InkCTC

OPSET = 17
MAX_IR_VERSION = 9  # README section 3: ORT 1.29 rejected IR 14


class _Single(nn.Module):
    def __init__(self, m: InkCTC):
        super().__init__()
        self.lstm, self.out = m.lstm, m.out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x)
        return self.out(h).log_softmax(-1).transpose(0, 1)


def export_onnx(model: InkCTC, path: str | Path, opset: int = OPSET) -> Path:
    import onnx

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = _Single(model).eval()
    x = torch.zeros(1, 50, model.config["n_in"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # LSTM batch_first warnings from the legacy exporter
        torch.onnx.export(w, (x,), str(path), dynamo=False, opset_version=opset,
                          input_names=["features"], output_names=["log_probs"],
                          dynamic_axes={"features": {1: "T"}, "log_probs": {0: "T"}})
    m = onnx.load(str(path))
    if m.ir_version > MAX_IR_VERSION:
        m.ir_version = MAX_IR_VERSION
        onnx.save(m, str(path))
    onnx.checker.check_model(m)
    return path


def ort_session(path: str | Path, threads: int = 1):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def parity(model: InkCTC, onnx_path: str | Path, feats: list[np.ndarray]) -> float:
    """Largest absolute log-prob difference between PyTorch (packed) and ONNX Runtime."""
    sess = ort_session(onnx_path)
    model.eval()
    worst = 0.0
    with torch.no_grad():
        for f in feats:
            x = torch.from_numpy(np.ascontiguousarray(f, np.float32))[None]
            ref = model(x, torch.tensor([x.shape[1]]))[:, 0].numpy()
            got = sess.run(None, {"features": x.numpy()})[0][:, 0]
            worst = max(worst, float(np.abs(ref - got).max()))
    return worst


def benchmark(onnx_path: str | Path, lengths=(150, 600, 1500), threads=(1, 2), reps: int = 50,
              warmup: int = 5, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for th in threads:
        sess = ort_session(onnx_path, th)
        for t in lengths:
            x = rng.standard_normal((1, t, 5)).astype(np.float32)
            for _ in range(warmup):
                sess.run(None, {"features": x})
            ms = []
            for _ in range(reps):
                t0 = time.perf_counter()
                sess.run(None, {"features": x})
                ms.append((time.perf_counter() - t0) * 1000)
            rows.append({"threads": th, "T": t, "median_ms": float(np.median(ms)),
                         "p90_ms": float(np.percentile(ms, 90)), "reps": reps})
    return rows
