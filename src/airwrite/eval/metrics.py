"""CER / WER with jiwer, per-sample rows and bootstrap intervals over writers.

Corpus-level rates are total edits / total reference units (characters or words), not the
mean of per-sample rates. Text is normalised first: lowercase, whitespace collapsed, trimmed.
"""

from __future__ import annotations

import csv
import datetime as dt
import subprocess
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np

from airwrite.io.schemas import RESULTS_COLUMNS


def normalize(text: str, lowercase: bool = True, collapse_spaces: bool = True) -> str:
    t = text.lower() if lowercase else text
    return " ".join(t.split()) if collapse_spaces else t.strip()


@dataclass
class SampleScore:
    id: str
    writer: str
    ref: str
    hyp: str
    char_edits: int
    char_ref: int
    word_edits: int
    word_ref: int

    @property
    def cer(self) -> float:
        return self.char_edits / self.char_ref if self.char_ref else float(self.char_edits > 0)

    @property
    def wer(self) -> float:
        return self.word_edits / self.word_ref if self.word_ref else float(self.word_edits > 0)


def _edits(o) -> int:
    return int(o.substitutions + o.deletions + o.insertions)


def score_sample(id_: str, writer: str, ref: str, hyp: str, **norm) -> SampleScore:
    r, h = normalize(ref, **norm), normalize(hyp, **norm)
    if r:
        c = jiwer.process_characters(r, h if h else "")
        ce = _edits(c)
        w = jiwer.process_words(r, h if h else "")
        we = _edits(w)
    else:  # empty reference: every hypothesis character / word is an insertion
        ce, we = len(h), len(h.split())
    return SampleScore(id_, writer, r, h, ce, len(r), we, len(r.split()))


def corpus_rates(scores: list[SampleScore]) -> tuple[float, float]:
    ce = sum(s.char_edits for s in scores)
    cr = sum(s.char_ref for s in scores)
    we = sum(s.word_edits for s in scores)
    wr = sum(s.word_ref for s in scores)
    return (ce / cr if cr else float("nan"), we / wr if wr else float("nan"))


def bootstrap_writers(scores: list[SampleScore], n_boot: int = 1000, seed: int = 0,
                      alpha: float = 0.05) -> dict:
    """95% intervals by resampling writers with replacement (samples of one writer stay
    together, so the interval reflects writer-to-writer variation)."""
    by_w: dict[str, list[SampleScore]] = {}
    for s in scores:
        by_w.setdefault(s.writer, []).append(s)
    writers = sorted(by_w)
    if len(writers) < 2:
        return {"cer_ci": [float("nan")] * 2, "wer_ci": [float("nan")] * 2,
                "note": "fewer than 2 writers: no interval"}
    # per-writer sums, then resample
    sums = np.array([[sum(s.char_edits for s in by_w[w]), sum(s.char_ref for s in by_w[w]),
                      sum(s.word_edits for s in by_w[w]), sum(s.word_ref for s in by_w[w])]
                     for w in writers], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(writers), size=(n_boot, len(writers)))
    tot = sums[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cer = tot[:, 0] / tot[:, 1]
        wer = tot[:, 2] / tot[:, 3]
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"cer_ci": np.nanpercentile(cer, q).tolist(),
            "wer_ci": np.nanpercentile(wer, q).tolist(), "n_boot": n_boot}


def evaluate(refs: dict[str, tuple[str, str]], hyps: dict[str, str], **norm) -> dict:
    """``refs``: id -> (writer, reference); ``hyps``: id -> hypothesis (missing = empty)."""
    scores = [score_sample(i, w, r, hyps.get(i, ""), **norm) for i, (w, r) in refs.items()]
    cer, wer = corpus_rates(scores)
    return {"cer": cer, "wer": wer, "n_samples": len(scores),
            "n_writers": len({s.writer for s in scores}), "scores": scores,
            "missing": sorted(set(refs) - set(hyps)), **bootstrap_writers(scores)}


def git_commit() -> str:
    try:
        from airwrite.config import PROJECT_ROOT

        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def append_result(path: str | Path, system: str, split: str, res: dict, config_hash: str,
                  notes: str = "") -> dict:
    """One row per evaluation in reports/results.csv (README 4.2 columns)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"date": dt.date.today().isoformat(), "git_commit": git_commit(), "system": system,
           "split": split, "cer": f"{res['cer']:.4f}", "wer": f"{res['wer']:.4f}",
           "n_samples": res["n_samples"], "n_writers": res["n_writers"],
           "config_hash": config_hash, "notes": notes}
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def write_sample_rows(path: str | Path, scores: list[SampleScore]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "writer", "ref", "hyp", "cer", "wer", "char_edits", "char_ref",
                    "word_edits", "word_ref"])
        for s in scores:
            w.writerow([s.id, s.writer, s.ref, s.hyp, f"{s.cer:.4f}", f"{s.wer:.4f}",
                        s.char_edits, s.char_ref, s.word_edits, s.word_ref])
    return path
