"""Training loop for InkCTC (README Prompts 11 and 12), driven by the config.

- Sources (manifest ``source`` column) are mixed by weight (``train.sources``), sampled with
  replacement each epoch, then grouped into length-bucketed batches.
- Augmentation (``augment`` section) runs on the fly on sources listed in ``train.augment_sources``.
- Adam, gradient-norm clipping, greedy CER / WER on each validation source every epoch,
  early stopping on own validation CER when it exists, otherwise on the first other source.
- Logs: ``<run>/log.csv`` always, TensorBoard when installed. Checkpoints hold the model
  config, the resolved config, git commit, labels and feature statistics.

Usage (CLI): python scripts/train.py [--init ckpt.pt] [--max-samples 1000] [key.sub=value ...]
"""

from __future__ import annotations

import csv
import logging
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from airwrite.config import config_hash, dump_config, resolve_path
from airwrite.data.augment import AR1, from_config
from airwrite.data.datasets import CharEncoder, InkDataset, pad_collate
from airwrite.eval.metrics import evaluate, git_commit
from airwrite.recog.ctc import ctc_loss, greedy_decode
from airwrite.recog.features import feature_stats, ink_features
from airwrite.recog.infer import save_checkpoint
from airwrite.recog.model import InkCTC

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- sampling


def mixing_weights(sources: list[str], weights: dict[str, float]) -> np.ndarray:
    """Per-sample probabilities so that each source gets its weight share overall
    (sources with weight 0 or missing are left out)."""
    sources = np.asarray(sources)
    p = np.zeros(len(sources))
    total = sum(weights.get(s, 0.0) for s in set(sources.tolist()))
    if total <= 0:
        raise ValueError(f"no training source has a positive weight: {weights}")
    for s in set(sources.tolist()):
        m = sources == s
        p[m] = weights.get(s, 0.0) / total / m.sum()
    return p / p.sum()


class MixedBucketSampler(Sampler[list[int]]):
    """Each epoch: draw ``n`` indices with ``probs`` (with replacement), sort them by length
    in chunks of ``bucket`` batches, cut into batches, shuffle the batches."""

    def __init__(self, lengths: list[int], probs: np.ndarray, batch_size: int,
                 n_per_epoch: int, bucket: int = 50, seed: int = 0):
        self.lengths = np.asarray(lengths)
        self.probs, self.bs, self.n = probs, batch_size, n_per_epoch
        self.bucket = bucket
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return math.ceil(self.n / self.bs)

    def __iter__(self):
        idx = self.rng.choice(len(self.lengths), size=self.n, replace=True, p=self.probs)
        chunk = self.bs * self.bucket
        batches = []
        for c in range(0, len(idx), chunk):
            part = idx[c: c + chunk]
            part = part[np.argsort(self.lengths[part], kind="stable")]
            batches += [part[i: i + self.bs].tolist() for i in range(0, len(part), self.bs)]
        self.rng.shuffle(batches)
        return iter(batches)


# --------------------------------------------------------------------------- helpers


class _Logger:
    def __init__(self, run_dir: Path):
        self.path = run_dir / "log.csv"
        self.rows: list[dict] = []
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(run_dir / "tb"))
        except ImportError:
            self.tb = None

    def log(self, row: dict) -> None:
        self.rows.append(row)
        keys = sorted({k for r in self.rows for k in r}, key=lambda k: (k != "epoch", k))
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
        if self.tb is not None:
            for k, v in row.items():
                if k != "epoch" and isinstance(v, int | float) and math.isfinite(v):
                    self.tb.add_scalar(k, v, row["epoch"])

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()


@torch.no_grad()
def evaluate_loader(model: InkCTC, ds: InkDataset, enc: CharEncoder, cfg: dict,
                    batch_size: int = 32) -> dict:
    model.eval()
    refs, hyps = {}, {}
    for b in DataLoader(ds, batch_size=batch_size, collate_fn=pad_collate):
        lp = model(b["features"], b["lengths"])
        for i, h in zip(b["ids"], greedy_decode(lp, b["lengths"], enc), strict=True):
            hyps[i] = h
        for i, w, r in zip(b["ids"], b["writers"], b["labels"], strict=True):
            refs[i] = (w, r)
    norm = {k: cfg["eval"][k] for k in ("lowercase", "collapse_spaces")}
    return evaluate(refs, hyps, **norm)


def compute_stats(rows: list[dict], enc: CharEncoder, cfg: dict, max_samples: int = 2000,
                  seed: int = 0) -> dict:
    ds = InkDataset(rows, enc, norm=cfg["norm"]["method"], dt_clip_s=cfg["features"]["dt_clip_s"])
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(ds))[:max_samples]
    return feature_stats([ink_features(ds.items[i], ds.norm, ds.dt_clip) for i in pick])


# --------------------------------------------------------------------------- main loop


def train(cfg: dict, rows: list[dict], run_dir: str | Path, init: str | Path | None = None,
          max_samples: int = 0, log_fn=print) -> dict:
    """``rows``: manifest rows (all splits). Returns a summary dict."""
    tcfg = cfg["train"]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    labels = cfg["charset"]["labels"]
    enc = CharEncoder(labels)
    norm, dtc = cfg["norm"]["method"], float(cfg["features"]["dt_clip_s"])

    weights = {k: float(v) for k, v in (tcfg.get("sources") or {"own": 1.0}).items()}
    tr_rows = [r for r in rows if r["split"] == "train" and weights.get(r["source"], 0) > 0]
    if max_samples:
        tr_rows = list(np.random.default_rng(seed).permutation(tr_rows)[:max_samples])
    if not tr_rows:
        raise ValueError("no training rows (check train.sources and the manifest splits)")

    ck = torch.load(init, map_location="cpu", weights_only=False) if init else None
    stats = ck["feature_stats"] if ck else compute_stats(tr_rows, enc, cfg, seed=seed)

    ar1_cfg = cfg["augment"].get("ar1_path")
    ar1_path = resolve_path(ar1_cfg) if ar1_cfg else None
    ar1 = AR1.load(ar1_path) if ar1_path and ar1_path.exists() else None
    aug_sources = set(tcfg.get("augment_sources", []))
    aug = from_config(cfg["augment"], ar1, seed=seed) if aug_sources else None

    # one dataset per source so augmentation can differ by source
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in tr_rows:
        by_src[r["source"]].append(r)
    parts = {s: InkDataset(rs, enc, norm, dtc, stats,
                           transform=aug if s in aug_sources else None)
             for s, rs in sorted(by_src.items())}
    train_ds = torch.utils.data.ConcatDataset(list(parts.values()))
    src_of = [s for s, d in parts.items() for _ in range(len(d))]
    lengths = [it.n_points for d in parts.values() for it in d.items]
    probs = mixing_weights(src_of, weights)
    n_epoch = int(tcfg.get("samples_per_epoch") or len(train_ds))
    sampler = MixedBucketSampler(lengths, probs, int(tcfg["batch_size"]), n_epoch,
                                 int(tcfg.get("bucket_batches", 50)), seed)
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=pad_collate,
                        num_workers=int(tcfg.get("num_workers", 0)))

    val_sets = {}
    val_max = int(tcfg.get("val_max_per_source", 0))
    for s in sorted({r["source"] for r in rows if r["split"] == "val"}):
        vr = [r for r in rows if r["split"] == "val" and r["source"] == s]
        if s != "own" and val_max and len(vr) > val_max:
            # fixed subset (same every epoch) to bound memory and evaluation time
            vr = list(np.random.default_rng(seed).permutation(vr)[:val_max])
        ds = InkDataset(vr, enc, norm, dtc, stats)
        if len(ds):
            val_sets[s] = ds
    stop_on = "own" if "own" in val_sets else (next(iter(val_sets)) if val_sets else None)

    mc = cfg["model"]
    model = InkCTC(int(mc["n_in"]), int(mc["hidden"]), int(mc["layers"]), float(mc["dropout"]),
                   len(labels))
    if ck:
        model.load_state_dict(ck["state_dict"])
    lr = float(tcfg["lr"]) * float(tcfg.get("lr_scale", 1.0))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = ctc_loss()
    logger = _Logger(run_dir)
    extra = {"config": cfg, "git_commit": git_commit(), "config_hash": config_hash(cfg),
             "init": str(init) if init else None}
    best, best_epoch, bad = math.inf, -1, 0
    patience = int(tcfg.get("patience", 10))
    tr_desc = ", ".join(f"{s} {len(d)}" for s, d in parts.items())
    va_desc = ", ".join(f"{s} {len(d)}" for s, d in val_sets.items()) or "none"
    log_fn(f"train: {len(train_ds)} samples ({tr_desc}), {n_epoch} per epoch; val: {va_desc}; "
           f"early stop on {stop_on or 'nothing (fixed epochs)'}; {model.n_params()} params, "
           f"lr {lr:g}")
    for epoch in range(1, int(tcfg.get("epochs", 50)) + 1):
        model.train()
        t0, tot, nb = time.perf_counter(), 0.0, 0
        for b in loader:
            opt.zero_grad()
            lp = model(b["features"], b["lengths"])
            loss = loss_fn(lp, b["targets"], b["lengths"], b["target_lengths"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            opt.step()
            tot, nb = tot + float(loss.detach()), nb + 1
        row = {"epoch": epoch, "train_loss": tot / max(nb, 1),
               "epoch_s": time.perf_counter() - t0}
        for s, ds in val_sets.items():
            res = evaluate_loader(model, ds, enc, cfg)
            row[f"val_{s}_cer"], row[f"val_{s}_wer"] = res["cer"], res["wer"]
        logger.log(row)
        log_fn("  " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                for k, v in row.items()))
        save_checkpoint(run_dir / "last.pt", model, labels, stats, norm, dtc,
                        {**extra, "epoch": epoch})
        score = row.get(f"val_{stop_on}_cer", row["train_loss"]) if stop_on else row["train_loss"]
        if score < best:
            best, best_epoch, bad = score, epoch, 0
            save_checkpoint(run_dir / "best.pt", model, labels, stats, norm, dtc,
                            {**extra, "epoch": epoch, "score": score})
        else:
            bad += 1
            if stop_on and bad >= patience:
                log_fn(f"early stop at epoch {epoch} (best {best:.4f} at {best_epoch})")
                break
    logger.close()
    return {"best_score": best, "best_epoch": best_epoch, "stopped_on": stop_on,
            "epochs_run": epoch, "run_dir": str(run_dir)}
