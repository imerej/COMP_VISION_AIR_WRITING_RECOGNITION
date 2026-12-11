"""Pen gesture + word segmentation: one ink sample per word.

Outputs per video id:
    data/ink/words/<id>.jsonl          one sample per word (labels from labels.csv when the
                                       word count matches)
    reports/segmentation/<id>.json     counts, boundary causes, word times
    reports/segmentation/<id>.png      words side by side, plus the hand state timeline

Usage:
    python scripts/segment_words.py data/landmarks/<id>.npz [...] [--writer w01] \
        [--config CFG] [key.sub=value ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from airwrite.config import dump_config, load_config, resolve_path
from airwrite.ink.gesture import HandState
from airwrite.ink.segment import boundaries, pen_track, segment_words
from airwrite.io.schemas import load_landmarks, save_ink


def read_labels(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["video_id"]: r["label"] for r in csv.DictReader(f)}


def figure(lm, cfg, samples, stats, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from airwrite.ink.gesture import finger_bends

    pt = pen_track(lm, cfg)
    word_b, line_b, _ = boundaries(pt, cfg)
    t = (pt.t_ms - pt.t_ms[0]) / 1000.0
    n = max(len(samples), 1)
    fig = plt.figure(figsize=(max(12, 3.2 * n), 8.5), dpi=100)
    gs = fig.add_gridspec(3, n, height_ratios=[2.2, 1, 1])
    for k, s in enumerate(samples):
        ax = fig.add_subplot(gs[0, k])
        a = s.to_array()
        for st in s.strokes():
            ax.plot(st[:, 0], st[:, 1], "-", lw=2, c="C0")
        hov = a[a[:, 3] == 0]
        ax.plot(hov[:, 0], hov[:, 1], ".", ms=1.5, c="0.7")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(f'{s.id.split("_")[-1]}: "{s.label or "?"}"  ({len(s.strokes())} strokes)',
                     fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[1, :])
    b = finger_bends(lm.lm_world)
    for j, name in enumerate(["index", "middle", "ring", "pinky"]):
        ax.plot(t, b[:, j], lw=1, label=name)
    g = cfg["gesture"]
    ax.axhline(g["theta_ext"], ls=":", c="k", lw=0.8)
    ax.axhline(g["theta_curl"], ls="--", c="k", lw=0.8)
    ax.set_ylabel("bend (deg)")
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    ax = fig.add_subplot(gs[2, :], sharex=ax)
    colors = {HandState.NONE: "0.85", HandState.WRITE: "C2", HandState.HOVER: "C1",
              HandState.PALM: "C4"}
    for s in HandState:
        m = pt.state == s
        ax.fill_between(t, 0, 1, where=m, color=colors[s], step="mid", label=s.name, lw=0)
    ax.fill_between(t, 1.05, 1.35, where=word_b, color="C3", step="mid", label="word break",
                    lw=0)
    for w in stats["words"]:
        ax.annotate(w["label"] or w["id"].split("_")[-1], ((w["t0_s"] + w["t1_s"]) / 2, 0.5),
                    ha="center", va="center", fontsize=9)
    ax.set_ylim(0, 1.4)
    ax.set_yticks([])
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", ncol=5, fontsize=8)
    fig.suptitle(f'{stats["video_id"]}: {stats["n_words"]} word(s)'
                 + (f' / {stats["n_expected"]} expected' if stats["n_expected"] else ""))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="npz files, then key.sub=value overrides")
    parser.add_argument("--writer", default="unknown")
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config, [a for a in args.inputs if "=" in a])
    files = [Path(a) for a in args.inputs if "=" not in a]
    labels = read_labels(args.labels or resolve_path(cfg["paths"]["raw"]) / "labels.csv")
    ink_dir = resolve_path(cfg["paths"]["ink"]) / "words"
    rep_dir = resolve_path("reports/segmentation")
    ink_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, rep_dir / "segment_words.config.yaml")

    for f in files:
        lm = load_landmarks(f)
        vid = lm.meta.get("video_id", f.stem)
        samples, stats = segment_words(lm, cfg, writer=args.writer, label=labels.get(vid, ""))
        if samples:
            save_ink(samples, ink_dir / f"{vid}.jsonl")
        figure(lm, cfg, samples, stats, rep_dir / f"{vid}.png")
        with open(rep_dir / f"{vid}.json", "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2, default=float)
        exp = stats["n_expected"]
        print(f"{vid}: {stats['n_words']} word(s)" + (f" / {exp} expected" if exp else "")
              + f", causes {stats['boundary_causes']}, dropped fragments "
              f"{stats['dropped_fragments']}, states "
              + ", ".join(f"{k} {100 * v:.0f}%" for k, v in stats["state_share"].items()))
        for w in stats["words"]:
            print(f"    {w['id']}: {w['t0_s']:5.2f}-{w['t1_s']:5.2f} s  {w['strokes']} stroke(s)"
                  f"  {w['points']} points  \"{w['label']}\"")
    print(f"\nink: {ink_dir}\nreports: {rep_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
