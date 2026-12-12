"""Synthetic air-style ink built from real pen-written letters (UJI Pen Characters v2).

A word is drawn by one UJI writer: one glyph per letter, scaled to a random x-height in hand
units, placed on a common baseline and chained left to right. Inside a word the strokes are
joined by pen-down connectors, as in gesture-mode air writing where the finger keeps
writing until the word ends. Between words the pen is up for 0.8-2 s (closed hand).
UJI has no timing, so time is assigned from a speed in hand units per second that slows at
sharp turns, then the path is resampled on a uniform time grid.

Labels never reuse the recording prompt lists: they are pseudo-words from a letter-bigram
model of those lists (exact prompt words rejected) and uniformly random letter strings,
so the own-data evaluation keeps no vocabulary advantage.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from airwrite.data.uji import Glyph
from airwrite.io.schemas import InkSample

XH_CHARS = set("acemnorsuvwxz")
DESCENDERS = set("gpqy")
LETTERS = "abcdefghijklmnopqrstuvwxyz"


@dataclass
class SynthConfig:
    xheight: tuple[float, float] = (0.4, 0.65)      # hand units (own words: ~1.15 tall)
    speed: tuple[float, float] = (1.3, 2.8)         # hand units / s (own median ~2.0)
    char_speed_jitter: float = 0.2                  # per-letter speed factor 1 +- this
    turn_slowdown: float = 1.5                      # speed / (1 + k * turn / pi)
    letter_gap: tuple[float, float] = (0.05, 0.3)   # x gap between letters, in x-heights
    word_gap: tuple[float, float] = (0.4, 1.2)      # x gap between words, in x-heights
    hover_s: tuple[float, float] = (0.8, 2.0)       # pen-up time between words
    dt_ms: tuple[float, ...] = (25.0, 33.3, 50.0)   # sampling step choices
    p_phrase: float = 0.25                          # 2-4 words instead of one
    p_random: float = 0.3                           # uniform letters instead of pseudo-word


def writer_xheight(chars: dict[str, list[Glyph]]) -> float:
    """Median bbox height of x-height letters for one writer (tablet units)."""
    hs = []
    for c in XH_CHARS:
        for g in chars.get(c, []):
            p = np.concatenate(g.strokes)
            hs.append(np.ptp(p[:, 1]))
    if not hs:
        raise ValueError("writer has no x-height letters")
    return float(np.median(hs))


def place_glyph(g: Glyph, scale: float, xh: float) -> list[np.ndarray]:
    """Strokes scaled to hand units, left edge at x = 0, baseline at y = 0 (y down, so the
    x-height line is y = -xh)."""
    st = [s * scale for s in g.strokes if len(s)]
    p = np.concatenate(st)
    x0, y0 = p.min(0)
    y1 = p[:, 1].max()
    if g.char in DESCENDERS:
        dy = -xh - y0                 # top on the x-height line
    elif g.char == "j":
        dy = 0.6 * xh - y1            # bottom half an x-height below the baseline
    elif g.char == "'":
        dy = -1.0 * xh - y1           # floats above the x-height line
    else:
        dy = -y1                      # bottom on the baseline
    return [s + np.array([-x0, dy]) for s in st]


def _turns(v: np.ndarray) -> np.ndarray:
    """Turning angle (rad) at each vertex; 0 at the ends."""
    out = np.zeros(len(v))
    if len(v) < 3:
        return out
    d = np.diff(v, axis=0)
    a = np.arctan2(d[:, 1], d[:, 0])
    t = np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi)
    out[1:-1] = t
    return out


def _timed_path(pieces: list[tuple[np.ndarray, int, float | None, float]],
                speed: float, turn_k: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """pieces: (vertices [n, 2], pen, duration_s or None, speed factor).
    Returns vertex xy [M, 2], times in ms [M] (strictly increasing), pen of the segment
    starting at each vertex [M]."""
    xy, tt, pen = [pieces[0][0][:1]], [np.zeros(1)], []
    t = 0.0
    for verts, p, dur, mult in pieces:
        v = np.vstack([xy[-1][-1:], verts])        # start from where the pen is
        seg = np.hypot(*np.diff(v, axis=0).T)
        if dur is not None:
            w = seg / seg.sum() if seg.sum() > 0 else np.full(len(seg), 1 / len(seg))
            dts = w * dur * 1000.0
        else:
            tr = _turns(v)[:-1]
            dts = seg / (speed * mult / (1 + turn_k * tr / np.pi)) * 1000.0
        dts = np.maximum(dts, 1.0)                 # keep times strictly increasing
        times = t + np.cumsum(dts)
        xy.append(v[1:])
        tt.append(times)
        pen.extend([p] * len(seg))
        t = float(times[-1])
    pen.append(pen[-1] if pen else 1)
    return np.vstack(xy), np.concatenate(tt), np.asarray(pen)


def compose(text: str, glyphs: dict[str, list[Glyph]], rng: np.random.Generator,
            cfg: SynthConfig) -> np.ndarray:
    """[N, 4] points (x, y, t_ms, pen) in hand units for ``text`` in one writer's hand."""
    xh_w = writer_xheight(glyphs)
    xh = rng.uniform(*cfg.xheight)
    scale = xh / xh_w
    pieces: list[tuple[np.ndarray, int, float | None, float]] = []
    x = 0.0
    for wi, word in enumerate(text.split(" ")):
        if wi:
            x += rng.uniform(*cfg.word_gap) * xh
        first_in_word = True
        for ci, c in enumerate(word):
            if ci:
                x += rng.uniform(*cfg.letter_gap) * xh
            opts = glyphs[c]
            st = place_glyph(opts[rng.integers(len(opts))], scale, xh)
            st = [s + np.array([x, 0.0]) for s in st]
            mult = 1.0 + rng.uniform(-cfg.char_speed_jitter, cfg.char_speed_jitter)
            for s in st:
                if not pieces:
                    pieces.append((s, 1, None, mult))
                elif first_in_word and wi:
                    pieces.append((s[:1], 0, rng.uniform(*cfg.hover_s), 1.0))  # hand closed
                    pieces.append((s[1:] if len(s) > 1 else s, 1, None, mult))
                else:
                    pieces.append((s, 1, None, mult))      # connector + stroke, pen down
                first_in_word = False
            x = max(float(np.concatenate(st)[:, 0].max()), x)
    xy, tv, pen_v = _timed_path(pieces, rng.uniform(*cfg.speed), cfg.turn_slowdown)
    dt = float(rng.choice(cfg.dt_ms))
    grid = np.arange(0.0, tv[-1] + 1e-9, dt)
    if grid[-1] < tv[-1]:
        grid = np.r_[grid, tv[-1]]
    gx = np.interp(grid, tv, xy[:, 0])
    gy = np.interp(grid, tv, xy[:, 1])
    seg = np.clip(np.searchsorted(tv, grid, side="right") - 1, 0, len(pen_v) - 1)
    gp = pen_v[seg].astype(float)
    gp[-1] = 1.0
    return np.stack([gx, gy, grid, gp], 1)


class TextSampler:
    """Pseudo-words from a letter-bigram model of ``words`` (exact ``banned`` strings are
    rejected) and uniform random letter strings."""

    def __init__(self, words: list[str], banned: set[str], cfg: SynthConfig):
        self.cfg, self.banned = cfg, banned
        nxt: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for w in words:
            for a, b in zip("^" + w, w + "$", strict=True):
                nxt[a][b] += 1
        self.table = {a: (list(d), np.array(list(d.values()), float) / sum(d.values()))
                      for a, d in nxt.items()}

    def pseudo_word(self, rng: np.random.Generator, max_len: int = 12) -> str:
        for _ in range(100):
            out, a = [], "^"
            while len(out) < max_len:
                keys, p = self.table[a]
                a = keys[rng.choice(len(keys), p=p)]
                if a == "$":
                    break
                out.append(a)
            w = "".join(out).strip("'")
            if len(w) >= 2 and w not in self.banned and "''" not in w:
                return w
        return self.random_word(rng)

    def random_word(self, rng: np.random.Generator) -> str:
        return "".join(rng.choice(list(LETTERS), size=int(rng.integers(1, 9))))

    def word(self, rng: np.random.Generator) -> str:
        return self.random_word(rng) if rng.random() < self.cfg.p_random \
            else self.pseudo_word(rng)

    def sample(self, rng: np.random.Generator) -> str:
        n = int(rng.integers(2, 5)) if rng.random() < self.cfg.p_phrase else 1
        return " ".join(self.word(rng) for _ in range(n))


def make_sample(idx: int, seed: int, writers: dict[str, dict[str, list[Glyph]]],
                names: list[str], texts: TextSampler, cfg: SynthConfig) -> InkSample:
    """Deterministic in (seed, idx)."""
    rng = np.random.default_rng([seed, idx])
    w = names[int(rng.integers(len(names)))]
    label = texts.sample(rng)
    pts = compose(label, writers[w], rng, cfg)
    return InkSample(id=f"synuji_{idx:06d}", writer=w, label=label, source="synthetic",
                     mode="gesture", units="hand", points=pts.tolist(),
                     meta={"generator": "uji_v1", "seed": seed, "flags": []})
