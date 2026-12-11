"""Overlay video: skeleton, fading fingertip trail and a side panel of x, y, speed, presence."""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from airwrite.io.schemas import Landmarks
from airwrite.tracking.review import INDEX_TIP, moving_average, speed, tip_px

# BGR is not used: frames are RGB throughout, colours below are RGB.
SKELETON = (0, 220, 255)
JOINT = (255, 255, 255)
TRAIL = (255, 60, 60)
CURSOR = (255, 200, 0)
PANEL_BG = (24, 24, 28)
GRID = (60, 60, 68)
TEXT = (220, 220, 220)
SERIES = {"x": (90, 170, 255), "y": (120, 220, 120), "speed": (255, 160, 60),
          "presence": (200, 200, 200)}


def hand_connections() -> list[tuple[int, int]]:
    from mediapipe.tasks.python import vision

    return [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]


def draw_hand(img: np.ndarray, pts: np.ndarray, conns: list[tuple[int, int]]) -> None:
    """Draw a skeleton from [21, 2] pixel points on an RGB image in place."""
    p = np.round(pts).astype(np.int32)
    for a, b in conns:
        cv2.line(img, tuple(p[a]), tuple(p[b]), SKELETON, 2, cv2.LINE_AA)
    for i, q in enumerate(p):
        cv2.circle(img, tuple(q), 4 if i == INDEX_TIP else 2, JOINT, -1, cv2.LINE_AA)


def draw_trail(img: np.ndarray, xy: np.ndarray, t_ms: np.ndarray, now_ms: int,
               trail_ms: float) -> None:
    """Fingertip trail over the last ``trail_ms``, fading with age, broken at gaps."""
    sel = (t_ms <= now_ms) & (t_ms > now_ms - trail_ms)
    idx = np.flatnonzero(sel)
    overlay = img.copy()
    for i, j in zip(idx[:-1], idx[1:], strict=True):
        if j != i + 1 or not (np.all(np.isfinite(xy[i])) and np.all(np.isfinite(xy[j]))):
            continue
        age = (now_ms - t_ms[j]) / trail_ms
        alpha = max(0.0, 1.0 - age)
        col = tuple(int(c * alpha + 40 * (1 - alpha)) for c in TRAIL)
        th = max(1, int(round(4 * alpha)))
        cv2.line(overlay, tuple(np.round(xy[i]).astype(int)), tuple(np.round(xy[j]).astype(int)),
                 col, th, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, dst=img)


class SidePanel:
    """Four stacked strips over the whole video, pre-rendered once; a cursor per frame."""

    def __init__(self, lm: Landmarks, width: int, height: int):
        self.w, self.h = width, height
        self.t0, self.t1 = float(lm.t_ms[0]), float(max(lm.t_ms[-1], lm.t_ms[0] + 1))
        xy = tip_px(lm)
        ok = np.all(np.isfinite(xy), axis=1)
        sm = xy.copy()
        if ok.sum() > 5:
            sm[ok] = moving_average(xy[ok], 3)
        v = speed(sm, lm.t_ms)
        fw, fh = lm.frame_size
        self.series = [
            ("x (px)", xy[:, 0], 0.0, float(fw), SERIES["x"]),
            ("y (px)", xy[:, 1], 0.0, float(fh), SERIES["y"]),
            ("speed (px/s)", v, 0.0, float(np.nanpercentile(v, 99)) if np.any(np.isfinite(v))
             else 1.0, SERIES["speed"]),
            ("hand present", lm.present.astype(float), -0.1, 1.1, SERIES["presence"]),
        ]
        self.t = lm.t_ms.astype(np.float64)
        self.base = self._render()

    def _tx(self, t: np.ndarray) -> np.ndarray:
        return 8 + (t - self.t0) / (self.t1 - self.t0) * (self.w - 16)

    def _render(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), PANEL_BG, np.uint8)
        n = len(self.series)
        sh = self.h // n
        for k, (name, y, lo, hi, col) in enumerate(self.series):
            top, bot = k * sh + 22, (k + 1) * sh - 8
            cv2.rectangle(img, (8, top), (self.w - 8, bot), GRID, 1)
            cv2.putText(img, name, (10, top - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT, 1,
                        cv2.LINE_AA)
            span = (hi - lo) or 1.0
            yy = bot - (np.clip(y, lo, hi) - lo) / span * (bot - top)
            xx = self._tx(self.t)
            ok = np.isfinite(yy)
            for s, e in _runs(ok):
                pts = np.stack([xx[s:e], yy[s:e]], axis=1).round().astype(np.int32)
                if len(pts) > 1:
                    cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
        dur = (self.t1 - self.t0) / 1000.0
        cv2.putText(img, f"0 s ... {dur:.1f} s", (10, self.h - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, TEXT, 1, cv2.LINE_AA)
        return img

    def frame(self, now_ms: int) -> np.ndarray:
        img = self.base.copy()
        x = int(round(float(self._tx(np.array([now_ms], dtype=np.float64))[0])))
        cv2.line(img, (x, 0), (x, self.h - 12), CURSOR, 1)
        return img


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    from airwrite.tracking.review import runs

    return runs(mask)


def render_overlay(
    lm: Landmarks,
    frames: Iterable[tuple[np.ndarray, int]],
    out_path: str | Path,
    trail_ms: float = 2000.0,
    panel_width: int = 360,
    crf: int = 23,
) -> dict:
    """Write an H.264 MP4 (VFR, timestamps from the landmarks file). Returns stats."""
    import av

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    conns = hand_connections()
    xy_all = lm.lm_img[:, :, :2].astype(np.float64) * lm.frame_size.astype(np.float64)
    tip = tip_px(lm)
    t_index = {int(t): i for i, t in enumerate(lm.t_ms)}
    fw, fh = (int(v) for v in lm.frame_size)
    panel = SidePanel(lm, panel_width, fh)
    out_w, out_h = fw + panel_width, fh
    out_w += out_w % 2
    out_h += out_h % 2
    n_written = n_unmatched = 0
    with av.open(str(out_path), "w") as c:
        s = c.add_stream("libx264", rate=30)
        s.width, s.height, s.pix_fmt = out_w, out_h, "yuv420p"
        s.time_base = Fraction(1, 1000)
        s.codec_context.time_base = Fraction(1, 1000)
        # no B-frames: with millisecond VFR timestamps they give non-monotonic DTS in MP4
        s.options = {"crf": str(crf), "preset": "veryfast", "bf": "0"}
        canvas = np.zeros((out_h, out_w, 3), np.uint8)
        for rgb, t_ms in frames:
            i = t_index.get(int(t_ms))
            if i is None:
                n_unmatched += 1
                continue
            img = rgb.copy()
            draw_trail(img, tip, lm.t_ms, int(t_ms), trail_ms)
            if lm.present[i]:
                draw_hand(img, xy_all[i], conns)
            else:
                cv2.rectangle(img, (1, 1), (fw - 2, fh - 2), (255, 40, 40), 3)
                cv2.putText(img, "no hand", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 40, 40), 2, cv2.LINE_AA)
            cv2.putText(img, f"{(t_ms - lm.t_ms[0]) / 1000:6.2f} s", (fw - 120, fh - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 1, cv2.LINE_AA)
            canvas[:fh, :fw] = img
            canvas[:fh, fw:fw + panel_width] = panel.frame(int(t_ms))
            fr = av.VideoFrame.from_ndarray(canvas, format="rgb24")
            fr.pts = int(t_ms - lm.t_ms[0])
            fr.time_base = Fraction(1, 1000)
            for p in s.encode(fr):
                c.mux(p)
            n_written += 1
        for p in s.encode():
            c.mux(p)
    return {"frames_written": n_written, "frames_unmatched": n_unmatched,
            "size": [out_w, out_h], "path": str(out_path)}


def needs_flip_for_writer_view(meta: dict) -> bool:
    """True when x must be flipped to read the writing as the writer sees it."""
    return not bool(meta.get("mirrored"))


def trail_png(lm: Landmarks, out_path: str | Path, title: str = "") -> Path:
    """Whole fingertip trail, coloured by time, in writer view.

    The camera faces the writer, so an unmirrored video shows writing right to left:
    writer view flips x unless the video is already mirrored (``meta.mirrored``).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    xy = tip_px(lm)
    fw, fh = (float(v) for v in lm.frame_size)
    flip = needs_flip_for_writer_view(lm.meta)
    if flip:
        xy[:, 0] = fw - xy[:, 0]
    t = (lm.t_ms - lm.t_ms[0]) / 1000.0
    fig, ax = plt.subplots(figsize=(8, 8 * fh / fw + 0.6), dpi=110)
    segs, cols = [], []
    for s, e in _runs(np.all(np.isfinite(xy), axis=1)):
        if e - s > 1:
            p = xy[s:e]
            segs.extend(np.stack([p[:-1], p[1:]], axis=1))
            cols.extend(t[s + 1:e])
    if segs:
        lc = LineCollection(segs, array=np.asarray(cols), cmap="viridis", linewidths=1.5)
        ax.add_collection(lc)
        fig.colorbar(lc, ax=ax, label="time (s)", fraction=0.04)
    ax.set_xlim(0, fw)
    ax.set_ylim(fh, 0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (px), writer view" + (" (camera x flipped)" if flip else ""))
    ax.set_ylabel("y (px)")
    ax.set_title(title or str(lm.meta.get("video_id", "")))
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
