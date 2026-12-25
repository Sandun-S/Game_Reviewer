"""Enemy detection v0: HSV mask of the in-game Enemy Highlight Color (no ML model needed).

Swap for YOLO later (vcoach/detect_yolo.py) once weights are downloaded.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import load_rois, roi_px

_CFG = load_rois()


@dataclass
class Det:
    x: int
    y: int
    w: int
    h: int
    head: tuple[int, int]   # estimated head point (px)
    px: int                 # mask pixel count
    score: float


def _playfield_mask(w: int, h: int) -> np.ndarray:
    m = np.full((h, w), 255, np.uint8)
    for name in _CFG["playfield_exclude"]:
        x, y, rw, rh = roi_px(_CFG["rois"][name], w, h)
        m[y:y + rh, x:x + rw] = 0
    m[int(0.90 * h):, :] = 0                       # bottom HUD strip
    m[: int(0.10 * h), int(0.2 * w):int(0.8 * w)] = 0   # top team bars / timer
    # first-person viewmodel (gun + hands + muzzle flash zone): bottom-right wedge
    pts = np.array([
        [int(0.52 * w), h],
        [int(0.52 * w), int(0.60 * h)],
        [int(0.58 * w), int(0.40 * h)],
        [int(0.75 * w), int(0.40 * h)],
        [w, int(0.48 * h)],
        [w, h],
    ])
    cv2.fillPoly(m, [pts], 0)
    return m


_PF_CACHE: dict = {}


def detect(frame: np.ndarray, color: str | None = None, min_px: int = 25) -> list[Det]:
    h, w = frame.shape[:2]
    key = (w, h)
    if key not in _PF_CACHE:
        _PF_CACHE[key] = _playfield_mask(w, h)
    cfg = load_rois()
    color = color or cfg["enemy_highlight"]["active"]
    ranges = cfg["enemy_highlight"].get(color, cfg["enemy_highlight"]["red"])
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = np.zeros((h, w), np.uint8)
    for lo, hi in zip(ranges[::2], ranges[1::2]):
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    m &= _PF_CACHE[key]
    s = w / 1280
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(7 * s)), max(3, int(9 * s))))
    merged = cv2.dilate(m, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(merged, 8)
    dets = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        comp = (lab[y:y + bh, x:x + bw] == i) & (m[y:y + bh, x:x + bw] > 0)
        npx = int(comp.sum())
        if npx < min_px * s * s or bh < 8 * s:
            continue
        aspect = bh / max(1, bw)
        if aspect < 0.8 or aspect > 6:          # humanoid outlines are taller than wide
            continue
        fill = npx / (bw * bh)
        if fill > 0.6:                          # solid red blobs = textures/abilities, outlines are sparse
            continue
        top_rows = comp[: max(1, int(0.15 * bh))]
        ys, xs = np.nonzero(top_rows)
        hx = x + int(xs.mean()) if len(xs) else x + bw // 2
        hy = y + int(0.07 * bh)
        score = min(1.0, npx / (200 * s * s)) * (1 - abs(aspect - 2.5) / 6)
        dets.append(Det(int(x), int(y), int(bw), int(bh), (hx, hy), npx, round(float(score), 3)))
    dets.sort(key=lambda d: -d.score)
    return dets
