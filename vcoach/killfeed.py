"""Killfeed parsing: find rows involving the player and classify kill/death.

Valorant marks the player's own rows with a yellow portrait backing + chevron:
  own kill  -> yellow block at the LEFT end of the row (player is the killer)
  own death -> yellow block at the RIGHT end of the row (player is the victim)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import load_rois

_CFG = load_rois()


def _mask(hsv: np.ndarray, ranges: list) -> np.ndarray:
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in zip(ranges[::2], ranges[1::2]):
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return m


@dataclass
class Row:
    idx: int
    kind: str          # "kill" | "death"
    blob_x: int        # yellow block centre (px, frame coords)
    row_x0: int        # row left edge (px)
    row_x1: int        # row right edge (px)
    area: int


def _row_extent(hsv_band: np.ndarray) -> tuple[int, int] | None:
    mid = hsv_band[hsv_band.shape[0] // 2]
    sat = (mid[:, 1] > 90) & (mid[:, 2] > 90)
    idx = np.where(sat)[0]
    if len(idx) < 20:
        return None
    return int(idx.min()), int(idx.max())


def own_rows(frame: np.ndarray) -> list[Row]:
    h, w = frame.shape[:2]
    s = w / 1280
    kr = _CFG["killfeed_rows"]
    yellow = _CFG["colors_hsv"]["own_row_yellow"]
    x_lo = int(0.765 * w)
    rows = []
    for i in range(kr["max_rows"]):
        y0 = int((kr["top"] + i * kr["pitch"]) * h) - int(2 * s)
        y1 = int((kr["top"] + i * kr["pitch"] + kr["height"]) * h) + int(3 * s)
        band = frame[max(0, y0):y1, x_lo:w]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        ym = _mask(hsv, yellow)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(ym, 8)
        best = None
        for k in range(1, n):
            x, y, bw, bh, area = stats[k]
            # Real own-row marker is a bright yellow frame + chevron (area ~220-340 at 720p)
            # that spans almost the full height of the row. Rejects yellow hair (~76 px) and tan walls (>550 px).
            if 150 * s * s <= area <= 550 * s * s and bh >= 0.72 * band.shape[0] and (best is None or area > best[1]):
                best = (k, area, cent[k][0])
        if best is None:
            continue
        ext = _row_extent(hsv)
        if ext is None:
            continue
        rx0, rx1 = ext
        if x_lo + rx1 < kr["right"] * w - 10 * s:   # real rows are right-aligned (rejects Shooting Error widget)
            continue
        width = max(1, rx1 - rx0)
        if width < 150 * s:
            continue
        # real rows are solid colour bars: mostly saturated, containing BOTH ally teal and enemy red
        mid = hsv[hsv.shape[0] // 2, rx0:rx1 + 1]
        if np.mean((mid[:, 1] > 90) & (mid[:, 2] > 90)) < 0.30:
            continue
        col = _CFG["colors_hsv"]
        inner = hsv[int(0.3 * hsv.shape[0]):int(0.7 * hsv.shape[0]), rx0:rx1 + 1]
        teal = _mask(inner, col["ally_teal"]).mean() / 255
        red = _mask(inner, col["enemy_red"]).mean() / 255
        if teal < 0.06 or red < 0.06:
            continue
        if best[2] < rx0 - 6 * s or best[2] > rx1 + 6 * s:
            continue
        if best[2] - rx0 < 0.18 * width:
            kind = "kill"
        elif rx1 - best[2] < 0.18 * width:
            kind = "death"
        else:
            continue
        rows.append(Row(i, kind, int(x_lo + best[2]), x_lo + rx0, x_lo + rx1, int(best[1])))
    return rows


def ally_kill_rows(frame: np.ndarray) -> int:
    """Count killfeed rows where a TEAMMATE (non-self) killed an enemy:
    ally_teal dominates the left half and enemy_red dominates the right half,
    without the player's yellow own-row marker."""
    h, w = frame.shape[:2]
    s = w / 1280
    kr = _CFG["killfeed_rows"]
    col = _CFG["colors_hsv"]
    x_lo = int(0.765 * w)
    count = 0
    for i in range(kr["max_rows"]):
        y0 = int((kr["top"] + i * kr["pitch"]) * h) - int(2 * s)
        y1 = int((kr["top"] + i * kr["pitch"] + kr["height"]) * h) + int(3 * s)
        band = frame[max(0, y0):y1, x_lo:w]
        if band.size == 0:
            continue
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        ext = _row_extent(hsv)
        if ext is None:
            continue
        rx0, rx1 = ext
        if x_lo + rx1 < kr["right"] * w - 10 * s or (rx1 - rx0) < 150 * s:
            continue
        mid_x = (rx0 + rx1) // 2
        y_a, y_b = int(0.28 * hsv.shape[0]), int(0.72 * hsv.shape[0])
        left_half = hsv[y_a:y_b, rx0:mid_x]
        right_half = hsv[y_a:y_b, mid_x:rx1 + 1]
        if left_half.size == 0 or right_half.size == 0:
            continue
        l_teal = _mask(left_half, col["ally_teal"]).mean() / 255
        r_red = _mask(right_half, col["enemy_red"]).mean() / 255
        if l_teal >= 0.14 and r_red >= 0.14:
            # Exclude player's own kill row (bright yellow on left)
            l_yellow = _mask(left_half, col["own_row_yellow"]).mean() / 255
            if l_yellow < 0.08:
                count += 1
    return count
