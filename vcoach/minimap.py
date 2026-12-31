"""Minimap geometry & teammate isolation analyzer (pure OpenCV).

Detects the player's own yellow/gold marker and alive teammate teal/green circular
icons inside the minimap ROI, then computes Euclidean distance to the nearest
teammate (normalized to minimap width so it works at 720p, 1080p, 1440p).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .config import load_rois, roi_px

# Normalized distance (fraction of minimap width) within which a teammate can refrag in <= 3s
TRADEABLE_NORM_THRESH = 0.23


def analyze_minimap(frame: np.ndarray, cfg: dict | None = None) -> dict:
    """Return player position, teammate count, nearest teammate distance, and tradeable flag."""
    cfg = cfg or load_rois()
    h, w = frame.shape[:2]
    mx, my, mw, mh = roi_px(cfg["rois"]["minimap"], w, h)
    mm = frame[my : my + mh, mx : mx + mw]
    if mm.size == 0 or mw < 40 or mh < 40:
        return {
            "player_found": False,
            "teammates_detected": 0,
            "nearest_teammate_px": None,
            "nearest_teammate_norm": None,
            "tradeable": None,
        }

    # Normalize crop to 260x260 so area/distance thresholds are resolution-independent
    ref = 260
    mm_r = cv2.resize(mm, (ref, ref), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(mm_r, cv2.COLOR_BGR2HSV)

    # 1. Player icon: bright yellow/gold circle + arrow (H: 18..36, S: 110..255, V: 155..255)
    ym = cv2.inRange(hsv, np.array([18, 110, 155]), np.array([36, 255, 255]))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ym = cv2.morphologyEx(ym, cv2.MORPH_CLOSE, k3)
    n_y, _, stats_y, cent_y = cv2.connectedComponentsWithStats(ym, 8)
    player_pt = None
    best_score = -1.0
    for i in range(1, n_y):
        x, y, bw, bh, area = stats_y[i]
        # Player marker on 260x260 minimap is ~25-260 px, compact, not touching the outer 6px edge
        if area < 18 or area > 420:
            continue
        if x < 6 or y < 6 or (x + bw) > ref - 6 or (y + bh) > ref - 6:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 2.6:
            continue
        # Prefer compact blobs closer to the minimap center (when "Keep Player Centered" is on or off)
        cx, cy = float(cent_y[i][0]), float(cent_y[i][1])
        center_dist = math.hypot(cx - ref / 2, cy - ref / 2) / ref
        score = min(area, 180) / 180.0 - 0.35 * center_dist
        if score > best_score:
            best_score = score
            player_pt = (cx, cy)

    # 2. Teammate icons: teal/green circular outlines/markers around ally agent portraits
    tm = cv2.inRange(hsv, np.array([72, 95, 130]), np.array([98, 255, 255]))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tm_closed = cv2.morphologyEx(tm, cv2.MORPH_CLOSE, k5)
    n_t, _, stats_t, cent_t = cv2.connectedComponentsWithStats(tm_closed, 8)
    teammates: list[tuple[float, float]] = []
    for i in range(1, n_t):
        x, y, bw, bh, area = stats_t[i]
        # Circular teammate portrait ring is ~35-520 px, roughly square (rejects long site/barrier lines)
        if area < 30 or area > 650:
            continue
        if bw < 6 or bh < 6 or bw > 36 or bh > 36:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 1.85:
            continue
        cx, cy = float(cent_t[i][0]), float(cent_t[i][1])
        # Skip if overlapping player marker itself
        if player_pt and math.hypot(cx - player_pt[0], cy - player_pt[1]) < 10.0:
            continue
        teammates.append((cx, cy))

    if not player_pt or not teammates:
        return {
            "player_found": player_pt is not None,
            "teammates_detected": len(teammates),
            "nearest_teammate_px": None,
            "nearest_teammate_norm": None,
            "tradeable": False if (player_pt and len(teammates) == 0) else None,
        }

    dists = [math.hypot(tx - player_pt[0], ty - player_pt[1]) for tx, ty in teammates]
    nearest_px = round(min(dists), 1)
    nearest_norm = round(nearest_px / ref, 3)
    return {
        "player_found": True,
        "teammates_detected": len(teammates),
        "nearest_teammate_px": nearest_px,
        "nearest_teammate_norm": nearest_norm,
        "tradeable": bool(nearest_norm <= TRADEABLE_NORM_THRESH),
    }
