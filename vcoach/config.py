from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
TEMPLATE_DIR = CONFIG_DIR / "templates"
OUT_DIR = ROOT / "out"
CLIPS_ROOT = Path(r"D:\Movies\Games\Valorant\Outplayed\VALORANT")

# Event is ~8s into each Outplayed clip; analyze this window densely.
DENSE_WINDOW = (4.0, 12.0)
SPARSE_FPS = 2
HFOV_DEG = 103.0  # Valorant horizontal FOV at 16:9


def load_rois() -> dict:
    """ROIs stored as fractions of width/height -> resolution independent (720p & 1080p)."""
    return json.loads((CONFIG_DIR / "rois.json").read_text())


def roi_px(roi: dict, w: int, h: int) -> tuple[int, int, int, int]:
    return (int(roi["x"] * w), int(roi["y"] * h), int(roi["w"] * w), int(roi["h"] * h))


def px_to_deg(dx: float, dy: float, w: int, h: int) -> tuple[float, float]:
    """Pinhole projection: pixel offset from centre -> yaw/pitch degrees."""
    import math
    f = (w / 2) / math.tan(math.radians(HFOV_DEG / 2))
    return math.degrees(math.atan(dx / f)), math.degrees(math.atan(dy / f))
