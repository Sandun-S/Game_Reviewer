"""Camera (mouse) motion via phase correlation on the centre of the screen."""
from __future__ import annotations

import cv2
import numpy as np

from .config import px_to_deg


class MotionTracker:
    def __init__(self, w: int, h: int, scale: float = 0.5):
        self.w, self.h, self.scale = w, h, scale
        # centre band, avoids HUD + viewmodel
        self.roi = (int(0.25 * w), int(0.15 * h), int(0.5 * w), int(0.40 * h))
        rw, rh = int(self.roi[2] * scale), int(self.roi[3] * scale)
        self.win = cv2.createHanningWindow((rw, rh), cv2.CV_32F)
        self.prev = None

    def _prep(self, frame):
        x, y, rw, rh = self.roi
        g = cv2.cvtColor(frame[y:y + rh, x:x + rw], cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return np.float32(g)

    def step(self, frame) -> dict:
        """Returns yaw/pitch delta in degrees since previous frame (+yaw = turned right, +pitch = looked down)."""
        cur = self._prep(frame)
        if self.prev is None:
            self.prev = cur
            return {"yaw": 0.0, "pitch": 0.0, "conf": 0.0}
        (dx, dy), conf = cv2.phaseCorrelate(self.prev, cur, self.win)
        self.prev = cur
        dx, dy = dx / self.scale, dy / self.scale
        yaw, pitch = px_to_deg(-dx, -dy, self.w, self.h)
        return {"yaw": round(yaw, 3), "pitch": round(pitch, 3), "conf": round(float(conf), 3)}
