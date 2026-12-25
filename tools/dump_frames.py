"""Dump frames from a clip for inspection/calibration.

usage: python tools/dump_frames.py <clip.mp4> [--start 6] [--end 10] [--step 0.25] [--out out/frames]
"""
import argparse
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("clip")
ap.add_argument("--start", type=float, default=6.0)
ap.add_argument("--end", type=float, default=10.0)
ap.add_argument("--step", type=float, default=0.5)
ap.add_argument("--out", default="out/frames")
a = ap.parse_args()

out = Path(a.out) / Path(a.clip).stem.replace(" ", "_")
out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(a.clip)
t = a.start
while t <= a.end:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    if not ok:
        break
    cv2.imwrite(str(out / f"t{t:06.2f}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
    t += a.step
print(out)
