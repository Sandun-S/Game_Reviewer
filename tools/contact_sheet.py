"""Contact sheet: one frame per clip at time t (or relative to end) for quick visual triage.

usage: python tools/contact_sheet.py --t 9 [--from-end] [--start 0 --count 16] [--crop x,y,w,h]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vcoach.config import CLIPS_ROOT, OUT_DIR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--t", type=float, default=9.0)
ap.add_argument("--from-end", action="store_true")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--count", type=int, default=16)
ap.add_argument("--cols", type=int, default=4)
ap.add_argument("--crop", default="")
ap.add_argument("--tile-w", type=int, default=480)
ap.add_argument("--out", default="")
a = ap.parse_args()

clips = sorted(CLIPS_ROOT.rglob("*.mp4"))[a.start:a.start + a.count]
tiles = []
for i, c in enumerate(clips):
    cap = cv2.VideoCapture(str(c))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    t = dur - a.t if a.from_end else a.t
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t) * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        f = np.zeros((720, 1280, 3), np.uint8)
    if a.crop:
        x, y, w, h = map(int, a.crop.split(","))
        f = f[y:y + h, x:x + w]
    th = int(f.shape[0] * a.tile_w / f.shape[1])
    f = cv2.resize(f, (a.tile_w, th))
    cv2.putText(f, f"{a.start + i}: {c.stem[-16:]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    tiles.append(f)
while len(tiles) % a.cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
sheet = np.vstack(rows)
out = Path(a.out or OUT_DIR / f"sheet_t{a.t}{'_end' if a.from_end else ''}_{a.start}.jpg")
out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out)
