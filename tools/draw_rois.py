"""Draw all ROIs + killfeed row grid on an image to verify calibration.

usage: python tools/draw_rois.py <frame.jpg> [<frame2.jpg> ...]  -> writes *_rois.jpg next to each
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vcoach.config import load_rois, roi_px  # noqa: E402

cfg = load_rois()
for p in sys.argv[1:]:
    im = cv2.imread(p)
    h, w = im.shape[:2]
    for name, r in cfg["rois"].items():
        x, y, rw, rh = roi_px(r, w, h)
        cv2.rectangle(im, (x, y), (x + rw, y + rh), (0, 255, 255), 1)
        cv2.putText(im, name, (x, max(10, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    kr = cfg["killfeed_rows"]
    for i in range(kr["max_rows"]):
        y0 = int((kr["top"] + i * kr["pitch"]) * h)
        cv2.line(im, (int(0.77 * w), y0), (int(kr["right"] * w), y0), (255, 0, 255), 1)
    cv2.drawMarker(im, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
    out = str(Path(p).with_name(Path(p).stem + "_rois.jpg"))
    cv2.imwrite(out, im)
    print(out)
