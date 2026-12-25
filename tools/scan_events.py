"""Run event locator over all clips and print a summary table.

usage: python tools/scan_events.py [--limit N] -> out/events_scan.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vcoach.config import CLIPS_ROOT, OUT_DIR  # noqa: E402
from vcoach.events import events_json, find_events  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--start", type=int, default=0)
a = ap.parse_args()
clips = sorted(CLIPS_ROOT.rglob("*.mp4"))[a.start:]
if a.limit:
    clips = clips[: a.limit]
res = []
for n, c in enumerate(clips, a.start):
    t0 = time.time()
    ev, _ = find_events(str(c))
    res.append({"i": n, "clip": c.name, "events": events_json(ev)})
    print(f"{n:3d} {c.stem[-20:]:22s} {time.time()-t0:4.1f}s  " +
          " ".join(f"{e.kind[0].upper()}@{e.t:.2f}" for e in ev))
(OUT_DIR / "events_scan.json").write_text(json.dumps(res, indent=1))
