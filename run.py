"""CLI: analyze clips and optionally get coaching.

python run.py <clip.mp4|folder> [--coach ollama|local|gemini|both|none] [--no-overlay]
"""
import argparse
import json
from pathlib import Path

from vcoach.analyze import analyze
from vcoach.coach import coach

ap = argparse.ArgumentParser()
ap.add_argument("target")
ap.add_argument("--coach", default="none", choices=["none", "ollama", "local", "gemini", "both"])
ap.add_argument("--no-overlay", action="store_true")
a = ap.parse_args()

t = Path(a.target)
clips = sorted(t.rglob("*.mp4")) if t.is_dir() else [t]
for c in clips:
    tl = analyze(str(c), overlay=not a.no_overlay)
    print(json.dumps({"clip": tl["clip"], "engagements": tl["engagements"]}, indent=1))
    if a.coach != "none":
        txt = coach(tl, [Path(p) for p in tl["keyframes"]][:4], a.coach)
        out = Path("out") / c.stem.replace(" ", "_") / f"coach_{a.coach}.md"
        out.write_text(txt, encoding="utf-8")
        print(txt)
