"""Audit clips: metadata, audio-track roles, and _0/_1 pairing.

usage: python tools/probe_clips.py [--limit N]
writes out/probe.json
"""
import argparse
import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vcoach import ffutil  # noqa: E402
from vcoach.config import CLIPS_ROOT, OUT_DIR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--audio-samples", type=int, default=6)
a = ap.parse_args()

clips = sorted(CLIPS_ROOT.rglob("*.mp4"))
if a.limit:
    clips = clips[: a.limit]

rows = []
for c in clips:
    info = ffutil.probe(c)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    auds = [s for s in info["streams"] if s["codec_type"] == "audio"]
    rows.append({
        "clip": str(c), "w": v["width"], "h": v["height"], "fps": v["r_frame_rate"],
        "dur": float(info["format"]["duration"]), "n_audio": len(auds),
        "audio_titles": [s.get("tags", {}).get("title") or s.get("tags", {}).get("handler_name") for s in auds],
    })

# Audio-track roles on a few clips: RMS per track + whether track2 ~= track0 + track1
audio_report = []
with tempfile.TemporaryDirectory() as td:
    for r in rows[: a.audio_samples]:
        sigs = []
        for t in range(r["n_audio"]):
            wav = ffutil.extract_audio(r["clip"], t, Path(td) / f"a{t}.wav")
            sigs.append(sf.read(wav)[0])
        n = min(len(s) for s in sigs)
        sigs = [s[:n] for s in sigs]
        rms = [float(np.sqrt(np.mean(s ** 2))) for s in sigs]
        corr = np.corrcoef(np.stack(sigs)).round(3).tolist() if len(sigs) > 1 else None
        mix_err = None
        if len(sigs) == 3:
            mix_err = float(np.sqrt(np.mean((sigs[2] - sigs[0] - sigs[1]) ** 2)) / (rms[2] + 1e-9))
        audio_report.append({"clip": Path(r["clip"]).name, "rms": rms, "corr": corr, "mix_err_t2_vs_t0+t1": mix_err})

# _0/_1 pairing: same base timestamp -> compare first/last frames
groups = defaultdict(list)
for r in rows:
    m = re.match(r"(.*)_(\d+)\.mp4$", Path(r["clip"]).name)
    if m:
        groups[m.group(1)].append((int(m.group(2)), r))


def frame_at(path, t):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(float) if ok else None


pairs = []
for base, items in groups.items():
    if len(items) < 2:
        continue
    items.sort()
    (_, r0), (_, r1) = items[0], items[1]
    f0_end, f1_start = frame_at(r0["clip"], r0["dur"] - 0.2), frame_at(r1["clip"], 0.1)
    f0_start = frame_at(r0["clip"], 0.1)
    d = lambda x, y: None if x is None or y is None else float(np.mean(np.abs(x - y)))  # noqa: E731
    pairs.append({"base": base, "n": len(items), "durs": [i[1]["dur"] for i in items],
                  "diff_end0_start1": d(f0_end, f1_start), "diff_start0_start1": d(f0_start, f1_start)})

OUT_DIR.mkdir(exist_ok=True)
report = {"clips": rows, "audio": audio_report, "pairs": pairs,
          "summary": {"n": len(rows), "res": sorted({f"{r['w']}x{r['h']}@{r['fps']}" for r in rows}),
                      "singletons": sum(1 for g in groups.values() if len(g) == 1),
                      "pairs": len(pairs)}}
(OUT_DIR / "probe.json").write_text(json.dumps(report, indent=2))
print(json.dumps({"summary": report["summary"], "audio": audio_report, "pairs": pairs[:8]}, indent=1))
