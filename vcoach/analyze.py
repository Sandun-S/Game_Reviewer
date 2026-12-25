"""Per-clip analysis: events -> per-engagement metrics (enemy/crosshair, camera motion, audio)
-> timeline.json, keyframes, and one continuous annotated overlay.mp4 with game audio."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from . import audio, ffutil
from .config import OUT_DIR, px_to_deg
from .enemy import detect
from .events import Event, events_json, find_events, iter_frames
from .motion import MotionTracker

PRE, POST = 3.0, 0.7   # seconds around each event
MAX_EVENTS = 5


def out_dir_for(path: str | Path, out_root: Path = OUT_DIR) -> Path:
    return out_root / Path(path).stem.replace(" ", "_")


def _nearest(dets, w, h):
    return min(dets, key=lambda d: (d.head[0] - w / 2) ** 2 + (d.head[1] - h / 2) ** 2) if dets else None


def _engagement(path: str, ev_t: float, shots: list[float], w: int, h: int) -> tuple[dict, dict]:
    mt = MotionTracker(w, h)
    first_seen, first_det, keyframes = None, None, {}
    yaw = pitch = 0.0
    last = None
    for i, t, f in iter_frames(path, 1, max(0, ev_t - PRE), ev_t + POST):
        m = mt.step(f)
        yaw += m["yaw"]; pitch += m["pitch"]
        d = _nearest(detect(f), w, h)
        if d and first_seen is None:
            ox, oy = px_to_deg(d.head[0] - w / 2, d.head[1] - h / 2, w, h)
            first_seen, first_det = t, [round(ox, 2), round(oy, 2)]
            keyframes["first_seen"] = f.copy()
        if abs(t - (ev_t - 1.0)) < 0.02:
            keyframes["t-1s"] = f.copy()
        if abs(t - ev_t) < 0.02:
            keyframes["event"] = f.copy()
        last = (yaw, pitch)
    win_shots = [s for s in shots if ev_t - PRE <= s <= ev_t + 0.1]
    first_shot = next((s for s in win_shots if first_seen is None or s >= first_seen), None)
    return {
        "enemy_first_seen": first_seen,
        "crosshair_offset_deg_at_first_seen": first_det,
        "first_shot": first_shot,
        "reaction_ms": round((first_shot - first_seen) * 1000) if first_seen is not None and first_shot else None,
        "shots_in_window": len(win_shots),
        "camera_turn_deg_in_window": [round(last[0], 2), round(last[1], 2)] if last else None,
    }, keyframes


def render_overlay(path: str, t0: float, t1: float, events: list[Event], shots: list[float], out: Path, fps: float, w: int, h: int):
    raw = out / "_overlay_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i, t, f in iter_frames(path, 1, t0, t1):
        dets = detect(f)
        d = _nearest(dets, w, h)
        cv2.drawMarker(f, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 16, 1)
        for dd in dets[:3]:
            cv2.rectangle(f, (dd.x, dd.y), (dd.x + dd.w, dd.y + dd.h), (0, 200, 255), 1)
        if d:
            ox, oy = px_to_deg(d.head[0] - w / 2, d.head[1] - h / 2, w, h)
            cv2.line(f, (w // 2, h // 2), d.head, (0, 0, 255), 2)
            cv2.putText(f, f"off {ox:+.1f},{oy:+.1f} deg", (w // 2 + 12, h // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if any(abs(s - t) < 0.02 for s in shots):
            cv2.circle(f, (w // 2, h // 2), 14, (0, 255, 255), 2)
        near = [e for e in events if 0 <= t - e.t < 0.8]
        if near:
            cv2.putText(f, near[0].kind.upper(), (w // 2 - 40, int(0.62 * h)), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 255, 0) if near[0].kind == "kill" else (0, 0, 255), 3)
        cv2.putText(f, f"t={t:5.2f}", (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        vw.write(f)
    vw.release()
    try:
        ffutil.mux_h264(raw, path, t0, t1 - t0, out / "overlay.mp4")
        raw.unlink(missing_ok=True)
    except Exception:
        raw.replace(out / "overlay.mp4")


def analyze(path: str, out_root: Path = OUT_DIR, overlay: bool = True) -> dict:
    path = str(path)
    out = out_dir_for(path, out_root)
    (out / "keyframes").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(path)
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30
    dur = cap.get(7) / fps
    cap.release()

    events, _ = find_events(path)
    if not events:   # fallback: Outplayed puts the moment ~8s in
        events = [Event("unknown", min(8.0, dur - 1), int(min(8.0, dur - 1) * fps))]
    events = events[:MAX_EVENTS]
    try:
        y, sr = audio.load_track(path)
        shots = [o["t"] for o in audio.onsets(y, sr)]
    except Exception:
        shots = []

    engagements, kf_paths = [], []
    for k, ev in enumerate(events):
        eng, kfs = _engagement(path, ev.t, shots, w, h)
        eng.update(kind=ev.kind, t_event=ev.t)
        engagements.append(eng)
        for name, img in kfs.items():
            p = out / "keyframes" / f"e{k}_{name}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            kf_paths.append(str(p))

    t0 = max(0.0, events[0].t - PRE)
    t1 = min(dur, events[-1].t + 1.5)
    if overlay:
        render_overlay(path, t0, t1, events, shots, out, fps, w, h)
    tl = {"clip": Path(path).name, "source": path, "resolution": [w, h], "duration": round(dur, 2),
          "overlay_span": [round(t0, 3), round(t1, 3)],
          "events": events_json(events), "engagements": engagements, "audio_onsets": shots[:60],
          "keyframes": kf_paths}
    (out / "timeline.json").write_text(json.dumps(tl, indent=1))
    return tl
