"""Per-clip analysis: events -> per-engagement metrics (enemy/crosshair, multi-enemy/crossfire,
shooting error, camera motion, audio) -> timeline.json, keyframes, and browser-playable overlay.mp4."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import audio, ffutil
from .config import OUT_DIR, load_rois, px_to_deg, roi_px
from .enemy import detect
from .events import Event, events_json, find_events, iter_frames
from .motion import MotionTracker
from .taxonomy import classify_engagement
from .telemetry import extract_3window_telemetry, _is_flashed

PRE, POST = 3.0, 0.7   # seconds around each event
MAX_EVENTS = 5
_CFG = load_rois()


def out_dir_for(path: str | Path, out_root: Path = OUT_DIR) -> Path:
    return out_root / Path(path).stem.replace(" ", "_")


def _nearest(dets, w, h):
    return min(dets, key=lambda d: (d.head[0] - w / 2) ** 2 + (d.head[1] - h / 2) ** 2) if dets else None


def _zone_counts(dets, w: int) -> dict:
    left = center = right = 0
    for d in dets:
        cx = (d.x + d.w / 2) / w
        if cx < 0.38:
            left += 1
        elif cx > 0.62:
            right += 1
        else:
            center += 1
    return {"left": left, "center": center, "right": right}


def _shooting_error(frame: np.ndarray) -> tuple[bool, bool]:
    """Detect movement error (blue bar) and recoil/inaccuracy error (orange/yellow bar)
    inside Valorant's Shooting Error graph ROI."""
    h, w = frame.shape[:2]
    x, y, rw, rh = roi_px(_CFG["rois"]["shooting_error"], w, h)
    crop = frame[y:y + rh, x:x + rw]
    if crop.size == 0:
        return False, False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([95, 130, 130]), np.array([128, 255, 255]))
    orange = cv2.inRange(hsv, np.array([12, 130, 150]), np.array([32, 255, 255]))
    move_err = int(blue.sum() // 255) >= 12
    recoil_err = int(orange.sum() // 255) >= 18
    return move_err, recoil_err


def _is_spectator_start(path: str) -> bool:
    """Detect clips where the player is already dead/spectating from the start (Outplayed assist clips):
    the dark semi-transparent Combat Report panel is already visible on the right at t=1s."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        return False
    h, w = f.shape[:2]
    # Red header strip of the Combat Report card ("KILLED BY ..." / killer banner)
    x, y, rw, rh = roi_px(_CFG["rois"]["combat_report"], w, h)
    strip = f[y + int(0.28 * rh):y + int(0.36 * rh), x:x + rw]
    if strip.size == 0:
        return False
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, np.array([165, 110, 120]), np.array([180, 255, 255])) | cv2.inRange(hsv, np.array([0, 110, 120]), np.array([8, 255, 255]))
    return bool((red.mean() / 255) > 0.35)


def _engagement(path: str, ev_t: float, shots: list[float], w: int, h: int, color: str | None = None) -> tuple[dict, dict]:
    mt = MotionTracker(w, h)
    first_seen, first_det, keyframes = None, None, {}
    peak_n, peak_t, peak_layout = 0, None, None
    crossfire_hits = 0
    move_err_frames = recoil_err_frames = 0
    yaw = pitch = 0.0
    last = None

    for i, t, f in iter_frames(path, 1, max(0, ev_t - PRE), ev_t + POST):
        m = mt.step(f)
        yaw += m["yaw"]; pitch += m["pitch"]
        dets = detect(f, color=color)
        n = len(dets)
        zones = _zone_counts(dets, w)
        active_zones = sum(1 for v in zones.values() if v > 0)
        if active_zones >= 2 or n >= 3:
            crossfire_hits += 1
        if n > peak_n:
            peak_n, peak_t, peak_layout = n, round(t, 3), zones
            if n >= 2:
                keyframes["peak_enemies"] = f.copy()

        d = _nearest(dets, w, h)
        # Pre-death frame guard: clamp first_seen strictly before death fade & skip flashed frames
        if d and first_seen is None and t <= ev_t - 0.15 and not _is_flashed(f):
            ox, oy = px_to_deg(d.head[0] - w / 2, d.head[1] - h / 2, w, h)
            first_seen, first_det = round(t, 3), [round(ox, 2), round(oy, 2)]
            keyframes["first_seen"] = f.copy()

        me, re_ = _shooting_error(f)
        if me:
            move_err_frames += 1
        if re_:
            recoil_err_frames += 1

        if abs(t - (ev_t - 2.0)) < 0.02:
            keyframes["t-2s"] = f.copy()
        if abs(t - (ev_t - 1.0)) < 0.02:
            keyframes["t-1s"] = f.copy()
        if abs(t - (ev_t - 0.25)) < 0.02:
            keyframes["pre_death"] = f.copy()
        if abs(t - ev_t) < 0.02:
            keyframes["event"] = f.copy()
        last = (yaw, pitch)

    crossfire = crossfire_hits >= 3

    win_shots = [s for s in shots if ev_t - PRE <= s <= ev_t + 0.1]
    # Guard against impossible reaction times (e.g. enemy gunfire already active when enemy appears).
    ongoing_audio = bool(
        first_seen is not None and any(first_seen - 0.25 <= s < first_seen for s in shots)
    )
    first_shot = next(
        (s for s in win_shots if first_seen is None or s >= first_seen),
        None,
    )
    raw_rx = round((first_shot - first_seen) * 1000) if first_seen is not None and first_shot is not None else None
    reaction_ms = None if (raw_rx is None or raw_rx < 80 or ongoing_audio) else raw_rx

    return {
        "enemy_first_seen": first_seen,
        "crosshair_offset_deg_at_first_seen": first_det,
        "horiz_flick_deg": round(abs(first_det[0]), 2) if first_det else None,
        "vert_head_drift_deg": round(first_det[1], 2) if first_det else None,
        "first_shot": first_shot,
        "reaction_ms": reaction_ms,
        "ongoing_fight_audio": ongoing_audio,
        "shots_in_window": len(win_shots),
        "max_enemies_visible": peak_n,
        "peak_enemies_t": peak_t,
        "peak_enemies_layout": peak_layout,
        "crossfire_detected": crossfire,
        "moved_while_shooting": move_err_frames >= 3,
        "move_error_frames": move_err_frames,
        "recoil_error_frames": recoil_err_frames,
        "camera_turn_deg_in_window": [round(last[0], 2), round(last[1], 2)] if last else None,
    }, keyframes


def render_overlay(path: str, t0: float, t1: float, events: list[Event], shots: list[float], out: Path, fps: float, w: int, h: int, color: str | None = None):
    raw = out / "_overlay_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i, t, f in iter_frames(path, 1, t0, t1):
        dets = detect(f, color=color)
        d = _nearest(dets, w, h)
        zones = _zone_counts(dets, w)
        me, _ = _shooting_error(f)
        cv2.drawMarker(f, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 16, 1)
        for dd in dets[:6]:
            cv2.rectangle(f, (dd.x, dd.y), (dd.x + dd.w, dd.y + dd.h), (0, 200, 255), 1)
        if d:
            ox, oy = px_to_deg(d.head[0] - w / 2, d.head[1] - h / 2, w, h)
            cv2.line(f, (w // 2, h // 2), d.head, (0, 0, 255), 2)
            cv2.putText(f, f"off {ox:+.1f},{oy:+.1f} deg", (w // 2 + 12, h // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(dets) >= 2:
            active_zones = sum(1 for v in zones.values() if v > 0)
            label = f"CROSSFIRE ({len(dets)}: L{zones['left']} C{zones['center']} R{zones['right']})" if active_zones >= 2 or len(dets) >= 3 else f"ENEMIES: {len(dets)}"
            col = (0, 80, 255) if active_zones >= 2 or len(dets) >= 3 else (0, 200, 255)
            cv2.putText(f, label, (w // 2 - 110, int(0.14 * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
        if me:
            cv2.putText(f, "MOVE ERR", (int(0.84 * w), int(0.28 * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)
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


def _grab_frame(path: str, t: float) -> np.ndarray | None:
    if t < 0:
        return None
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def _build_prefight_strip(kfs: dict[str, np.ndarray], ev_t: float) -> np.ndarray | None:
    """Compose a single 1280x720 2x2 image: [t-4s, t-2s, t-1s, 2x upscaled minimap].
    Gives Gemini 4s of pre-fight context + razor-sharp minimap in ONE vision image (saves tokens)."""
    ref = kfs.get("t-2s") if "t-2s" in kfs else kfs.get("t-1s")
    if ref is None:
        return None
    tw, th = 640, 360

    def tile(img: np.ndarray | None, label: str) -> np.ndarray:
        if img is None:
            t = np.zeros((th, tw, 3), np.uint8)
        else:
            t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (195, 24), (15, 20, 25), -1)
        cv2.putText(t, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 1, cv2.LINE_AA)
        return t

    # 2x upscaled minimap crop centered on a dark canvas
    h, w = ref.shape[:2]
    mx, my, mw, mh = roi_px(_CFG["rois"]["minimap"], w, h)
    mm = ref[my:my + mh, mx:mx + mw]
    mm_tile = np.full((th, tw, 3), 18, np.uint8)
    if mm.size > 0:
        scale = min((tw - 20) / mm.shape[1], (th - 34) / mm.shape[0])
        nw, nh = int(mm.shape[1] * scale), int(mm.shape[0] * scale)
        mm_up = cv2.resize(mm, (nw, nh), interpolation=cv2.INTER_CUBIC)
        ox, oy = (tw - nw) // 2, 26 + (th - 26 - nh) // 2
        mm_tile[oy:oy + nh, ox:ox + nw] = mm_up
    cv2.rectangle(mm_tile, (0, 0), (260, 24), (15, 20, 25), -1)
    cv2.putText(mm_tile, "MINIMAP (2x @ t-2s)", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (46, 230, 166), 1, cv2.LINE_AA)

    top = np.hstack([tile(kfs.get("t-4s"), f"t-4s ({max(0, ev_t-4):.1f}s)"), tile(kfs.get("t-2s"), f"t-2s ({max(0, ev_t-2):.1f}s)")])
    bot = np.hstack([tile(kfs.get("t-1s"), f"t-1s ({max(0, ev_t-1):.1f}s)"), mm_tile])
    return np.vstack([top, bot])


def analyze(path: str, out_root: Path = OUT_DIR, overlay: bool = True, color: str | None = None) -> dict:
    path = str(path)
    out = out_dir_for(path, out_root)
    (out / "keyframes").mkdir(parents=True, exist_ok=True)
    # Remove stale keyframes from previous runs so the lightbox stays accurate
    for old_kf in (out / "keyframes").glob("*.jpg"):
        old_kf.unlink(missing_ok=True)

    cap = cv2.VideoCapture(path)
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30
    dur = cap.get(7) / fps
    cap.release()

    spectator = False
    events, _ = find_events(path)
    if not events:
        spectator = _is_spectator_start(path)
        kind = "assist" if spectator else "unknown"
        events = [Event(kind, min(8.0, dur - 1), int(min(8.0, dur - 1) * fps))]
    events = events[:MAX_EVENTS]
    try:
        y, sr = audio.load_track(path)
        shots = [o["t"] for o in audio.onsets(y, sr)]
    except Exception:
        shots = []

    engagements, kf_paths, ai_frames = [], [], []
    kill_count = sum(1 for e in events if e.kind == "kill")
    for k, ev in enumerate(events):
        eng, kfs = _engagement(path, ev.t, shots, w, h, color=color)
        eng.update(kind=ev.kind, t_event=ev.t)
        # 3-window deterministic telemetry (Macro Setup + Micro Exec + Trade Check)
        tel = extract_3window_telemetry(path, ev.t, ev.kind, fps, dur, cfg=_CFG)
        eng["telemetry"] = tel
        # Keep moved_while_shooting aligned with first-bullet Shooting Error Graph
        if tel["micro_exec"].get("move_error_first_bullet"):
            eng["moved_while_shooting"] = True
        tax = classify_engagement(eng, spectator_clip=spectator, multi_kill_count=kill_count)
        eng["taxonomy"] = tax
        engagements.append(eng)
        f4 = _grab_frame(path, max(0.0, ev.t - 4.0))
        if f4 is not None:
            kfs["t-4s"] = f4
        strip = _build_prefight_strip(kfs, ev.t)
        if strip is not None:
            sp = out / "keyframes" / f"e{k}_prefight_strip.jpg"
            cv2.imwrite(str(sp), strip, [cv2.IMWRITE_JPEG_QUALITY, 85])
            kf_paths.append(str(sp))
            if k == 0:
                ai_frames.append(str(sp))
        for name in ("t-4s", "t-2s", "t-1s", "pre_death", "first_seen", "peak_enemies", "event"):
            if name in kfs:
                p = out / "keyframes" / f"e{k}_{name}.jpg"
                cv2.imwrite(str(p), kfs[name], [cv2.IMWRITE_JPEG_QUALITY, 85])
                kf_paths.append(str(p))
                if k == 0 and name in ("first_seen", "pre_death", "event"):
                    if len(ai_frames) < 3:
                        ai_frames.append(str(p))

    t0 = max(0.0, events[0].t - PRE)
    t1 = min(dur, events[-1].t + 1.5)
    if overlay:
        render_overlay(path, t0, t1, events, shots, out, fps, w, h, color=color)
    tl = {"clip": Path(path).name, "source": path, "resolution": [w, h], "duration": round(dur, 2),
          "overlay_span": [round(t0, 3), round(t1, 3)], "spectator_clip": spectator,
          "enemy_color": color or load_rois()["enemy_highlight"]["active"],
          "events": events_json(events), "engagements": engagements, "audio_onsets": shots[:60],
          "keyframes": kf_paths, "ai_frames": ai_frames or kf_paths[:3]}
    (out / "timeline.json").write_text(json.dumps(tl, indent=1))
    return tl
