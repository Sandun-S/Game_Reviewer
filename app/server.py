"""Valorant Clip Coach web UI.

run:  .\\.venv\\Scripts\\python -m app.server   ->  http://127.0.0.1:8765
"""
from __future__ import annotations

import json
import re
import threading
import traceback
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from vcoach import tts
from vcoach.analyze import analyze, out_dir_for
from vcoach.coach import AVAILABLE_AGY_MODELS, coach_big_picture, coach_with_meta
from vcoach.config import CLIPS_ROOT, CONFIG_DIR, OUT_DIR, ROOT

SETTINGS = CONFIG_DIR / "ui_settings.json"
ROIS_FILE = CONFIG_DIR / "rois.json"
THUMBS = OUT_DIR / "_thumbs"
REPORT_MD = OUT_DIR / "_big_picture.md"
REPORT_MP3 = OUT_DIR / "_big_picture.mp3"

app = FastAPI()
JOBS: dict[str, dict] = {}   # key = clip path -> {"state","msg"}
BP_JOB: dict = {"state": "idle", "msg": ""}
LOCK = threading.Lock()


def settings() -> dict:
    s = {
        "folder": str(CLIPS_ROOT),
        "backend": "gemini",
        "agy_model": "gemini-helium-low",
        "enemy_color": "red",
        "ign": "Syntax",
        "rank": "Gold 2",
        "tts_url": tts.KOKORO,
        "voice": "af_heart",
        "tts_speed": 1.05,
        "kokoro_enabled": True,
        "kokoro_profile": "gpu",
    }
    if SETTINGS.exists():
        s.update(json.loads(SETTINGS.read_text()))
    return s


def save_settings(s: dict):
    SETTINGS.write_text(json.dumps(s, indent=1))
    # Keep config/rois.json in sync when enemy_color changes
    if ROIS_FILE.exists() and s.get("enemy_color") in ("red", "purple", "yellow"):
        rois = json.loads(ROIS_FILE.read_text())
        if rois["enemy_highlight"].get("active") != s["enemy_color"]:
            rois["enemy_highlight"]["active"] = s["enemy_color"]
            ROIS_FILE.write_text(json.dumps(rois, indent=2))


def _status(clip: Path, backend: str) -> dict:
    o = out_dir_for(clip)
    tl = o / "timeline.json"
    st = {
        "analyzed": tl.exists(),
        "has_overlay": (o / "overlay.mp4").exists(),
        "coached": (o / f"coach_{backend}.md").exists(),
        "job": JOBS.get(str(clip)),
    }
    if tl.exists():
        d = json.loads(tl.read_text())
        st["events"] = [e["kind"] for e in d.get("events", [])]
    return st


def _run(clip: Path, s: dict, force: bool):
    key = str(clip)
    backend = s["backend"]
    try:
        o = out_dir_for(clip)
        tlp = o / "timeline.json"
        ovp = o / "overlay.mp4"
        if force or not tlp.exists() or not ovp.exists():
            JOBS[key] = {"state": "running", "msg": "Analyzing video (CV + audio overlay)…"}
            tl = analyze(key, color=s.get("enemy_color"))
        else:
            tl = json.loads(tlp.read_text())
        cp = o / f"coach_{backend}.md"
        mp3 = o / f"coach_{backend}.mp3"
        metap = o / f"coach_{backend}.meta.json"
        if force or not cp.exists():
            JOBS[key] = {"state": "running", "msg": f"Coaching ({backend} · {s['agy_model']})…"}
            mp3.unlink(missing_ok=True)
            txt, meta = coach_with_meta(
                tl,
                [Path(p) for p in tl["keyframes"]][:5],
                backend=backend,
                agy_model=s["agy_model"],
                ign=s["ign"],
                rank=s["rank"],
            )
            cp.write_text(txt, encoding="utf-8")
            metap.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        JOBS[key] = {"state": "done", "msg": ""}
    except Exception as e:
        traceback.print_exc()
        JOBS[key] = {"state": "error", "msg": str(e)[-600:]}


class SettingsPatch(BaseModel):
    folder: str | None = None
    backend: str | None = None
    agy_model: str | None = None
    enemy_color: str | None = None
    ign: str | None = None
    rank: str | None = None
    tts_url: str | None = None
    voice: str | None = None
    tts_speed: float | None = None
    kokoro_enabled: bool | None = None
    kokoro_profile: str | None = None


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/api/settings")
def get_settings():
    return {**settings(), "agy_models": AVAILABLE_AGY_MODELS}


@app.post("/api/settings")
def set_settings(patch: SettingsPatch):
    cur = settings()
    for k, v in patch.model_dump().items():
        if v is not None and v != "":
            cur[k] = v
    if not Path(cur["folder"]).is_dir():
        raise HTTPException(400, "Folder not found")
    save_settings(cur)
    return {**cur, "agy_models": AVAILABLE_AGY_MODELS}


_TS_RE = re.compile(r"(\d{2})-(\d{2})-(\d{4})[ _](\d{2})-(\d{2})-(\d{2})")
MATCH_GAP_MIN = 12.0


def _clip_dt(p: Path) -> datetime:
    m = _TS_RE.search(p.name)
    if m:
        mo, d, y, H, M, S = map(int, m.groups())
        try:
            return datetime(y, mo, d, H, M, S)
        except ValueError:
            pass
    return datetime.fromtimestamp(p.stat().st_mtime)


@app.get("/api/dates")
def get_dates():
    root = Path(settings()["folder"])
    counts: dict[str, int] = defaultdict(int)
    for c in root.rglob("*.mp4"):
        counts[_clip_dt(c).strftime("%Y-%m-%d")] += 1
    dates = [{"date": d, "count": counts[d]} for d in sorted(counts.keys(), reverse=True)]
    today = date.today().isoformat()
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    default = today if today in counts else (dates[0]["date"] if dates else today)
    return {"dates": dates, "today": today, "yesterday": yesterday, "default": default}


@app.get("/api/clips")
def clips(date_str: str | None = None, date: str | None = None):
    """Return clips for a specific YYYY-MM-DD date (or 'all'), grouped into matches by time gap."""
    s = settings()
    root = Path(s["folder"])
    target_date = date or date_str
    items: list[tuple[datetime, Path]] = []
    for c in root.rglob("*.mp4"):
        dt = _clip_dt(c)
        if target_date and target_date != "all" and dt.strftime("%Y-%m-%d") != target_date:
            continue
        items.append((dt, c))
    items.sort(key=lambda x: (x[0], x[1].name))

    # Split into matches whenever time gap >= MATCH_GAP_MIN or day changes
    matches: list[list[tuple[datetime, Path]]] = []
    for dt, c in items:
        if not matches:
            matches.append([(dt, c)])
            continue
        prev_dt, prev_c = matches[-1][-1]
        gap_min = (dt - prev_dt).total_seconds() / 60.0
        if dt.date() != prev_dt.date() or gap_min >= MATCH_GAP_MIN:
            matches.append([(dt, c)])
        else:
            matches[-1].append((dt, c))

    # Number matches chronologically per day, return newest match first
    day_seq: dict[str, int] = defaultdict(int)
    out_groups = []
    for grp in matches:
        d_str = grp[0][0].strftime("%Y-%m-%d")
        day_seq[d_str] += 1
        m_num = day_seq[d_str]
        t_start = grp[0][0].strftime("%H:%M")
        t_end = grp[-1][0].strftime("%H:%M")
        span = f"{t_start} – {t_end}" if t_start != t_end else t_start
        out_groups.append({
            "id": f"{d_str}_m{m_num}",
            "date": d_str,
            "match_num": m_num,
            "label": f"Match {m_num} · {span}",
            "span": span,
            "clips": [
                {
                    "path": str(c),
                    "name": c.stem,
                    "time": dt.strftime("%H:%M:%S"),
                    **_status(c, s["backend"]),
                }
                for dt, c in reversed(grp)
            ],
        })
    out_groups.reverse()
    return out_groups


class Req(BaseModel):
    path: str
    force: bool = False


@app.post("/api/analyze")
def start(r: Req):
    clip = Path(r.path)
    if not clip.exists():
        raise HTTPException(404)
    s = settings()
    with LOCK:
        if JOBS.get(r.path, {}).get("state") == "running":
            return JOBS[r.path]
        st = _status(clip, s["backend"])
        if st["analyzed"] and st["has_overlay"] and st["coached"] and not r.force:
            return {"state": "done", "cached": True}
        JOBS[r.path] = {"state": "running", "msg": "Queued…"}
    threading.Thread(target=_run, args=(clip, s, r.force), daemon=True).start()
    return JOBS[r.path]


@app.get("/api/result")
def result(path: str):
    clip = Path(path)
    s = settings()
    o = out_dir_for(clip)
    res = {"job": JOBS.get(path), **_status(clip, s["backend"])}
    if (o / "timeline.json").exists():
        res["timeline"] = json.loads((o / "timeline.json").read_text())
    cp = o / f"coach_{s['backend']}.md"
    if cp.exists():
        res["coach"] = cp.read_text(encoding="utf-8")
    metap = o / f"coach_{s['backend']}.meta.json"
    if metap.exists():
        res["coach_meta"] = json.loads(metap.read_text())
    res["coach_other"] = sorted(p.stem.replace("coach_", "") for p in o.glob("coach_*.md")) if o.exists() else []
    res["has_tts"] = (o / f"coach_{s['backend']}.mp3").exists()
    return res


@app.get("/api/thumb")
def thumb(path: str):
    clip = Path(path)
    if not clip.exists():
        raise HTTPException(404)
    THUMBS.mkdir(parents=True, exist_ok=True)
    tp = THUMBS / (clip.stem.replace(" ", "_") + ".jpg")
    if not tp.exists():
        o = out_dir_for(clip)
        kf = sorted((o / "keyframes").glob("*event*.jpg")) or sorted((o / "keyframes").glob("*.jpg"))
        if kf:
            img = cv2.imread(str(kf[0]))
        else:
            cap = cv2.VideoCapture(str(clip))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps) if fps else 0.0
            t = min(8.0, max(0.0, dur * 0.6))
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, img = cap.read()
            cap.release()
            if not ok:
                raise HTTPException(404, "Could not read thumbnail frame")
        h, w = img.shape[:2]
        tw = 360
        img = cv2.resize(img, (tw, int(h * tw / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(tp), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return FileResponse(tp, media_type="image/jpeg")


@app.get("/api/video")
def video(path: str, kind: str = "overlay", download: bool = False):
    p = Path(path)
    f = p if kind == "original" else out_dir_for(path) / "overlay.mp4"
    if not f.exists():
        raise HTTPException(404)
    if download:
        fname = f"{p.stem}_overlay.mp4" if kind == "overlay" else p.name
        return FileResponse(f, media_type="video/mp4", filename=fname)
    return FileResponse(f, media_type="video/mp4")


@app.get("/api/keyframe")
def keyframe(f: str):
    p = Path(f)
    if "out" not in p.parts or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/tts")
def speak_clip(path: str):
    s = settings()
    o = out_dir_for(path)
    cp = o / f"coach_{s['backend']}.md"
    mp3 = o / f"coach_{s['backend']}.mp3"
    if not cp.exists():
        raise HTTPException(404, "No coaching yet")
    if not mp3.exists() or mp3.stat().st_mtime < cp.stat().st_mtime:
        try:
            tts.speak(
                cp.read_text(encoding="utf-8"),
                mp3,
                voice=s.get("voice", "af_heart"),
                speed=s.get("tts_speed", 1.05),
                url=s.get("tts_url", tts.KOKORO),
            )
        except Exception as e:
            raise HTTPException(503, f"Kokoro TTS not reachable (docker compose -f docker-compose.kokoro.yml --profile gpu up -d): {e}")
    return FileResponse(mp3, media_type="audio/mpeg")


def _aggregate_stats() -> tuple[dict, list[dict]]:
    kills = deaths = assists = real_fights = move_err = crossfire = 0
    off_x, off_y, rxs = [], [], []
    clip_notes = []
    timelines = sorted(OUT_DIR.glob("*/timeline.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for tlp in timelines:
        try:
            tl = json.loads(tlp.read_text())
        except Exception:
            continue
        engs = tl.get("engagements", [])
        if tl.get("spectator_clip"):
            assists += 1
            continue
        for e in engs:
            k = e.get("kind")
            if k == "kill":
                kills += 1
            elif k == "death":
                deaths += 1
            elif k == "assist":
                assists += 1
                continue
            real_fights += 1
            if e.get("moved_while_shooting"):
                move_err += 1
            if e.get("crossfire_detected"):
                crossfire += 1
            off = e.get("crosshair_offset_deg_at_first_seen")
            if off and len(off) == 2:
                off_x.append(abs(off[0]))
                off_y.append(off[1])
            if e.get("reaction_ms"):
                rxs.append(e["reaction_ms"])
        # Grab any available coach note for big-picture context
        o = tlp.parent
        coach_txt = ""
        for name in ("coach_gemini.md", "coach_both.md", "coach_local.md", "coach_ollama.md"):
            if (o / name).exists():
                coach_txt = (o / name).read_text(encoding="utf-8")[:320]
                break
        clip_notes.append({
            "clip": tl.get("clip"),
            "events": [f"{e['kind']}@{e['t_event']}" for e in engs],
            "move_err": any(e.get("moved_while_shooting") for e in engs),
            "crossfire": any(e.get("crossfire_detected") for e in engs),
            "note": coach_txt,
        })
    stats = {
        "analyzed_clips": len(timelines),
        "real_fights": real_fights,
        "kills": kills,
        "deaths": deaths,
        "assists": assists,
        "move_error_pct": round(100 * move_err / real_fights, 1) if real_fights else 0.0,
        "crossfire_pct": round(100 * crossfire / real_fights, 1) if real_fights else 0.0,
        "avg_abs_offset_x_deg": round(sum(off_x) / len(off_x), 2) if off_x else None,
        "avg_offset_y_deg": round(sum(off_y) / len(off_y), 2) if off_y else None,
        "avg_reaction_ms": round(sum(rxs) / len(rxs)) if rxs else None,
    }
    return stats, clip_notes


@app.get("/api/stats")
def get_stats():
    stats, notes = _aggregate_stats()
    return {
        "stats": stats,
        "recent": notes[:20],
        "report": REPORT_MD.read_text(encoding="utf-8") if REPORT_MD.exists() else None,
        "job": BP_JOB,
    }


@app.post("/api/big_picture")
def run_big_picture():
    global BP_JOB
    if BP_JOB.get("state") == "running":
        return BP_JOB
    s = settings()
    BP_JOB = {"state": "running", "msg": f"Generating Big-Picture Pattern ({s['backend']} · {s['agy_model']})…"}

    def _work():
        global BP_JOB
        try:
            stats, notes = _aggregate_stats()
            if not stats["analyzed_clips"]:
                raise RuntimeError("Analyze at least 2-3 clips first.")
            txt = coach_big_picture(stats, notes, backend=s["backend"], agy_model=s["agy_model"], ign=s["ign"], rank=s["rank"])
            REPORT_MP3.unlink(missing_ok=True)
            REPORT_MD.write_text(txt, encoding="utf-8")
            BP_JOB = {"state": "done", "msg": ""}
        except Exception as e:
            traceback.print_exc()
            BP_JOB = {"state": "error", "msg": str(e)[-600:]}

    threading.Thread(target=_work, daemon=True).start()
    return BP_JOB


@app.get("/api/big_picture/tts")
def speak_big_picture():
    s = settings()
    if not REPORT_MD.exists():
        raise HTTPException(404, "No big-picture report yet")
    if not REPORT_MP3.exists() or REPORT_MP3.stat().st_mtime < REPORT_MD.stat().st_mtime:
        try:
            tts.speak(
                REPORT_MD.read_text(encoding="utf-8"),
                REPORT_MP3,
                voice=s.get("voice", "af_heart"),
                speed=s.get("tts_speed", 1.05),
                url=s.get("tts_url", tts.KOKORO),
            )
        except Exception as e:
            raise HTTPException(503, f"Kokoro TTS not reachable: {e}")
    return FileResponse(REPORT_MP3, media_type="audio/mpeg")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
