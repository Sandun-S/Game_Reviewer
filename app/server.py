"""Valorant Clip Coach web UI.

run:  .\\.venv\\Scripts\\python -m app.server   ->  http://localhost:8765
"""
from __future__ import annotations

import json
import threading
import traceback
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from vcoach.analyze import analyze, out_dir_for
from vcoach.coach import coach
from vcoach.config import CLIPS_ROOT, OUT_DIR, ROOT
from vcoach import tts

SETTINGS = ROOT / "config" / "ui_settings.json"
THUMBS = OUT_DIR / "_thumbs"
app = FastAPI()
JOBS: dict[str, dict] = {}   # key = clip path -> {"state","msg"}
LOCK = threading.Lock()


def settings() -> dict:
    s = {"folder": str(CLIPS_ROOT), "backend": "local", "voice": "af_heart"}
    if SETTINGS.exists():
        s.update(json.loads(SETTINGS.read_text()))
    return s


def save_settings(s: dict):
    SETTINGS.write_text(json.dumps(s, indent=1))


def _status(clip: Path, backend: str) -> dict:
    o = out_dir_for(clip)
    tl = o / "timeline.json"
    st = {"analyzed": tl.exists(), "coached": (o / f"coach_{backend}.md").exists(), "job": JOBS.get(str(clip))}
    if tl.exists():
        d = json.loads(tl.read_text())
        st["events"] = [e["kind"] for e in d["events"]]
    return st


def _run(clip: Path, backend: str, force: bool):
    key = str(clip)
    try:
        o = out_dir_for(clip)
        tlp = o / "timeline.json"
        if force or not tlp.exists():
            JOBS[key] = {"state": "running", "msg": "Analyzing video (CV)…"}
            tl = analyze(key)
        else:
            tl = json.loads(tlp.read_text())
        cp = o / f"coach_{backend}.md"
        if force or not cp.exists():
            JOBS[key] = {"state": "running", "msg": f"Coaching ({backend})…"}
            cp.write_text(coach(tl, [Path(p) for p in tl["keyframes"]][:4], backend), encoding="utf-8")
        JOBS[key] = {"state": "done", "msg": ""}
    except Exception as e:
        traceback.print_exc()
        JOBS[key] = {"state": "error", "msg": str(e)[-600:]}


class Settings(BaseModel):
    folder: str | None = None
    backend: str | None = None
    voice: str | None = None


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/api/settings")
def get_settings():
    return settings()


@app.post("/api/settings")
def set_settings(s: Settings):
    cur = settings()
    cur.update({k: v for k, v in s.model_dump().items() if v})
    if not Path(cur["folder"]).is_dir():
        raise HTTPException(400, "Folder not found")
    save_settings(cur)
    return cur


@app.get("/api/clips")
def clips():
    s = settings()
    root = Path(s["folder"])
    groups: dict[str, list] = {}
    for c in sorted(root.rglob("*.mp4"), reverse=True):
        day = c.parent.name if c.parent != root else "(root)"
        groups.setdefault(day, []).append({"path": str(c), "name": c.stem, **_status(c, s["backend"])})
    return [{"day": d, "clips": v} for d, v in groups.items()]


class Req(BaseModel):
    path: str
    force: bool = False


@app.post("/api/analyze")
def start(r: Req):
    clip = Path(r.path)
    if not clip.exists():
        raise HTTPException(404)
    backend = settings()["backend"]
    with LOCK:
        if JOBS.get(r.path, {}).get("state") == "running":
            return JOBS[r.path]
        st = _status(clip, backend)
        if st["analyzed"] and st["coached"] and not r.force:
            return {"state": "done", "cached": True}
        JOBS[r.path] = {"state": "running", "msg": "Queued…"}
    threading.Thread(target=_run, args=(clip, backend, r.force), daemon=True).start()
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
def video(path: str, kind: str = "overlay"):
    f = Path(path) if kind == "original" else out_dir_for(path) / "overlay.mp4"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="video/mp4")


@app.get("/api/keyframe")
def keyframe(f: str):
    p = Path(f)
    if "out" not in p.parts or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/tts")
def speak(path: str):
    s = settings()
    o = out_dir_for(path)
    mp3 = o / f"coach_{s['backend']}.mp3"
    if not mp3.exists():
        cp = o / f"coach_{s['backend']}.md"
        if not cp.exists():
            raise HTTPException(404, "No coaching yet")
        try:
            tts.speak(cp.read_text(encoding="utf-8"), mp3, voice=s.get("voice", "af_heart"))
        except Exception as e:
            raise HTTPException(503, f"Kokoro TTS not reachable (cd E:\\Github\\TTS; docker compose --profile gpu up -d): {e}")
    return FileResponse(mp3, media_type="audio/mpeg")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
