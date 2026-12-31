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
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from vcoach import match_review, memory_db, riot, tts
from vcoach.analyze import analyze, out_dir_for
from vcoach.coach import AVAILABLE_AGY_MODELS, coach_big_picture, coach_with_meta, split_coach_and_tags
from vcoach.config import CLIPS_ROOT, CONFIG_DIR, OUT_DIR, ROOT

SETTINGS = CONFIG_DIR / "ui_settings.json"
ROIS_FILE = CONFIG_DIR / "rois.json"
THUMBS = OUT_DIR / "_thumbs"
REPORT_MD = OUT_DIR / "_big_picture.md"
REPORT_META = OUT_DIR / "_big_picture.meta.json"
REPORT_MP3 = OUT_DIR / "_big_picture.mp3"

app = FastAPI()
JOBS: dict[str, dict] = {}   # key = clip path -> {"state","msg"}
MATCH_JOBS: dict[str, dict] = {}   # key = match_id -> {"state","msg"}
THEATER_JOBS: dict[str, dict] = {}   # key = match_id -> {"state","msg"}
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
        "match_gap_min": 7.0,
        "riot_id": "Syntax#main",
        "riot_region": "ap",
        "henrik_api_key": "",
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
            JOBS[key] = {"state": "running", "msg": "Analyzing video (3-window telemetry + audio overlay)…"}
            tl = analyze(key, color=s.get("enemy_color"))
        else:
            tl = json.loads(tlp.read_text())
        try:
            rm = riot.match_for_timestamp(_clip_dt(clip))
            memory_db.upsert_clip_event(tl, match_id=rm["matchid"] if rm else None, riot_match=rm)
        except Exception:
            pass
        cp = o / f"coach_{backend}.md"
        mp3 = o / f"coach_{backend}.mp3"
        metap = o / f"coach_{backend}.meta.json"
        tagsp = o / "tags.json"
        if force or not cp.exists():
            JOBS[key] = {"state": "running", "msg": f"Coaching ({backend} · {s['agy_model']})…"}
            mp3.unlink(missing_ok=True)
            ai_kfs = tl.get("ai_frames") or tl["keyframes"][:3]
            raw_txt, meta = coach_with_meta(
                tl,
                [Path(p) for p in ai_kfs],
                backend=backend,
                agy_model=s["agy_model"],
                ign=s["ign"],
                rank=s["rank"],
            )
            clean_txt, tags = split_coach_and_tags(raw_txt)
            cp.write_text(clean_txt, encoding="utf-8")
            metap.write_text(json.dumps(meta, indent=1), encoding="utf-8")
            if tags:
                tags["clip"] = tl.get("clip")
                tagsp.write_text(json.dumps(tags, indent=1), encoding="utf-8")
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
    match_gap_min: float | None = None
    riot_id: str | None = None
    riot_region: str | None = None
    henrik_api_key: str | None = None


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


_SIG_CACHE: dict[str, np.ndarray | None] = {}


def _agent_bar_sig(p: Path) -> np.ndarray | None:
    k = str(p)
    if k in _SIG_CACHE:
        return _SIG_CACHE[k]
    cap = cv2.VideoCapture(k)
    cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        _SIG_CACHE[k] = None
        return None
    h, w = f.shape[:2]
    L = cv2.resize(f[int(0.025 * h):int(0.068 * h), int(0.26 * w):int(0.41 * w)], (48, 12))
    R = cv2.resize(f[int(0.025 * h):int(0.068 * h), int(0.59 * w):int(0.74 * w)], (48, 12))
    v = np.hstack([L, R]).astype(np.float32)
    v = (v - v.mean()) / (v.std() + 1e-5)
    sig = v.ravel()
    _SIG_CACHE[k] = sig
    return sig


def _is_new_match(prev_dt: datetime, prev_c: Path, dt: datetime, c: Path, gap_thresh: float) -> bool:
    if dt.date() != prev_dt.date():
        return True
    gap_min = (dt - prev_dt).total_seconds() / 60.0
    if gap_min >= max(15.0, gap_thresh * 2):
        return True
    if gap_min < gap_thresh:
        return False
    # Ambiguous gap (e.g. 7-15 min): could be a new match OR quiet rounds in the same match.
    # Compare top-bar agent portraits: same match has high correlation (>= 0.30), new match drops near 0.
    s0, s1 = _agent_bar_sig(prev_c), _agent_bar_sig(c)
    if s0 is None or s1 is None:
        return True
    corr = float(np.dot(s0, s1) / len(s0))
    return corr < 0.30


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

    gap_thresh = float(s.get("match_gap_min", 7.0))
    rcache = riot.load_cache()
    # Attach matched Riot match (if cached) to each clip
    enriched = [(dt, c, riot.match_for_timestamp(dt, rcache)) for dt, c in items]

    # Split into matches: exact Riot matchid wins when known, else time gap + top-bar portrait check
    matches: list[list[tuple[datetime, Path, dict | None]]] = []
    for dt, c, rm in enriched:
        if not matches:
            matches.append([(dt, c, rm)])
            continue
        prev_dt, prev_c, prev_rm = matches[-1][-1]
        if rm and prev_rm:
            new_match = rm["matchid"] != prev_rm["matchid"]
        elif rm or prev_rm:
            new_match = True
        else:
            new_match = _is_new_match(prev_dt, prev_c, dt, c, gap_thresh)
        if new_match:
            matches.append([(dt, c, rm)])
        else:
            matches[-1].append((dt, c, rm))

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
        rm = next((x[2] for x in grp if x[2]), None)
        if rm:
            label = f"{rm['map']} · {rm['wl']} {rm['score']} · {rm['agent']} ({rm['kills']}/{rm['deaths']}/{rm['assists']} · {rm['hs_pct']}% HS) · {span}"
        else:
            label = f"Match {m_num} · {span}"
        mid = rm["matchid"] if rm else f"{d_str}_m{m_num}"
        out_groups.append({
            "id": mid,
            "date": d_str,
            "match_num": m_num,
            "label": label,
            "span": span,
            "riot_match": rm,
            "has_report": (match_review.match_dir(mid) / "match_report.json").exists(),
            "has_theater": (match_review.match_dir(mid) / "theater.json").exists(),
            "match_job": MATCH_JOBS.get(mid),
            "theater_job": THEATER_JOBS.get(mid),
            "clips": [
                {
                    "path": str(c),
                    "name": c.stem,
                    "time": dt.strftime("%H:%M:%S"),
                    **_status(c, s["backend"]),
                }
                for dt, c, _ in reversed(grp)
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
    tagsp = o / "tags.json"
    if tagsp.exists():
        res["tags"] = json.loads(tagsp.read_text())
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


def _aggregate_stats(scope: str = "all") -> tuple[dict, list[dict]]:
    kills = deaths = assists = real_fights = move_err = crossfire = 0
    off_x, off_y, rxs = [], [], []
    tag_counts: dict[str, int] = defaultdict(int)
    death_tag_counts: dict[str, int] = defaultdict(int)
    by_agent: dict[str, dict] = {}
    by_map: dict[str, dict] = {}
    clip_notes = []
    fight_series = []   # (clip_dt_str, move_err_bool, abs_off_x)

    timelines = sorted(OUT_DIR.glob("*/timeline.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    # Filter by scope: 'all', 'last10', 'last25', or 'YYYY-MM-DD'
    filtered = []
    for tlp in timelines:
        try:
            tl = json.loads(tlp.read_text())
        except Exception:
            continue
        dt = _clip_dt(Path(tl.get("clip", tlp.parent.name)))
        d_str = dt.strftime("%Y-%m-%d")
        if re.match(r"^\d{4}-\d{2}-\d{2}$", scope) and d_str != scope:
            continue
        filtered.append((dt, d_str, tlp, tl))
    filtered.sort(key=lambda x: x[0], reverse=True)
    if scope == "last10":
        filtered = filtered[:10]
    elif scope == "last25":
        filtered = filtered[:25]

    for dt, d_str, tlp, tl in filtered:
        engs = tl.get("engagements", [])
        if tl.get("spectator_clip"):
            assists += 1
            continue
        o = tlp.parent
        tagsp = o / "tags.json"
        tg = None
        if tagsp.exists():
            try:
                tg = json.loads(tagsp.read_text())
            except Exception:
                tg = None

        clip_k = clip_d = 0
        clip_me = False
        clip_ox = None
        for e in engs:
            k = e.get("kind")
            if k == "kill":
                kills += 1; clip_k += 1
            elif k == "death":
                deaths += 1; clip_d += 1
            elif k == "assist":
                assists += 1
                continue
            real_fights += 1
            if e.get("moved_while_shooting"):
                move_err += 1; clip_me = True
            if e.get("crossfire_detected"):
                crossfire += 1
            off = e.get("crosshair_offset_deg_at_first_seen")
            if off and len(off) == 2:
                off_x.append(abs(off[0])); clip_ox = abs(off[0])
                off_y.append(off[1])
            if e.get("reaction_ms"):
                rxs.append(e["reaction_ms"])
        fight_series.append((clip_me, clip_ox))

        if tg:
            is_death = clip_d > 0 or tg.get("outcome") in ("died", "untraded_death", "traded")
            for t in tg.get("game_sense_tags", []):
                tag_counts[t] += 1
                if is_death and t != "good_play":
                    death_tag_counts[t] += 1
            ag = tg.get("agent")
            if ag and ag.lower() != "unknown":
                b = by_agent.setdefault(ag, {"clips": 0, "kills": 0, "deaths": 0, "move_err": 0})
                b["clips"] += 1; b["kills"] += clip_k; b["deaths"] += clip_d; b["move_err"] += int(clip_me)
            mp = tg.get("map")
            if mp and mp.lower() != "unknown":
                b = by_map.setdefault(mp, {"clips": 0, "kills": 0, "deaths": 0, "move_err": 0})
                b["clips"] += 1; b["kills"] += clip_k; b["deaths"] += clip_d; b["move_err"] += int(clip_me)
            clip_notes.append(tg)
        else:
            coach_txt = ""
            for name in ("coach_gemini.md", "coach_both.md", "coach_local.md", "coach_ollama.md"):
                if (o / name).exists():
                    coach_txt = (o / name).read_text(encoding="utf-8")[:260]
                    break
            clip_notes.append({
                "clip": tl.get("clip"),
                "date": d_str,
                "events": [f"{e['kind']}@{e['t_event']}" for e in engs],
                "move_err": clip_me,
                "crossfire": any(e.get("crossfire_detected") for e in engs),
                "note": coach_txt,
            })

    # Trend: newest half vs older half (fight_series is newest-first)
    trend = None
    if len(fight_series) >= 4:
        mid = len(fight_series) // 2
        recent, older = fight_series[:mid], fight_series[mid:]
        r_me = round(100 * sum(1 for x in recent if x[0]) / len(recent), 1)
        o_me = round(100 * sum(1 for x in older if x[0]) / len(older), 1)
        r_ox = [x[1] for x in recent if x[1] is not None]
        o_ox = [x[1] for x in older if x[1] is not None]
        trend = {
            "recent_clips": len(recent),
            "older_clips": len(older),
            "move_error_pct_older_to_recent": [o_me, r_me],
            "avg_abs_offset_x_older_to_recent": [
                round(sum(o_ox) / len(o_ox), 1) if o_ox else None,
                round(sum(r_ox) / len(r_ox), 1) if r_ox else None,
            ],
        }

    stats = {
        "scope": scope,
        "analyzed_clips": len(filtered),
        "real_fights": real_fights,
        "kills": kills,
        "deaths": deaths,
        "assists": assists,
        "move_error_pct": round(100 * move_err / real_fights, 1) if real_fights else 0.0,
        "crossfire_pct": round(100 * crossfire / real_fights, 1) if real_fights else 0.0,
        "avg_abs_offset_x_deg": round(sum(off_x) / len(off_x), 2) if off_x else None,
        "avg_offset_y_deg": round(sum(off_y) / len(off_y), 2) if off_y else None,
        "avg_reaction_ms": round(sum(rxs) / len(rxs)) if rxs else None,
        "tag_counts": dict(sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "death_tag_counts": dict(sorted(death_tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_agent": by_agent,
        "by_map": by_map,
        "trend": trend,
        "riot": riot.macro_summary(),
        "player_history": memory_db.get_player_history(last_n_matches=5),
    }
    return stats, clip_notes


@app.get("/api/memory/summary")
def get_memory_summary(matches: int = 5):
    memory_db.backfill_from_out_dir()
    return memory_db.get_player_history(last_n_matches=matches)


@app.post("/api/riot/sync")
def sync_riot():
    s = settings()
    try:
        cache = riot.sync(s.get("riot_id", ""), s.get("riot_region", "ap"), s.get("henrik_api_key", ""))
        # Auto-keep rank & IGN in sync with live Riot profile
        prof = cache.get("profile") or {}
        if prof.get("rank"):
            s["rank"] = prof["rank"]
            save_settings(s)
        return {"ok": True, "riot": riot.macro_summary(cache)}
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/api/stats")
def get_stats(scope: str = "all"):
    stats, notes = _aggregate_stats(scope=scope)
    return {
        "stats": stats,
        "recent": notes[:20],
        "report": REPORT_MD.read_text(encoding="utf-8") if REPORT_MD.exists() else None,
        "report_meta": json.loads(REPORT_META.read_text()) if REPORT_META.exists() else None,
        "job": BP_JOB,
    }


class BPReq(BaseModel):
    scope: str = "all"


@app.post("/api/big_picture")
def run_big_picture(req: BPReq | None = None):
    global BP_JOB
    if BP_JOB.get("state") == "running":
        return BP_JOB
    scope = req.scope if req else "all"
    s = settings()
    BP_JOB = {"state": "running", "msg": f"Generating Big-Picture Pattern ({scope} · {s['agy_model']})…"}

    def _work():
        global BP_JOB
        try:
            stats, notes = _aggregate_stats(scope=scope)
            if not stats["analyzed_clips"]:
                raise RuntimeError(f"No analyzed clips in scope '{scope}'. Analyze a few clips first.")
            txt, meta = coach_big_picture(stats, notes, backend=s["backend"], agy_model=s["agy_model"], ign=s["ign"], rank=s["rank"])
            meta["scope"] = scope
            meta["clips"] = stats["analyzed_clips"]
            meta["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            REPORT_MP3.unlink(missing_ok=True)
            REPORT_MD.write_text(txt, encoding="utf-8")
            REPORT_META.write_text(json.dumps(meta, indent=1), encoding="utf-8")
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


class MatchReq(BaseModel):
    match_id: str
    clip_paths: list[str]
    riot_match: dict | None = None
    force: bool = False


@app.post("/api/match/analyze")
def start_match_review(req: MatchReq):
    mid = req.match_id
    mdir = match_review.match_dir(mid)
    with LOCK:
        if MATCH_JOBS.get(mid, {}).get("state") == "running":
            return MATCH_JOBS[mid]
        if (mdir / "match_report.json").exists() and not req.force:
            return {"state": "done", "cached": True}
        MATCH_JOBS[mid] = {"state": "running", "msg": "Starting full-match CV sweep…"}
    s = settings()

    def _work():
        try:
            def _prog(msg: str):
                MATCH_JOBS[mid] = {"state": "running", "msg": msg}
            match_review.run_match_review(
                match_id=mid,
                clip_paths=req.clip_paths,
                riot_match=req.riot_match,
                backend=s["backend"],
                agy_model=s["agy_model"],
                color=s.get("enemy_color"),
                ign=s["ign"],
                rank=s["rank"],
                progress=_prog,
            )
            MATCH_JOBS[mid] = {"state": "done", "msg": ""}
        except Exception as e:
            traceback.print_exc()
            MATCH_JOBS[mid] = {"state": "error", "msg": str(e)[-600:]}

    threading.Thread(target=_work, daemon=True).start()
    return MATCH_JOBS[mid]


@app.get("/api/match/result")
def get_match_result(match_id: str):
    mdir = match_review.match_dir(match_id)
    rp = mdir / "match_report.json"
    res = {"match_id": match_id, "job": MATCH_JOBS.get(match_id)}
    if rp.exists():
        res["data"] = json.loads(rp.read_text(encoding="utf-8"))
    return res


@app.get("/api/match/sheet")
def get_match_sheet(match_id: str, name: str):
    p = match_review.match_dir(match_id) / Path(name).name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/match/tts")
def speak_match(match_id: str):
    s = settings()
    mdir = match_review.match_dir(match_id)
    md_p = mdir / "match_report.md"
    mp3 = mdir / "match_report.mp3"
    if not md_p.exists():
        raise HTTPException(404, "No match report yet")
    if not mp3.exists() or mp3.stat().st_mtime < md_p.stat().st_mtime:
        try:
            tts.speak(
                md_p.read_text(encoding="utf-8"),
                mp3,
                voice=s.get("voice", "af_heart"),
                speed=s.get("tts_speed", 1.05),
                url=s.get("tts_url", tts.KOKORO),
            )
        except Exception as e:
            raise HTTPException(503, f"Kokoro TTS not reachable: {e}")
    return FileResponse(mp3, media_type="audio/mpeg")


@app.post("/api/match/theater/analyze")
def start_match_theater(req: MatchReq):
    mid = req.match_id
    mdir = match_review.match_dir(mid)
    with LOCK:
        if THEATER_JOBS.get(mid, {}).get("state") == "running":
            return THEATER_JOBS[mid]
        if (mdir / "theater.json").exists() and not req.force:
            return {"state": "done", "cached": True}
        t0 = datetime.now().timestamp()
        THEATER_JOBS[mid] = {
            "state": "running",
            "msg": "Starting Coach Theater…",
            "started_at": t0,
            "log": ["[00:00] Starting Coach Theater…"],
        }
    s = settings()

    def _work():
        try:
            def _prog(msg: str):
                job = THEATER_JOBS.get(mid) or {}
                el = max(0, int(datetime.now().timestamp() - job.get("started_at", t0)))
                ts = f"{el // 60:02d}:{el % 60:02d}"
                logs = list(job.get("log") or [])
                entry = f"[{ts}] {msg}"
                if not logs or logs[-1] != entry:
                    logs.append(entry)
                THEATER_JOBS[mid] = {
                    "state": "running",
                    "msg": msg,
                    "started_at": job.get("started_at", t0),
                    "elapsed_s": el,
                    "log": logs[-30:],
                }
            match_review.run_coach_theater(
                match_id=mid,
                clip_paths=req.clip_paths,
                riot_match=req.riot_match,
                backend=s["backend"],
                agy_model=s["agy_model"],
                color=s.get("enemy_color"),
                ign=s["ign"],
                rank=s["rank"],
                progress=_prog,
            )
            job = THEATER_JOBS.get(mid) or {}
            THEATER_JOBS[mid] = {"state": "done", "msg": "", "log": job.get("log", [])}
        except Exception as e:
            traceback.print_exc()
            job = THEATER_JOBS.get(mid) or {}
            THEATER_JOBS[mid] = {"state": "error", "msg": str(e)[-600:], "log": job.get("log", [])}

    threading.Thread(target=_work, daemon=True).start()
    return THEATER_JOBS[mid]


@app.get("/api/match/theater/result")
def get_match_theater(match_id: str):
    mdir = match_review.match_dir(match_id)
    tp = mdir / "theater.json"
    res = {"match_id": match_id, "job": THEATER_JOBS.get(match_id)}
    if tp.exists():
        res["data"] = json.loads(tp.read_text(encoding="utf-8"))
    return res


@app.get("/api/match/theater/tts")
def speak_theater_seg(match_id: str, idx: int):
    """Generate/serve Kokoro MP3 for segment idx (0=intro, 1..N=chapters, N+1=outro)."""
    s = settings()
    mdir = match_review.match_dir(match_id)
    tp = mdir / "theater.json"
    if not tp.exists():
        raise HTTPException(404, "No theater session yet")
    th = json.loads(tp.read_text(encoding="utf-8"))
    segs = [th.get("intro", {}).get("narration", "")]
    for ch in th.get("chapters", []):
        segs.append(f"{ch.get('title','')}. {ch.get('narration','')} Fix: {ch.get('fix','')}")
    segs.append(th.get("outro", {}).get("narration", ""))
    if idx < 0 or idx >= len(segs):
        raise HTTPException(404, "Invalid segment index")
    tdir = mdir / "theater_tts"
    tdir.mkdir(parents=True, exist_ok=True)
    mp3 = tdir / f"seg_{idx}.mp3"
    if not mp3.exists() or mp3.stat().st_mtime < tp.stat().st_mtime:
        try:
            tts.speak(
                segs[idx] or "Next moment.",
                mp3,
                voice=s.get("voice", "af_heart"),
                speed=s.get("tts_speed", 1.05),
                url=s.get("tts_url", tts.KOKORO),
            )
        except Exception as e:
            raise HTTPException(503, f"Kokoro TTS not reachable: {e}")
    return FileResponse(mp3, media_type="audio/mpeg")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
