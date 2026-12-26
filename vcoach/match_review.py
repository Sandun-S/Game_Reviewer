"""Full-Match Review Pipeline (Option C+):
1. Fast local CV sweep across all match clips (0 tokens, skips overlays).
2. Split into Half 1 vs Half 2 (Attack vs Defense when Riot match is synced).
3. Deduplicate recurring mistake patterns & select 3-4 representative Key Moments;
   render H.264 + audio overlay.mp4 ONLY for those 3-4 key clips.
4. Stitch 2 high-res visual contact sheets (Half 1 & Half 2, up to 6 tiles each
   with minimap inset + CV tags) -> 2 images total.
5. ONE single Gemini call (~35k-55k tokens total instead of ~550k) combining:
   Riot round-by-round stats + CV match summary + Half 1 & Half 2 visual sheets.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .analyze import analyze, out_dir_for
from .coach import AGY_MODEL, _agy, _ollama, LOCAL_TEXT
from .config import OUT_DIR, load_rois, roi_px

MATCHES_DIR = OUT_DIR / "_matches"
_CFG = load_rois()
_TS_RE = re.compile(r"(\d{2})-(\d{2})-(\d{4})[ _](\d{2})-(\d{2})-(\d{2})")


def match_dir(match_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", match_id)
    return MATCHES_DIR / safe


def _clip_ts(p: Path) -> float:
    m = _TS_RE.search(p.name)
    if m:
        mo, d, y, H, M, S = map(int, m.groups())
        try:
            return datetime(y, mo, d, H, M, S).timestamp()
        except ValueError:
            pass
    return p.stat().st_mtime


def _pattern_of(tl: dict) -> tuple[str, int]:
    """Classify a clip into a primary mistake/highlight pattern + severity priority."""
    if tl.get("spectator_clip"):
        return "assist_spectator", 0
    engs = tl.get("engagements") or []
    if not engs:
        return "other", 1
    e = engs[0]
    kind = e.get("kind")
    me = bool(e.get("moved_while_shooting"))
    cf = bool(e.get("crossfire_detected"))
    off = e.get("crosshair_offset_deg_at_first_seen")
    wide = bool(off and (abs(off[0]) > 6.0 or off[1] < -2.5))
    if kind == "death":
        if me:
            return "move_error_death", 10
        if cf:
            return "crossfire_death", 9
        if wide:
            return "wide_flick_death", 8
        return "duel_death", 6
    if kind == "kill":
        if len(engs) >= 2:
            return "multi_kill", 7
        return "kill_highlight", 4
    return "other", 1


def _build_half_sheet(items: list[dict], out_path: Path, half_title: str) -> Path | None:
    """Build a 1920x1080 3x2 (or 2x2) contact sheet of up to 6 key moments from one half,
    each tile showing the pre-contact/event frame + crisp 1.5x minimap inset + CV label."""
    if not items:
        return None
    picked = items[:6]
    cols = 3 if len(picked) > 4 else 2
    rows = 2 if len(picked) > 2 else 1
    tw, th = 1920 // cols, 1080 // rows
    tiles = []
    for idx, it in enumerate(picked, 1):
        # Prefer t-1s or first_seen so Gemini sees positioning + cover + util before dying
        kfs = it["tl"].get("keyframes") or []
        kf = next((k for k in kfs if "first_seen" in k), None) or next((k for k in kfs if "t-1s" in k), None) or (kfs[0] if kfs else None)
        img = cv2.imread(kf) if kf else None
        if img is None:
            tile = np.zeros((th, tw, 3), np.uint8)
        else:
            tile = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            # Paste crisp 1.4x minimap inset in bottom-left so Gemini can read teammate/enemy spacing
            h, w = img.shape[:2]
            mx, my, mw, mh = roi_px(_CFG["rois"]["minimap"], w, h)
            mm = img[my:my + mh, mx:mx + mw]
            if mm.size > 0:
                ms = min(int(th * 0.42), int(tw * 0.28))
                mm_up = cv2.resize(mm, (ms, ms), interpolation=cv2.INTER_CUBIC)
                tile[th - ms - 4:th - 4, 4:4 + ms] = mm_up
                cv2.rectangle(tile, (4, th - ms - 4), (4 + ms, th - 4), (46, 230, 166), 1)
        # Header strip on tile
        cv2.rectangle(tile, (0, 0), (tw, 28), (12, 16, 22), -1)
        lbl = f"#{idx} {it['time']} | {it['pattern'].replace('_',' ').upper()}"
        if it.get("off"):
            lbl += f" | off {it['off'][0]:+.0f},{it['off'][1]:+.0f}deg"
        col = (85, 70, 255) if "death" in it["pattern"] else (166, 230, 46)
        cv2.putText(tile, lbl[:62], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) < rows * cols:
        tiles.append(np.full((th, tw, 3), 15, np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    # Banner bar on top
    bar = np.full((36, grid.shape[1], 3), 18, np.uint8)
    cv2.putText(bar, half_title, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 230, 255), 2, cv2.LINE_AA)
    sheet = np.vstack([bar, grid])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return out_path


def run_match_review(
    match_id: str,
    clip_paths: list[str],
    riot_match: dict | None,
    backend: str = "gemini",
    agy_model: str = AGY_MODEL,
    color: str | None = None,
    ign: str = "Syntax",
    rank: str = "Gold 2",
    progress: Callable[[str], None] | None = None,
) -> dict:
    def _p(msg: str):
        if progress:
            progress(msg)

    mdir = match_dir(match_id)
    mdir.mkdir(parents=True, exist_ok=True)

    # Sort clips chronologically
    ordered = sorted((Path(c) for c in clip_paths if Path(c).exists()), key=lambda p: (_clip_ts(p), p.name))
    if not ordered:
        raise RuntimeError("No clips found for this match.")

    # 1. Fast local CV sweep (0 tokens, reuse cached timeline.json if present, skip overlay)
    items = []
    for idx, cp in enumerate(ordered, 1):
        _p(f"CV sweep {idx}/{len(ordered)}: {cp.name[-20:]}…")
        o = out_dir_for(cp)
        tlp = o / "timeline.json"
        if tlp.exists():
            tl = json.loads(tlp.read_text())
        else:
            tl = analyze(str(cp), overlay=False, color=color)
        pat, prio = _pattern_of(tl)
        e0 = (tl.get("engagements") or [{}])[0]
        items.append({
            "path": str(cp),
            "clip": cp.name,
            "ts": _clip_ts(cp),
            "time": datetime.fromtimestamp(_clip_ts(cp)).strftime("%H:%M:%S"),
            "tl": tl,
            "pattern": pat,
            "prio": prio,
            "kind": e0.get("kind", "unknown"),
            "move_err": bool(e0.get("moved_while_shooting")),
            "crossfire": bool(e0.get("crossfire_detected")),
            "off": e0.get("crosshair_offset_deg_at_first_seen"),
        })

    # 2. Split into Half 1 & Half 2
    if riot_match and riot_match.get("start_ts") and riot_match.get("end_ts"):
        mid_ts = (riot_match["start_ts"] + riot_match["end_ts"]) / 2.0
        starts = (riot_match.get("breakdown") or {}).get("starts_side", "defense")
        h1_name = f"HALF 1 — {starts.upper()}"
        h2_name = f"HALF 2 — {'ATTACK' if starts == 'defense' else 'DEFENSE'}"
    else:
        mid_ts = (items[0]["ts"] + items[-1]["ts"]) / 2.0
        h1_name, h2_name = "HALF 1 (Early Match)", "HALF 2 (Late Match)"

    half1 = [it for it in items if it["ts"] <= mid_ts]
    half2 = [it for it in items if it["ts"] > mid_ts]
    if not half1 or not half2:
        cut = max(1, len(items) // 2)
        half1, half2 = items[:cut], items[cut:]

    # 3. Deduplicate & pick 3-4 representative Key Moments (render overlays ONLY for these!)
    pat_counts: dict[str, int] = defaultdict(int)
    for it in items:
        pat_counts[it["pattern"]] += 1

    picked_keys: list[dict] = []
    seen_pats: set[str] = set()
    # Priority order: 1 representative per distinct death pattern, plus 1 best highlight kill
    for it in sorted(items, key=lambda x: (-x["prio"], x["ts"])):
        if it["pattern"] in ("assist_spectator", "other"):
            continue
        if it["pattern"] not in seen_pats and len(picked_keys) < 4:
            seen_pats.add(it["pattern"])
            picked_keys.append(it)
    # Render overlay.mp4 ONLY for the 3-4 selected key moments
    key_moments = []
    for idx, it in enumerate(picked_keys, 1):
        _p(f"Rendering key overlay {idx}/{len(picked_keys)} ({it['pattern'].replace('_',' ')})…")
        o = out_dir_for(it["path"])
        if not (o / "overlay.mp4").exists():
            analyze(it["path"], overlay=True, color=color)
        key_moments.append({
            "path": it["path"],
            "clip": it["clip"],
            "time": it["time"],
            "half": h1_name if it in half1 else h2_name,
            "pattern": it["pattern"],
            "pattern_count": pat_counts[it["pattern"]],
            "kind": it["kind"],
            "move_err": it["move_err"],
            "crossfire": it["crossfire"],
            "off": it["off"],
        })

    # 4. Build Half 1 & Half 2 visual contact sheets (prioritize deaths, deduplicated)
    _p("Building Half 1 & Half 2 visual contact sheets…")
    h1_pick = sorted([x for x in half1 if x["pattern"] != "assist_spectator"], key=lambda x: (-x["prio"], x["ts"]))[:6]
    h2_pick = sorted([x for x in half2 if x["pattern"] != "assist_spectator"], key=lambda x: (-x["prio"], x["ts"]))[:6]
    s1 = _build_half_sheet(h1_pick, mdir / "half1_sheet.jpg", f"{h1_name} — Key Moments ({len(half1)} clips)")
    s2 = _build_half_sheet(h2_pick, mdir / "half2_sheet.jpg", f"{h2_name} — Key Moments ({len(half2)} clips)")
    sheets = [p for p in (s1, s2) if p is not None]

    # 5. Build compact CV match summary
    real_items = [x for x in items if x["pattern"] != "assist_spectator"]
    deaths_cv = [x for x in real_items if x["kind"] == "death"]
    kills_cv = [x for x in real_items if x["kind"] == "kill"]
    move_err_n = sum(1 for x in real_items if x["move_err"])
    cf_n = sum(1 for x in real_items if x["crossfire"])
    cv_summary = {
        "total_clips": len(items),
        "real_fights_clipped": len(real_items),
        "kills_clipped": len(kills_cv),
        "deaths_clipped": len(deaths_cv),
        "move_error_pct": round(100.0 * move_err_n / max(1, len(real_items)), 1),
        "crossfire_pct": round(100.0 * cf_n / max(1, len(real_items)), 1),
        "pattern_counts": dict(sorted(pat_counts.items(), key=lambda kv: -kv[1])),
        "half1": {"label": h1_name, "clips": len(half1), "deaths": sum(1 for x in half1 if x["kind"] == "death"), "move_err": sum(1 for x in half1 if x["move_err"])},
        "half2": {"label": h2_name, "clips": len(half2), "deaths": sum(1 for x in half2 if x["kind"] == "death"), "move_err": sum(1 for x in half2 if x["move_err"])},
    }

    # 6. ONE Gemini call for the entire match!
    _p(f"Coaching full match ({backend} · {agy_model})…")
    files_txt = "\n".join(str(p.resolve()) for p in sheets)
    prompt = f"""You are an Immortal/Radiant Valorant Head Coach delivering a FULL-MATCH VOD review for {ign} ({rank}).
You are given:
1. Two visual contact sheets (Half 1 and Half 2) showing the highest-impact moments of the match, each tile with a 1.5x minimap inset and CV tags.
2. Exact Riot round-by-round breakdown (Attack vs Defense, First Bloods/Deaths, Untraded Death %, Nemesis) if available.
3. Full-match CV sweep summary across all {len(items)} clips.

Read the contact sheet images:
{files_txt}

RIOT MATCH DATA:
{json.dumps(riot_match, indent=1) if riot_match else "Not synced"}

FULL-MATCH CV SUMMARY:
{json.dumps(cv_summary, indent=1)}

Write a sharp, spoken-friendly Full-Match Coach Report (under 240 words, no raw degree decimals):
### Match Story (Attack vs Defense)
(2-3 sentences comparing Half 1 vs Half 2, turning points, and impact)

### Top 3 Match-Losing Leaks
(3 concrete bullets referencing BOTH the round/CV stats AND what you visually see on the Half 1 / Half 2 sheets — group repeating mistakes instead of listing every death)

### What Worked
(2 short bullets)

### Next Match Game Plan
(1 concrete if/then rule to apply next game + 1 quick 5-min warm-up drill)"""

    if backend in ("gemini", "both"):
        report_txt, meta = _agy(prompt, model=agy_model)
    else:
        report_txt, meta = _ollama(LOCAL_TEXT, f"{prompt}\n/no_think")

    meta["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    result = {
        "match_id": match_id,
        "riot_match": riot_match,
        "cv_summary": cv_summary,
        "key_moments": key_moments,
        "sheets": [p.name for p in sheets],
        "report": report_txt,
        "meta": meta,
    }
    (mdir / "match_report.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (mdir / "match_report.md").write_text(report_txt, encoding="utf-8")
    (mdir / "match_report.mp3").unlink(missing_ok=True)
    return result


def _parse_json_block(raw: str) -> dict:
    m = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", raw)
    txt = m.group(1) if m else raw[raw.find("{"): raw.rfind("}") + 1]
    return json.loads(txt)


def run_coach_theater(
    match_id: str,
    clip_paths: list[str],
    riot_match: dict | None,
    backend: str = "gemini",
    agy_model: str = AGY_MODEL,
    color: str | None = None,
    ign: str = "Syntax",
    rank: str = "Gold 2",
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Agentic VOD Coach Theater:
    1. Reuses cached CV timelines + Half 1/2 sheets (sweeps only missing clips).
    2. Gives Gemini the 2 overview sheets + full-res frame manifest for all key clips.
    3. Gemini zooms in on demand (via read_file) on the 4-5 most teachable clips,
       deduplicating repetitive mistakes, and returns a structured chapter script.
    4. Renders overlay.mp4 ONLY for Gemini's chosen chapters; UI plays video + Kokoro TTS in sync.
    """
    def _p(msg: str):
        if progress:
            progress(msg)

    mdir = match_dir(match_id)
    mdir.mkdir(parents=True, exist_ok=True)
    ordered = sorted((Path(c) for c in clip_paths if Path(c).exists()), key=lambda p: (_clip_ts(p), p.name))
    if not ordered:
        raise RuntimeError("No clips found for this match.")

    # 1. Reuse cached timelines (or run fast CV sweep for any missing clips)
    items = []
    by_name: dict[str, dict] = {}
    cached_n = 0
    for idx, cp in enumerate(ordered, 1):
        o = out_dir_for(cp)
        tlp = o / "timeline.json"
        if tlp.exists():
            tl = json.loads(tlp.read_text())
            cached_n += 1
        else:
            _p(f"🎞 CV sweep {idx}/{len(ordered)}: {cp.name.replace('VALORANT ', '')}")
            tl = analyze(str(cp), overlay=False, color=color)
        pat, prio = _pattern_of(tl)
        e0 = (tl.get("engagements") or [{}])[0]
        kfs = tl.get("keyframes") or []
        it = {
            "path": str(cp),
            "clip": cp.name,
            "ts": _clip_ts(cp),
            "time": datetime.fromtimestamp(_clip_ts(cp)).strftime("%H:%M:%S"),
            "tl": tl,
            "pattern": pat,
            "prio": prio,
            "kind": e0.get("kind", "unknown"),
            "t_event": e0.get("t_event"),
            "move_err": bool(e0.get("moved_while_shooting")),
            "crossfire": bool(e0.get("crossfire_detected")),
            "off": e0.get("crosshair_offset_deg_at_first_seen"),
            "prefight_strip": next((k for k in kfs if "prefight_strip" in k), None),
            "first_seen_kf": next((k for k in kfs if "first_seen" in k), None),
            "event_kf": next((k for k in kfs if k.endswith("_event.jpg")), None),
        }
        items.append(it)
        by_name[cp.name] = it

    # 2. Half split & ensure sheets exist
    if riot_match and riot_match.get("start_ts") and riot_match.get("end_ts"):
        mid_ts = (riot_match["start_ts"] + riot_match["end_ts"]) / 2.0
        starts = (riot_match.get("breakdown") or {}).get("starts_side", "defense")
        h1_name = f"Half 1 ({starts.title()})"
        h2_name = f"Half 2 ({'Attack' if starts == 'defense' else 'Defense'})"
    else:
        mid_ts = (items[0]["ts"] + items[-1]["ts"]) / 2.0
        h1_name, h2_name = "Half 1", "Half 2"

    half1 = [it for it in items if it["ts"] <= mid_ts]
    half2 = [it for it in items if it["ts"] > mid_ts]
    if not half1 or not half2:
        cut = max(1, len(items) // 2)
        half1, half2 = items[:cut], items[cut:]

    if cached_n:
        _p(f"✓ Loaded {cached_n}/{len(ordered)} cached clip timelines")
    s1_p, s2_p = mdir / "half1_sheet.jpg", mdir / "half2_sheet.jpg"
    if not s1_p.exists():
        _p(f"🖼 Building {h1_name} visual contact sheet…")
        _build_half_sheet(sorted([x for x in half1 if x["pattern"] != "assist_spectator"], key=lambda x: (-x["prio"], x["ts"]))[:6], s1_p, h1_name)
    if not s2_p.exists():
        _p(f"🖼 Building {h2_name} visual contact sheet…")
        _build_half_sheet(sorted([x for x in half2 if x["pattern"] != "assist_spectator"], key=lambda x: (-x["prio"], x["ts"]))[:6], s2_p, h2_name)
    sheets = [p for p in (s1_p, s2_p) if p.exists()]

    # Build compact manifest of up to 30 non-spectator clips so Gemini sees the whole match
    cands = sorted([x for x in items if x["pattern"] != "assist_spectator"], key=lambda x: (-x["prio"], x["ts"]))[:30]
    manifest = [
        {
            "clip": x["clip"],
            "time": x["time"],
            "half": h1_name if x in half1 else h2_name,
            "kind": x["kind"],
            "pattern": x["pattern"],
            "move_err": x["move_err"],
            "crossfire": x["crossfire"],
            "off_deg": x["off"],
            "frames": {k: str(Path(v).resolve()) for k, v in (
                ("prefight_strip", x["prefight_strip"]),
                ("first_seen", x["first_seen_kf"]),
                ("event", x["event_kf"]),
            ) if v and Path(v).exists()},
        }
        for x in cands
    ]

    # 3. Agentic Gemini VOD Coach Pass (can call read_file to zoom into chosen clips!)
    _p(f"Agentic Coach inspecting sheets & zooming into key moments ({agy_model})…")
    sheets_txt = "\n".join(str(p.resolve()) for p in sheets)
    prompt = f"""You are an Immortal/Radiant Valorant VOD Coach recording a synchronized, spoken coaching session for {ign} ({rank}).
Step 1: Read the two overview sheets first:
{sheets_txt}

Step 2: Pick between **3 and 12** MOST TEACHABLE, DISTINCT clips from the manifest below depending on how much actually happened in this match (a short stomp may only need 3-5 chapters; a full 24-round or overtime match with many distinct mistakes/plays can have 8-12 chapters). Do NOT pick repetitive copies of the same mistake — pick 1 representative per distinct leak (mention if it repeated), plus 1-2 strong highlights/kills if present.
Step 3: ZOOM IN! Use your file-reading tool on the `prefight_strip` and `event` frames of ONLY the clips you chose so you see the exact minimap spacing, utility in hand, cover, HP, and combat report before writing your coaching.

RIOT MATCH DATA:
{json.dumps(riot_match, indent=1) if riot_match else "Not synced"}

CLIP MANIFEST (pick 3-12 exact `clip` filenames from here):
{json.dumps(manifest, indent=1)}

Return ONLY a single ```json``` block with this exact schema (keep every `narration` natural, punchy, spoken-friendly for TTS — 2-3 sentences max per chapter, NO raw degree decimals):
```json
{{
  "intro": {{
    "title": "Match Overview",
    "narration": "2-3 spoken sentences summarizing Attack vs Defense, impact, and the main theme of this VOD."
  }},
  "chapters": [
    {{
      "clip": "EXACT filename from manifest",
      "title": "Short 4-6 word chapter title",
      "half": "Defense or Attack",
      "tag": "e.g. dying_with_utility_out | moving_while_shooting | peeking_into_multiple_enemies | bad_crosshair_placement | good_play",
      "narration": "2-3 natural spoken sentences explaining what happened on screen, referencing minimap/cover/util/teammates, and how to play it better.",
      "fix": "One crisp takeaway line."
    }}
  ],
  "outro": {{
    "title": "Next Match Game Plan",
    "narration": "2-3 spoken sentences with ONE concrete if/then rule for the next 5 games and one 5-minute warm-up drill."
  }}
}}
```"""

    if backend in ("gemini", "both"):
        raw, meta = _agy(prompt, model=agy_model, timeout=360, on_event=_p)
    else:
        raw, meta = _ollama(LOCAL_TEXT, f"{prompt}\n/no_think")

    script = _parse_json_block(raw)
    chapters_out = []
    for idx, ch in enumerate(script.get("chapters") or [], 1):
        cname = ch.get("clip") or ""
        it = by_name.get(cname) or next((v for k, v in by_name.items() if cname and cname in k), None)
        if not it:
            continue
        _p(f"Rendering chapter overlay {idx}/{len(script.get('chapters') or [])}: {ch.get('title','')}…")
        o = out_dir_for(it["path"])
        if not (o / "overlay.mp4").exists():
            analyze(it["path"], overlay=True, color=color)
        chapters_out.append({
            "clip": it["clip"],
            "path": it["path"],
            "time": it["time"],
            "half": ch.get("half") or (h1_name if it in half1 else h2_name),
            "title": ch.get("title") or it["pattern"].replace("_", " ").title(),
            "tag": ch.get("tag") or it["pattern"],
            "narration": ch.get("narration") or "",
            "fix": ch.get("fix") or "",
        })

    # Clear old chapter TTS MP3s so Kokoro regenerates fresh audio
    tts_dir = mdir / "theater_tts"
    if tts_dir.exists():
        for old in tts_dir.glob("*.mp3"):
            old.unlink(missing_ok=True)

    meta["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    theater = {
        "match_id": match_id,
        "riot_match": riot_match,
        "intro": script.get("intro") or {"title": "Match Overview", "narration": ""},
        "chapters": chapters_out,
        "outro": script.get("outro") or {"title": "Next Match Game Plan", "narration": ""},
        "meta": meta,
    }
    (mdir / "theater.json").write_text(json.dumps(theater, indent=1), encoding="utf-8")
    return theater
