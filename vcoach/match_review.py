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

from . import ffutil, memory_db
from .analyze import analyze, out_dir_for
from .coach import AGY_MODEL, _agy, _ollama, LOCAL_TEXT
from .config import OUT_DIR, load_rois, roi_px
from .taxonomy import TAXONOMY_V2, classify_engagement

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


def _pattern_of(tl: dict) -> tuple[str, int, dict]:
    """Classify a clip using Death Taxonomy v2 + Round-Leverage Score."""
    if tl.get("spectator_clip"):
        return "ASSIST_SPECTATOR", 0, {"primary_tag": "ASSIST_SPECTATOR", "all_tags": [], "leverage_score": 0, "is_leak": False, "needs_miniclip": False, "coaching_hint": ""}
    engs = tl.get("engagements") or []
    if not engs:
        return "GOOD_PLAY", 10, {"primary_tag": "GOOD_PLAY", "all_tags": [], "leverage_score": 10, "is_leak": False, "needs_miniclip": False, "coaching_hint": ""}
    e0 = engs[0]
    tax = e0.get("taxonomy") or classify_engagement(
        e0,
        spectator_clip=bool(tl.get("spectator_clip")),
        multi_kill_count=sum(1 for e in engs if e.get("kind") == "kill"),
    )
    return tax["primary_tag"], int(tax.get("leverage_score") or 0), tax


def _strip_focus_json(raw: str) -> tuple[str, str | None, str | None]:
    """Extract optional trailing ```json {"next_focus_rule":..., "focus_tag":...} ``` from match report."""
    m = re.search(r"```json\s*(\{[\s\S]*?\})\s*```\s*$", raw.strip())
    if not m:
        return raw.strip(), None, None
    clean = raw[: m.start()].strip()
    try:
        d = json.loads(m.group(1))
        rule = (d.get("next_focus_rule") or "").strip() or None
        tag = (d.get("focus_tag") or "").strip() or None
        if tag and tag not in TAXONOMY_V2:
            tag = None
        return clean, rule, tag
    except Exception:
        return clean, None, None


def _build_half_sheet(items: list[dict], out_path: Path, half_title: str) -> Path | None:
    """Build a 1920x1080 3x2 (or 2x2) contact sheet of up to 6 key moments from one half,
    each tile showing a strictly pre-death frame + crisp 1.5x minimap inset + v2 telemetry label."""
    if not items:
        return None
    picked = items[:6]
    cols = 3 if len(picked) > 4 else 2
    rows = 2 if len(picked) > 2 else 1
    tw, th = 1920 // cols, 1080 // rows
    tiles = []
    for idx, it in enumerate(picked, 1):
        # Strictly pre-death frame preference: first_seen (clamped pre-death) -> pre_death -> t-1s -> t-2s
        kfs = it["tl"].get("keyframes") or []
        kf = (
            next((k for k in kfs if "first_seen" in k), None)
            or next((k for k in kfs if "pre_death" in k), None)
            or next((k for k in kfs if "t-1s" in k), None)
            or next((k for k in kfs if "t-2s" in k), None)
            or (kfs[0] if kfs else None)
        )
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
        # Header strip on tile with deterministic alive count + v2 tag + trade status
        cv2.rectangle(tile, (0, 0), (tw, 28), (12, 16, 22), -1)
        tel = it.get("telemetry") or {}
        macro = tel.get("macro_setup") or {}
        trade = tel.get("trade_check") or {}
        xvy = f"{macro['allies_alive']}v{macro['enemies_alive']} " if macro.get("allies_alive") is not None else ""
        tr_lbl = " [TRADED]" if trade.get("was_traded") else ""
        lbl = f"#{idx} {it['time']} | {xvy}{it['pattern'].replace('_',' ')}{tr_lbl}"
        is_leak = bool((it.get("taxonomy") or {}).get("is_leak"))
        col = (85, 70, 255) if is_leak else (166, 230, 46)
        cv2.putText(tile, lbl[:66], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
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

    # 1. Fast local CV sweep (0 tokens, reuse cached v2 timeline.json if present, skip overlay)
    items = []
    for idx, cp in enumerate(ordered, 1):
        _p(f"CV sweep {idx}/{len(ordered)}: {cp.name[-20:]}…")
        o = out_dir_for(cp)
        tlp = o / "timeline.json"
        tl = None
        if tlp.exists():
            cand_tl = json.loads(tlp.read_text())
            # Upgrade legacy v1 timelines that lack 3-window telemetry
            e0_c = (cand_tl.get("engagements") or [{}])[0]
            if "telemetry" in e0_c and "taxonomy" in e0_c:
                tl = cand_tl
        if tl is None:
            tl = analyze(str(cp), overlay=False, color=color)
        pat, prio, tax = _pattern_of(tl)
        e0 = (tl.get("engagements") or [{}])[0]
        items.append({
            "path": str(cp),
            "clip": cp.name,
            "ts": _clip_ts(cp),
            "time": datetime.fromtimestamp(_clip_ts(cp)).strftime("%H:%M:%S"),
            "tl": tl,
            "pattern": pat,
            "prio": prio,
            "taxonomy": tax,
            "telemetry": e0.get("telemetry") or {},
            "kind": e0.get("kind", "unknown"),
            "move_err": bool(e0.get("moved_while_shooting")),
            "crossfire": bool(e0.get("crossfire_detected")),
            "off": e0.get("crosshair_offset_deg_at_first_seen"),
            "vert_drift": e0.get("vert_head_drift_deg"),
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

    # Log all clips to SQLite cross-match memory
    for it in items:
        sd = "attack" if ("ATTACK" in (h1_name if it in half1 else h2_name)) else ("defense" if ("DEFENSE" in (h1_name if it in half1 else h2_name)) else None)
        memory_db.upsert_clip_event(it["tl"], match_id=match_id, riot_match=riot_match, side=sd)

    # 3. Deduplicate & pick 3-4 representative Key Moments (render overlays ONLY for these!)
    pat_counts: dict[str, int] = defaultdict(int)
    for it in items:
        pat_counts[it["pattern"]] += 1

    picked_keys: list[dict] = []
    seen_pats: set[str] = set()
    for it in sorted(items, key=lambda x: (-x["prio"], x["ts"])):
        if it["pattern"] in ("ASSIST_SPECTATOR", "other"):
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

    # 4. Build Half 1 & Half 2 visual contact sheets (prioritize high-leverage leaks)
    _p("Building Half 1 & Half 2 visual contact sheets…")
    h1_pick = sorted([x for x in half1 if x["pattern"] != "ASSIST_SPECTATOR"], key=lambda x: (-x["prio"], x["ts"]))[:6]
    h2_pick = sorted([x for x in half2 if x["pattern"] != "ASSIST_SPECTATOR"], key=lambda x: (-x["prio"], x["ts"]))[:6]
    s1 = _build_half_sheet(h1_pick, mdir / "half1_sheet.jpg", f"{h1_name} — Key Moments ({len(half1)} clips)")
    s2 = _build_half_sheet(h2_pick, mdir / "half2_sheet.jpg", f"{h2_name} — Key Moments ({len(half2)} clips)")
    sheets = [p for p in (s1, s2) if p is not None]

    # 5. Build compact CV match summary + vertical crosshair drift split + SQLite player_history
    real_items = [x for x in items if x["pattern"] != "ASSIST_SPECTATOR"]
    deaths_cv = [x for x in real_items if x["kind"] == "death"]
    kills_cv = [x for x in real_items if x["kind"] == "kill"]
    move_err_n = sum(1 for x in real_items if x["move_err"])
    cf_n = sum(1 for x in real_items if x["crossfire"])
    traded_n = sum(1 for x in deaths_cv if ((x.get("telemetry") or {}).get("trade_check") or {}).get("was_traded"))
    v_h1 = [x["vert_drift"] for x in half1 if x.get("vert_drift") is not None]
    v_h2 = [x["vert_drift"] for x in half2 if x.get("vert_drift") is not None]
    cv_summary = {
        "total_clips": len(items),
        "real_fights_clipped": len(real_items),
        "kills_clipped": len(kills_cv),
        "deaths_clipped": len(deaths_cv),
        "traded_deaths_cv": traded_n,
        "move_error_pct": round(100.0 * move_err_n / max(1, len(real_items)), 1),
        "crossfire_pct": round(100.0 * cf_n / max(1, len(real_items)), 1),
        "vert_crosshair_drift_h1_vs_h2_deg": [
            round(sum(v_h1) / len(v_h1), 2) if v_h1 else None,
            round(sum(v_h2) / len(v_h2), 2) if v_h2 else None,
        ],
        "pattern_counts": dict(sorted(pat_counts.items(), key=lambda kv: -kv[1])),
        "half1": {"label": h1_name, "clips": len(half1), "deaths": sum(1 for x in half1 if x["kind"] == "death"), "move_err": sum(1 for x in half1 if x["move_err"])},
        "half2": {"label": h2_name, "clips": len(half2), "deaths": sum(1 for x in half2 if x["kind"] == "death"), "move_err": sum(1 for x in half2 if x["move_err"])},
    }
    player_history = memory_db.get_player_history(current_match_id=match_id, current_tag_counts=dict(pat_counts), last_n_matches=5)

    # 6. ONE Gemini call for the entire match!
    _p(f"Coaching full match ({backend} · {agy_model})…")
    files_txt = "\n".join(str(p.resolve()) for p in sheets)
    tags_list = ", ".join(TAXONOMY_V2)
    prompt = f"""You are a Radiant-grade Valorant Head Coach delivering a FULL-MATCH VOD review for {ign} ({rank}).
You are given:
1. Two visual contact sheets (Half 1 and Half 2) with strictly pre-death frames, 1.5x minimap insets, alive counts (XvY), and Death Taxonomy v2 tags.
2. Exact Riot round-by-round breakdown (Attack vs Defense, FB/FD, Untraded %, Nemesis) if available.
3. Full-match CV telemetry summary (including Half 1 vs Half 2 vertical crosshair drift and traded-death count).
4. Cross-match `player_history` (rolling 5-match top leaks + last match's `active_focus_rule`).

Read the contact sheet images:
{files_txt}

CROSS-MATCH PLAYER HISTORY (SQLite):
{json.dumps(player_history, indent=1)}

RIOT MATCH DATA:
{json.dumps(riot_match, indent=1) if riot_match else "Not synced"}

FULL-MATCH CV SUMMARY:
{json.dumps(cv_summary, indent=1)}

Write a sharp, spoken-friendly Full-Match Coach Report (under 260 words, no raw degree decimals; NEVER criticize `GOOD_TRADED_ENTRY` deaths):
### Focus Rule Scorecard
(If `active_focus_rule` exists, grade today's count vs last match in 1-2 crisp sentences. If none yet, state the #1 rolling habit to fix first.)

### Match Story (Attack vs Defense)
(2-3 sentences comparing Half 1 vs Half 2, man-advantage discipline, and vertical crosshair drift if it dropped in Half 2)

### Top 3 Match-Losing Leaks
(3 concrete bullets referencing BOTH the Death Taxonomy v2 counts AND what you visually see on the Half 1 / Half 2 sheets)

### What Worked
(2 short bullets — praise `GOOD_TRADED_ENTRY` spacing or strong highlights)

### Next Match Game Plan
(1 concrete if/then rule to apply next game + 1 quick 5-min warm-up drill)

At the very end, append ONLY this compact JSON block so the app tracks your new Focus Rule in SQLite (pick `focus_tag` from [{tags_list}]):
```json
{{"next_focus_rule":"One concrete if/then rule for the next match","focus_tag":"EXACT_TAG_NAME"}}
```"""

    if backend in ("gemini", "both"):
        raw_txt, meta = _agy(prompt, model=agy_model)
    else:
        raw_txt, meta = _ollama(LOCAL_TEXT, f"{prompt}\n/no_think")

    report_txt, next_rule, focus_tag = _strip_focus_json(raw_txt)
    memory_db.upsert_match_record(
        match_id=match_id,
        riot_match=riot_match,
        rank=rank,
        focus_rule=next_rule,
        focus_tag=focus_tag,
    )

    meta["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    result = {
        "match_id": match_id,
        "riot_match": riot_match,
        "cv_summary": cv_summary,
        "player_history": player_history,
        "next_focus_rule": {"rule": next_rule, "tag": focus_tag} if next_rule else None,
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

    # 1. Reuse cached v2 timelines (or run fast CV sweep for any missing/legacy clips)
    items = []
    by_name: dict[str, dict] = {}
    cached_n = 0
    for idx, cp in enumerate(ordered, 1):
        o = out_dir_for(cp)
        tlp = o / "timeline.json"
        tl = None
        if tlp.exists():
            cand_tl = json.loads(tlp.read_text())
            e0_c = (cand_tl.get("engagements") or [{}])[0]
            if "telemetry" in e0_c and "taxonomy" in e0_c:
                tl = cand_tl
                cached_n += 1
        if tl is None:
            _p(f"🎞 CV sweep {idx}/{len(ordered)}: {cp.name.replace('VALORANT ', '')}")
            tl = analyze(str(cp), overlay=False, color=color)
        pat, prio, tax = _pattern_of(tl)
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
            "taxonomy": tax,
            "telemetry": e0.get("telemetry") or {},
            "kind": e0.get("kind", "unknown"),
            "t_event": e0.get("t_event"),
            "move_err": bool(e0.get("moved_while_shooting")),
            "crossfire": bool(e0.get("crossfire_detected")),
            "off": e0.get("crosshair_offset_deg_at_first_seen"),
            "prefight_strip": next((k for k in kfs if "prefight_strip" in k), None),
            "first_seen_kf": next((k for k in kfs if "first_seen" in k), None),
            "pre_death_kf": next((k for k in kfs if "pre_death" in k), None),
            "event_kf": next((k for k in kfs if k.endswith("_event.jpg")), None),
            "miniclip": None,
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
        _p(f"✓ Loaded {cached_n}/{len(ordered)} cached v2 clip timelines")

    # Log clips into SQLite cross-match memory & compute tag counts
    pat_counts: dict[str, int] = defaultdict(int)
    for it in items:
        pat_counts[it["pattern"]] += 1
        sd = "attack" if ("Attack" in (h1_name if it in half1 else h2_name)) else ("defense" if ("Defense" in (h1_name if it in half1 else h2_name)) else None)
        memory_db.upsert_clip_event(it["tl"], match_id=match_id, riot_match=riot_match, side=sd)

    player_history = memory_db.get_player_history(current_match_id=match_id, current_tag_counts=dict(pat_counts), last_n_matches=5)

    # Cut lightweight 6s mini-clips ONLY for the top 2 highest-leverage/high-motion deaths
    mc_cands = [
        x for x in sorted(items, key=lambda x: (-x["prio"], x["ts"]))
        if (x.get("taxonomy") or {}).get("needs_miniclip") and x.get("t_event") is not None
    ][:2]
    for mc_idx, it in enumerate(mc_cands, 1):
        mc_path = out_dir_for(it["path"]) / "e0_miniclip.mp4"
        if not mc_path.exists():
            _p(f"🎬 Cutting 6s mini-clip {mc_idx}/{len(mc_cands)} ({it['pattern']})…")
            try:
                ffutil.cut_mini_clip(it["path"], max(0.0, float(it["t_event"]) - 4.0), 6.0, mc_path)
            except Exception:
                mc_path = None
        if mc_path and mc_path.exists():
            it["miniclip"] = str(mc_path.resolve())

    s1_p, s2_p = mdir / "half1_sheet.jpg", mdir / "half2_sheet.jpg"
    _p(f"🖼 Building {h1_name} & {h2_name} visual contact sheets…")
    _build_half_sheet(sorted([x for x in half1 if x["pattern"] != "ASSIST_SPECTATOR"], key=lambda x: (-x["prio"], x["ts"]))[:6], s1_p, h1_name)
    _build_half_sheet(sorted([x for x in half2 if x["pattern"] != "ASSIST_SPECTATOR"], key=lambda x: (-x["prio"], x["ts"]))[:6], s2_p, h2_name)
    sheets = [p for p in (s1_p, s2_p) if p.exists()]

    # Build compact manifest of up to 30 non-spectator clips with flattened 3-window telemetry + Taxonomy v2
    def _compact_tel(tel: dict) -> dict:
        m = tel.get("macro_setup") or {}
        u = tel.get("micro_exec") or {}
        tr = tel.get("trade_check") or {}
        mm = m.get("minimap") or {}
        out: dict = {}
        if m.get("allies_alive") is not None:
            out["xvy"] = f"{m['allies_alive']}v{m['enemies_alive']}"
        if m.get("spike_planted"):
            out["spike"] = True
        if mm.get("nearest_teammate_norm") is not None:
            out["tm_dist"] = mm["nearest_teammate_norm"]
        if mm.get("tradeable") is not None:
            out["tradeable"] = mm["tradeable"]
        if u.get("weapon_at_t0") and u["weapon_at_t0"] != "gun":
            out["weapon"] = u["weapon_at_t0"]
        if u.get("equip_transition_s") is not None:
            out["equip_dt"] = u["equip_transition_s"]
        if u.get("move_error_first_bullet"):
            out["move_1st"] = True
        if u.get("is_flashed_at_death"):
            out["flashed_s"] = u.get("flash_duration_s")
        if u.get("low_hp"):
            out["low_hp"] = True
        if u.get("reload_detected"):
            out["reload"] = True
        if tr.get("was_traded") is not None:
            out["traded"] = tr["was_traded"]
        return out

    cands = sorted([x for x in items if x["pattern"] != "ASSIST_SPECTATOR"], key=lambda x: (-x["prio"], x["ts"]))[:30]
    manifest = [
        {
            "clip": x["clip"],
            "time": x["time"],
            "half": h1_name if x in half1 else h2_name,
            "kind": x["kind"],
            "primary_tag": x["pattern"],
            "all_tags": (x.get("taxonomy") or {}).get("all_tags") or [],
            "lev": x["prio"],
            "tel": _compact_tel(x.get("telemetry") or {}),
            "off": x["off"],
            "frames": {k: str(Path(v).resolve()) for k, v in (
                ("strip", x["prefight_strip"]),
                ("pre_death", x["pre_death_kf"] or x["first_seen_kf"]),
                ("event", x["event_kf"]),
            ) if v and Path(v).exists()},
            **({"miniclip_6s": x["miniclip"]} if x.get("miniclip") else {}),
        }
        for x in cands
    ]

    # 3. Agentic Gemini VOD Coach Pass (can zoom into keyframes OR 6s mini-clips!)
    _p(f"Agentic Coach inspecting sheets & zooming into key moments ({agy_model})…")
    sheets_txt = "\n".join(str(p.resolve()) for p in sheets)
    tags_list = ", ".join(TAXONOMY_V2)
    prompt = f"""You are a Radiant-grade Valorant VOD Coach recording a synchronized, spoken coaching session for {ign} ({rank}).
Step 1: Read the two overview sheets first:
{sheets_txt}

Step 2: Pick between **3 and 12** MOST TEACHABLE, DISTINCT clips from the manifest below (sorted by `lev` leverage score — prioritize high-leverage throws like `THROWING_MAN_ADVANTAGE`, `POST_PLANT_OVERPEEK`, `EQUIP_ANIM_DEATH`, `MOVE_ERROR_FIRST_BULLET`). NEVER criticize `GOOD_TRADED_ENTRY` deaths (praise spacing if shown). Pick 1 representative per repeating leak + 1-2 strong highlights.
Step 3: ZOOM IN! Use your file-reading tool on `strip` and `pre_death`/`event` of ONLY your chosen clips. For the 1-2 most complex or high-motion deaths that include a `miniclip_6s` `.mp4` path, you may read the 6-second video clip directly to inspect exact peek/equip/movement timing.
Step 4: Open your `intro` with a **Focus Rule Scorecard** if `player_history.active_focus_rule` is present (grading today's count vs last match).

CROSS-MATCH PLAYER HISTORY (SQLite rolling 5 matches):
{json.dumps(player_history, separators=(",", ":"))}

RIOT MATCH DATA:
{json.dumps(riot_match, separators=(",", ":")) if riot_match else "Not synced"}

CLIP MANIFEST (pick 3-12 exact `clip` filenames from here):
{json.dumps(manifest, separators=(",", ":"))}

Return ONLY a single ```json``` block with this exact schema (keep every `narration` natural, punchy, spoken-friendly for TTS — 2-3 sentences max per chapter, NO raw degree decimals):
```json
{{
  "intro": {{
    "title": "Focus Rule Scorecard & Match Overview",
    "narration": "2-3 spoken sentences: open with Focus Rule Scorecard if an active_focus_rule exists, then summarize Attack vs Defense and the main theme."
  }},
  "chapters": [
    {{
      "clip": "EXACT filename from manifest",
      "title": "Short 4-6 word chapter title",
      "half": "Defense or Attack",
      "tag": "EXACT tag from [{tags_list}]",
      "narration": "2-3 natural spoken sentences explaining what happened using the deterministic telemetry (alive count, minimap spacing, weapon/equip state, trade status) and how to play it better.",
      "fix": "One crisp takeaway line."
    }}
  ],
  "outro": {{
    "title": "Next Match Game Plan",
    "narration": "2-3 spoken sentences with ONE concrete if/then rule for the next 5 games and one 5-minute warm-up drill.",
    "next_focus_rule": "One concise if/then rule to track in the next match",
    "focus_tag": "EXACT tag from [{tags_list}]"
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

    outro = script.get("outro") or {"title": "Next Match Game Plan", "narration": ""}
    next_rule = (outro.get("next_focus_rule") or "").strip() or None
    focus_tag = (outro.get("focus_tag") or "").strip() or None
    if focus_tag and focus_tag not in TAXONOMY_V2:
        focus_tag = None
    memory_db.upsert_match_record(
        match_id=match_id,
        riot_match=riot_match,
        rank=rank,
        focus_rule=next_rule,
        focus_tag=focus_tag,
    )

    meta["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    theater = {
        "match_id": match_id,
        "riot_match": riot_match,
        "player_history": player_history,
        "intro": script.get("intro") or {"title": "Match Overview", "narration": ""},
        "chapters": chapters_out,
        "outro": outro,
        "meta": meta,
    }
    (mdir / "theater.json").write_text(json.dumps(theater, indent=1), encoding="utf-8")
    return theater
