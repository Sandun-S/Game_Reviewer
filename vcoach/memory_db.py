"""SQLite Cross-Match Coaching Memory & Focus Rule Tracker.

Persists tagged death/kill telemetry across matches in `out/coach_memory.db`
(stdlib sqlite3, zero extra dependencies) so Gemini receives rolling 5-match
leak stats, vertical crosshair drift trends, and an Active Focus Rule Scorecard.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .config import OUT_DIR
from .taxonomy import classify_engagement

DB_PATH = OUT_DIR / "coach_memory.db"
_TS_RE = re.compile(r"(\d{2})-(\d{2})-(\d{4})[ _](\d{2})-(\d{2})-(\d{2})")
_NON_LEAK_TAGS = {"GOOD_PLAY", "GOOD_TRADED_ENTRY", "MULTI_KILL_IMPACT", "ASSIST_SPECTATOR", ""}


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS matches (
                match_id TEXT PRIMARY KEY,
                played_at TEXT,
                map TEXT,
                agent TEXT,
                rank TEXT,
                score TEXT,
                wl TEXT,
                hs_pct REAL,
                acs INTEGER,
                focus_rule TEXT,
                focus_tag TEXT,
                updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                clip TEXT PRIMARY KEY,
                match_id TEXT,
                played_at TEXT,
                map TEXT,
                agent TEXT,
                side TEXT,
                kind TEXT,
                primary_tag TEXT,
                all_tags_json TEXT,
                move_error_px INTEGER,
                horiz_offset_deg REAL,
                vert_offset_deg REAL,
                nearest_teammate_norm REAL,
                allies_alive INTEGER,
                enemies_alive INTEGER,
                spike_planted INTEGER,
                was_traded INTEGER,
                leverage_score INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_events_match ON events(match_id);
            CREATE INDEX IF NOT EXISTS idx_events_played ON events(played_at);
            """
        )


def _clip_iso(clip_name: str) -> str:
    m = _TS_RE.search(clip_name or "")
    if m:
        mo, d, y, H, M, S = map(int, m.groups())
        try:
            return datetime(y, mo, d, H, M, S).isoformat(timespec="seconds")
        except ValueError:
            pass
    return datetime.now().isoformat(timespec="seconds")


def upsert_clip_event(
    tl: dict,
    match_id: str | None = None,
    riot_match: dict | None = None,
    side: str | None = None,
    db_path: Path = DB_PATH,
) -> None:
    """Persist a clip's primary engagement telemetry & Death Taxonomy v2 tags."""
    init_db(db_path)
    clip = tl.get("clip") or ""
    if not clip:
        return
    engs = tl.get("engagements") or []
    e0 = engs[0] if engs else {}
    tax = e0.get("taxonomy") or classify_engagement(
        e0,
        spectator_clip=bool(tl.get("spectator_clip")),
        multi_kill_count=sum(1 for e in engs if e.get("kind") == "kill"),
    )
    tel = e0.get("telemetry") or {}
    macro = tel.get("macro_setup") or {}
    micro = tel.get("micro_exec") or {}
    trade = tel.get("trade_check") or {}
    mm = macro.get("minimap") or {}
    off = e0.get("crosshair_offset_deg_at_first_seen")

    horiz = e0.get("horiz_flick_deg")
    if horiz is None and off:
        horiz = round(abs(float(off[0])), 2)
    vert = e0.get("vert_head_drift_deg")
    if vert is None and off:
        vert = round(float(off[1]), 2)

    mid = match_id or (riot_match.get("matchid") if riot_match else None) or f"day_{_clip_iso(clip)[:10]}"
    played_at = _clip_iso(clip)
    map_name = (riot_match or {}).get("map") or "Unknown"
    agent_name = (riot_match or {}).get("agent") or "Unknown"

    was_traded = trade.get("was_traded")
    was_traded_int = None if was_traded is None else int(bool(was_traded))
    spike_int = None if macro.get("spike_planted") is None else int(bool(macro.get("spike_planted")))

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO events (
                clip, match_id, played_at, map, agent, side, kind,
                primary_tag, all_tags_json, move_error_px,
                horiz_offset_deg, vert_offset_deg, nearest_teammate_norm,
                allies_alive, enemies_alive, spike_planted, was_traded, leverage_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(clip) DO UPDATE SET
                match_id=excluded.match_id,
                map=CASE WHEN excluded.map != 'Unknown' THEN excluded.map ELSE events.map END,
                agent=CASE WHEN excluded.agent != 'Unknown' THEN excluded.agent ELSE events.agent END,
                side=COALESCE(excluded.side, events.side),
                kind=excluded.kind,
                primary_tag=excluded.primary_tag,
                all_tags_json=excluded.all_tags_json,
                move_error_px=excluded.move_error_px,
                horiz_offset_deg=excluded.horiz_offset_deg,
                vert_offset_deg=excluded.vert_offset_deg,
                nearest_teammate_norm=excluded.nearest_teammate_norm,
                allies_alive=excluded.allies_alive,
                enemies_alive=excluded.enemies_alive,
                spike_planted=excluded.spike_planted,
                was_traded=excluded.was_traded,
                leverage_score=excluded.leverage_score
            """,
            (
                clip,
                mid,
                played_at,
                map_name,
                agent_name,
                side,
                e0.get("kind", "unknown"),
                tax.get("primary_tag", ""),
                json.dumps(tax.get("all_tags") or []),
                int(micro.get("peak_move_error_px") or (20 if e0.get("moved_while_shooting") else 0)),
                horiz,
                vert,
                mm.get("nearest_teammate_norm"),
                macro.get("allies_alive"),
                macro.get("enemies_alive"),
                spike_int,
                was_traded_int,
                int(tax.get("leverage_score") or 0),
            ),
        )


def upsert_match_record(
    match_id: str,
    riot_match: dict | None = None,
    rank: str = "",
    focus_rule: str | None = None,
    focus_tag: str | None = None,
    played_at: str | None = None,
    db_path: Path = DB_PATH,
) -> None:
    """Save or update a match summary + the Focus Rule assigned for the next match."""
    init_db(db_path)
    rm = riot_match or {}
    if not played_at:
        if rm.get("start_ts"):
            played_at = datetime.fromtimestamp(rm["start_ts"]).isoformat(timespec="seconds")
        else:
            played_at = datetime.now().isoformat(timespec="seconds")
    now = datetime.now().isoformat(timespec="seconds")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO matches (
                match_id, played_at, map, agent, rank, score, wl, hs_pct, acs,
                focus_rule, focus_tag, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id) DO UPDATE SET
                played_at=COALESCE(excluded.played_at, matches.played_at),
                map=CASE WHEN excluded.map != 'Unknown' THEN excluded.map ELSE matches.map END,
                agent=CASE WHEN excluded.agent != 'Unknown' THEN excluded.agent ELSE matches.agent END,
                rank=CASE WHEN excluded.rank != '' THEN excluded.rank ELSE matches.rank END,
                score=COALESCE(excluded.score, matches.score),
                wl=COALESCE(excluded.wl, matches.wl),
                hs_pct=COALESCE(excluded.hs_pct, matches.hs_pct),
                acs=COALESCE(excluded.acs, matches.acs),
                focus_rule=COALESCE(excluded.focus_rule, matches.focus_rule),
                focus_tag=COALESCE(excluded.focus_tag, matches.focus_tag),
                updated_at=excluded.updated_at
            """,
            (
                match_id,
                played_at,
                rm.get("map") or "Unknown",
                rm.get("agent") or "Unknown",
                rank,
                rm.get("score"),
                rm.get("wl"),
                rm.get("hs_pct"),
                rm.get("acs"),
                focus_rule,
                focus_tag,
                now,
            ),
        )


def backfill_from_out_dir(out_root: Path = OUT_DIR, db_path: Path = DB_PATH) -> int:
    """Import existing out/*/timeline.json files into SQLite if not yet tracked."""
    init_db(db_path)
    if not out_root.exists():
        return 0
    with _connect(db_path) as conn:
        existing = {r["clip"] for r in conn.execute("SELECT clip FROM events")}
    added = 0
    for tlp in out_root.glob("*/timeline.json"):
        if tlp.parent.name.startswith("_"):
            continue
        try:
            tl = json.loads(tlp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if tl.get("clip") in existing:
            continue
        upsert_clip_event(tl, db_path=db_path)
        added += 1
    return added


def get_player_history(
    current_match_id: str | None = None,
    current_tag_counts: dict[str, int] | None = None,
    last_n_matches: int = 5,
    db_path: Path = DB_PATH,
) -> dict:
    """Build the compact `player_history` block injected into Gemini coaching prompts
    and displayed in the Web UI Focus Rule & Leak Trend dashboard."""
    init_db(db_path)
    with _connect(db_path) as conn:
        # Distinct recent matches (excluding current match when grading against prior history)
        if current_match_id:
            m_rows = conn.execute(
                """
                SELECT match_id, MAX(played_at) AS ts
                FROM events
                WHERE match_id != ?
                GROUP BY match_id
                ORDER BY ts DESC
                LIMIT ?
                """,
                (current_match_id, last_n_matches),
            ).fetchall()
        else:
            m_rows = conn.execute(
                """
                SELECT match_id, MAX(played_at) AS ts
                FROM events
                GROUP BY match_id
                ORDER BY ts DESC
                LIMIT ?
                """,
                (last_n_matches,),
            ).fetchall()

        recent_mids = [r["match_id"] for r in m_rows]
        leak_counts: dict[str, int] = defaultdict(int)
        vert_vals: list[float] = []
        horiz_vals: list[float] = []
        traded_n = 0
        deaths_n = 0

        if recent_mids:
            q_marks = ",".join("?" for _ in recent_mids)
            ev_rows = conn.execute(
                f"SELECT * FROM events WHERE match_id IN ({q_marks})",
                recent_mids,
            ).fetchall()
            for r in ev_rows:
                if r["kind"] == "death":
                    deaths_n += 1
                    if r["was_traded"] == 1:
                        traded_n += 1
                pt = r["primary_tag"] or ""
                if pt not in _NON_LEAK_TAGS:
                    leak_counts[pt] += 1
                if r["vert_offset_deg"] is not None:
                    vert_vals.append(float(r["vert_offset_deg"]))
                if r["horiz_offset_deg"] is not None:
                    horiz_vals.append(float(r["horiz_offset_deg"]))

        # Latest active focus rule from a previous match
        if current_match_id:
            fr_row = conn.execute(
                """
                SELECT match_id, map, agent, played_at, focus_rule, focus_tag
                FROM matches
                WHERE focus_rule IS NOT NULL AND focus_rule != '' AND match_id != ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (current_match_id,),
            ).fetchone()
        else:
            fr_row = conn.execute(
                """
                SELECT match_id, map, agent, played_at, focus_rule, focus_tag
                FROM matches
                WHERE focus_rule IS NOT NULL AND focus_rule != ''
                ORDER BY updated_at DESC
                LIMIT 1
                """
            ).fetchone()

        active_focus = None
        if fr_row:
            ftag = fr_row["focus_tag"] or ""
            prev_cnt = 0
            if ftag:
                prev_cnt = conn.execute(
                    "SELECT COUNT(*) AS c FROM events WHERE match_id = ? AND (primary_tag = ? OR all_tags_json LIKE ?)",
                    (fr_row["match_id"], ftag, f'%"{ftag}"%'),
                ).fetchone()["c"]
            cur_cnt = (current_tag_counts or {}).get(ftag, 0) if (ftag and current_tag_counts is not None) else None
            active_focus = {
                "rule": fr_row["focus_rule"],
                "target_tag": ftag or None,
                "from_match_id": fr_row["match_id"],
                "from_map": fr_row["map"],
                "prev_match_count": int(prev_cnt),
                "current_match_count": cur_cnt,
            }

        total_events = conn.execute("SELECT COUNT(*) AS c FROM events").fetchone()["c"]

    top_leaks = dict(sorted(leak_counts.items(), key=lambda kv: -kv[1])[:6])
    vert_avg = round(sum(vert_vals) / len(vert_vals), 2) if vert_vals else None
    horiz_avg = round(sum(horiz_vals) / len(horiz_vals), 2) if horiz_vals else None
    vert_status = None
    if vert_avg is not None:
        if vert_avg <= -1.5:
            vert_status = "DROPPED_LOW (chest/stomach height)"
        elif vert_avg >= 1.5:
            vert_status = "TOO_HIGH"
        else:
            vert_status = "HEAD_LEVEL_GOOD"

    return {
        "matches_tracked": len(recent_mids),
        "total_events_logged": int(total_events),
        "last_5_matches_top_leaks": top_leaks,
        "vertical_crosshair_drift_avg_deg": vert_avg,
        "vertical_crosshair_status": vert_status,
        "horiz_flick_avg_deg": horiz_avg,
        "traded_death_pct": round(100.0 * traded_n / deaths_n, 1) if deaths_n else None,
        "active_focus_rule": active_focus,
    }
