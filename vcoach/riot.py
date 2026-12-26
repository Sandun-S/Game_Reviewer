"""HenrikDev Valorant API integration (https://api.henrikdev.xyz).

Fetches MMR/rank + recent match history for a Riot ID (name#tag), caches locally in
`out/_riot_cache.json` (accumulating matches by matchid over time), and maps clip
timestamps to their exact Valorant match (map, agent, score, K/D/A, HS%, ACS).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import requests

from .config import OUT_DIR

CACHE_FILE = OUT_DIR / "_riot_cache.json"
BASE = "https://api.henrikdev.xyz"


def parse_riot_id(riot_id: str) -> tuple[str, str]:
    if "#" not in riot_id:
        raise ValueError("Riot ID must be in Name#Tag format (e.g. Syntax#main)")
    name, tag = riot_id.split("#", 1)
    return name.strip(), tag.strip()


def load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"profile": None, "matches": {}, "synced_at": None}


def _extract_match(raw: dict, name: str, tag: str) -> dict | None:
    meta = raw.get("metadata") or {}
    mid = meta.get("matchid")
    if not mid:
        return None
    players = (raw.get("players") or {}).get("all_players") or []
    me = next(
        (p for p in players if p.get("name", "").lower() == name.lower() and p.get("tag", "").lower() == tag.lower()),
        None,
    )
    if not me:
        me = next((p for p in players if p.get("name", "").lower() == name.lower()), None)
    if not me:
        return None

    st = me.get("stats") or {}
    team_key = (me.get("team") or "").lower()
    teams = raw.get("teams") or {}
    tinfo = teams.get(team_key) or {}
    rounds = max(1, int(meta.get("rounds_played") or (tinfo.get("rounds_won", 0) + tinfo.get("rounds_lost", 0)) or 1))

    hs = int(st.get("headshots") or 0)
    bs = int(st.get("bodyshots") or 0)
    ls = int(st.get("legshots") or 0)
    shots_hit = hs + bs + ls
    hs_pct = round(100.0 * hs / shots_hit, 1) if shots_hit else 0.0
    acs = round(int(st.get("score") or 0) / rounds)

    start_ts = int(meta.get("game_start") or 0)
    length_s = int(meta.get("game_length") or 0)
    # HenrikDev v3 returns game_length in seconds (sometimes ms in older responses)
    if length_s > 100000:
        length_s //= 1000

    rw = int(tinfo.get("rounds_won") or 0)
    rl = int(tinfo.get("rounds_lost") or 0)
    won = bool(tinfo.get("has_won")) if "has_won" in tinfo else (rw > rl)
    wl = "W" if won else ("D" if rw == rl else "L")

    # Round-by-round breakdown (Attack vs Defense, FB/FD, untraded deaths, nemesis)
    my_puuid = me.get("puuid")
    puuid_agent = {p.get("puuid"): p.get("character") or p.get("name") for p in players}
    puuid_team = {p.get("puuid"): (p.get("team") or "").lower() for p in players}
    # In Valorant, Red attacks rounds 0..11, Blue defends rounds 0..11, then swap at round 12
    starts_attack = team_key == "red"

    def side_of(r_idx: int) -> str:
        first_half = r_idx < 12
        is_atk = starts_attack if first_half else (not starts_attack)
        return "attack" if is_atk else "defense"

    halves = {
        "attack": {"rounds_won": 0, "rounds_lost": 0, "kills": 0, "deaths": 0, "fb": 0, "fd": 0},
        "defense": {"rounds_won": 0, "rounds_lost": 0, "kills": 0, "deaths": 0, "fb": 0, "fd": 0},
    }
    for r_idx, rnd in enumerate(raw.get("rounds") or []):
        sd = side_of(r_idx)
        wt = (rnd.get("winning_team") or "").lower()
        if wt == team_key:
            halves[sd]["rounds_won"] += 1
        elif wt:
            halves[sd]["rounds_lost"] += 1

    kills_by_round: dict[int, list[dict]] = {}
    for k in raw.get("kills") or []:
        kills_by_round.setdefault(int(k.get("round") or 0), []).append(k)

    untraded = traded = 0
    nemesis_cnt: dict[str, int] = {}
    multi = {"2k": 0, "3k": 0, "4k": 0, "5k": 0}
    for r_idx, rk in kills_by_round.items():
        rk.sort(key=lambda x: x.get("kill_time_in_round") or 0)
        sd = side_of(r_idx)
        if rk:
            if rk[0].get("killer_puuid") == my_puuid:
                halves[sd]["fb"] += 1
            if rk[0].get("victim_puuid") == my_puuid:
                halves[sd]["fd"] += 1
        my_r_kills = 0
        for idx, k in enumerate(rk):
            if k.get("killer_puuid") == my_puuid:
                halves[sd]["kills"] += 1
                my_r_kills += 1
            if k.get("victim_puuid") == my_puuid:
                halves[sd]["deaths"] += 1
                killer = k.get("killer_puuid")
                k_agent = puuid_agent.get(killer, "Enemy")
                nemesis_cnt[k_agent] = nemesis_cnt.get(k_agent, 0) + 1
                t_d = k.get("kill_time_in_round") or 0
                was_traded = any(
                    k2.get("victim_puuid") == killer
                    and puuid_team.get(k2.get("killer_puuid")) == team_key
                    and 0 <= (k2.get("kill_time_in_round") or 0) - t_d <= 5000
                    for k2 in rk[idx + 1 :]
                )
                if was_traded:
                    traded += 1
                else:
                    untraded += 1
        if my_r_kills >= 2:
            multi[f"{min(5, my_r_kills)}k"] += 1

    nemesis = max(nemesis_cnt.items(), key=lambda kv: kv[1]) if nemesis_cnt else None
    breakdown = {
        "starts_side": "attack" if starts_attack else "defense",
        "attack": halves["attack"],
        "defense": halves["defense"],
        "fb": halves["attack"]["fb"] + halves["defense"]["fb"],
        "fd": halves["attack"]["fd"] + halves["defense"]["fd"],
        "untraded_deaths": untraded,
        "traded_deaths": traded,
        "untraded_pct": round(100.0 * untraded / max(1, untraded + traded), 1) if (untraded + traded) else 0.0,
        "multi_kills": multi,
        "nemesis": f"{nemesis[0]} ({nemesis[1]} deaths)" if nemesis else None,
    }

    return {
        "matchid": mid,
        "start_ts": start_ts,
        "end_ts": start_ts + length_s,
        "duration_min": round(length_s / 60.0, 1),
        "map": meta.get("map") or "Unknown",
        "mode": meta.get("mode") or meta.get("queue") or "Unknown",
        "agent": me.get("character") or "Unknown",
        "team": team_key,
        "won": won,
        "wl": wl,
        "score": f"{rw}-{rl}",
        "kills": int(st.get("kills") or 0),
        "deaths": int(st.get("deaths") or 0),
        "assists": int(st.get("assists") or 0),
        "hs_pct": hs_pct,
        "acs": acs,
        "breakdown": breakdown,
    }


def sync(riot_id: str, region: str, api_key: str, size: int = 10) -> dict:
    if not api_key:
        raise ValueError("HenrikDev API key not set. Add it in Settings.")
    name, tag = parse_riot_id(riot_id)
    headers = {"Authorization": api_key.strip()}
    qn, qt = quote(name), quote(tag)

    # 1. MMR / Rank
    r1 = requests.get(f"{BASE}/valorant/v3/mmr/{region}/pc/{qn}/{qt}", headers=headers, timeout=20)
    if r1.status_code != 200:
        raise RuntimeError(f"HenrikDev MMR error {r1.status_code}: {r1.text[:300]}")
    d1 = (r1.json() or {}).get("data") or {}
    cur = d1.get("current") or {}
    peak = d1.get("peak") or {}
    profile = {
        "riot_id": f"{name}#{tag}",
        "region": region,
        "rank": (cur.get("tier") or {}).get("name") or "Unranked",
        "rr": int(cur.get("rr") or 0),
        "last_change": int(cur.get("last_change") or 0),
        "elo": int(cur.get("elo") or 0),
        "peak_rank": (peak.get("tier") or {}).get("name") or "",
        "peak_season": (peak.get("season") or {}).get("short") or "",
    }

    # 2. Recent matches (v3 returns up to 10 across modes; accumulate in cache by matchid)
    r2 = requests.get(f"{BASE}/valorant/v3/matches/{region}/{qn}/{qt}?size={size}", headers=headers, timeout=30)
    if r2.status_code != 200:
        raise RuntimeError(f"HenrikDev Matches error {r2.status_code}: {r2.text[:300]}")
    raw_matches = (r2.json() or {}).get("data") or []

    cache = load_cache()
    matches = cache.get("matches") or {}
    for rm in raw_matches:
        m = _extract_match(rm, name, tag)
        if m:
            matches[m["matchid"]] = m

    cache = {
        "profile": profile,
        "matches": matches,
        "synced_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return cache


def match_for_timestamp(dt: datetime, cache: dict | None = None) -> dict | None:
    """Return the cached Riot match covering local datetime `dt`, if any."""
    cache = cache if cache is not None else load_cache()
    ts = dt.timestamp()
    best = None
    for m in (cache.get("matches") or {}).values():
        s, e = m.get("start_ts") or 0, m.get("end_ts") or 0
        if not s:
            continue
        # Outplayed timestamps can lead/lag Riot's game_start/end by a couple minutes
        if (s - 180) <= ts <= (e + 300):
            if best is None or abs(ts - s) < abs(ts - best["start_ts"]):
                best = m
    return best


def macro_summary(cache: dict | None = None) -> dict | None:
    """Summarize cached Riot competitive + all matches for Stats & Big-Picture coaching."""
    cache = cache if cache is not None else load_cache()
    if not cache.get("profile"):
        return None
    all_m = sorted((cache.get("matches") or {}).values(), key=lambda m: m.get("start_ts", 0), reverse=True)
    comp = [m for m in all_m if (m.get("mode") or "").lower() == "competitive"]
    pool = comp if comp else all_m
    if not pool:
        return {"profile": cache["profile"], "synced_at": cache.get("synced_at"), "matches_count": 0}
    wins = sum(1 for m in pool if m.get("won"))
    k = sum(m["kills"] for m in pool)
    d = sum(m["deaths"] for m in pool)
    return {
        "profile": cache["profile"],
        "synced_at": cache.get("synced_at"),
        "matches_count": len(pool),
        "mode": "Competitive" if comp else "All",
        "win_pct": round(100.0 * wins / len(pool), 1),
        "kd": round(k / max(1, d), 2),
        "avg_hs_pct": round(sum(m["hs_pct"] for m in pool) / len(pool), 1),
        "avg_acs": round(sum(m["acs"] for m in pool) / len(pool)),
        "recent_matches": [
            {
                "map": m["map"], "agent": m["agent"], "wl": m["wl"], "score": m["score"],
                "kda": f"{m['kills']}/{m['deaths']}/{m['assists']}", "hs_pct": m["hs_pct"], "acs": m["acs"],
            }
            for m in pool[:8]
        ],
    }
