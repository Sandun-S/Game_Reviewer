"""Spot-check 3-window OpenCV telemetry, Death Taxonomy v2, and SQLite memory on real clips.

usage: .\\.venv\\Scripts\\python tools\\verify_telemetry.py [limit=5]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vcoach import memory_db  # noqa: E402
from vcoach.analyze import analyze  # noqa: E402
from vcoach.config import CLIPS_ROOT, OUT_DIR  # noqa: E402


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    clips = sorted(CLIPS_ROOT.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    if not clips:
        print(f"No clips found under {CLIPS_ROOT}")
        return

    print(f"=== Verifying 3-window telemetry on {len(clips)} recent clips ===")
    for cp in clips:
        tl = analyze(str(cp), overlay=False)
        e0 = (tl.get("engagements") or [{}])[0]
        tel = e0.get("telemetry") or {}
        macro = tel.get("macro_setup") or {}
        micro = tel.get("micro_exec") or {}
        trade = tel.get("trade_check") or {}
        tax = e0.get("taxonomy") or {}
        mm = macro.get("minimap") or {}
        print(
            f"\n[{cp.name}] kind={e0.get('kind')} t={e0.get('t_event')}s"
            f"\n  Macro : {macro.get('allies_alive')}v{macro.get('enemies_alive')} | spike={macro.get('spike_planted')} "
            f"| minimap player={mm.get('player_found')} tm={mm.get('teammates_detected')} "
            f"nearest={mm.get('nearest_teammate_norm')} tradeable={mm.get('tradeable')}"
            f"\n  Micro : weapon={micro.get('weapon_at_t0')} equip_dt={micro.get('equip_transition_s')}s "
            f"move_1st={micro.get('move_error_first_bullet')} (px={micro.get('peak_move_error_px')}) "
            f"flash={micro.get('is_flashed_at_death')}({micro.get('flash_duration_s')}s) low_hp={micro.get('low_hp')} reload={micro.get('reload_detected')}"
            f"\n  Trade : was_traded={trade.get('was_traded')} delay={trade.get('trade_delay_s')}s"
            f"\n  Aim   : horiz={e0.get('horiz_flick_deg')}deg vert={e0.get('vert_head_drift_deg')}deg"
            f"\n  Tag v2: {tax.get('primary_tag')} (lev={tax.get('leverage_score')}, miniclip={tax.get('needs_miniclip')}) all={tax.get('all_tags')}"
        )
        memory_db.upsert_clip_event(tl)

    added = memory_db.backfill_from_out_dir(OUT_DIR)
    hist = memory_db.get_player_history(last_n_matches=5)
    print(f"\n=== SQLite Memory Check (backfilled {added} existing clips) ===")
    print(json.dumps(hist, indent=2))


if __name__ == "__main__":
    main()
