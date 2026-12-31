"""Death Taxonomy v2 & Round-Leverage Scoring Engine.

Evaluates deterministic 3-window telemetry + engagement CV signals to tag every
death/kill with exact Valorant scenarios BEFORE Gemini writes coaching.
"""
from __future__ import annotations

# Canonical v2 tag set shared across deterministic CV, SQLite memory, and Gemini prompts
TAXONOMY_V2 = [
    "EQUIP_ANIM_DEATH",
    "THROWING_MAN_ADVANTAGE",
    "POST_PLANT_OVERPEEK",
    "UNTRADED_SOLO_PEEK",
    "LOW_HP_EGO_SWING",
    "FLASH_ANCHOR_DEATH",
    "RELOAD_EXPOSED",
    "MOVE_ERROR_FIRST_BULLET",
    "CROSSFIRE_DEATH",
    "BAD_CROSSHAIR_PLACEMENT",
    "UNTRADED_DUEL",
    "GOOD_TRADED_ENTRY",
    "MULTI_KILL_IMPACT",
    "GOOD_PLAY",
]

# Coaching guidance per deterministic tag (injected into prompts so Gemini stays grounded)
TAG_GUIDANCE: dict[str, str] = {
    "EQUIP_ANIM_DEATH": "Pre-equip primary behind hard cover before swinging chokes, jumping, or Clove-ulting.",
    "THROWING_MAN_ADVANTAGE": "Up in numbers — play crossfires, tradeable contact, and time instead of solo dry-peeking.",
    "POST_PLANT_OVERPEEK": "Spike is planted with equal/man advantage — play time, tuck passive, force the defuser to tap first.",
    "UNTRADED_SOLO_PEEK": "No teammate in refrag range and death went untraded — wait for trade spacing or jiggle for info only.",
    "LOW_HP_EGO_SWING": "Low HP (<=35) — stop wide-swinging; hold a tight passive off-angle and force them into your crosshair.",
    "FLASH_ANCHOR_DEATH": "Held the angle while blind (>0.5s) — break line of sight behind cover immediately on flash.",
    "RELOAD_EXPOSED": "Reloaded while still exposed — clear completely behind solid cover before hitting R.",
    "MOVE_ERROR_FIRST_BULLET": "Blue movement error spiked on first bullet — tighten deadzone/counter-strafe timing before clicking.",
    "CROSSFIRE_DEATH": "Exposed to 2+ enemy angles at once — slice the pie or isolate 1v1s with utility/cover.",
    "BAD_CROSSHAIR_PLACEMENT": "Crosshair drifted off head-level or tight angle — pre-aim head height along the angle edge.",
    "UNTRADED_DUEL": "Lost an isolated 1v1 duel without getting traded — check angle advantage, timing, and cover distance.",
    "GOOD_TRADED_ENTRY": "Death was immediately traded within 3s — DO NOT criticize; praise the space creation and trade spacing.",
    "MULTI_KILL_IMPACT": "High-impact multi-kill round — highlight what positioning/timing made it work.",
    "GOOD_PLAY": "Clean execution — reinforce the repeatable habit.",
}

# Base round-leverage severity (0..100) used to rank clips for contact sheets & Coach Theater
_TAG_LEVERAGE: dict[str, int] = {
    "THROWING_MAN_ADVANTAGE": 95,
    "POST_PLANT_OVERPEEK": 92,
    "EQUIP_ANIM_DEATH": 90,
    "LOW_HP_EGO_SWING": 84,
    "RELOAD_EXPOSED": 82,
    "FLASH_ANCHOR_DEATH": 80,
    "MOVE_ERROR_FIRST_BULLET": 78,
    "UNTRADED_SOLO_PEEK": 74,
    "CROSSFIRE_DEATH": 72,
    "BAD_CROSSHAIR_PLACEMENT": 65,
    "UNTRADED_DUEL": 55,
    "MULTI_KILL_IMPACT": 58,
    "GOOD_PLAY": 40,
    "GOOD_TRADED_ENTRY": 22,  # Low critique priority (praise, not a leak)
}


def classify_engagement(eng: dict, spectator_clip: bool = False, multi_kill_count: int = 0) -> dict:
    """Deterministically tag an engagement using its 3-window telemetry + CV metrics.

    Returns:
        {
            "primary_tag": str,
            "all_tags": list[str],
            "leverage_score": int,
            "is_leak": bool,
            "needs_miniclip": bool,
            "coaching_hint": str,
        }
    """
    if spectator_clip:
        return {
            "primary_tag": "ASSIST_SPECTATOR",
            "all_tags": [],
            "leverage_score": 0,
            "is_leak": False,
            "needs_miniclip": False,
            "coaching_hint": "Dead-spectator/assist clip — do not critique teammate aim.",
        }

    kind = eng.get("kind", "unknown")
    tel = eng.get("telemetry") or {}
    macro = tel.get("macro_setup") or {}
    micro = tel.get("micro_exec") or {}
    trade = tel.get("trade_check") or {}
    mm = macro.get("minimap") or {}

    if kind == "kill":
        tag = "MULTI_KILL_IMPACT" if multi_kill_count >= 2 else "GOOD_PLAY"
        return {
            "primary_tag": tag,
            "all_tags": [tag],
            "leverage_score": _TAG_LEVERAGE[tag],
            "is_leak": False,
            "needs_miniclip": False,
            "coaching_hint": TAG_GUIDANCE[tag],
        }

    if kind != "death":
        return {
            "primary_tag": "GOOD_PLAY",
            "all_tags": [],
            "leverage_score": 15,
            "is_leak": False,
            "needs_miniclip": False,
            "coaching_hint": "",
        }

    tags: list[str] = []
    was_traded = bool(trade.get("was_traded"))
    allies = macro.get("allies_alive")
    enemies = macro.get("enemies_alive")
    man_adv = macro.get("man_advantage")  # allies - enemies
    spike = bool(macro.get("spike_planted"))
    tradeable = mm.get("tradeable")

    # 1. Equip animation / knife or util out
    if micro.get("died_with_non_gun") or (
        micro.get("equip_transition_s") is not None and micro["equip_transition_s"] <= 0.75
    ):
        tags.append("EQUIP_ANIM_DEATH")

    # 2. Post-plant overpeek (spike down + equal or man-advantage + untraded)
    if spike and not was_traded and (man_adv is None or man_adv >= 0):
        tags.append("POST_PLANT_OVERPEEK")

    # 3. Throwing man advantage (up >= 1 player and died untraded)
    if man_adv is not None and man_adv >= 1 and not was_traded:
        tags.append("THROWING_MAN_ADVANTAGE")

    # 4. Flash anchor death (blind > 0.5s up to death)
    if micro.get("is_flashed_at_death") and (micro.get("flash_duration_s") or 0) >= 0.5:
        tags.append("FLASH_ANCHOR_DEATH")

    # 5. Low-HP ego swing (HP <= 35 red + significant camera/lateral motion)
    cam = eng.get("camera_turn_deg_in_window") or [0.0, 0.0]
    if micro.get("low_hp") and (abs(cam[0]) >= 6.0 or eng.get("enemy_first_seen") is not None):
        tags.append("LOW_HP_EGO_SWING")

    # 6. Reload exposed
    if micro.get("reload_detected"):
        tags.append("RELOAD_EXPOSED")

    # 7. Move error on first bullet
    if micro.get("move_error_first_bullet") or eng.get("moved_while_shooting"):
        tags.append("MOVE_ERROR_FIRST_BULLET")

    # 8. Crossfire death
    if eng.get("crossfire_detected"):
        tags.append("CROSSFIRE_DEATH")

    # 9. Untraded solo peek (isolated on minimap + no teammate trade)
    if tradeable is False and not was_traded:
        tags.append("UNTRADED_SOLO_PEEK")

    # 10. Bad crosshair placement (wide horizontal flick or vertical head-height drop)
    off = eng.get("crosshair_offset_deg_at_first_seen")
    if off and (abs(off[0]) > 6.0 or off[1] < -2.2):
        tags.append("BAD_CROSSHAIR_PLACEMENT")

    # 11. Good traded entry filter: if traded within 3s and no glaring mechanical throw, praise!
    if was_traded:
        if not any(t in tags for t in ("EQUIP_ANIM_DEATH", "RELOAD_EXPOSED")):
            tags = ["GOOD_TRADED_ENTRY"] + [t for t in tags if t not in ("UNTRADED_SOLO_PEEK",)]
        else:
            tags.append("GOOD_TRADED_ENTRY")

    if not tags:
        if was_traded:
            tags = ["GOOD_TRADED_ENTRY"]
        elif tradeable is True:
            tags = ["UNTRADED_DUEL"]
        else:
            tags = ["UNTRADED_SOLO_PEEK"]

    # Pick highest-leverage primary tag (preserve GOOD_TRADED_ENTRY if it's the sole/first non-throw tag)
    if tags[0] == "GOOD_TRADED_ENTRY":
        primary = "GOOD_TRADED_ENTRY"
    else:
        primary = max(tags, key=lambda t: _TAG_LEVERAGE.get(t, 50))

    leverage = _TAG_LEVERAGE.get(primary, 60)
    # Boost leverage for man-advantage throws; discount 2v4/1v3 low-odds retakes slightly
    if man_adv is not None:
        if man_adv >= 2 and not was_traded:
            leverage = min(100, leverage + 8)
        elif man_adv <= -2 and primary not in ("EQUIP_ANIM_DEATH", "RELOAD_EXPOSED"):
            leverage = max(25, leverage - 18)
    # Multi-leak death deserves extra attention
    if len(tags) >= 3 and primary != "GOOD_TRADED_ENTRY":
        leverage = min(100, leverage + 5)

    # Escalate to 6s mini-clip for high-motion / timing-sensitive deaths
    needs_miniclip = primary in (
        "EQUIP_ANIM_DEATH",
        "CROSSFIRE_DEATH",
        "THROWING_MAN_ADVANTAGE",
        "POST_PLANT_OVERPEEK",
        "FLASH_ANCHOR_DEATH",
    )

    return {
        "primary_tag": primary,
        "all_tags": tags,
        "leverage_score": int(leverage),
        "is_leak": primary != "GOOD_TRADED_ENTRY",
        "needs_miniclip": needs_miniclip,
        "coaching_hint": TAG_GUIDANCE.get(primary, ""),
    }
