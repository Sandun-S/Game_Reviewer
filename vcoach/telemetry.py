"""3-Window Deterministic Telemetry Pipeline (pure OpenCV, 0 LLM tokens).

Samples around every detected kill/death event across three focused windows:
  1. T-4.0s .. T-1.0s (Macro Setup @ ~2 FPS): alive count (XvY), spike state, minimap isolation.
  2. T-1.2s .. T0     (Micro Exec  @ ~5 FPS): weapon/knife/util slot + equip transitions,
                                              Shooting Error Graph (blue/orange px + first-bullet),
                                              flash/blind duration, low-HP red check, reload blink.
  3. T0+0.25s..T+3.2s (Trade Check @ ~2 FPS): ally killfeed trade detection within 3s of death.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

from .config import load_rois, roi_px
from .events import iter_frames
from .killfeed import ally_kill_rows
from .minimap import analyze_minimap

# Minimum portrait Laplacian variance on 32x32 grayscale crop to count as an alive agent portrait
_PORTRAIT_ALIVE_VAR = 650.0


@dataclass
class FrameTelemetry:
    ts: float
    move_error_px: int        # Blue bar pixels in Shooting Error Graph (normalized to 720p)
    fire_error_px: int        # Yellow/orange bar pixels (normalized to 720p)
    is_flashed: bool          # Full-screen whiteout or Reyna/Omen purple nearsight
    weapon_slot: str          # "gun" | "util" | "knife"
    low_hp: bool              # HP text turned Valorant low-HP red (<= ~35 HP)
    ammo_white_px: int        # Bright white pixel count in ammo ROI (720p-normalized)
    allies_alive: int | None = None
    enemies_alive: int | None = None
    spike_planted: bool | None = None


def _shooting_graph_px(frame: np.ndarray, cfg: dict) -> tuple[int, int]:
    """Return 720p-normalized (blue_move_px, orange_fire_px) in Shooting Error Graph ROI."""
    h, w = frame.shape[:2]
    x, y, rw, rh = roi_px(cfg["rois"]["shooting_error"], w, h)
    crop = frame[y : y + rh, x : x + rw]
    if crop.size == 0:
        return 0, 0
    scale = (1280.0 / max(1, w)) * (720.0 / max(1, h))
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([95, 130, 130]), np.array([128, 255, 255]))
    orange = cv2.inRange(hsv, np.array([12, 130, 150]), np.array([32, 255, 255]))
    return int(round(np.count_nonzero(blue) * scale)), int(round(np.count_nonzero(orange) * scale))


def _is_flashed(frame: np.ndarray) -> bool:
    """Detect white flashbang blind OR Reyna/Omen purple nearsight vignette."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mean_v = float(hsv[:, :, 2].mean())
    mean_s = float(hsv[:, :, 1].mean())
    if mean_v > 212 and mean_s < 48:
        return True
    # Nearsight: strong purple vignette around outer border of frame
    border = np.concatenate(
        [hsv[:12, :, :].reshape(-1, 3), hsv[-12:, :, :].reshape(-1, 3),
         hsv[:, :16, :].reshape(-1, 3), hsv[:, -16:, :].reshape(-1, 3)],
        axis=0,
    )
    purple = (border[:, 0] >= 130) & (border[:, 0] <= 162) & (border[:, 1] >= 90) & (border[:, 2] >= 45)
    return bool(purple.mean() > 0.42)


def _weapon_and_hp(frame: np.ndarray, cfg: dict) -> tuple[str, int, bool]:
    """Infer weapon_slot ('gun'|'util'|'knife'), ammo_white_px, and low_hp from bottom HUD."""
    h, w = frame.shape[:2]
    scale = (1280.0 / max(1, w)) * (720.0 / max(1, h))

    # 1. Ammo ROI: bright white digits are visible whenever a gun is equipped, hidden for knife/util
    ax, ay, aw, ah = roi_px(cfg["rois"]["ammo"], w, h)
    acrop = frame[ay : ay + ah, ax : ax + aw]
    ammo_white = 0
    if acrop.size > 0:
        ahsv = cv2.cvtColor(acrop, cv2.COLOR_BGR2HSV)
        wm = cv2.inRange(ahsv, np.array([0, 0, 200]), np.array([180, 48, 255]))
        ammo_white = int(round(np.count_nonzero(wm) * scale))

    if ammo_white >= 16:
        slot = "gun"
    else:
        # Distinguish utility vs knife via bright cyan/teal active indicator in ability_bar
        ab_roi = cfg["rois"].get("ability_bar")
        slot = "knife"
        if ab_roi:
            bx, by, bw, bh = roi_px(ab_roi, w, h)
            bcrop = frame[by : by + bh, bx : bx + bw]
            if bcrop.size > 0:
                bhsv = cv2.cvtColor(bcrop, cv2.COLOR_BGR2HSV)
                cyan = cv2.inRange(bhsv, np.array([75, 110, 175]), np.array([102, 255, 255]))
                if int(round(np.count_nonzero(cyan) * scale)) >= 45:
                    slot = "util"

    # 2. Low HP check: Valorant turns the HP number bright red when HP <= ~35
    hx, hy, hw, hh = roi_px(cfg["rois"]["hp"], w, h)
    hcrop = frame[hy : hy + hh, hx : hx + hw]
    low_hp = False
    if hcrop.size > 0:
        hhsv = cv2.cvtColor(hcrop, cv2.COLOR_BGR2HSV)
        red = (
            cv2.inRange(hhsv, np.array([0, 130, 140]), np.array([8, 255, 255]))
            | cv2.inRange(hhsv, np.array([168, 130, 140]), np.array([180, 255, 255]))
        )
        low_hp = int(round(np.count_nonzero(red) * scale)) >= 14

    return slot, ammo_white, low_hp


def _alive_counts_and_spike(frame: np.ndarray, cfg: dict) -> tuple[int, int, bool]:
    """Count alive allies & enemies from top portrait Laplacian variance, plus red spike icon."""
    h, w = frame.shape[:2]
    tp = cfg.get("top_bar_portraits")
    allies = enemies = 5
    if tp:
        y0, y1 = int(tp["y0"] * h), int(tp["y1"] * h)
        sw = max(4, int(tp["slot_w"] * w))

        def _count(xs: list[float]) -> int:
            alive = 0
            for xf in xs:
                x0 = int(xf * w)
                crop = frame[y0:y1, x0 : x0 + sw]
                if crop.size == 0:
                    continue
                g = cv2.cvtColor(cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                if float(cv2.Laplacian(g, cv2.CV_64F).var()) >= _PORTRAIT_ALIVE_VAR:
                    alive += 1
            return alive

        allies = _count(tp["ally_xs"])
        enemies = _count(tp["enemy_xs"])

    spike_planted = False
    sp_roi = cfg["rois"].get("spike_planted")
    if sp_roi:
        sx, sy, srw, srh = roi_px(sp_roi, w, h)
        scrop = frame[sy : sy + srh, sx : sx + srw]
        if scrop.size > 0:
            shsv = cv2.cvtColor(scrop, cv2.COLOR_BGR2HSV)
            red = (
                cv2.inRange(shsv, np.array([0, 130, 130]), np.array([8, 255, 255]))
                | cv2.inRange(shsv, np.array([168, 130, 130]), np.array([180, 255, 255]))
            )
            spike_planted = bool((np.count_nonzero(red) / max(1, red.size)) >= 0.08)

    return allies, enemies, spike_planted


def extract_frame_telemetry(frame: np.ndarray, ts: float, cfg: dict | None = None, include_macro: bool = False) -> FrameTelemetry:
    cfg = cfg or load_rois()
    me_px, fe_px = _shooting_graph_px(frame, cfg)
    flashed = _is_flashed(frame)
    slot, ammo_w, low_hp = _weapon_and_hp(frame, cfg)
    allies = enemies = spike = None
    if include_macro:
        allies, enemies, spike = _alive_counts_and_spike(frame, cfg)
    return FrameTelemetry(
        ts=round(ts, 3),
        move_error_px=me_px,
        fire_error_px=fe_px,
        is_flashed=flashed,
        weapon_slot=slot,
        low_hp=low_hp,
        ammo_white_px=ammo_w,
        allies_alive=allies,
        enemies_alive=enemies,
        spike_planted=spike,
    )


def extract_3window_telemetry(path: str, ev_t: float, kind: str, fps: float, dur: float, cfg: dict | None = None) -> dict:
    """Run the 3-window OpenCV state machine around a single event timestamp `ev_t`."""
    cfg = cfg or load_rois()
    step_2fps = max(1, round(fps / 2.0))
    step_5fps = max(1, round(fps / 5.0))

    # --- Window 1: T-4.0s .. T-1.0s (Macro Setup @ ~2 FPS) ---
    w1_t0, w1_t1 = max(0.0, ev_t - 4.0), max(0.0, ev_t - 1.0)
    allies_samples, enemies_samples, spike_samples = [], [], []
    minimap_best: dict | None = None
    if w1_t1 > w1_t0 + 0.1:
        for _, t, f in iter_frames(path, step=step_2fps, t0=w1_t0, t1=w1_t1):
            a, e, sp = _alive_counts_and_spike(f, cfg)
            allies_samples.append(a)
            enemies_samples.append(e)
            spike_samples.append(sp)
            # Measure minimap isolation closest to T-1.5s..T-1.0s
            mm = analyze_minimap(f, cfg)
            if mm.get("player_found") and (minimap_best is None or t > minimap_best.get("_t", -1)):
                mm["_t"] = round(t, 2)
                minimap_best = mm

    allies_alive = int(round(median(allies_samples))) if allies_samples else None
    enemies_alive = int(round(median(enemies_samples))) if enemies_samples else None
    spike_planted = bool(sum(spike_samples) >= max(1, len(spike_samples) // 3)) if spike_samples else False
    if minimap_best:
        minimap_best.pop("_t", None)

    # --- Window 2: T-1.2s .. T0-0.08s (Micro Execution @ ~5 FPS, clamped strictly pre-death) ---
    w2_t0 = max(0.0, ev_t - 1.2)
    w2_t1 = max(w2_t0 + 0.05, ev_t - 0.08)
    micro: list[FrameTelemetry] = []
    for _, t, f in iter_frames(path, step=step_5fps, t0=w2_t0, t1=w2_t1):
        micro.append(extract_frame_telemetry(f, t, cfg=cfg, include_macro=False))

    # Analyze weapon slot transitions & equip animation timing
    slots = [m.weapon_slot for m in micro]
    weapon_at_t0 = slots[-1] if slots else "gun"
    died_with_non_gun = weapon_at_t0 in ("knife", "util")
    equip_transition_s = None
    # Detect knife|util -> gun switch within the last 0.75s before death
    if micro and weapon_at_t0 == "gun":
        last_non_gun = next((m for m in reversed(micro[:-1]) if m.weapon_slot in ("knife", "util")), None)
        if last_non_gun is not None:
            dt = round(ev_t - last_non_gun.ts, 2)
            if 0.0 <= dt <= 0.85:
                equip_transition_s = dt

    # Shooting error: first-bullet move error vs peak
    peak_move_px = max((m.move_error_px for m in micro), default=0)
    peak_fire_px = max((m.fire_error_px for m in micro), default=0)
    # First shot frame where either blue or orange bar activates
    first_shot_sample = next((m for m in micro if m.move_error_px >= 12 or m.fire_error_px >= 16), None)
    move_error_first_bullet = bool(first_shot_sample is not None and first_shot_sample.move_error_px >= 12)

    # Flash duration before death
    flashed_samples = [m for m in micro if m.is_flashed]
    flash_duration_s = round(len(flashed_samples) * 0.2, 2)  # 5 FPS -> 0.2s per sample
    is_flashed_at_death = bool(micro and micro[-1].is_flashed)

    # Low HP before death (check last 3 pre-death frames)
    low_hp = bool(any(m.low_hp for m in micro[-3:])) if micro else False

    # Reload exposed: ammo drops to <10 while previously holding gun, then returns or stays gone during gun hold
    reload_detected = False
    if len(micro) >= 4:
        ammo_seq = [m.ammo_white_px for m in micro]
        # Pattern: had gun ammo (>=18) -> dipped (<8) -> recovered (>=18) within 1.2s (not a knife switch)
        had_high = False
        dipped = False
        for a in ammo_seq:
            if not had_high and a >= 18:
                had_high = True
            elif had_high and not dipped and a < 8:
                dipped = True
            elif dipped and a >= 18:
                reload_detected = True
                break

    # --- Window 3: T0+0.25s .. T+3.2s (Trade Check @ ~2 FPS, deaths only) ---
    was_traded = None
    trade_delay_s = None
    if kind == "death" and ev_t + 0.35 < dur:
        w3_t0 = ev_t + 0.25
        w3_t1 = min(dur, ev_t + 3.2)
        baseline_ally_kills = None
        for _, t, f in iter_frames(path, step=step_2fps, t0=w3_t0, t1=w3_t1):
            cnt = ally_kill_rows(f)
            if baseline_ally_kills is None:
                baseline_ally_kills = cnt
            elif cnt > baseline_ally_kills:
                was_traded = True
                trade_delay_s = round(t - ev_t, 2)
                break
        if was_traded is None:
            was_traded = False

    man_diff = (allies_alive - enemies_alive) if (allies_alive is not None and enemies_alive is not None) else None

    return {
        "macro_setup": {
            "allies_alive": allies_alive,
            "enemies_alive": enemies_alive,
            "man_advantage": man_diff,
            "spike_planted": spike_planted,
            "minimap": minimap_best or {
                "player_found": False,
                "teammates_detected": 0,
                "nearest_teammate_px": None,
                "nearest_teammate_norm": None,
                "tradeable": None,
            },
        },
        "micro_exec": {
            "weapon_at_t0": weapon_at_t0,
            "died_with_non_gun": died_with_non_gun,
            "equip_transition_s": equip_transition_s,
            "peak_move_error_px": peak_move_px,
            "peak_fire_error_px": peak_fire_px,
            "move_error_first_bullet": move_error_first_bullet,
            "is_flashed_at_death": is_flashed_at_death,
            "flash_duration_s": flash_duration_s,
            "low_hp": low_hp,
            "reload_detected": reload_detected,
        },
        "trade_check": {
            "was_traded": was_traded,
            "trade_delay_s": trade_delay_s,
        },
    }
