"""Coaching backends.

- "gemini": shells out to the Antigravity CLI (`agy -p`) - uses your AGY plan quota, no API key.
            Keyframes are passed as file paths the agent can read (it has image reading).
- "ollama": local text model via http://localhost:11434 (qwen3:4b).
- "local":  fully offline (qwen3-vl:4b scene notes + qwen3:4b coach).
- "both":   local VLM describes scenes, Gemini writes the final coaching.
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import requests

from . import memory_db
from .config import OUT_DIR
from .taxonomy import TAXONOMY_V2

OLLAMA = "http://localhost:11434/api/generate"
LOCAL_TEXT = "qwen3:4b"
LOCAL_VISION = "qwen3-vl:4b"
AGY_MODEL = "gemini-helium-low"

AVAILABLE_AGY_MODELS = [
    ("gemini-helium-low", "Gemini Helium (Low — fast, recommended)"),
    ("gemini-helium-medium", "Gemini Helium (Medium)"),
    ("gemini-4-hydrogen-low", "Gemini Hydrogen (Low — lightest)"),
    ("gemini-4-hydrogen-medium", "Gemini Hydrogen (Medium)"),
    ("gemini-4-neon-low", "Gemini Neon (Low — deep)"),
    ("gemini-4-neon-medium", "Gemini Neon (Medium — deepest)"),
]


TAXONOMY = list(TAXONOMY_V2)


def _rubric(ign: str = "Syntax", rank: str = "Gold 2") -> str:
    tags = ", ".join(TAXONOMY)
    return f"""You are a Radiant-grade Valorant coach reviewing a {rank} player (IGN: {ign}).
The first image is a 2x2 pre-fight strip (t-4s, t-2s, t-1s, and a 2x upscaled MINIMAP). The remaining images show pre-death/first-contact and the event/combat report.
You are ALSO given deterministic 3-window OpenCV `telemetry` (`macro_setup`: alive count, spike_planted, minimap nearest_teammate_norm/tradeable; `micro_exec`: weapon_at_t0, equip_transition_s, move_error_first_bullet, is_flashed_at_death, low_hp, reload_detected; `trade_check`: was_traded within 3s) and `taxonomy` (`primary_tag`, `all_tags`, `coaching_hint`).

Valorant fundamentals you MUST respect:
- TRUST the deterministic `telemetry` & `taxonomy` over guessing from blurry pixels.
- If `primary_tag == "GOOD_TRADED_ENTRY"` (death was immediately traded within 3s on entry): DO NOT criticize — praise the space creation and trade spacing.
- Crosshair placement should ALWAYS be at HEAD LEVEL (never tell the player to aim low). `vert_head_drift_deg < -1.5` means crosshair dropped to chest/stomach height.
- If `spectator_clip` is true, briefly note this is a dead-spectator/assist clip and do not critique the teammate's aim.
- Frame deaths by man-advantage (`4v2` aggressive death = huge throw; `2v4` = acceptable calculated risk to find a pick).
- Do NOT dump raw numbers, degree decimals, or JSON field names. Speak like a real Radiant coach.

Reply in TWO parts:
1. Short spoken-friendly markdown (under 115 words):
**What happened** (1-2 sentences, include alive count / minimap tradeability / weapon state if relevant)
**Good** (1-2 short bullets)
**Fix** (max 3 short, concrete bullets — or "Keep doing this" if GOOD_TRADED_ENTRY / GOOD_PLAY)
**Drill** (1 quick sentence)

2. At the very end, append a compact ```json``` block for session tracking using ONLY tags from [{tags}]:
```json
{{"map":"...","agent":"...","round_context":"e.g. 4v2 post-plant","outcome":"kill|traded|untraded_death|assist","game_sense_tags":["..."],"one_line_lesson":"..."}}
```"""


def split_coach_and_tags(raw: str) -> tuple[str, dict | None]:
    """Strip trailing ```json ... ``` telemetry block from coaching markdown so UI & Kokoro TTS stay clean."""
    m = re.search(r"```json\s*(\{[\s\S]*?\})\s*```\s*$", raw.strip())
    if not m:
        return raw.strip(), None
    clean = raw[: m.start()].strip()
    try:
        tags = json.loads(m.group(1))
        if isinstance(tags.get("game_sense_tags"), list):
            tags["game_sense_tags"] = [t for t in tags["game_sense_tags"] if t in TAXONOMY]
    except Exception:
        tags = None
    return clean, tags


def _shrink_image(p: Path, max_w: int = 896) -> str:
    """Resize keyframe to keep qwen3-vl:4b fast & inside 6 GB VRAM."""
    import cv2
    img = cv2.imread(str(p))
    if img is None:
        return base64.b64encode(Path(p).read_bytes()).decode()
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode() if ok else base64.b64encode(Path(p).read_bytes()).decode()


def _ollama(
    model: str,
    prompt: str,
    images: list[Path] | None = None,
    fmt: str | None = None,
    num_ctx: int = 4096,
    keep_alive: str | int = "5m",
) -> tuple[str, dict]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"num_ctx": num_ctx},
    }
    if images:
        payload["images"] = [_shrink_image(Path(p)) for p in images]
    if fmt:
        payload["format"] = fmt
    r = requests.post(OLLAMA, json=payload, timeout=600)
    r.raise_for_status()
    d = r.json()
    inp = int(d.get("prompt_eval_count") or 0)
    outp = int(d.get("eval_count") or 0)
    meta = {
        "model": model,
        "input_tokens": inp,
        "output_tokens": outp,
        "total_tokens": inp + outp,
        "duration_s": round((d.get("total_duration") or 0) / 1e9, 1),
    }
    return d["response"], meta


def _agy(prompt: str, model: str = AGY_MODEL, timeout: int = 300, on_event=None) -> tuple[str, dict]:
    exe = shutil.which("agy")
    if not exe:
        raise RuntimeError("agy CLI not on PATH")

    # Windows CreateProcess has a 32,767-char command-line limit (WinError 206).
    # If the prompt is large, spill it to a temp file and let agy read it.
    tmp_prompt_file: Path | None = None
    cli_prompt = prompt
    if len(prompt) > 12000:
        tmp_dir = OUT_DIR / "_tmp_prompts"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, pstr = tempfile.mkstemp(prefix="prompt_", suffix=".md", dir=str(tmp_dir))
        tmp_prompt_file = Path(pstr)
        with open(fd, "w", encoding="utf-8") as fh:
            fh.write(prompt)
        cli_prompt = (
            f"Read and follow every instruction in this prompt file exactly (do not skip any step or output format): "
            f"{tmp_prompt_file.resolve()}"
        )

    try:
        if on_event is None:
            out = subprocess.run(
                [exe, "-p", cli_prompt, "--model", model, "--mode", "plan", "--output-format", "json", "--print-timeout", f"{timeout}s"],
                capture_output=True, text=True, encoding="utf-8", timeout=timeout + 30,
            )
            if out.returncode != 0:
                raise RuntimeError(out.stderr[-2000:] or out.stdout[-2000:])
            raw = out.stdout.strip()
            try:
                jstart = raw.rfind("{")
                d = json.loads(raw[jstart:] if jstart != -1 and not raw.startswith("{") else raw)
                u = d.get("usage") or {}
                meta = {
                    "model": model,
                    "input_tokens": int(u.get("input_tokens") or 0),
                    "output_tokens": int(u.get("output_tokens") or 0),
                    "thinking_tokens": int(u.get("thinking_tokens") or 0),
                    "cache_read_tokens": int(u.get("cache_read_tokens") or 0),
                    "total_tokens": int(u.get("total_tokens") or 0),
                    "duration_s": round(float(d.get("duration_seconds") or 0), 1),
                }
                return (d.get("response") or "").strip(), meta
            except Exception:
                return raw, {"model": model}

        # Streaming mode: emit live tool-use events (e.g., which keyframe Gemini is zooming into!)
        proc = subprocess.Popen(
            [exe, "-p", cli_prompt, "--model", model, "--mode", "plan", "--output-format", "stream-json", "--print-timeout", f"{timeout}s"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        final_res = None
        wrote_notice = False
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            et = ev.get("event")
            if et == "step_update":
                su = ev.get("step_update") or {}
                if su.get("step_type") == "tool" and su.get("state") == "ACTIVE":
                    tname = su.get("tool_name") or ""
                    params = (su.get("tool_info") or {}).get("parameters") or {}
                    fpath = params.get("Path") or params.get("AbsolutePath") or ""
                    if fpath and tname in ("read_file", "view_file"):
                        p = Path(fpath)
                        if tmp_prompt_file and p.name == tmp_prompt_file.name:
                            continue
                        # Show concise clip/frame label (e.g. "half1_sheet.jpg" or "13-19-24-762_0 / e0_prefight_strip.jpg")
                        label = p.name
                        if p.parent.name == "keyframes" and p.parent.parent.name:
                            clip_short = p.parent.parent.name.replace("VALORANT_", "")[-18:]
                            label = f"{clip_short} → {p.name}"
                        on_event(f"🔍 Gemini zooming into {label}")
                elif su.get("step_type") == "agent_response" and su.get("state") == "ACTIVE" and su.get("text_delta") and not wrote_notice:
                    wrote_notice = True
                    on_event("✍️ Gemini writing synced chapter script…")
            elif et == "result":
                final_res = ev.get("result") or {}
        stderr_txt = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait(timeout=timeout + 30)
        if rc != 0:
            raise RuntimeError((stderr_txt or "")[-2000:] or f"agy exited with code {rc}")
        if not final_res:
            raise RuntimeError("agy stream ended without a result event")
        u = final_res.get("usage") or {}
        meta = {
            "model": model,
            "input_tokens": int(u.get("input_tokens") or 0),
            "output_tokens": int(u.get("output_tokens") or 0),
            "thinking_tokens": int(u.get("thinking_tokens") or 0),
            "cache_read_tokens": int(u.get("cache_read_tokens") or 0),
            "total_tokens": int(u.get("total_tokens") or 0),
            "duration_s": round(float(final_res.get("duration_seconds") or 0), 1),
        }
        return (final_res.get("response") or "").strip(), meta
    finally:
        if tmp_prompt_file is not None:
            tmp_prompt_file.unlink(missing_ok=True)


def describe_scene_local(frames: list[Path]) -> tuple[str, dict]:
    q = ("Valorant first-person frames in time order. Answer JSON only: "
         '{"area":"map area guess","angle":"tight|wide|open","cover_near":true,"enemies_visible":0,'
         '"utility_seen":["smoke","flash",...],"action":"brief 1-sentence summary"}')
    return _ollama(LOCAL_VISION, q, frames[:3], fmt="json", num_ctx=2048, keep_alive=0)


def coach_with_meta(
    timeline: dict,
    frames: list[Path],
    backend: str = "gemini",
    agy_model: str = AGY_MODEL,
    ign: str = "Syntax",
    rank: str = "Gold 2",
) -> tuple[str, dict]:
    tl = json.dumps(timeline, indent=1)
    rub = _rubric(ign=ign, rank=rank)
    if backend == "local":
        try:
            scene, m1 = describe_scene_local(frames)
        except Exception as e:
            scene, m1 = f"(local VLM unavailable: {e})", {}
        txt, m2 = _ollama(LOCAL_TEXT, f"{rub}\n\nScene notes: {scene}\n\nTIMELINE:\n{tl}\n/no_think")
        m2["total_tokens"] = m2.get("total_tokens", 0) + m1.get("total_tokens", 0)
        m2["duration_s"] = round(m2.get("duration_s", 0) + m1.get("duration_s", 0), 1)
        return txt, m2
    if backend == "ollama":
        return _ollama(LOCAL_TEXT, f"{rub}\n\nTIMELINE:\n{tl}\n/no_think")
    if backend == "gemini":
        files = "\n".join(str(Path(f).resolve()) for f in frames[:3])
        return _agy(f"{rub}\n\nRead these keyframe images (time order) for scene context:\n{files}\n\nTIMELINE:\n{tl}", model=agy_model)
    if backend == "both":
        try:
            scene, _ = describe_scene_local(frames)
        except Exception as e:
            scene = f"(local VLM unavailable: {e})"
        return _agy(f"{rub}\n\nLocal VLM scene notes: {scene}\n\nTIMELINE:\n{tl}", model=agy_model)
    raise ValueError(backend)


def coach(
    timeline: dict,
    frames: list[Path],
    backend: str = "gemini",
    agy_model: str = AGY_MODEL,
    ign: str = "Syntax",
    rank: str = "Gold 2",
) -> str:
    txt, _ = coach_with_meta(timeline, frames, backend=backend, agy_model=agy_model, ign=ign, rank=rank)
    return txt


def coach_big_picture(
    stats: dict,
    clip_notes: list[dict],
    backend: str = "gemini",
    agy_model: str = AGY_MODEL,
    ign: str = "Syntax",
    rank: str = "Gold 2",
) -> tuple[str, dict]:
    history = memory_db.get_player_history(last_n_matches=5)
    prompt = f"""You are a Radiant-level Valorant Head Coach reviewing {stats.get('analyzed_clips', len(clip_notes))} clips (scope: {stats.get('scope', 'all')}) for a {rank} player (IGN: {ign}).
Do NOT summarize individual clips. Analyze the structured telemetry tags, Death Taxonomy v2 counts, cross-match player_history, vertical crosshair drift, and agent/map splits to find RECURRING game-sense leaks.
Keep it punchy and spoken-friendly (under 200 words):
### Big-Picture Pattern ({rank} → Next Rank)
1. **Focus Rule & Habit Check** (if `active_focus_rule` exists in `player_history`, grade progress; otherwise name the #1 leak from `last_5_matches_top_leaks` / `death_tag_counts` with exact counts)
2. **Macro, Trade Spacing & Crosshair Drift** (comment on man-advantage throws, traded death %, and `vertical_crosshair_status` if dropping to chest height)
3. **Trend Check** (briefly note if `trend` shows improvement or regression)
4. **One Mental Rule for the Next 5 Games** (one concrete if/then rule + 1 quick 5-min warm-up drill)

CROSS-MATCH PLAYER HISTORY (SQLite rolling 5 matches):
{json.dumps(history, indent=1)}

AGGREGATED CV STATS, DEATH TAGS, AGENT/MAP SPLITS, TREND & RIOT MACRO PROFILE (if synced):
{json.dumps(stats, indent=1)}

STRUCTURED CLIP LOGS (Pass 1 telemetry):
{json.dumps(clip_notes[:30], indent=1)}"""
    if backend in ("gemini", "both"):
        return _agy(prompt, model=agy_model)
    return _ollama(LOCAL_TEXT, f"{prompt}\n/no_think")
