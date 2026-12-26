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
from pathlib import Path

import requests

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


TAXONOMY = [
    "peeking_into_multiple_enemies",
    "dying_with_utility_out",
    "overpeeking_with_man_advantage",
    "untraded_solo_peek",
    "no_info_dry_peek",
    "moving_while_shooting",
    "committed_spray_at_range",
    "bad_crosshair_placement",
    "bad_post_plant_positioning",
    "good_play",
]


def _rubric(ign: str = "Syntax", rank: str = "Gold 2") -> str:
    tags = ", ".join(TAXONOMY)
    return f"""You are an Immortal/Radiant Valorant coach reviewing a {rank} player (IGN: {ign}).
The first image is a 2x2 pre-fight strip (t-4s, t-2s, t-1s, and a 2x upscaled MINIMAP so you can see teammate positions, trade potential, and rotations). The remaining images show first contact and the event/combat report.
Valorant fundamentals you MUST respect:
- Crosshair placement should ALWAYS be at HEAD LEVEL (never tell the player to aim low).
- In `crosshair_offset_deg_at_first_seen` [x, y]: y < -1.5 means crosshair was TOO LOW; y > +1.5 means too high; |y| <= 1.5 is good head-level height. |x| <= 3 is tight pre-aim; |x| > 5 means wide flick needed.
- If `spectator_clip` is true, briefly note this is a dead-spectator/assist clip and do not critique the teammate's aim.
- Only mention movement error if `moved_while_shooting` is true. Only mention crossfire if keyframes agree.
- Do NOT dump raw numbers, degree decimals, or threshold formulas. Speak like a real coach.

Reply in TWO parts:
1. Short spoken-friendly markdown (under 110 words):
**What happened** (1-2 sentences, include minimap/teammate context if relevant)
**Good** (1-2 short bullets)
**Fix** (max 3 short, concrete bullets)
**Drill** (1 quick sentence)

2. At the very end, append a compact ```json``` block for session tracking using ONLY tags from [{tags}]:
```json
{{"map":"...","agent":"...","round_context":"e.g. 2v1 post-plant","outcome":"kill|traded|untraded_death|assist","game_sense_tags":["..."],"one_line_lesson":"..."}}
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
    if on_event is None:
        out = subprocess.run(
            [exe, "-p", prompt, "--model", model, "--mode", "plan", "--output-format", "json", "--print-timeout", f"{timeout}s"],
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
        [exe, "-p", prompt, "--model", model, "--mode", "plan", "--output-format", "stream-json", "--print-timeout", f"{timeout}s"],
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
    prompt = f"""You are a Radiant-level Valorant Head Coach reviewing {stats.get('analyzed_clips', len(clip_notes))} clips (scope: {stats.get('scope', 'all')}) for a {rank} player (IGN: {ign}).
Do NOT summarize individual clips. Analyze the structured telemetry tags, death-cause breakdown, agent/map splits, and recent-vs-older trend below to find RECURRING game-sense leaks.
Keep it punchy and spoken-friendly (under 190 words):
### Big-Picture Pattern ({rank} → Next Rank)
1. **The #1 Habit Costing You Rounds** (focus on `death_tag_counts` and `move_error_pct`, cite exact counts)
2. **Macro & Agent/Map Pattern** (how they play man-advantages, utility timing, trade spacing, or specific agent/map leaks)
3. **Trend Check** (briefly note if `trend` shows improvement or regression)
4. **One Mental Rule for the Next 5 Games** (one concrete if/then rule + 1 quick 5-min warm-up drill)

AGGREGATED CV STATS, DEATH TAGS, AGENT/MAP SPLITS, TREND & RIOT MACRO PROFILE (if synced):
{json.dumps(stats, indent=1)}

STRUCTURED CLIP LOGS (Pass 1 telemetry):
{json.dumps(clip_notes[:30], indent=1)}"""
    if backend in ("gemini", "both"):
        return _agy(prompt, model=agy_model)
    return _ollama(LOCAL_TEXT, f"{prompt}\n/no_think")
