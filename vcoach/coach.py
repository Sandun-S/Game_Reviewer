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


def _rubric(ign: str = "Syntax", rank: str = "Gold 2") -> str:
    return f"""You are an Immortal/Radiant Valorant coach reviewing a {rank} player (IGN: {ign}).
Write short, natural, spoken-friendly coaching based on the CV timeline and keyframes/scene notes.
Valorant fundamentals you MUST respect:
- Crosshair placement should ALWAYS be at HEAD LEVEL (never tell the player to aim low or keep crosshair low).
- In `crosshair_offset_deg_at_first_seen` [x, y]: y < -1.5 means crosshair was TOO LOW (below head); y > +1.5 means too high; |y| <= 1.5 is good head-level height. |x| <= 3 is tight pre-aim; |x| > 5 means wide flick needed.
- If `spectator_clip` is true, say briefly that this is a dead-spectator/assist clip and do not critique the spectated teammate's aim.
- Only mention movement error if `moved_while_shooting` is true.
- Only mention crossfire if `crossfire_detected` is true AND the keyframes agree.
- Do NOT dump raw numbers, degree decimals, or threshold formulas. Speak like a real coach reviewing a VOD.
Reply in short markdown (under 110 words total):
**What happened** (1-2 sentences)
**Good** (1-2 short bullets)
**Fix** (max 3 short, concrete bullets)
**Drill** (1 quick sentence)"""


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
) -> str:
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
    return r.json()["response"]


def _agy(prompt: str, model: str = AGY_MODEL, timeout: int = 300) -> str:
    exe = shutil.which("agy")
    if not exe:
        raise RuntimeError("agy CLI not on PATH")
    out = subprocess.run(
        [exe, "-p", prompt, "--model", model, "--mode", "plan", "--print-timeout", f"{timeout}s"],
        capture_output=True, text=True, encoding="utf-8", timeout=timeout + 30,
    )
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-2000:])
    return out.stdout.strip()


def describe_scene_local(frames: list[Path]) -> str:
    q = ("Valorant first-person frames in time order. Answer JSON only: "
         '{"area":"map area guess","angle":"tight|wide|open","cover_near":true,"enemies_visible":0,'
         '"utility_seen":["smoke","flash",...],"action":"brief 1-sentence summary"}')
    return _ollama(LOCAL_VISION, q, frames[:3], fmt="json", num_ctx=2048, keep_alive=0)


def coach(
    timeline: dict,
    frames: list[Path],
    backend: str = "gemini",
    agy_model: str = AGY_MODEL,
    ign: str = "Syntax",
    rank: str = "Gold 2",
) -> str:
    tl = json.dumps(timeline, indent=1)
    rub = _rubric(ign=ign, rank=rank)
    if backend == "local":
        try:
            scene = describe_scene_local(frames)
        except Exception as e:
            scene = f"(local VLM unavailable: {e})"
        return _ollama(LOCAL_TEXT, f"{rub}\n\nScene notes: {scene}\n\nTIMELINE:\n{tl}\n/no_think")
    if backend == "ollama":
        return _ollama(LOCAL_TEXT, f"{rub}\n\nTIMELINE:\n{tl}\n/no_think")
    if backend == "gemini":
        files = "\n".join(str(Path(f).resolve()) for f in frames[:5])
        return _agy(f"{rub}\n\nRead these keyframe images (time order) for scene context:\n{files}\n\nTIMELINE:\n{tl}", model=agy_model)
    if backend == "both":
        try:
            scene = describe_scene_local(frames)
        except Exception as e:
            scene = f"(local VLM unavailable: {e})"
        return _agy(f"{rub}\n\nLocal VLM scene notes: {scene}\n\nTIMELINE:\n{tl}", model=agy_model)
    raise ValueError(backend)


def coach_big_picture(
    stats: dict,
    clip_notes: list[dict],
    backend: str = "gemini",
    agy_model: str = AGY_MODEL,
    ign: str = "Syntax",
    rank: str = "Gold 2",
) -> str:
    prompt = f"""You are an Immortal/Radiant Valorant coach reviewing a session/multi-clip report for a {rank} player (IGN: {ign}).
Based on the aggregated stats and recent clip reviews below, write a punchy, spoken-friendly **Big-Picture Pattern** report to help them rank up.
Format in clean markdown (under 180 words):
### Big-Picture Pattern ({rank} → Next Rank)
**Top Repeating Habits** (2-3 crisp bullets referencing real patterns from these clips)
**What's Working** (1-2 bullets)
**Next Session Focus** (1 main habit + 1 quick 5-minute warm-up drill)

AGGREGATED STATS:
{json.dumps(stats, indent=1)}

RECENT CLIPS:
{json.dumps(clip_notes[:25], indent=1)}"""
    if backend in ("gemini", "both"):
        return _agy(prompt, model=agy_model)
    return _ollama(LOCAL_TEXT, f"{prompt}\n/no_think")
