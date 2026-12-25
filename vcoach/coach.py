"""Coaching backends.

- "gemini": shells out to the Antigravity CLI (`agy -p`) - uses your AGY plan quota, no API key.
            Keyframes are passed as file paths the agent can read (it has image reading).
- "ollama": local model via http://localhost:11434 (text: qwen3:4b; vision: qwen2.5vl:3b once pulled).
- "both":   local VLM describes scenes cheaply, Gemini writes the final coaching.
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
LOCAL_VISION = "qwen3-vl:4b"       # local scene describer (used by backend "both"/"local")
AGY_MODEL = "gemini-4-hydrogen-medium"   # cheap+fast; use gemini-4-neon-medium for deeper reviews

RUBRIC = """You are a friendly Valorant coach for a Gold 2 player (in-game name: Syntax; plays Breach, Clove).
Write short, natural, spoken-friendly coaching based on the CV timeline and scene notes.
Do NOT dump raw numbers, degree decimals, or threshold formulas — only mention a number if it really helps (at most 1-2).
Focus on what actually happened and 2-3 simple habits to improve (crosshair height, pre-aim, clearing, reload timing, cover, positioning).
Reply in short markdown (aim for under 110 words total):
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
    out = subprocess.run([exe, "-p", prompt, "--model", model, "--mode", "plan", "--print-timeout", f"{timeout}s"],
                         capture_output=True, text=True, encoding="utf-8", timeout=timeout + 30)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-2000:])
    return out.stdout.strip()


def describe_scene_local(frames: list[Path]) -> str:
    q = ("Valorant first-person frames in time order. Answer JSON only: "
         '{"area":"map area guess","angle":"tight|wide|open","cover_near":true,"enemies_visible":0,'
         '"utility_seen":["smoke","flash",...],"action":"brief 1-sentence summary"}')
    # Unload VLM right after so qwen3:4b gets full 6 GB VRAM.
    return _ollama(LOCAL_VISION, q, frames[:3], fmt="json", num_ctx=2048, keep_alive=0)


def coach(timeline: dict, frames: list[Path], backend: str = "ollama") -> str:
    tl = json.dumps(timeline, indent=1)
    if backend == "local":   # fully offline: local VLM scene notes + local text coach
        try:
            scene = describe_scene_local(frames)
        except Exception as e:
            scene = f"(local VLM unavailable: {e})"
        return _ollama(LOCAL_TEXT, f"{RUBRIC}\n\nScene notes: {scene}\n\nTIMELINE:\n{tl}\n/no_think")
    if backend == "ollama":
        return _ollama(LOCAL_TEXT, f"{RUBRIC}\n\nTIMELINE:\n{tl}\n/no_think")
    if backend == "gemini":
        files = "\n".join(str(Path(f).resolve()) for f in frames)
        return _agy(f"{RUBRIC}\n\nRead these keyframe images (time order) for scene context:\n{files}\n\nTIMELINE:\n{tl}")
    if backend == "both":
        try:
            scene = describe_scene_local(frames)
        except Exception as e:  # VLM not pulled yet
            scene = f"(local VLM unavailable: {e})"
        return _agy(f"{RUBRIC}\n\nLocal VLM scene notes: {scene}\n\nTIMELINE:\n{tl}")
    raise ValueError(backend)
