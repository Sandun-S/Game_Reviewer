"""Kokoro TTS (OpenAI-compatible, E:\\Github\\TTS -> docker compose --profile gpu up -d)."""
from __future__ import annotations

import re
from pathlib import Path

import requests

KOKORO = "http://localhost:8880/v1/audio/speech"
VOICE = "af_heart"


def md_to_speech(md: str) -> str:
    t = re.sub(r"`([^`]*)`", r"\1", md)
    t = re.sub(r"[*_#>]+", "", t)
    t = t.replace("deg", " degrees").replace("ms", " milliseconds").replace("->", " to ")
    t = re.sub(r"^\s*[-•]\s*", "", t, flags=re.M)
    return re.sub(r"\n{2,}", ".\n", t).strip()


def speak(md: str, out: Path, voice: str = VOICE, speed: float = 1.05, url: str = KOKORO) -> Path:
    r = requests.post(url or KOKORO, json={"model": "kokoro", "input": md_to_speech(md), "voice": voice,
                                           "response_format": "mp3", "speed": float(speed)}, timeout=300)
    r.raise_for_status()
    out.write_bytes(r.content)
    return out
