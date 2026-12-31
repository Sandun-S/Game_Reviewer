"""ffmpeg/ffprobe helpers. Uses native Windows ffmpeg if on PATH, else falls back to WSL."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

_NATIVE = shutil.which("ffmpeg") is not None


def _wsl_path(p: str | Path) -> str:
    p = str(Path(p).resolve())
    drive, rest = p[0].lower(), p[2:].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def _cmd(tool: str, args: list[str]) -> list[str]:
    if _NATIVE:
        return [tool, *args]
    return ["wsl", "-e", tool, *args]


def _p(path: str | Path) -> str:
    return str(path) if _NATIVE else _wsl_path(path)


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        _cmd("ffprobe", ["-v", "error", "-show_streams", "-show_format", "-of", "json", _p(path)]),
        capture_output=True, check=True,
    ).stdout
    return json.loads(out)


def extract_audio(path: str | Path, track: int, out_wav: str | Path, sr: int = 16000) -> Path:
    """Extract audio stream index `track` (0-based among audio streams) as mono wav."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        _cmd("ffmpeg", ["-y", "-v", "error", "-i", _p(path), "-map", f"0:a:{track}",
                        "-ac", "1", "-ar", str(sr), _p(out_wav)]),
        check=True,
    )
    return out_wav


def mux_h264(video_only: str | Path, src_clip: str | Path, start: float, dur: float, out: str | Path) -> Path:
    """Browser-playable H.264 + original game audio for [start, start+dur] of src_clip."""
    subprocess.run(
        _cmd("ffmpeg", ["-y", "-v", "error", "-i", _p(video_only), "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
                        "-i", _p(src_clip), "-map", "0:v", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
                        "-movflags", "+faststart", _p(out)]),
        check=True,
    )
    return Path(out)


def cut_mini_clip(src_clip: str | Path, start: float, dur: float, out: str | Path, fps: int = 15, width: int = 1280) -> Path:
    """Extract a compact 6s H.264 mini-clip (720p @ 15fps) for Gemini video inspection on high-motion deaths."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = max(0.0, start)
    subprocess.run(
        _cmd("ffmpeg", ["-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", _p(src_clip),
                        "-vf", f"fps={fps},scale='min({width},iw)':-2",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                        "-an", "-movflags", "+faststart", _p(out)]),
        check=True,
    )
    return out
