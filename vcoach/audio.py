"""Audio: gunshot/transient onsets from the game audio track."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, find_peaks, sosfilt

from . import ffutil

GAME_TRACK = 0   # Outplayed: tracks 0/1 = game/desktop (near-identical RMS), track 2 = mic (silent in samples)


def load_track(path: str, track: int = GAME_TRACK, sr: int = 16000) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory() as td:
        wav = ffutil.extract_audio(path, track, Path(td) / "a.wav", sr=sr)
        y, sr = sf.read(wav)
    return y.astype(np.float32), sr


def onsets(y: np.ndarray, sr: int, hop: float = 0.005, min_gap: float = 0.06, rel_thresh: float = 0.35) -> list[dict]:
    """High-passed energy flux peaks. Own gunshots are the loudest broadband transients."""
    sos = butter(4, 1500, "highpass", fs=sr, output="sos")
    hp = sosfilt(sos, y)
    n = int(hop * sr)
    frames = len(hp) // n
    env = np.sqrt(np.mean(hp[: frames * n].reshape(frames, n) ** 2, axis=1))
    flux = np.maximum(0, np.diff(env, prepend=env[0]))
    if flux.max() <= 0:
        return []
    peaks, props = find_peaks(flux, height=rel_thresh * np.percentile(flux, 99.5), distance=max(1, int(min_gap / hop)))
    return [{"t": round(float(p * hop), 3), "strength": round(float(h), 5)} for p, h in zip(peaks, props["peak_heights"])]
