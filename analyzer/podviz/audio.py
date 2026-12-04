"""Audio I/O via ffmpeg, so the core pipeline needs only numpy."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is required but was not found on PATH")
    return exe


def load_mono(path: str | Path, sample_rate: int) -> np.ndarray:
    """Decode any ffmpeg-readable file to mono float32 in [-1, 1]."""
    cmd = [
        _ffmpeg(), "-v", "error", "-nostdin", "-i", str(path),
        "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").copy()


def save_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write mono float32 samples to a 16-bit PCM wav."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(samples, dtype="<f4").tobytes()
    cmd = [
        _ffmpeg(), "-v", "error", "-nostdin", "-y",
        "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "-",
        "-c:a", "pcm_s16le", str(path),
    ]
    subprocess.run(cmd, check=True, input=data, capture_output=True)


def duration_seconds(path: str | Path) -> float:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe is required but was not found on PATH")
    out = subprocess.run(
        [exe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return float(out.strip())
