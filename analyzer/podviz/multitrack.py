"""Track files from a multitrack recording: one audio file per mic.

No ML: each speaker already has their own track, so this only measures
levels. Mic bleed (each mic hearing the others more quietly) is removed by
comparing the tracks frame by frame (see LevelOptions.bleed_db).

    podviz multitrack alice.wav bob.wav music.wav --mix episode.mp3 \\
        -o library/episodes/ep1 --title "Episode 1"

Tracks are named after their files. Names containing "music", "bed",
"background", "ambience" and the like are guessed as background; everything
else is a speaker. Fix the guesses, rename and merge in the studio.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

#: Filename words that suggest a non-speech track, checked in order.
KIND_HINTS: list[tuple[str, str]] = [
    (r"music|song|theme|jingle|intro|outro|bed", "music"),
    (r"background|backing|ambien[ct]e?|room|sfx|fx|effects?|bg", "background"),
]


def track_ids(paths: list[Path]) -> dict[str, Path]:
    """Stable, unique ids from file names: "Alice Mic.wav" -> "alice-mic"."""
    out: dict[str, Path] = {}
    for p in paths:
        base = re.sub(r"[^a-z0-9]+", "-", p.stem.lower()).strip("-") or "track"
        tid, n = base, 2
        while tid in out:
            tid, n = f"{base}-{n}", n + 1
        out[tid] = p
    return out


def guess_kind(name: str) -> str:
    words = re.sub(r"[^a-z0-9]+", " ", name.lower())
    for pattern, kind in KIND_HINTS:
        if re.search(rf"\b(?:{pattern})\b", words):
            return kind
    return "voice"


def mixdown(paths: list[Path], out: Path) -> Path:
    """Sum the tracks into one file the studio can play, when there's no published mix."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is required but was not found on PATH")
    inputs = [arg for p in paths for arg in ("-i", str(p))]
    mix = f"amix=inputs={len(paths)}:duration=longest:normalize=0,alimiter=limit=0.95"
    cmd = [exe, "-v", "error", "-nostdin", "-y", *inputs, "-filter_complex", mix]
    try:
        subprocess.run([*cmd, "-c:a", "libmp3lame", "-q:a", "3", str(out)], check=True, capture_output=True)
        return out
    except subprocess.CalledProcessError:
        # ffmpeg built without an MP3 encoder: fall back to WAV.
        wav = out.with_suffix(".wav")
        subprocess.run([*cmd, "-c:a", "pcm_s16le", str(wav)], check=True, capture_output=True)
        return wav
