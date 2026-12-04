"""Synthesize a demo "podcast" with known stems and produce its viz data.

Two synthetic voices (buzzy pitched syllables at different pitches) take
turns, overlap briefly, and sit over a quiet music bed. Because we build the
stems ourselves we can skip the ML separation step and feed them straight to
`podviz levels`, which exercises the exact data path a real episode uses.

    python scripts/make_demo.py web/public/demo
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyzer"))
from podviz.audio import save_wav  # noqa: E402
from podviz.cli import main as podviz  # noqa: E402

SR = 22050
DURATION = 42.0
rng = np.random.default_rng(7)

# (speaker, start, end) in seconds
SCRIPT = [
    ("host", 2.0, 8.5),
    ("guest", 9.0, 15.0),
    ("host", 14.2, 16.0),   # interrupts
    ("guest", 16.3, 22.0),
    ("host", 22.6, 26.0),
    ("guest", 26.4, 27.6),  # quick reply
    ("host", 28.0, 34.5),
    ("guest", 33.8, 39.5),  # overlap again
]
VOICES = {"host": 115.0, "guest": 205.0}


def voice(f0: float, length: int) -> np.ndarray:
    """Buzzy harmonic source with a wandering pitch and syllable envelope."""
    t = np.arange(length) / SR
    contour = f0 * (1 + 0.08 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6)) + 0.03 * rng.standard_normal() )
    phase = 2 * np.pi * np.cumsum(contour) / SR
    src = sum((0.9 ** k) * np.sin(k * phase) for k in range(1, 18))

    env = np.zeros(length)
    pos = 0
    while pos < length:
        syl = int(SR * rng.uniform(0.09, 0.22))
        gap = int(SR * (rng.uniform(0.25, 0.5) if rng.random() < 0.15 else rng.uniform(0.02, 0.07)))
        end = min(length, pos + syl)
        env[pos:end] = np.hanning(syl)[: end - pos] * rng.uniform(0.5, 1.0)
        pos = end + gap
    env = np.convolve(env, np.ones(200) / 200, mode="same")
    return (src * env / 8).astype(np.float32)


def music(length: int) -> np.ndarray:
    t = np.arange(length) / SR
    chords = [(220.0, 277.2, 329.6), (196.0, 246.9, 293.7), (174.6, 220.0, 261.6), (196.0, 246.9, 329.6)]
    out = np.zeros(length)
    bar = 2.0
    for i, chord in enumerate(chords * int(np.ceil(DURATION / (bar * len(chords))))):
        a, b = int(i * bar * SR), min(length, int((i + 1) * bar * SR))
        if a >= length:
            break
        seg_t = t[a:b] - t[a]
        pluck = np.exp(-seg_t * 1.5)
        out[a:b] = sum(np.sin(2 * np.pi * f * seg_t) for f in chord) * pluck
    # Louder intro and outro, ducked under speech.
    swell = np.interp(t, [0, 2, 3, DURATION - 3, DURATION - 1.5, DURATION], [1, 1, 0.12, 0.12, 1, 0.6])
    return (out * swell * 0.12).astype(np.float32)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    n = int(DURATION * SR)
    stems = {name: np.zeros(n, dtype=np.float32) for name in VOICES}
    for name, a, b in SCRIPT:
        i, j = int(a * SR), int(b * SR)
        stems[name][i:j] += voice(VOICES[name], j - i)
    stems["music"] = music(n)

    stem_dir = out / "stems"
    for name, s in stems.items():
        save_wav(stem_dir / f"{name}.wav", s, SR)

    mix = sum(stems.values())
    mix = mix / max(1e-6, np.max(np.abs(mix))) * 0.9
    save_wav(stem_dir / "mix.wav", mix, SR)

    import subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(stem_dir / "mix.wav"),
                    "-b:a", "96k", str(out / "demo.mp3")], check=True)

    podviz([
        "levels",
        "-t", f"host={stem_dir / 'host.wav'}",
        "-t", f"guest={stem_dir / 'guest.wav'}",
        "-t", f"music={stem_dir / 'music.wav'}",
        "-k", "music=music",
        "--label", "host=Sam (host)", "--label", "guest=Riley (guest)", "--label", "music=Music",
        "--bands", "8",
        "-o", str(out / "demo.viz.json"),
    ])
    for f in stem_dir.glob("*.wav"):
        f.unlink()
    stem_dir.rmdir()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "web/public/demo")
