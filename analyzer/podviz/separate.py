"""Offline source separation: background music + one stem per speaker.

Pipeline
--------
1. Demucs (htdemucs, two-stem mode) splits the mix into `vocals` and
   `background` (music, beds, room tone, sfx).
2. Speakers are pulled out of the vocal stem with one of:

   - "diarize": pyannote speaker diarization finds who speaks when; each
     speaker's stem is the vocal stem multiplied by a smoothed mask of their
     turns. Cheap and robust. During crosstalk both speakers get the full
     vocal signal, so overlap shows as both visualizers active (which is
     what you want for "who is talking").
   - "separate": pyannote's joint diarization + separation model
     (speech-separation-ami-1.0) produces truly separated waveforms per
     speaker, then gates them with the diarization so bleed is silenced.
     Better for heavy crosstalk, slower, 16 kHz output.
   - "none": a single "voices" stem.

All heavy dependencies are imported lazily so the levels stage works
without torch installed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import load_mono


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


def run_demucs(
    input_path: Path,
    sample_rate: int,
    model: str = "htdemucs",
    device: str | None = None,
    cache_dir: Path | None = None,
    chunk_seconds: float = 600.0,
    overlap: float = 0.25,
    cached_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (vocals, background) mono arrays at sample_rate.

    Long inputs are separated in chunks of chunk_seconds: Demucs holds all four
    of its sources for the whole input in memory (~10 GB for two hours), and
    chunking makes the job resumable. Chunks are contiguous; the seams are a
    few milliseconds wide, which doesn't matter for level data.

    With cache_dir, outputs are kept there and reused on later runs.
    """
    from .audio import duration_seconds

    try:
        import demucs  # noqa: F401
    except ImportError as e:
        raise RuntimeError("Background separation needs demucs: pip install 'podviz[ml]'") from e

    def load(out: Path):
        return load_mono(out / "vocals.wav", sample_rate), load_mono(out / "no_vocals.wav", sample_rate)

    def done(out: Path):
        return (out / "vocals.wav").exists() and (out / "no_vocals.wav").exists()

    if cache_dir:
        # Unchunked cache from earlier versions.
        legacy = Path(cache_dir) / model / input_path.stem
        if done(legacy):
            print(f"  reusing cached demucs stems in {legacy}")
            return load(legacy)

    duration = duration_seconds(input_path)
    n_chunks = max(1, int(np.ceil(duration / chunk_seconds)))
    if cached_only and not (cache_dir and all(done(Path(cache_dir) / model / f"chunk_{i:03d}") for i in range(n_chunks))):
        raise FileNotFoundError(f"no complete demucs cache in {cache_dir}")
    vocals, background = [], []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(cache_dir) if cache_dir else Path(tmp)
        for i in range(n_chunks):
            name = f"chunk_{i:03d}"
            out = root / model / name
            if done(out):
                print(f"  chunk {i + 1}/{n_chunks}: cached")
            else:
                print(f"  chunk {i + 1}/{n_chunks}: separating", flush=True)
                wav = Path(tmp) / f"{name}.wav"
                subprocess.run([
                    "ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(input_path),
                    "-ss", str(i * chunk_seconds), "-t", str(chunk_seconds), "-c:a", "pcm_s16le", str(wav),
                ], check=True)
                cmd = [sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", model,
                       "--overlap", str(overlap), "-o", str(root)]
                if device:
                    cmd += ["-d", device]
                subprocess.run(cmd + [str(wav)], check=True)
                wav.unlink()
            v, b = load(out)
            vocals.append(v)
            background.append(b)
    return np.concatenate(vocals), np.concatenate(background)


def _hf_token(token: str | None) -> str | None:
    return token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")


def _load_pipeline(name: str, token: str | None, device: str | None):
    try:
        from pyannote.audio import Pipeline
    except ImportError as e:
        raise RuntimeError("Speaker separation needs pyannote.audio: pip install 'podviz[ml]'") from e
    tok = _hf_token(token)
    try:
        pipe = Pipeline.from_pretrained(name, token=tok)  # pyannote >= 4
    except TypeError:
        pipe = Pipeline.from_pretrained(name, use_auth_token=tok)  # pyannote 3.x
    if pipe is None:
        raise RuntimeError(
            f"Could not load {name}. Accept its terms on huggingface.co and set HF_TOKEN."
        )
    if device:
        import torch
        pipe.to(torch.device(device))
    return pipe


def _waveform_input(samples: np.ndarray, sample_rate: int) -> dict:
    import torch
    return {"waveform": torch.from_numpy(samples[None, :].astype(np.float32)), "sample_rate": sample_rate}


def _annotation(output):
    """pyannote 4 wraps results; 3.x returns the Annotation directly."""
    return getattr(output, "speaker_diarization", output)


def _turns(annotation) -> list[Turn]:
    return [Turn(seg.start, seg.end, str(spk)) for seg, _, spk in annotation.itertracks(yield_label=True)]


def diarize(
    samples: np.ndarray,
    sample_rate: int,
    model: str = "pyannote/speaker-diarization-community-1",
    token: str | None = None,
    device: str | None = None,
    num_speakers: int | None = None,
    step: float | None = None,
) -> list[Turn]:
    """step: sliding-window step as a fraction of pyannote's 10 s window
    (default 0.1 = 1 s). Runtime scales roughly with 1/step."""
    pipe = _load_pipeline(model, token, device)
    if step:
        pipe.segmentation_step = step
        pipe._segmentation.step = step * pipe._segmentation.duration
    kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    audio = _waveform_input(samples, sample_rate)
    try:
        from pyannote.audio.pipelines.utils.hook import ProgressHook
        with ProgressHook() as hook:
            output = pipe(audio, hook=hook, **kwargs)
    except ImportError:
        output = pipe(audio, **kwargs)
    return _turns(_annotation(output))


def speaker_mask(turns: list[Turn], speaker: str, n_samples: int, sample_rate: int, ramp: float = 0.05) -> np.ndarray:
    """One speaker's mask in [0, 1] with short linear fades to avoid clicks."""
    m = np.zeros(n_samples, dtype=np.float32)
    r = max(1, int(ramp * sample_rate))
    fade = np.linspace(0, 1, r, dtype=np.float32)
    for t in turns:
        if t.speaker != speaker:
            continue
        a = max(0, int(t.start * sample_rate) - r)
        b = min(n_samples, int(t.end * sample_rate) + r)
        if b <= a:
            continue
        seg = np.ones(b - a, dtype=np.float32)
        k = min(r, len(seg) // 2)
        if k:
            seg[:k] = fade[:k]
            seg[-k:] = fade[:k][::-1]
        m[a:b] = np.maximum(m[a:b], seg)
    return m


def turn_masks(turns: list[Turn], n_samples: int, sample_rate: int, ramp: float = 0.05) -> dict[str, np.ndarray]:
    speakers = sorted({t.speaker for t in turns})
    return {s: speaker_mask(turns, s, n_samples, sample_rate, ramp) for s in speakers}


def speakers_by_mask(vocals: np.ndarray, sample_rate: int, turns: list[Turn]) -> dict[str, Callable[[], np.ndarray]]:
    """Per-speaker stems, built lazily: each is vocals * mask, made when called."""
    speakers = sorted({t.speaker for t in turns})
    return {s: (lambda s=s: vocals * speaker_mask(turns, s, len(vocals), sample_rate)) for s in speakers}


def speakers_by_separation(
    vocals: np.ndarray,
    sample_rate: int,
    token: str | None = None,
    device: str | None = None,
    model: str = "pyannote/speech-separation-ami-1.0",
) -> dict[str, np.ndarray]:
    """Joint diarization + separation (PixIT). Model runs at 16 kHz."""
    model_sr = 16000
    pipe = _load_pipeline(model, token, device)
    x = _resample(vocals, sample_rate, model_sr)
    diarization, sources = pipe(_waveform_input(x, model_sr))
    annotation = _annotation(diarization)
    labels = annotation.labels()
    data = np.asarray(sources.data)
    masks = turn_masks(_turns(annotation), data.shape[0], model_sr)
    out = {}
    for i, spk in enumerate(labels):
        if i >= data.shape[1]:
            break
        stem = data[:, i] * masks.get(spk, 1.0)
        out[spk] = _resample(stem, model_sr, sample_rate)[: len(vocals)]
    return out


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    t_out = np.arange(n_out) * (sr_in / sr_out)
    return np.interp(t_out, np.arange(len(x)), x).astype(np.float32)
