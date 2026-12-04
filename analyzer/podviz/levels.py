"""Turn per-source audio stems into compact, timecoded visualizer frames.

Each track becomes a matrix of uint8 values, shape (frames, channels):
  channel 0          overall loudness (RMS)
  channels 1..bands  log-spaced frequency band energies (optional)

Values are dB mapped linearly from [floor_db, ceil_db] onto [0, 255], which
keeps quiet speech visible while still fitting in one byte per value.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Union

import numpy as np


@dataclass
class LevelOptions:
    fps: float = 30.0
    bands: int = 0
    floor_db: float = -60.0
    ceil_db: float = 0.0
    # Values below the gate are zeroed: suppresses separation bleed so a
    # silent speaker's visualizer actually sits still.
    gate_db: float = -45.0
    min_freq: float = 80.0
    max_freq: float = 8000.0
    # Normalize all tracks by a shared gain so the loudest frame across the
    # whole mix reaches ceil_db. Shared (not per-track) preserves the relative
    # loudness between speakers and background music.
    normalize: bool = True
    # Multitrack recordings: each mic also picks up the other speakers, a
    # little quieter. When set, a voice track's frame is silenced if it is more
    # than this many dB below the loudest voice track at that moment. Real
    # crosstalk (two people talking at once) is usually within a few dB, so it
    # survives. None = off (separated stems don't need it).
    bleed_db: float | None = None


@dataclass
class Segment:
    start: float
    end: float


@dataclass
class TrackLevels:
    id: str
    frames: np.ndarray  # uint8, (n_frames, channels)
    label: str = ""
    kind: str = "voice"
    segments: list[Segment] = field(default_factory=list)


def _frame_windows(samples: np.ndarray, sample_rate: int, fps: float, f0: int, f1: int) -> tuple[np.ndarray, int]:
    """Windows for frames [f0, f1), each centred on its frame's timestamp."""
    hop = sample_rate / fps
    win = int(round(hop * 2))
    win += win % 2
    pad = win // 2
    starts = np.round(np.arange(f0, f1) * hop).astype(np.int64) - pad
    lo = max(0, int(starts[0])) if len(starts) else 0
    hi = min(len(samples), int(starts[-1]) + win) if len(starts) else 0
    # Pad only the slice we need, so memory scales with the block, not the file.
    seg = samples[lo:hi]
    left = lo - int(starts[0]) if len(starts) else 0
    seg = np.pad(seg, (left, max(0, (int(starts[-1]) + win) - hi) if len(starts) else 0))
    idx = (starts - starts[0])[:, None] + np.arange(win)[None, :]
    return seg[idx], win


def _band_edges(n_bands: int, n_fft_bins: int, sample_rate: int, lo: float, hi: float) -> np.ndarray:
    hi = min(hi, sample_rate / 2)
    edges_hz = np.geomspace(lo, hi, n_bands + 1)
    bin_hz = (sample_rate / 2) / (n_fft_bins - 1)
    edges = np.clip(np.round(edges_hz / bin_hz).astype(int), 0, n_fft_bins - 1)
    # Guarantee each band covers at least one bin.
    for i in range(1, len(edges)):
        edges[i] = max(edges[i], edges[i - 1] + 1)
    return np.minimum(edges, n_fft_bins)


# Frames per block in compute_db: bounds memory to ~block * window * 8 bytes
# (~25 MB at 16 kHz / 30 fps) regardless of file length.
BLOCK_FRAMES = 4096


def compute_db(samples: np.ndarray, sample_rate: int, opts: LevelOptions) -> np.ndarray:
    """Return float dB matrix (frames, 1 + bands), unnormalized."""
    samples = np.asarray(samples, dtype=np.float32)
    hop = sample_rate / opts.fps
    n_frames = int(np.ceil(len(samples) / hop))
    out = np.empty((n_frames, 1 + max(0, opts.bands)), dtype=np.float64)
    hann = None
    edges = None
    for f0 in range(0, n_frames, BLOCK_FRAMES):
        f1 = min(n_frames, f0 + BLOCK_FRAMES)
        windows, win = _frame_windows(samples, sample_rate, opts.fps, f0, f1)
        if hann is None:
            hann = np.hanning(win).astype(np.float32)
        # RMS on the windowed signal, compensated for the window's energy loss.
        w = windows * hann
        rms = np.sqrt(np.mean(w * w, axis=1) / np.mean(hann * hann))
        out[f0:f1, 0] = 20 * np.log10(np.maximum(rms, 1e-10))
        if opts.bands > 0:
            spec = np.abs(np.fft.rfft(w, axis=1))
            power = (spec * spec) / (np.sum(hann) ** 2 / 4)
            if edges is None:
                edges = _band_edges(opts.bands, spec.shape[1], sample_rate, opts.min_freq, opts.max_freq)
            for b in range(opts.bands):
                band_power = np.sum(power[:, edges[b]:edges[b + 1]], axis=1)
                out[f0:f1, 1 + b] = 10 * np.log10(np.maximum(band_power, 1e-20))
    return out


def quantize(db: np.ndarray, opts: LevelOptions, gain_db: float = 0.0) -> np.ndarray:
    db = db + gain_db
    gated = db < opts.gate_db
    scaled = (db - opts.floor_db) / (opts.ceil_db - opts.floor_db)
    out = np.clip(np.round(scaled * 255), 0, 255).astype(np.uint8)
    # Gate is decided on overall loudness, then applied to the whole frame.
    out[gated[:, 0]] = 0
    return out


def activity_segments(
    frames: np.ndarray,
    fps: float,
    on_threshold: int = 90,
    off_threshold: int = 60,
    min_gap: float = 0.5,
    min_length: float = 0.15,
) -> list[Segment]:
    """Hysteresis over channel 0 -> "is this track making sound" spans.

    Gaps shorter than min_gap are bridged (pauses between words), and
    blips shorter than min_length are dropped.
    """
    level = frames[:, 0].astype(int)
    spans: list[list[float]] = []
    active = False
    start = 0
    for i, v in enumerate(level):
        if not active and v >= on_threshold:
            active, start = True, i
        elif active and v < off_threshold:
            active = False
            spans.append([start / fps, i / fps])
    if active:
        spans.append([start / fps, len(level) / fps])

    merged: list[list[float]] = []
    for s in spans:
        if merged and s[0] - merged[-1][1] < min_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [Segment(round(a, 3), round(b, 3)) for a, b in merged if b - a >= min_length]


Stem = Union[np.ndarray, Callable[[], np.ndarray]]


def suppress_bleed(dbs: dict[str, np.ndarray], voice_ids: list[str], bleed_db: float) -> None:
    """Silence frames of each voice track that sit far below the loudest voice (in place)."""
    if len(voice_ids) < 2:
        return
    loudest = np.max(np.stack([dbs[t][:, 0] for t in voice_ids]), axis=0)
    for t in voice_ids:
        d = dbs[t]
        d[d[:, 0] < loudest - bleed_db] = -200.0


def compute_tracks(
    stems: Mapping[str, Stem],
    sample_rate: int,
    opts: LevelOptions,
    labels: dict[str, str] | None = None,
    kinds: dict[str, str] | None = None,
    on_stem: Callable[[str, np.ndarray], None] | None = None,
) -> list[TrackLevels]:
    """Stems may be arrays or zero-arg callables that build them on demand.

    Callables are invoked one at a time and released after their levels are
    computed, so peak memory is one stem rather than all of them.
    """
    labels = labels or {}
    kinds = kinds or {}
    dbs = {}
    for tid, stem in stems.items():
        samples = stem() if callable(stem) else stem
        dbs[tid] = compute_db(samples, sample_rate, opts)
        if on_stem:
            on_stem(tid, samples)
        del samples

    # Align frame counts (stems may differ by a few samples).
    n = max(d.shape[0] for d in dbs.values())
    for tid, d in dbs.items():
        if d.shape[0] < n:
            pad = np.full((n - d.shape[0], d.shape[1]), -200.0)
            dbs[tid] = np.vstack([d, pad])

    if opts.bleed_db is not None:
        suppress_bleed(dbs, [t for t in dbs if kinds.get(t, "voice") == "voice"], opts.bleed_db)

    gain = 0.0
    if opts.normalize:
        peak = max(float(np.max(d[:, 0])) for d in dbs.values())
        if peak > -120:
            gain = opts.ceil_db - peak

    tracks = []
    for tid, d in dbs.items():
        q = quantize(d, opts, gain)
        tracks.append(TrackLevels(
            id=tid,
            frames=q,
            label=labels.get(tid, tid),
            kind=kinds.get(tid, "voice"),
            segments=activity_segments(q, opts.fps),
        ))
    return tracks
