"""Serialize visualizer data to the `.viz.json` format read by the React side.

Format (version 1):

{
  "format": "podviz",
  "version": 1,
  "duration": 312.48,            # seconds
  "fps": 30,                     # frames per second of level data
  "channels": 9,                 # 1 (level) + bands
  "bands": {"count": 8, "minHz": 80, "maxHz": 8000},
  "range": {"floorDb": -60, "ceilDb": 0},
  "encoding": "u8-base64",       # frame-major bytes: frame0[c0..cN], frame1[...]
  "tracks": [
    {
      "id": "SPEAKER_00",
      "label": "Alice",
      "kind": "voice",           # voice | music | background | other
      "segments": [[1.2, 4.8], ...],  # seconds when the track is active
      "data": "<base64>"
    }
  ]
}

Size: one byte per value. One hour at 30 fps with level only is ~108 KB per
track before base64 (~144 KB after) and compresses well with HTTP gzip/brotli.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from .levels import LevelOptions, TrackLevels

FORMAT_VERSION = 1


def to_dict(tracks: list[TrackLevels], opts: LevelOptions, duration: float) -> dict:
    channels = tracks[0].frames.shape[1] if tracks else 1 + opts.bands
    return {
        "format": "podviz",
        "version": FORMAT_VERSION,
        "duration": round(duration, 3),
        "fps": opts.fps,
        "channels": channels,
        "bands": {"count": opts.bands, "minHz": opts.min_freq, "maxHz": opts.max_freq},
        "range": {"floorDb": opts.floor_db, "ceilDb": opts.ceil_db},
        "encoding": "u8-base64",
        "tracks": [
            {
                "id": t.id,
                "label": t.label,
                "kind": t.kind,
                "segments": [[s.start, s.end] for s in t.segments],
                "data": base64.b64encode(t.frames.tobytes(order="C")).decode("ascii"),
            }
            for t in tracks
        ],
    }


def write(path: str | Path, tracks: list[TrackLevels], opts: LevelOptions, duration: float) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_dict(tracks, opts, duration), separators=(",", ":")))
    return path
