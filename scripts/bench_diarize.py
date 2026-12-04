"""Benchmark pyannote diarization settings on an excerpt.

Times each pipeline stage and scores every variant against the default
settings (segmentation_step=0.1) with DER, so speedups can be weighed
against accuracy loss.

    python scripts/bench_diarize.py episode.mp3 --start 1800 --duration 240
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyzer"))
from podviz.audio import load_mono  # noqa: E402

SR = 16000


class StageTimer:
    """pyannote hook: records wall time spent in each named step."""

    def __init__(self):
        self.stages: dict[str, float] = {}
        self._cur: str | None = None
        self._t = time.perf_counter()

    def __call__(self, step_name, step_artifact, file=None, total=None, completed=None):
        now = time.perf_counter()
        if self._cur is not None:
            self.stages[self._cur] = self.stages.get(self._cur, 0.0) + now - self._t
        self._cur, self._t = step_name, now

    def finish(self):
        self("_end", None)
        self.stages.pop("_end", None)


def excerpt(path: str, start: float, duration: float) -> np.ndarray:
    import subprocess
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", str(start), "-t", str(duration), "-i", path,
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, dtype="<f4").copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--start", type=float, default=1800)
    ap.add_argument("--duration", type=float, default=240)
    ap.add_argument("--steps", default="0.1,0.25,0.5", help="segmentation_step values; first is the reference")
    ap.add_argument("--threads", default="", help="also try these torch thread counts on the fastest step, e.g. 4")
    ap.add_argument("--out", default=None, help="write results JSON here")
    a = ap.parse_args()

    import torch
    from pyannote.audio import Pipeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    x = excerpt(a.audio, a.start, a.duration)
    audio = {"waveform": torch.from_numpy(x[None, :]), "sample_rate": SR}
    print(f"excerpt {a.start:.0f}s +{len(x) / SR:.0f}s, torch threads {torch.get_num_threads()}", flush=True)

    steps = [float(s) for s in a.steps.split(",")]
    runs = [(s, torch.get_num_threads()) for s in steps]
    runs += [(max(steps), int(t)) for t in a.threads.split(",") if t]

    reference = None
    results = []
    for step, threads in runs:
        torch.set_num_threads(threads)
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
        pipe.segmentation_step = step
        pipe._segmentation.step = step * pipe._segmentation.duration
        timer = StageTimer()
        t0 = time.perf_counter()
        out = pipe(audio, hook=timer)
        wall = time.perf_counter() - t0
        timer.finish()
        ann = getattr(out, "speaker_diarization", out)
        if reference is None:
            reference = ann
        der = DiarizationErrorRate()(reference, ann)
        r = {
            "step": step, "threads": threads, "wall_s": round(wall, 1),
            "rtf": round(wall / (len(x) / SR), 3),
            "speakers": len(ann.labels()), "der_vs_ref": round(float(der), 4),
            "stages": {k: round(v, 1) for k, v in timer.stages.items()},
        }
        results.append(r)
        print(json.dumps(r), flush=True)

    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
