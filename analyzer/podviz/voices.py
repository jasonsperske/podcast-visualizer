"""Voice profiles: speaker embeddings learned from corrected episodes.

A profile is the average speaker embedding of everything a person said in
the parts of episodes where the editor's labels can be trusted. Embeddings
come from the same model pyannote's diarization clusters with, so a new
episode's speakers can be compared against the library directly.

Profiles are rebuilt from scratch by every `podviz tune` run, so they are a
pure function of the edits on disk: renaming or un-enrolling a speaker in the
editor and re-running tune removes their audio from the old profile.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .library import Episode, Span, Track, slug, subtract, intersect, total, union, write_json

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
EMBED_SR = 16000
WINDOW = 4.0           # seconds of speech per embedding
MIN_WINDOW = 1.5       # shorter solo stretches are too unreliable to use
MAX_WINDOWS = 40       # per track per episode; spread evenly over the episode
OUTLIER = 0.35         # windows less similar than this to their own track get flagged
DEFAULT_THRESHOLD = 0.5
MIN_MARGIN = 0.05      # best match must beat the runner-up by this much


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


# ---------------------------------------------------------------- embedding


class Embedder:
    """pyannote's diarization embedding model, with a per-episode cache."""

    def __init__(self, token: str | None = None, device: str | None = None, model: str = DIARIZATION_MODEL):
        from .separate import _load_pipeline

        pipe = _load_pipeline(model, token, device)
        self._fn = pipe._embedding
        self.sr = int(self._fn.sample_rate)
        self.model_id = f"{model}:{pipe.embedding if isinstance(pipe.embedding, str) else 'embedding'}"

    def __call__(self, audio: np.ndarray, spans: list[Span], cache: dict | None = None, batch: int = 16) -> np.ndarray:
        """One embedding per span (rows may be NaN if a span was unusable)."""
        import torch

        out = np.full((len(spans), self._fn.dimension), np.nan, dtype=np.float32)
        todo = []
        for i, (a, b) in enumerate(spans):
            key = f"{a:.3f}-{b:.3f}"
            if cache is not None and key in cache:
                out[i] = cache[key]
            else:
                todo.append((i, key, a, b))
        n = int(WINDOW * self.sr)
        for k in range(0, len(todo), batch):
            chunk = todo[k:k + batch]
            wav = np.zeros((len(chunk), 1, n), dtype=np.float32)
            mask = np.zeros((len(chunk), n), dtype=np.float32)
            for j, (_, _, a, b) in enumerate(chunk):
                x = audio[int(a * self.sr): int(b * self.sr)][:n]
                wav[j, 0, : len(x)] = x
                mask[j, : len(x)] = 1
            with torch.inference_mode():
                emb = np.asarray(self._fn(torch.from_numpy(wav), masks=torch.from_numpy(mask)), dtype=np.float32)
            for j, (i, key, _, _) in enumerate(chunk):
                out[i] = emb[j]
                if cache is not None and np.all(np.isfinite(emb[j])):
                    cache[key] = emb[j]
        return out


def load_cache(ep: Episode, model_id: str) -> dict:
    p = ep.dir / "embeddings.npz"
    if not p.exists():
        return {}
    z = np.load(p, allow_pickle=False)
    if str(z["model"]) != model_id:
        return {}
    return dict(zip(z["keys"].tolist(), z["values"]))


def save_cache(ep: Episode, model_id: str, cache: dict) -> None:
    if not cache:
        return
    keys = list(cache)
    np.savez_compressed(ep.dir / "embeddings.npz", model=np.array(model_id), keys=np.array(keys),
                        values=np.stack([cache[k] for k in keys]))


def episode_audio(ep: Episode, sr: int = EMBED_SR) -> tuple[np.ndarray, str]:
    """The vocal stem diarization ran on (from the Demucs cache), else the mix."""
    from .audio import load_mono
    from .separate import run_demucs

    src = ep.path("source")
    cache = ep.dir / "demucs"
    if src and src.exists() and cache.is_dir():
        chunk = ep.manifest.get("settings", {}).get("demucs_chunk", 600.0)
        try:
            vocals, _ = run_demucs(src, sr, cache_dir=cache, chunk_seconds=chunk, cached_only=True)
            return vocals, "vocals"
        except FileNotFoundError:
            pass
    audio = ep.path("audio") or src
    return load_mono(audio, sr), "mix"


# ---------------------------------------------------------------- windows + centroids


def windows(spans: list[Span], max_windows: int = MAX_WINDOWS) -> list[Span]:
    pieces = []
    for s, e in spans:
        t = s
        while e - t >= MIN_WINDOW:
            pieces.append((round(t, 3), round(min(t + WINDOW, e), 3)))
            t += WINDOW
    if len(pieces) > max_windows:
        idx = np.unique(np.linspace(0, len(pieces) - 1, max_windows).round().astype(int))
        pieces = [pieces[i] for i in idx]
    return pieces


def solo_speech(track: Track, others: list[Track], keep: list[Span] | None) -> list[Span]:
    """Where only this speaker talks (overlap would blend two voices)."""
    spans = subtract(track.segments, union([o.segments for o in others]))
    return intersect(spans, keep) if keep else spans


@dataclass
class TrackVoice:
    """Embedding summary of one track in one episode."""
    track: str
    label: str
    spans: list[Span]
    emb: np.ndarray                     # (n, dim) unit vectors, finite only
    centroid: np.ndarray | None = None
    consistency: float = 0.0
    outliers: list[tuple[Span, float]] = field(default_factory=list)
    halves: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def seconds(self) -> float:
        return total(self.spans)


def summarize(track: Track, spans: list[Span], emb: np.ndarray) -> TrackVoice:
    ok = np.all(np.isfinite(emb), axis=1)
    spans = [s for s, k in zip(spans, ok) if k]
    e = unit(emb[ok])
    tv = TrackVoice(track.id, track.label, spans, e)
    if len(e) == 0:
        return tv
    c = unit(e.mean(0))
    sims = e @ c
    # Leave-one-out similarity, so one window can't vouch for itself.
    if len(e) > 2:
        sims = np.einsum("nd,nd->n", unit(e.sum(0)[None, :] - e), e)
    bad = sims < OUTLIER
    if bad.all():
        bad[:] = False
    keep = e[~bad]
    tv.centroid = unit(keep.mean(0))
    tv.consistency = float(np.mean(keep @ tv.centroid))
    tv.outliers = [(spans[i], float(sims[i])) for i in np.flatnonzero(bad)]
    if len(keep) >= 4:
        h = len(keep) // 2
        tv.halves = (unit(keep[:h].mean(0)), unit(keep[h:].mean(0)))
    return tv


def embed_tracks(tracks: list[Track], audio: np.ndarray, embedder: Embedder, cache: dict,
                 keep: list[Span] | None = None) -> dict[str, TrackVoice]:
    voices = [t for t in tracks if t.kind == "voice"]
    out = {}
    for t in voices:
        spans = windows(solo_speech(t, [o for o in voices if o is not t], keep))
        emb = embedder(audio, spans, cache) if spans else np.zeros((0, 1), dtype=np.float32)
        out[t.id] = summarize(t, spans, emb) if spans else TrackVoice(t.id, t.label, [], emb)
    return out


# ---------------------------------------------------------------- profiles


@dataclass
class Source:
    episode: str
    track: str
    revision: int
    seconds: float
    windows: int
    consistency: float
    embedding: np.ndarray


@dataclass
class Profile:
    id: str
    name: str
    model: str
    sources: list[Source] = field(default_factory=list)

    def vector(self, exclude_episode: str | None = None) -> np.ndarray | None:
        src = [s for s in self.sources if s.episode != exclude_episode]
        if not src:
            return None
        w = np.array([s.seconds for s in src])
        return unit((np.stack([s.embedding for s in src]) * w[:, None]).sum(0))

    @property
    def seconds(self) -> float:
        return sum(s.seconds for s in self.sources)

    def to_json(self) -> dict:
        r = lambda v: [round(float(x), 5) for x in v]  # noqa: E731
        return {
            "format": "podviz-voice",
            "version": 1,
            "id": self.id,
            "name": self.name,
            "model": self.model,
            "seconds": round(self.seconds, 1),
            "embedding": r(self.vector()),
            "sources": [
                {"episode": s.episode, "track": s.track, "revision": s.revision, "seconds": round(s.seconds, 1),
                 "windows": s.windows, "consistency": round(s.consistency, 3), "embedding": r(s.embedding)}
                for s in self.sources
            ],
        }

    @classmethod
    def from_json(cls, d: dict) -> Profile:
        p = cls(d["id"], d["name"], d.get("model", ""))
        for s in d.get("sources", []):
            p.sources.append(Source(s["episode"], s["track"], s.get("revision", 0), s["seconds"], s.get("windows", 0),
                                    s.get("consistency", 0.0), np.asarray(s["embedding"], dtype=np.float32)))
        return p


def load_profiles(voices_dir: Path) -> dict[str, Profile]:
    out = {}
    for p in sorted(Path(voices_dir).glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("format") == "podviz-voice":
            out[d["id"]] = Profile.from_json(d)
    return out


def save_profiles(voices_dir: Path, profiles: dict[str, Profile]) -> None:
    voices_dir = Path(voices_dir)
    voices_dir.mkdir(parents=True, exist_ok=True)
    for p in voices_dir.glob("*.json"):
        try:
            stale = json.loads(p.read_text()).get("format") == "podviz-voice" and p.stem not in profiles
        except json.JSONDecodeError:
            stale = False
        if stale:
            p.unlink()
    for pid, prof in profiles.items():
        write_json(voices_dir / f"{pid}.json", prof.to_json())


def load_threshold(voices_dir: Path) -> float:
    p = Path(voices_dir) / "config.json"
    if p.exists():
        return float(json.loads(p.read_text()).get("threshold", DEFAULT_THRESHOLD))
    return DEFAULT_THRESHOLD


def calibrate(profiles: dict[str, Profile], halves: dict[str, list[tuple[np.ndarray, np.ndarray]]]) -> dict:
    """Pick a match threshold between same-voice and different-voice similarity.

    Same-voice pairs: first half vs second half of a speaker's windows within
    an episode, plus the same voice across different episodes. Different-voice
    pairs: every pair of sources belonging to different profiles.
    """
    genuine = [float(a @ b) for pairs in halves.values() for a, b in pairs]
    impostor = []
    items = [(pid, s) for pid, p in profiles.items() for s in p.sources]
    for i, (pa, sa) in enumerate(items):
        for pb, sb in items[i + 1:]:
            sim = float(unit(sa.embedding) @ unit(sb.embedding))
            if pa != pb:
                impostor.append(sim)
            elif sa.episode != sb.episode:
                genuine.append(sim)
    info = {"genuine": len(genuine), "impostor": len(impostor)}
    if not genuine or not impostor:
        return {"threshold": DEFAULT_THRESHOLD, "calibrated": False, **info}
    lo, hi = max(impostor), min(genuine)
    if hi > lo:
        th = (lo + hi) / 2
    else:  # overlapping distributions: split the difference of the means
        th = (float(np.mean(impostor)) + float(np.mean(genuine))) / 2
    return {
        "threshold": round(float(np.clip(th, 0.3, 0.8)), 3), "calibrated": True, "separable": hi > lo,
        "maxImpostor": round(lo, 3), "minGenuine": round(hi, 3), **info,
    }


# ---------------------------------------------------------------- matching


def match(voices: dict[str, TrackVoice], profiles: dict[str, Profile], threshold: float,
          exclude_episode: str | None = None) -> dict[str, dict]:
    """Best profile per track. Several tracks may match one profile: that
    usually means diarization split one person in two."""
    vecs = {pid: v for pid, p in profiles.items() if (v := p.vector(exclude_episode)) is not None}
    out = {}
    for tid, tv in voices.items():
        if tv.centroid is None or not vecs:
            continue
        sims = sorted(((float(tv.centroid @ v), pid) for pid, v in vecs.items()), reverse=True)
        best, pid = sims[0]
        margin = best - (sims[1][0] if len(sims) > 1 else -1.0)
        ok = best >= threshold and margin >= MIN_MARGIN
        out[tid] = {
            "match": pid if ok else None,
            "name": profiles[pid].name if ok else None,
            "similarity": round(best, 3),
            "candidates": [[p, round(s, 3)] for s, p in sims[:3]],
            "windows": len(tv.emb),
        }
    by_profile: dict[str, list[str]] = {}
    for tid, m in out.items():
        if m["match"]:
            by_profile.setdefault(m["match"], []).append(tid)
    for tids in by_profile.values():
        if len(tids) > 1:
            for t in tids:
                out[t]["sameAs"] = [x for x in tids if x != t]
    return out


def review_suggestions(voices: dict[str, TrackVoice]) -> list[dict]:
    """Windows that don't sound like the rest of their track, with the
    episode track they sound most like instead."""
    cents = {tid: tv.centroid for tid, tv in voices.items() if tv.centroid is not None}
    out = []
    for tid, tv in voices.items():
        for (a, b), sim in tv.outliers:
            i = tv.spans.index((a, b))
            e = tv.emb[i]
            alt = max(((float(e @ c), o) for o, c in cents.items() if o != tid), default=(None, None))
            better = alt[0] is not None and alt[0] > sim + 0.1
            out.append({
                "track": tid, "start": a, "end": b, "similarity": round(sim, 3),
                "suggest": alt[1] if better else None,
                "suggestSimilarity": round(alt[0], 3) if better else None,
                "reason": "sounds like another speaker" if better else "doesn't sound like the rest of this speaker",
            })
    out.sort(key=lambda s: s["start"])
    return out


def profile_id_for(track: Track, analysis_match: dict | None, reviewed: bool) -> tuple[str, str] | None:
    """Which profile a corrected track feeds, if any.

    Names typed in the editor always count. A name the analyzer assigned from a
    profile only counts once someone has marked part of the episode reviewed,
    so the system never trains on its own unchecked guesses.
    """
    if not track.enroll:
        return None
    if track.named_by_user:
        return slug(track.label), track.label
    if reviewed and analysis_match and analysis_match.get("match") and track.label == analysis_match.get("name"):
        return analysis_match["match"], track.label
    return None
