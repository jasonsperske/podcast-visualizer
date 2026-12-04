"""The episode library: analyses, the editor's corrections, and voice profiles.

    library/
      episodes/<id>/
        analysis.json        manifest written by `podviz analyze` (paths, settings, voice matches)
        <name>.viz.json      level data the visualizer plays
        diarization.rttm     raw diarization turns (newer analyses only)
        edits.json           corrections saved by the editor (latest revision)
        edits.log.jsonl      every revision the editor saved, append-only
        review.json          suggestions written by `podviz tune` for the editor
        demucs/  stems/      caches
      voices/<id>.json       voice profiles built by `podviz tune`
      voices/config.json     calibrated match threshold
      corpus/                reference RTTM/UEM exported for evaluation and fine-tuning

Edits are applied here exactly as the web editor applies them
(web/src/demo/edits.ts), but to activity segments only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

Span = tuple[float, float]

DEFAULT_LIBRARY = Path(os.environ.get("PODVIZ_LIBRARY", "library"))


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return s or "voice"


def write_json(path: Path, obj) -> None:
    """Atomic write so the editor server never reads half a file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------- span maths


def union(lists: list[list[Span]]) -> list[Span]:
    spans = sorted(s for lst in lists for s in lst if s[1] > s[0])
    out: list[list[float]] = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def clip(spans: list[Span], a: float, b: float) -> list[Span]:
    return [(max(s, a), min(e, b)) for s, e in spans if min(e, b) > max(s, a)]


def subtract_range(spans: list[Span], a: float, b: float) -> list[Span]:
    out = []
    for s, e in spans:
        if e <= a or s >= b:
            out.append((s, e))
        else:
            if s < a:
                out.append((s, a))
            if e > b:
                out.append((b, e))
    return out


def subtract(spans: list[Span], remove: list[Span]) -> list[Span]:
    for a, b in remove:
        spans = subtract_range(spans, a, b)
    return spans


def intersect(spans: list[Span], keep: list[Span]) -> list[Span]:
    return union([clip(spans, a, b) for a, b in keep])


def total(spans: list[Span]) -> float:
    return sum(e - s for s, e in spans)


# ---------------------------------------------------------------- tracks + edits


@dataclass
class Track:
    id: str
    label: str
    kind: str
    segments: list[Span]
    sources: list[str] = field(default_factory=list)
    #: label came from the editor (a person typed it), not the analyzer
    named_by_user: bool = False
    enroll: bool = True


def root_of(tid: str, edits: dict, ids: set[str]) -> str:
    seen: set[str] = set()
    cur = tid
    while True:
        nxt = (edits.get(cur) or {}).get("mergeInto")
        if not nxt or nxt not in ids:
            return cur
        if nxt in seen:
            return tid
        seen.add(cur)
        cur = nxt


def apply_edits(tracks: list[Track], edits: dict) -> list[Track]:
    """Merges, then renames, then section reassignments, like the editor."""
    te = edits.get("tracks") or {}
    ids = {t.id for t in tracks}
    by_id = {t.id: t for t in tracks}
    groups: dict[str, list[Track]] = {}
    for t in tracks:
        groups.setdefault(root_of(t.id, te, ids), []).append(t)
    out: dict[str, Track] = {}
    for t in tracks:  # keep original order of roots
        if t.id not in groups:
            continue
        members = groups[t.id]
        e = te.get(t.id) or {}
        label = (e.get("label") or "").strip()
        out[t.id] = Track(
            id=t.id,
            label=label or by_id[t.id].label,
            kind=e.get("kind") or t.kind,
            segments=union([m.segments for m in members]),
            sources=[m.id for m in members],
            named_by_user=bool(label),
            enroll=e.get("enroll", True) is not False,
        )
    root = lambda i: root_of(i, te, ids)  # noqa: E731
    for s in edits.get("sections") or []:
        src = out.get(root(s["from"]))
        a, b = float(s["start"]), float(s["end"])
        if not src or not b > a:
            continue
        moved = clip(src.segments, a, b)
        src.segments = subtract_range(src.segments, a, b)
        for tid in dict.fromkeys(root(x) for x in s.get("to") or []):
            if tid != src.id and tid in out:
                out[tid].segments = union([out[tid].segments, moved])
    return list(out.values())


# ---------------------------------------------------------------- episodes


@dataclass
class Episode:
    id: str
    dir: Path
    manifest: dict
    viz_path: Path

    @property
    def title(self) -> str:
        return self.manifest.get("title") or self.id

    def path(self, key: str) -> Path | None:
        rel = self.manifest.get(key)
        return (self.dir / rel).resolve() if rel else None

    @property
    def edits_path(self) -> Path:
        return self.dir / "edits.json"

    def viz(self) -> dict:
        return json.loads(self.viz_path.read_text())

    def viz_sha1(self) -> str:
        return hashlib.sha1(self.viz_path.read_bytes()).hexdigest()

    def edits(self) -> dict | None:
        p = self.edits_path
        return json.loads(p.read_text()) if p.exists() else None

    def original_tracks(self) -> list[Track]:
        return [
            Track(t["id"], t.get("label", t["id"]), t.get("kind", "voice"),
                  [tuple(s) for s in t.get("segments", [])], [t["id"]])
            for t in self.viz()["tracks"]
        ]

    def diarization_tracks(self) -> list[Track] | None:
        """Raw diarization turns as tracks (finer than viz segments), if saved."""
        p = self.path("rttm")
        if not p or not p.exists():
            return None
        turns = read_rttm(p)
        labels = {t.id: t for t in self.original_tracks()}
        out = []
        for spk in sorted(turns):
            base = labels.get(spk)
            out.append(Track(spk, base.label if base else spk, "voice", union([turns[spk]]), [spk]))
        return out

    def save_manifest(self) -> None:
        write_json(self.dir / "analysis.json", self.manifest)


def find_viz(d: Path) -> Path | None:
    found = sorted(d.glob("*.viz.json"))
    return found[0] if found else None


def load_episode(d: Path) -> Episode | None:
    d = Path(d)
    mpath = d / "analysis.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    viz = d / manifest["viz"] if manifest.get("viz") else find_viz(d)
    if not viz or not viz.exists():
        return None
    return Episode(d.name, d, manifest, viz)


def episodes(library: Path) -> list[Episode]:
    root = Path(library) / "episodes"
    if not root.is_dir():
        return []
    return [e for d in sorted(root.iterdir()) if d.is_dir() and (e := load_episode(d))]


def new_manifest(out_dir: Path, *, title: str, source: Path, audio: Path, viz: Path,
                 rttm: Path | None, settings: dict, models: dict) -> dict:
    from datetime import datetime, timezone

    rel = lambda p: os.path.relpath(Path(p).resolve(), Path(out_dir).resolve())  # noqa: E731
    return {
        "format": "podviz-analysis",
        "version": 1,
        "title": title,
        "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": rel(source),
        "audio": rel(audio),
        "viz": Path(viz).name,
        "rttm": Path(rttm).name if rttm else None,
        "settings": settings,
        "models": models,
    }


# ---------------------------------------------------------------- RTTM / UEM


def write_rttm(path: Path, uri: str, tracks: dict[str, list[Span]]) -> None:
    lines = []
    for spk, spans in tracks.items():
        for s, e in spans:
            lines.append(f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk.replace(' ', '_')} <NA> <NA>")
    lines.sort(key=lambda ln: float(ln.split()[3]))
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def read_rttm(path: Path) -> dict[str, list[Span]]:
    out: dict[str, list[Span]] = {}
    for ln in Path(path).read_text().splitlines():
        f = ln.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            s, d = float(f[3]), float(f[4])
            out.setdefault(f[7], []).append((s, s + d))
    return out


def write_uem(path: Path, uri: str, spans: list[Span]) -> None:
    path.write_text("".join(f"{uri} 1 {a:.3f} {b:.3f}\n" for a, b in spans))

