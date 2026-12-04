"""`podviz tune`: process the editor's corrections.

One run, start to finish, from what is on disk:

1. Apply each episode's edits (merges, renames, reassigned sections).
2. Embed every speaker's solo speech (cached per episode).
3. Rebuild voice profiles from the named speakers.
4. Calibrate the match threshold from same- vs different-voice similarity.
5. Suggest names for every episode's speakers (never using an episode's own
   audio to name it) and flag stretches that don't sound like their speaker.
6. Export reference RTTM/UEM (pyannote database format) for evaluation and
   future fine-tuning, and score how far each analysis was from its corrections.
7. Record which edit revisions were processed, so the editor can show what's pending.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import voices as V
from .library import Episode, Track, apply_edits, episodes, total, union, write_json, write_rttm, write_uem


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def base_tracks(ep: Episode) -> list[Track]:
    """Finest speaker timing available: raw diarization turns, else viz segments."""
    raw = ep.diarization_tracks()
    if raw is None:
        return ep.original_tracks()
    others = [t for t in ep.original_tracks() if t.kind != "voice"]
    return raw + others


def corrected(ep: Episode) -> tuple[list[Track], dict | None, list]:
    edits = ep.edits()
    tracks = base_tracks(ep)
    if edits:
        tracks = apply_edits(tracks, edits)
    reviewed = union([[tuple(r)] for r in (edits or {}).get("reviewed", [])])
    return tracks, edits, reviewed


def der(reference: dict, hypothesis: dict, uem: list, uri: str) -> float | None:
    try:
        from pyannote.core import Annotation, Segment, Timeline
        from pyannote.metrics.diarization import DiarizationErrorRate
    except ImportError:
        return None

    def ann(tracks):
        a = Annotation(uri=uri)
        for spk, spans in tracks.items():
            for s, e in spans:
                a[Segment(s, e), spk] = spk
        return a

    tl = Timeline([Segment(a, b) for a, b in uem], uri=uri)
    if not tl:
        return None
    return float(DiarizationErrorRate()(ann(reference), ann(hypothesis), uem=tl))


def run(library: Path, token: str | None = None, device: str | None = None, log=print) -> dict:
    library = Path(library)
    eps = episodes(library)
    if not eps:
        log(f"no episodes in {library / 'episodes'}")
        return {}
    voices_dir = library / "voices"
    old_state = json.loads((library / "tune.json").read_text()) if (library / "tune.json").exists() else {}
    log(f"loading embedding model ({V.DIARIZATION_MODEL})...")
    embedder = V.Embedder(token=token, device=device)

    per_ep = {}
    for ep in eps:
        tracks, edits, reviewed = corrected(ep)
        stale = bool(edits and edits.get("basedOn") and edits["basedOn"] != ep.viz_sha1())
        if stale:
            log(f"  {ep.id}: edits were made against an older analysis; using the analysis as-is")
            tracks, edits, reviewed = base_tracks(ep), None, []
        audio, kind = V.episode_audio(ep, embedder.sr)
        cache = V.load_cache(ep, embedder.model_id)
        n0 = len(cache)
        tv = V.embed_tracks(tracks, audio, embedder, cache, keep=reviewed or None)
        V.save_cache(ep, embedder.model_id, cache)
        del audio
        log(f"  {ep.id}: {len(tv)} speakers, {sum(len(v.emb) for v in tv.values())} windows "
            f"({len(cache) - n0} new) from {kind}" + (f", {total(reviewed):.0f}s reviewed" if reviewed else ""))
        per_ep[ep.id] = (ep, tracks, edits, reviewed, tv, stale)

    # Profiles ------------------------------------------------------------
    profiles: dict[str, V.Profile] = {}
    halves: dict[str, list] = {}
    enrolled: dict[str, dict] = {}
    for ep, tracks, edits, reviewed, tv, _ in per_ep.values():
        # Names the analyzer applied from profiles when this episode was analyzed.
        matches = ((ep.manifest.get("voices") or {}).get("analysis") or {}).get("tracks", {})
        for t in tracks:
            v = tv.get(t.id)
            target = V.profile_id_for(t, matches.get(t.id), bool(reviewed)) if v else None
            if not target:
                continue
            pid, name = target
            if v.centroid is None:
                why = (f"no solo stretch of {V.MIN_WINDOW:g}s or longer"
                       + (" in reviewed time" if reviewed else ""))
                enrolled.setdefault(ep.id, {})[t.id] = {"profile": pid, "name": name, "skipped": why}
                log(f"  skipped {name} ({ep.id}/{t.id}): {why}")
                continue
            enrolled.setdefault(ep.id, {})[t.id] = {"profile": pid, "name": name, "seconds": round(v.seconds, 1),
                                                     "windows": len(v.emb), "consistency": round(v.consistency, 3)}
            prof = profiles.setdefault(pid, V.Profile(pid, name, embedder.model_id))
            prof.sources.append(V.Source(ep.id, t.id, (edits or {}).get("revision", 0), v.seconds, len(v.emb),
                                         v.consistency, v.centroid))
            if v.halves:
                halves.setdefault(pid, []).append(v.halves)
    V.save_profiles(voices_dir, profiles)
    cal = V.calibrate(profiles, halves)
    write_json(voices_dir / "config.json", {**cal, "updatedAt": _now()})
    threshold = cal["threshold"]
    log(f"{len(profiles)} voice profile(s); match threshold {threshold}"
        + ("" if cal["calibrated"] else " (default: need 2+ named voices to calibrate)"))
    for p in profiles.values():
        log(f"  {p.name:<20} {p.seconds:7.1f}s from {len(p.sources)} episode(s)")

    # Suggestions, corpus, scores ---------------------------------------------
    corpus = library / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    state = {"runAt": _now(), "threshold": threshold, "profiles": sorted(profiles), "episodes": {}}
    db_files = []
    for ep, tracks, edits, reviewed, tv, stale in per_ep.values():
        m = V.match(tv, profiles, threshold, exclude_episode=ep.id)
        prev = ep.manifest.get("voices") or {}
        ep.manifest["voices"] = {"matchedAt": _now(), "threshold": threshold, "tracks": m,
                                 "enrolled": enrolled.get(ep.id, {}),
                                 **({"analysis": prev["analysis"]} if "analysis" in prev else {})}
        ep.save_manifest()
        sugg = V.review_suggestions(tv)
        write_json(ep.dir / "review.json", {"generatedAt": _now(), "revision": (edits or {}).get("revision", 0),
                                            "suggestions": sugg})
        named = {tid: x["name"] for tid, x in m.items() if x["match"]}
        info = {"revision": (edits or {}).get("revision", 0), "basedOn": (edits or {}).get("basedOn"),
                "stale": stale, "suggestions": len(sugg), "matches": named}
        if edits:
            voices_ref = {t.label if t.named_by_user else t.id: t.segments for t in tracks if t.kind == "voice"}
            hyp = {t.id: t.segments for t in base_tracks(ep) if t.kind == "voice"}
            duration = ep.viz().get("duration", 0)
            uem = reviewed or [(0.0, duration)]
            write_rttm(corpus / f"{ep.id}.rttm", ep.id, voices_ref)
            write_uem(corpus / f"{ep.id}.uem", ep.id, uem)
            db_files.append(ep.id)
            score = der(voices_ref, hyp, uem, ep.id)
            info["correctedDer"] = None if score is None else round(score, 4)
            info["reviewedSeconds"] = round(total(reviewed), 1)
        state["episodes"][ep.id] = info
        last = old_state.get("episodes", {}).get(ep.id, {}).get("revision")
        bits = [f"rev {info['revision']}" + (" (new)" if last != info["revision"] else "")]
        if named:
            bits.append("suggests " + ", ".join(f"{k}→{v}" for k, v in named.items()))
        if info.get("correctedDer") is not None:
            bits.append(f"analysis vs corrections DER {info['correctedDer']:.1%}")
        bits.append(f"{len(sugg)} review suggestion(s)")
        log(f"  {ep.id}: " + "; ".join(bits))

    (corpus / "list.txt").write_text("".join(f"{u}\n" for u in db_files))
    (corpus / "database.yml").write_text(
        "# pyannote.database protocol over the reviewed episodes (audio paths: see each episode's analysis.json)\n"
        "Protocols:\n  Podviz:\n    SpeakerDiarization:\n      Corrected:\n        train:\n"
        "          uri: list.txt\n          annotation: '{uri}.rttm'\n          annotated: '{uri}.uem'\n"
    )
    write_json(library / "tune.json", state)
    return state
