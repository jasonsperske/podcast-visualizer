"""podviz command line.

  podviz analyze episode.mp3 -o library/episodes/ep1   # separate + diarize + levels
  podviz tune                                         # learn from the studio's corrections
  podviz voices                                       # list voice profiles
  podviz multitrack alice.wav bob.wav --mix ep1.mp3 -o library/episodes/ep1   # one file per mic, no ML
  podviz levels -t alice=a.wav -t bob=b.wav -t music=bg.wav -o ep.viz.json
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


from . import format as vizformat
from .audio import load_mono, save_wav
from .levels import LevelOptions, compute_tracks

# 16 kHz: bands top out at 8 kHz and pyannote works at 16 kHz anyway.
DEFAULT_SR = 16000


def _level_args(p: argparse.ArgumentParser, bands: int = 0) -> None:
    g = p.add_argument_group("level data")
    g.add_argument("--fps", type=float, default=30.0, help="frames per second of level data (default 30)")
    g.add_argument("--bands", type=int, default=bands,
                   help=f"frequency bands per frame, 0 = loudness only (default {bands})")
    g.add_argument("--floor-db", type=float, default=-60.0)
    g.add_argument("--gate-db", type=float, default=-45.0, help="zero frames quieter than this (hides bleed)")
    g.add_argument("--no-normalize", action="store_true", help="don't boost the mix so its peak hits 0 dB")
    g.add_argument("--label", action="append", default=[], metavar="ID=NAME",
                   help="display label for a track, e.g. SPEAKER_00=Alice (repeatable)")
    g.add_argument("--sample-rate", type=int, default=DEFAULT_SR)


def _opts(a: argparse.Namespace) -> LevelOptions:
    bleed = getattr(a, "bleed_db", None)
    return LevelOptions(
        fps=a.fps, bands=a.bands, floor_db=a.floor_db, gate_db=a.gate_db,
        normalize=not a.no_normalize, bleed_db=bleed if bleed else None,
    )


def _pairs(items: list[str], what: str) -> dict[str, str]:
    out = {}
    for item in items:
        if "=" not in item:
            sys.exit(f"{what} must look like ID=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _emit(stems, kinds: dict[str, str], a: argparse.Namespace, out: Path, duration: float,
          save_dir: Path | None = None, labels: dict[str, str] | None = None) -> None:
    opts = _opts(a)
    labels = {**(labels or {}), **_pairs(a.label, "--label")}
    on_stem = (lambda tid, s: save_wav(save_dir / f"{tid}.wav", s, a.sample_rate)) if save_dir else None
    tracks = compute_tracks(stems, a.sample_rate, opts, labels=labels, kinds=kinds, on_stem=on_stem)
    vizformat.write(out, tracks, opts, duration)
    size = out.stat().st_size
    if save_dir:
        print(f"stems saved to {save_dir}")
    print(f"wrote {out} ({size / 1024:.1f} KiB, {len(tracks)} tracks, {duration:.1f}s)")
    for t in tracks:
        talk = sum(s.end - s.start for s in t.segments)
        print(f"  {t.id:<14} {t.kind:<10} active {talk:7.1f}s in {len(t.segments)} segments")


def cmd_levels(a: argparse.Namespace) -> None:
    tracks = _pairs(a.track, "--track")
    kinds = _pairs(a.kind, "--kind")
    stems = {tid: (lambda p=path: load_mono(p, a.sample_rate)) for tid, path in tracks.items()}
    from .audio import duration_seconds
    duration = max(duration_seconds(p) for p in tracks.values())
    _emit(stems, kinds, a, Path(a.output), duration)


def cmd_multitrack(a: argparse.Namespace) -> None:
    from .audio import duration_seconds
    from .library import new_manifest, write_json
    from .multitrack import guess_kind, mixdown, track_ids

    files = [Path(f) for f in a.tracks]
    for f in files:
        if not f.is_file():
            sys.exit(f"no such file: {f}")
    ids = track_ids(files)
    kinds = {tid: guess_kind(p.stem) for tid, p in ids.items()}
    kinds.update(_pairs(a.kind, "--kind"))
    labels = {tid: p.stem for tid, p in ids.items()}

    durations = {tid: duration_seconds(p) for tid, p in ids.items()}
    duration = max(durations.values())
    if max(durations.values()) - min(durations.values()) > 1.0:
        print("warning: tracks differ in length by more than 1 s; they should all start at the same moment")
        for tid, d in durations.items():
            print(f"  {tid:<20} {d:8.1f}s")

    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.mix:
        mix = Path(a.mix)
        if not mix.is_file():
            sys.exit(f"no such file: {mix}")
        if abs(duration_seconds(mix) - duration) > 1.0:
            print(f"warning: the mix is {duration_seconds(mix):.1f}s but the tracks are {duration:.1f}s; "
                  "if the published episode was edited, the visuals won't line up")
    else:
        print("no --mix given: mixing the tracks down so the studio has something to play...")
        mix = mixdown(files, out_dir / "mix.mp3")

    voices = sum(k == "voice" for k in kinds.values())
    print(f"{len(ids)} tracks: {voices} speaker(s), {len(ids) - voices} other")
    stems = {tid: (lambda p=p: load_mono(p, a.sample_rate)) for tid, p in ids.items()}
    viz = out_dir / f"{(a.mix and Path(a.mix).stem) or out_dir.name}.viz.json"
    _emit(stems, kinds, a, viz, duration, labels=labels)

    manifest = new_manifest(
        out_dir, title=a.title or (Path(a.mix).stem if a.mix else out_dir.name), source=mix, audio=mix,
        viz=viz, rttm=None,
        settings={"speakers": "multitrack", "sample_rate": a.sample_rate, "fps": a.fps, "bands": a.bands,
                  "bleed_db": a.bleed_db or None},
        models={"separation": None, "diarization": None},
    )
    manifest["tracks"] = {tid: os.path.relpath(p.resolve(), out_dir.resolve()) for tid, p in ids.items()}
    write_json(out_dir / "analysis.json", manifest)
    print(f"wrote {out_dir / 'analysis.json'}")


def cmd_analyze(a: argparse.Namespace) -> None:
    from . import separate

    src = Path(a.input)
    out_dir = Path(a.output)
    sr = a.sample_rate
    stems: dict = {}
    kinds: dict[str, str] = {}

    if a.no_background:
        vocals = load_mono(src, sr)
    else:
        print("separating background with demucs...")
        vocals, background = separate.run_demucs(
            src, sr, device=a.device, cache_dir=out_dir / "demucs",
            chunk_seconds=a.demucs_chunk, overlap=a.demucs_overlap,
        )
        stems["background"], kinds["background"] = background, "background"

    turns = None
    labels: dict[str, str] = {}
    voice_info = None
    if a.speakers == "none":
        stems["voices"] = vocals
    elif a.speakers == "diarize":
        print("diarizing speakers with pyannote...")
        turns = separate.diarize(vocals, sr, token=a.hf_token, device=a.device,
                                 num_speakers=a.num_speakers, step=a.diarize_step)
        if not a.no_voices:
            turns, labels, voice_info = _match_voices(a, out_dir, vocals, sr, turns)
        stems.update(separate.speakers_by_mask(vocals, sr, turns))
    else:
        print("separating speakers with pyannote...")
        stems.update(separate.speakers_by_separation(vocals, sr, token=a.hf_token, device=a.device))

    # Speakers first, background last, in a stable order.
    ordered = {k: stems[k] for k in sorted(stems, key=lambda k: (k == "background", k))}
    duration = len(vocals) / sr
    save_dir = out_dir / "stems" if a.save_stems else None
    out_dir.mkdir(parents=True, exist_ok=True)
    viz = out_dir / f"{src.stem}.viz.json"
    _emit(ordered, kinds, a, viz, duration, save_dir, labels)

    from .library import new_manifest, write_json, write_rttm
    rttm = None
    if turns is not None:
        rttm = out_dir / "diarization.rttm"
        spk: dict[str, list] = {}
        for t in turns:
            spk.setdefault(t.speaker, []).append((t.start, t.end))
        write_rttm(rttm, out_dir.name, spk)
    manifest = new_manifest(
        out_dir, title=a.title or src.stem, source=src, audio=src, viz=viz, rttm=rttm,
        settings={"speakers": a.speakers, "num_speakers": a.num_speakers, "diarize_step": a.diarize_step,
                  "background": not a.no_background, "demucs_overlap": a.demucs_overlap,
                  "demucs_chunk": a.demucs_chunk, "sample_rate": sr, "fps": a.fps, "bands": a.bands},
        models={"separation": None if a.no_background else "htdemucs",
                "diarization": "pyannote/speaker-diarization-community-1" if a.speakers == "diarize" else None},
    )
    if voice_info:
        manifest["voices"] = {"analysis": voice_info}
    write_json(out_dir / "analysis.json", manifest)
    print(f"wrote {out_dir / 'analysis.json'}")


def _voices_dir(a: argparse.Namespace) -> Path | None:
    from .library import DEFAULT_LIBRARY
    d = Path(a.voices) if a.voices else DEFAULT_LIBRARY / "voices"
    return d if d.is_dir() else None


def _match_voices(a, out_dir: Path, vocals, sr: int, turns):
    """Name speakers from voice profiles; merge clusters that are the same person."""
    from . import voices as V
    from .library import Track, union
    from .separate import Turn, _resample

    vdir = _voices_dir(a)
    profiles = V.load_profiles(vdir) if vdir else {}
    if not profiles:
        return turns, {}, None
    threshold = V.load_threshold(vdir)
    print(f"matching speakers against {len(profiles)} voice profile(s) in {vdir} (threshold {threshold})...")
    embedder = V.Embedder(token=a.hf_token, device=a.device)
    audio = _resample(vocals, sr, embedder.sr)
    by_spk: dict[str, list] = {}
    for t in turns:
        by_spk.setdefault(t.speaker, []).append((t.start, t.end))
    tracks = [Track(s, s, "voice", union([sp])) for s, sp in sorted(by_spk.items())]
    tv = V.embed_tracks(tracks, audio, embedder, {})
    m = V.match(tv, profiles, threshold, exclude_episode=out_dir.name)
    rename, labels = {}, {}
    first_for: dict[str, str] = {}
    for tid in sorted(m):
        pid = m[tid]["match"]
        if not pid:
            continue
        keep = first_for.setdefault(pid, tid)
        rename[tid] = keep
        labels[keep] = m[tid]["name"]
        m[tid]["applied"] = keep
        print(f"  {tid} -> {m[tid]['name']} ({m[tid]['similarity']:.2f})" + (f", merged into {keep}" if keep != tid else ""))
    for tid, x in m.items():
        if not x["match"]:
            print(f"  {tid}: no profile match (best {x['candidates'][0][0]} {x['similarity']:.2f})")
    turns = [Turn(t.start, t.end, rename.get(t.speaker, t.speaker)) for t in turns]
    return turns, labels, {"threshold": threshold, "tracks": m}


def _library(a) -> Path:
    from .library import DEFAULT_LIBRARY
    return Path(a.library) if a.library else DEFAULT_LIBRARY


def cmd_tune(a: argparse.Namespace) -> None:
    from . import tune
    tune.run(_library(a), token=a.hf_token, device=a.device)


def cmd_voices(a: argparse.Namespace) -> None:
    from . import voices as V
    d = _library(a) / "voices"
    profiles = V.load_profiles(d)
    if not profiles:
        print(f"no voice profiles in {d} yet: name speakers in the editor, then run `podviz tune`")
        return
    print(f"match threshold {V.load_threshold(d)}")
    for p in profiles.values():
        eps = ", ".join(f"{s.episode}/{s.track}" for s in p.sources)
        print(f"  {p.name:<20} {p.seconds:7.1f}s  {eps}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="podviz", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="separate an audio file and write visualizer data")
    an.add_argument("input")
    an.add_argument("-o", "--output", default="out", help="output directory (default ./out)")
    an.add_argument("--speakers", choices=["diarize", "separate", "none"], default="diarize")
    an.add_argument("--num-speakers", type=int, help="hint the number of speakers to diarization")
    an.add_argument("--no-background", action="store_true", help="skip demucs (speech-only audio)")
    an.add_argument("--save-stems", action="store_true", help="also write each stem as a wav")
    an.add_argument("--device", help="torch device, e.g. cuda, mps, cpu")
    an.add_argument("--hf-token", help="Hugging Face token (or set HF_TOKEN)")
    an.add_argument("--title", help="episode title shown in the editor (default: file name)")
    an.add_argument("--voices", help="voice profile directory (default: library/voices if it exists)")
    an.add_argument("--no-voices", action="store_true", help="don't name speakers from voice profiles")
    perf = an.add_argument_group("performance")
    perf.add_argument("--diarize-step", type=float, default=None,
                      help="pyannote window step as a fraction of its 10 s window (default 0.1); "
                           "larger is proportionally faster")
    perf.add_argument("--demucs-overlap", type=float, default=0.25, help="Demucs window overlap (default 0.25)")
    perf.add_argument("--demucs-chunk", type=float, default=600.0,
                      help="separate in chunks of this many seconds (bounds memory, resumable; default 600)")
    _level_args(an)
    an.set_defaults(func=cmd_analyze)

    lv = sub.add_parser("levels", help="write visualizer data from stems you already have")
    lv.add_argument("-t", "--track", action="append", required=True, metavar="ID=FILE")
    lv.add_argument("-k", "--kind", action="append", default=[], metavar="ID=KIND",
                    help="voice|music|background|other (default voice)")
    lv.add_argument("-o", "--output", required=True)
    _level_args(lv)
    lv.set_defaults(func=cmd_levels)

    mt = sub.add_parser("multitrack", help="write visualizer data from a multitrack recording (one file per mic, no ML)",
                        description="One audio file per mic, all starting at the same moment. Tracks are named after "
                                    "their files; set speakers, background and names in the studio.")
    mt.add_argument("tracks", nargs="+", metavar="FILE", help="one audio file per mic or source")
    mt.add_argument("-o", "--output", required=True, help="episode directory, e.g. library/episodes/ep1")
    mt.add_argument("--mix", help="the published episode audio (default: mix the tracks down to mix.mp3)")
    mt.add_argument("--title", help="episode title shown in the studio (default: the mix's file name)")
    mt.add_argument("-k", "--kind", action="append", default=[], metavar="ID=KIND",
                    help="override a guessed kind: voice|music|background|other (ids are the file names, "
                         "lower-cased with dashes)")
    mt.add_argument("--bleed-db", type=float, default=20.0,
                    help="hide a speaker when they're this many dB below the loudest speaker, i.e. it's "
                         "only bleed from another mic (default 20; 0 = off)")
    _level_args(mt, bands=8)
    mt.set_defaults(func=cmd_multitrack)

    tu = sub.add_parser("tune", help="process the editor's corrections: voice profiles, suggestions, reference data")
    tu.add_argument("--library", default=None, help="library directory (default ./library or $PODVIZ_LIBRARY)")
    tu.add_argument("--device")
    tu.add_argument("--hf-token")
    tu.set_defaults(func=cmd_tune)

    vo = sub.add_parser("voices", help="list voice profiles")
    vo.add_argument("--library", default=None)
    vo.set_defaults(func=cmd_voices)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
