import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from podviz.audio import save_wav
from podviz.cli import main
from podviz.library import Track, apply_edits, episodes
from podviz.levels import LevelOptions, compute_tracks
from podviz.multitrack import guess_kind, track_ids

SR = 16000


def tone(seconds, freq=220.0, amp=0.5):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_track_ids_are_slugs_and_unique():
    ids = track_ids([Path("a/Alice Mic.wav"), Path("b/alice-mic.flac"), Path("Bob.mp3")])
    assert list(ids) == ["alice-mic", "alice-mic-2", "bob"]


@pytest.mark.parametrize("name,kind", [
    ("Alice", "voice"),
    ("John Green", "voice"),
    ("Music Bed", "music"),
    ("intro_theme", "music"),
    ("room tone", "background"),
    ("SFX", "background"),
    ("Robert", "voice"),  # "bg"/"bed" must match whole words only
])
def test_guess_kind(name, kind):
    assert guess_kind(name) == kind


def test_bleed_is_hidden_but_crosstalk_survives():
    # Alice talks for 1 s, then Bob; each mic hears the other 30 dB down.
    # In the last second they both talk at once at similar levels.
    alice = np.concatenate([tone(1, 200), tone(1, 300, 0.5 * 10 ** (-30 / 20)), tone(1, 200)])
    bob = np.concatenate([tone(1, 200, 0.5 * 10 ** (-30 / 20)), tone(1, 300), tone(1, 300, 0.4)])
    opts = LevelOptions(fps=20, bleed_db=20)
    a, b = compute_tracks({"alice": alice, "bob": bob}, SR, opts)
    assert a.frames[5:15, 0].min() > 200 and b.frames[5:15, 0].max() == 0  # Bob's mic only has bleed
    assert b.frames[25:35, 0].min() > 200 and a.frames[25:35, 0].max() == 0
    assert a.frames[45:55, 0].min() > 200 and b.frames[45:55, 0].min() > 200  # real crosstalk

    # Without the filter the bleed shows up as quiet speech.
    a, b = compute_tracks({"alice": alice, "bob": bob}, SR, LevelOptions(fps=20, gate_db=-60))
    assert b.frames[5:15, 0].min() > 0


def test_bleed_ignores_music():
    # A loud music track must not hide a quieter speaker.
    voice = tone(1, 200, 0.05)
    music = tone(1, 400, 0.9)
    v, m = compute_tracks({"v": voice, "m": music}, SR, LevelOptions(fps=20, bleed_db=20, gate_db=-60),
                          kinds={"m": "music"})
    assert v.frames[5:15, 0].min() > 0


def test_kind_edits_apply():
    tracks = [Track("a", "a", "voice", [(0, 1)]), Track("m", "m", "voice", [(0, 1)])]
    out = apply_edits(tracks, {"tracks": {"m": {"kind": "background"}}})
    assert [t.kind for t in out] == ["voice", "background"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_multitrack_command_writes_a_library_episode(tmp_path):
    src = tmp_path / "src"
    save_wav(src / "Alice.wav", np.concatenate([tone(1), silence(1)]), SR)
    save_wav(src / "Bob.wav", np.concatenate([silence(1), tone(1, 300)]), SR)
    save_wav(src / "Music Bed.wav", tone(2, 500, 0.1), SR)
    lib = tmp_path / "library"
    out = lib / "episodes" / "ep1"
    main(["multitrack", str(src / "Alice.wav"), str(src / "Bob.wav"), str(src / "Music Bed.wav"),
          "-o", str(out), "--title", "Episode 1", "--fps", "20"])

    manifest = json.loads((out / "analysis.json").read_text())
    assert manifest["title"] == "Episode 1"
    assert manifest["settings"]["speakers"] == "multitrack"
    assert (out / manifest["audio"]).resolve().is_file()  # mixed down, since no --mix
    viz = json.loads((out / manifest["viz"]).read_text())
    assert viz["channels"] == 9  # 8 bands by default
    assert [(t["id"], t["label"], t["kind"]) for t in viz["tracks"]] == [
        ("alice", "Alice", "voice"), ("bob", "Bob", "voice"), ("music-bed", "Music Bed", "music")]
    alice = next(t for t in viz["tracks"] if t["id"] == "alice")
    assert alice["segments"][0][0] < 0.2 and 0.8 < alice["segments"][0][1] < 1.2

    [ep] = episodes(lib)
    assert ep.title == "Episode 1"
