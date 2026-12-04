import base64
import json

import numpy as np

from podviz import format as vizformat
from podviz.levels import LevelOptions, activity_segments, compute_tracks
from podviz.separate import Turn, turn_masks

SR = 16000


def tone(seconds, freq=220.0, amp=0.5):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_frame_count_matches_duration():
    opts = LevelOptions(fps=25)
    [t] = compute_tracks({"a": tone(2.0)}, SR, opts)
    assert t.frames.shape == (50, 1)
    assert t.frames.dtype == np.uint8


def test_loud_vs_silent_and_gating():
    a = np.concatenate([tone(1.0), silence(1.0)])
    b = np.concatenate([silence(1.0), tone(1.0, amp=0.05)])
    opts = LevelOptions(fps=20)
    ta, tb = compute_tracks({"a": a, "b": b}, SR, opts)
    # Shared normalization: loud track peaks near 255, quiet one ~20 dB lower.
    assert ta.frames[5:15, 0].min() > 240
    assert 150 < tb.frames[25:35, 0].mean() < 200
    # Silence is gated to exactly zero (not just "low").
    assert ta.frames[25:35, 0].max() == 0
    assert tb.frames[5:15, 0].max() == 0


def test_bands_locate_frequency():
    opts = LevelOptions(fps=20, bands=8)
    low, high = compute_tracks({"low": tone(1.0, 150), "high": tone(1.0, 4000)}, SR, opts)
    assert low.frames.shape[1] == 9
    assert np.argmax(low.frames[10, 1:]) < 2
    assert np.argmax(high.frames[10, 1:]) > 5


def test_activity_segments_bridge_short_gaps():
    fps = 10
    level = np.zeros((40, 1), dtype=np.uint8)
    level[5:12] = 200
    level[14:20] = 200  # 0.2 s gap -> bridged
    level[30:35] = 200  # 1.0 s gap -> separate segment
    segs = activity_segments(level, fps)
    assert [(s.start, s.end) for s in segs] == [(0.5, 2.0), (3.0, 3.5)]


def test_turn_masks_are_per_speaker():
    turns = [Turn(0.5, 1.0, "A"), Turn(1.5, 2.0, "B"), Turn(1.8, 2.5, "A")]
    m = turn_masks(turns, 3 * SR, SR, ramp=0.01)
    assert set(m) == {"A", "B"}
    assert m["A"][int(0.75 * SR)] == 1 and m["B"][int(0.75 * SR)] == 0
    assert m["A"][int(1.9 * SR)] == 1 and m["B"][int(1.9 * SR)] == 1  # overlap
    assert m["A"][int(2.8 * SR)] == 0


def test_serialized_roundtrip(tmp_path):
    opts = LevelOptions(fps=10, bands=4)
    tracks = compute_tracks({"x": tone(1.0)}, SR, opts, labels={"x": "Xavier"})
    path = vizformat.write(tmp_path / "x.viz.json", tracks, opts, 1.0)
    doc = json.loads(path.read_text())
    assert doc["channels"] == 5 and doc["fps"] == 10
    tr = doc["tracks"][0]
    assert tr["label"] == "Xavier"
    raw = np.frombuffer(base64.b64decode(tr["data"]), dtype=np.uint8).reshape(-1, 5)
    assert np.array_equal(raw, tracks[0].frames)


def test_blocked_compute_db_matches_single_block(monkeypatch):
    from podviz import levels
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SR * 3) * np.linspace(0, 0.5, SR * 3)).astype(np.float32)
    opts = LevelOptions(fps=30, bands=6)
    monkeypatch.setattr(levels, "BLOCK_FRAMES", 10**9)
    whole = levels.compute_db(x, SR, opts)
    monkeypatch.setattr(levels, "BLOCK_FRAMES", 7)  # odd size: exercises every boundary case
    blocked = levels.compute_db(x, SR, opts)
    assert whole.shape == blocked.shape == (90, 7)
    np.testing.assert_allclose(whole, blocked, rtol=0, atol=1e-6)


def test_lazy_stems_are_built_one_at_a_time():
    built = []

    def make(name, amp):
        def build():
            built.append(name)
            return tone(1.0, amp=amp)
        return build

    seen = []
    tracks = compute_tracks({"a": make("a", 0.5), "b": make("b", 0.1)}, SR, LevelOptions(fps=10),
                            on_stem=lambda tid, s: seen.append((tid, len(s))))
    assert built == ["a", "b"]
    assert seen == [("a", SR), ("b", SR)]
    assert [t.id for t in tracks] == ["a", "b"]
