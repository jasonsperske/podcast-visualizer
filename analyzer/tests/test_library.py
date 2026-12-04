import json

import numpy as np

from podviz import voices as V
from podviz.library import Track, apply_edits, episodes, read_rttm, union, write_rttm


def tracks():
    return [
        Track("A", "A", "voice", [(0, 10), (20, 30)], ["A"]),
        Track("B", "B", "voice", [(10, 20)], ["B"]),
        Track("C", "C", "voice", [(40, 45)], ["C"]),
        Track("bg", "background", "background", [(0, 50)], ["bg"]),
    ]


def test_apply_edits_merge_rename_and_sections():
    edits = {
        "tracks": {"C": {"mergeInto": "B"}, "B": {"label": "Bea"}, "A": {"label": "Al", "enroll": False}},
        # C was merged into B, so "to: C" means B.
        "sections": [{"from": "A", "start": 22, "end": 25, "to": ["C"]},
                     {"from": "A", "start": 28, "end": 40, "to": []}],
    }
    out = {t.id: t for t in apply_edits(tracks(), edits)}
    assert list(out) == ["A", "B", "bg"]
    assert out["B"].label == "Bea" and out["B"].named_by_user and out["B"].sources == ["B", "C"]
    assert out["B"].segments == [(10, 20), (22, 25), (40, 45)]
    assert out["A"].segments == [(0, 10), (20, 22), (25, 28)]
    assert not out["A"].enroll
    assert not out["bg"].named_by_user


def test_merge_cycles_are_ignored():
    out = apply_edits(tracks(), {"tracks": {"A": {"mergeInto": "B"}, "B": {"mergeInto": "A"}}})
    assert {t.id for t in out} >= {"A", "B"}


def test_rttm_roundtrip(tmp_path):
    p = tmp_path / "x.rttm"
    write_rttm(p, "ep", {"Al Smith": [(0, 1.5), (3, 4)], "B": [(1, 2)]})
    assert read_rttm(p) == {"Al_Smith": [(0, 1.5), (3, 4)], "B": [(1, 2)]}


def test_windows_skip_short_and_overlap():
    a = Track("A", "A", "voice", [(0, 10), (12, 13)])
    b = Track("B", "B", "voice", [(8, 9)])
    solo = V.solo_speech(a, [b], None)
    assert solo == [(0, 8), (9, 10), (12, 13)]
    assert V.windows(solo) == [(0, 4), (4, 8)]  # 1 s stretches are too short
    assert V.solo_speech(a, [b], [(0, 3)]) == [(0, 3)]


def _emb(rng, base, n, noise=0.15):
    return V.unit(base[None, :] + noise * rng.standard_normal((n, base.size)))


def test_summary_flags_outliers():
    rng = np.random.default_rng(0)
    a, b = V.unit(rng.standard_normal(64)), V.unit(rng.standard_normal(64))
    emb = np.vstack([_emb(rng, a, 10), _emb(rng, b, 1)])
    spans = [(i * 4.0, i * 4.0 + 4) for i in range(11)]
    tv = V.summarize(Track("A", "A", "voice", []), spans, emb)
    assert [s for s, _ in tv.outliers] == [(40.0, 44.0)]
    assert tv.centroid @ a > 0.85  # 10 noisy windows (each ~0.64 to a) average close to a
    other = V.summarize(Track("B", "B", "voice", []), spans[:5], _emb(rng, b, 5))
    [sug] = V.review_suggestions({"A": tv, "B": other})
    assert sug["suggest"] == "B" and sug["start"] == 40.0


def test_match_leave_one_out_and_same_as():
    rng = np.random.default_rng(1)
    alice, bob = V.unit(rng.standard_normal(64)), V.unit(rng.standard_normal(64))
    src = lambda ep, v: V.Source(ep, "S", 1, 60, 10, 0.8, V.unit(v + 0.05 * rng.standard_normal(64)))  # noqa: E731
    profiles = {"alice": V.Profile("alice", "Alice", "m", [src("ep1", alice), src("ep2", alice)]),
                "bob": V.Profile("bob", "Bob", "m", [src("ep1", bob)])}
    tvs = {}
    for tid, base in [("S0", alice), ("S1", alice), ("S2", bob)]:
        tvs[tid] = V.summarize(Track(tid, tid, "voice", []), [(0, 4)] * 6, _emb(rng, base, 6, 0.05))
    m = V.match(tvs, profiles, 0.5)
    assert m["S0"]["match"] == "alice" and m["S0"]["sameAs"] == ["S1"]
    assert m["S2"]["name"] == "Bob"
    # Bob's only source is ep1: when naming ep1 itself he can't be matched.
    m1 = V.match(tvs, profiles, 0.5, exclude_episode="ep1")
    assert m1["S2"]["match"] is None and m1["S0"]["match"] == "alice"


def test_calibrate_threshold_between_distributions():
    a = np.array([1.0, 0.0]); b = np.array([0.6, 0.8])  # cos 0.6
    profiles = {"a": V.Profile("a", "A", "m", [V.Source("e", "t", 1, 1, 1, 1, a)]),
                "b": V.Profile("b", "B", "m", [V.Source("e", "u", 1, 1, 1, 1, b)])}
    halves = {"a": [(a, V.unit(np.array([1.0, 0.1])))]}
    cal = V.calibrate(profiles, halves)
    assert cal["calibrated"] and cal["separable"]
    assert 0.6 < cal["threshold"] < 0.995
    assert not V.calibrate({}, {})["calibrated"]


def test_profile_rules_never_train_on_unchecked_guesses():
    named = Track("S0", "Alice", "voice", [], named_by_user=True)
    auto = Track("S1", "Bob", "voice", [])
    match = {"match": "bob", "name": "Bob"}
    assert V.profile_id_for(named, None, False) == ("alice", "Alice")
    assert V.profile_id_for(auto, match, False) is None
    assert V.profile_id_for(auto, match, True) == ("bob", "Bob")
    off = Track("S0", "Alice", "voice", [], named_by_user=True, enroll=False)
    assert V.profile_id_for(off, None, True) is None


def test_profiles_save_and_prune(tmp_path):
    p = V.Profile("alice", "Alice", "m", [V.Source("e", "t", 1, 10, 3, 0.9, np.ones(4, dtype=np.float32))])
    V.save_profiles(tmp_path, {"alice": p, "bob": V.Profile("bob", "Bob", "m", p.sources)})
    V.save_profiles(tmp_path, {"alice": p})
    assert sorted(x.name for x in tmp_path.iterdir()) == ["alice.json"]
    back = V.load_profiles(tmp_path)["alice"]
    assert back.name == "Alice" and np.allclose(back.vector(), 0.5)


def test_library_discovers_episodes(tmp_path):
    d = tmp_path / "episodes" / "ep1"
    d.mkdir(parents=True)
    (d / "x.viz.json").write_text(json.dumps({"duration": 3, "tracks": [{"id": "S0", "segments": [[0, 1]]}]}))
    (tmp_path / "episodes" / "empty").mkdir()
    [ep] = episodes(tmp_path)
    assert ep.id == "ep1" and ep.title == "ep1"
    assert ep.original_tracks()[0].segments == [(0, 1)]
    assert union([[(0, 1)], [(0.5, 2)]]) == [(0, 2)]
