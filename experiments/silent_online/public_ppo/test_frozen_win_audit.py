"""Synthetic panels for matching and model identity checks."""
import json

import pytest

from frozen_win_audit import (
    boss_pairs, check_standard, combined, compare, load_blocks, split_effects, summary, verify_weights,
)
from policy_pilot import digest, write


def row(i, win, *, played=True):
    seed = f"TIME1129_EVAL_{i:07d}"
    return dict(seed=seed, source=seed, status="terminal", start_floor=1, act=3, act_floor=16, floor=49,
                act1_name="Overgrowth", a1=True, a2=True, floors=[17, 16, 16], win=win, steps=500,
                bosses=[dict(key=[3, k], enemy=f"boss{k}", hp=k, potions=1)
                        for k in ([15, 16] if played else [15])], choices={},
                phases={"combat_play": 500})


def test_reaching_boss_and_taking_a_combat_decision_are_distinct():
    out = summary([row(0, False, played=False), row(1, True)])
    assert out["counts"] == [2, 2, 2, 2, 2, 1]
    assert out["boss_decisions"] == [2, 1]


def test_pairs_require_same_enemy_and_both_opening_turns():
    a = [row(3, True), row(4, False), row(5, False, played=False)]
    b = [row(3, False), row(4, True), row(5, True)]
    b[1]["bosses"][-1]["enemy"] = "other"
    b[0]["bosses"][-1]["hp"] = 2
    r = boss_pairs(a, b)
    assert r["boss1"]["old"]["cleared"] == 3
    assert r["boss2"] == dict(both_acted=2, same_enemy=1,
                               old=dict(mean_hp=16, mean_potions=1, cleared=1),
                               new=dict(mean_hp=2, mean_potions=1, cleared=0))
    a[0]["bosses"].append(a[0]["bosses"][-1])
    with pytest.raises(ValueError, match="Repeated"):
        boss_pairs(a, b)


def test_pairs_are_held_together_and_strata_do_not_overlap():
    a = [row(3, True), row(4, False)]
    b = [row(4, True), row(3, True)]
    c = [row(7, False), row(8, False)]
    first = compare(a, b)
    assert first["old_stage"] == "54" and first["new_stage"] == "55"
    result = combined([(a, b), (c, c)])
    assert result["paired"]["win_delta"] == .25 and result["paired"]["gained"] == 1
    assert result["paired"]["bootstrap95"] == [0., .5]
    with pytest.raises(ValueError, match="Overlapping"):
        combined([(a, b), (a, a)])
    with pytest.raises(ValueError, match="equal-weight"):
        combined([(a, b), (c[:1], c[:1])])
    with pytest.raises(ValueError, match="Incomplete pairing"):
        compare(a, c)


def test_combined_effects_match_the_same_seed_differences():
    a = [row(3, True), row(4, False)]
    b = [row(4, False), row(3, False)]
    c = [row(4, True), row(3, True)]
    d = [row(3, True), row(4, True)]
    effects = split_effects(a, b, c, d)["win"]
    assert effects["combat"]["delta"] == .75
    assert effects["macro"]["delta"] == -.25
    assert effects["macro_minus_combat"]["delta"] == -1.
    assert effects["macro_minus_combat"]["bootstrap95"] == [-1., -1.]
    assert effects["interaction"]["delta"] == .5
    assert effects["combat"]["bootstrap95"] == [.5, 1.]
    with pytest.raises(ValueError, match="Incomplete pairing"):
        split_effects(a, b[:1], c, d)


def test_log_must_show_publication_and_behavior_hash(tmp_path):
    ck = tmp_path / "v15.npz"
    ck.write_bytes(b"fixture")
    log = tmp_path / "metrics-14-ok.jsonl"
    base = dict(version=14, sha=digest(ck))
    for value in (digest(ck), "other"):
        future = dict(version=16, behavior_version=15, behavior_sha=value)
        log.write_text(json.dumps(base) + "\n" + json.dumps(future) + "\n")
        if value == "other":
            with pytest.raises(ValueError, match="behavior"):
                verify_weights(tmp_path, [15], train=tmp_path)
        else:
            assert verify_weights(tmp_path, [15], train=tmp_path) == {15: digest(ck)}


def test_cannot_mix_menus_engines_or_checkpoints(tmp_path):
    cfg = dict(schema=13, weights="raw", act_list="seeded", panel="TIME1129_EVAL",
               rng_entropy=[21129, 2, "index"], max_episode=3000, search_gamma=None,
               policy_options=dict(commit_smith=True), host_sha256="host", actor_dll_sha256="dll",
               action_selection={"sample": [1., 1.]}, checkpoint_sha256="ck",
               runtime_sha256="rt", source={"actor": "code"}, seeds=1, block=1)
    for i in [3, 4]:
        folder = tmp_path / f"pair-20096-{i}"
        folder.mkdir()
        write(folder / "manifest.json", dict(cfg, seed_start=i, host_sha256=f"host{i}"))
        write(folder / f"sample-{i:07d}.json", dict(manifest=digest(folder / "manifest.json"),
                                                   mode="sample", rows=[row(i, False)]))
    assert len(load_blocks(tmp_path, 20096, "ck", 3, 1, 1)[1]) == 1
    with pytest.raises(ValueError, match="host_sha256"):
        load_blocks(tmp_path, 20096, "ck", 3, 2, 1)
    with pytest.raises(ValueError, match="Wrong panel"):
        load_blocks(tmp_path, 20096, "other", 3, 1, 1)
    with pytest.raises(ValueError, match="policy_options"):
        check_standard(dict(cfg, policy_options={}), "raw")
