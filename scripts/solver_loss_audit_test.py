"""Small offline fixtures for the paired boss and solver receipt audit."""
import json

import pytest

from solver_loss_audit import chains, changed, digest, outcomes


def chain(hp, win):
    row = dict(act3_boss1_clear=True, reached_a3_boss=True, win=win)
    first = dict(fights=[dict(start_hp=80, end_hp=hp, name="A")], hp_in=84,
                 next=dict(hp=hp, max_hp=80, potions=["Potion"]))
    second = dict(fights=[dict(start_hp=hp + 1, end_hp=int(win), name="B")],
                  inventory=[dict(potions=["Potion"])])
    return chains([row], [[first, second]])


def test_combat_hp_and_paired_changes():
    stats, before = chain(55, False)
    assert stats["deaths"] == {"B": 1}
    assert stats["second"]["cost_ge25"]["second_hp"] == 56
    after = chain(56, True)[1]
    result = changed(before, after)
    assert result["gained"] == result["second_hp_higher"] == result["cost_lower"] == 1
    assert result["belt_tied"] == 1
    after[0]["order"] = "B -> A"
    with pytest.raises(ValueError, match="order"):
        changed(before, after)


def test_reject_incomplete_boss_chain():
    row = dict(act3_boss1_clear=True, reached_a3_boss=True, win=True)
    with pytest.raises(ValueError, match="visits"):
        chains([row], [[]])


def test_progress_hash_skip_and_grouping(tmp_path):
    ids = ("anchor_sha256", "protocol_version", "rules", "mix", "gap_sha256")
    identity = dict.fromkeys(ids, "fixture")
    identity["k"] = 5
    report = dict(identity, ema_sha256="ema")
    rows = [dict(index=i, act_floor=15, greedy_alive=False,
                 start=dict(id=f"S14_EVAL_{i:07d}", loc=[3, 15])) for i in range(2)]
    tag = digest([identity, "ema", "fresh", digest(rows)])
    path = tmp_path / f"progress-v1-fresh-{tag}.json"
    skipped = {digest(rows[0]["start"]): {}}
    prefix = digest(rows[1]["start"]) + "/1/15/"
    result = {prefix + "greedy/0": False, prefix + "solver/0": False}
    result.update({prefix + f"sampled/{i}": i == 2 for i in range(1, 6)})
    payload = dict(results=result, skipped_openings=skipped, sha256=digest([result, skipped]))
    path.write_text(json.dumps(payload))
    got = list(outcomes(tmp_path, report, 1, rows, "fresh"))
    assert got == [(rows[1], False, [False, True, False, False, False])]
    result[prefix + "greedy/0"] = True
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="digest"):
        list(outcomes(tmp_path, report, 1, rows, "fresh"))
