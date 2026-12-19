"""Inventory-only public EMA diagnostics, with no simulator or GPU."""
import json
from types import SimpleNamespace
import pytest
from schema14_valuation import archive, capture, contrasts, intervene
from schema14_public import encode_public


def test_macro_scores_unpacks_distinct_value_and_continuation():
    from schema14_valuation import macro_scores
    def public_values(ctx, mask):
        assert len(ctx) == 1 and mask == [True]
        return SimpleNamespace(item=lambda: ctx[0]), None
    critic = SimpleNamespace(public_values=public_values)
    assert macro_scores(critic, [0.2, 0.3], [True, True]) == [0.2, 0.3]
    with pytest.raises(ValueError, match="lengths"):
        macro_scores(critic, [0.2], [])


def fixture():
    player = dict(hp=30, max_hp=60, deck=[], deck_size=0, relics=[dict(id="R")],
                  potions=[dict(id="P", index=2)], potion_slots=[2])
    return dict(player=player, decision="card_reward", cards=[dict(id="A")], context={})


def test_inventory_replays_curse_marker_only_for_enabled_checkpoints():
    from schema14_valuation import inventory_public
    sample = dict(probe_menu={})
    state = fixture()
    changed = intervene(state, "card", dict(id="CARD.SHAME", type="Curse"))
    for probe, enabled, expected in ((state, True, []), (changed, True, ["permanent_removable"]),
                                     (changed, False, [])):
        rows = inventory_public(sample, probe, curses=enabled)["records"]
        assert [r["curse_persistence"] for r in rows if "curse_persistence" in r] == expected


def test_project_inventory_without_mutating_the_panel():
    state = fixture()
    before = json.dumps(state)
    assert intervene(state, "relic", {"id": "R"}) is None
    changed = intervene(state, "card", dict(id="A", upgrades=1))
    assert changed["player"]["deck_size"] == 1
    assert encode_public(changed)["macro"]
    assert json.dumps(state) == before


def test_matched_belt_capacity_baselines_and_duplicate_relics():
    states = [fixture(), fixture()]
    states[1]["player"].update(relics=[], potion_slots=[-1, 2])
    def value(p):
        return (sum(1 + c["upgrades"] for c in p["deck"]) + 4*len(p["relics"])
                + 8*len(p["potions"]) + 100*len(p["potion_slots"]))
    samples = [dict(state=s, act=i+1, phase="card_reward", seed=str(i),
                    base_macro_value=value(s["player"])) for i, s in enumerate(states)]
    def infer(rows):
        return [value(s["player"]) for _, s in rows]
    items = [("card", "deck", dict(id="A", upgrades=k)) for k in (0, 1)]
    items.extend([("relic", "equipped", dict(id="R")), ("potion", "belt", dict(id="P"))])
    def run():
        return contrasts(samples, items, lambda item: item["id"], infer, lambda: None)
    data = run()
    assert [r["delta_v"] for r in data["card_values"]] == [2, 1]
    assert data["card_values"][0]["name"] == "A+"
    assert data["relic_values"][0]["base_n"] == 1
    assert data["relic_values"][0]["by_act"]["2"]["delta_v"] == 4
    assert data["potion_values"][0]["delta_v"] == 8
    assert data["potion_valuation"]["extra_slot_states"] == 1
    assert states[0]["player"]["potion_slots"] == [2]
    samples[0]["base_macro_value"] += 1
    with pytest.raises(ValueError, match="baseline mismatch"):
        run()


def test_capture_immutable_and_bounded():
    state = fixture()
    state["context"]["act"] = 1
    frame = SimpleNamespace(state=state, actions=(), steps=0)
    t = SimpleNamespace(samples={}, sample_rank=lambda seed, act, step, s: ((act, s["decision"], step), str(step)))
    trace = SimpleNamespace(t=t, seed="s")
    capture(trace, frame, 1)
    frame.steps = 1
    state["player"]["hp"] = 0
    capture(trace, frame, 2)
    sample, = t.samples.values()
    assert sample["base_macro_value"] == 1 and sample["state"]["player"]["hp"] == 30


def test_backfill_requires_original_modes(tmp_path):
    for suffix in ("", "-greedy"):
        folder = tmp_path / "ema-eval" / ("v4096" + suffix)
        folder.mkdir(parents=True)
        (folder / "receipts.json").write_text(json.dumps([{"act": 1}, {"act": 3}]))
        path = tmp_path / ("ema-eval-v4096" + suffix + ".json")
        path.write_text(json.dumps(dict(schema=14, checkpoint="v4096", weights="ema", seeds=2,
                                        policy="greedy" if suffix else "sampled")))
    assert archive(tmp_path, 4096, 2)["greedy"]["indices"] == {0, 1}
    with pytest.raises(ValueError):
        archive(tmp_path, 4096, 192)
