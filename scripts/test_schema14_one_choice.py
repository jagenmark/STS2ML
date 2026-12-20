from types import SimpleNamespace

import pytest

import schema14_one_choice as c


def reward(cards, deck, *, room="Monster"):
    player = dict(deck=[dict(id="CARD." + name) for name in deck], deck_size=len(deck))
    actions = [SimpleNamespace(kind="select_card_reward", args={"card_index": i}) for i in range(len(cards))]
    actions.append(SimpleNamespace(kind="skip_card_reward", args={}))
    return SimpleNamespace(actions=actions, state=dict(
        context=dict(act=2, room_type=room), decision="card_reward", player=player,
        cards=[dict(id="CARD." + name) for name in cards]))


def test_confirm_live_deck_and_do_not_chain_interventions():
    prior = set()
    pool = {"ACROBATICS", "TACTICIAN", "REFLEX", "BURST", "A", "B"}
    first = reward(["ACROBATICS", "A", "B"], [])
    assert not c.observe(first, 0, pool, prior)
    assert prior == {"ACROBATICS"}
    later = reward(["TACTICIAN", "REFLEX", "BURST"], ["ACROBATICS"])
    triggers = c.observe(later, 3, pool, prior)
    assert set(triggers) == {"TACTICIAN", "REFLEX"}
    assert triggers["REFLEX"][1:] == (1, ["ACROBATICS"])
    assert triggers["TACTICIAN"][1:] == (0, ["ACROBATICS"])
    assert prior == {"ACROBATICS"}
    # If the enabler was removed the original skip must stand.
    later.state["player"].update(deck=[], deck_size=0)
    assert c.observe(later, 3, pool, prior)["REFLEX"][1:] == (3, [])
    later.state["player"]["deck_size"] = 1
    with pytest.raises(ValueError, match="Incomplete current"):
        c.observe(later, 3, pool, prior)


def test_reward_filters_and_missing_prior_pick():
    pool = {"DEADLY_POISON", "BURST", "TACTICIAN", "B"}
    prior = {"DEADLY_POISON"}
    frame = reward(["BURST", "B", "TACTICIAN"], list(prior))
    assert set(c.observe(frame, 3, pool, prior)) == {"BURST"}
    assert not c.observe(frame, 3, pool, set())
    assert not c.observe(frame, 3, pool - {"B"}, prior)
    frame.state["context"]["room_type"] = "Event"
    assert not c.observe(frame, 3, pool, prior)
    assert not c.observe(reward(["BURST", "B", "B"], list(prior)), 3, pool, prior)


def test_keep_first_legal_slot_only_for_potion_event():
    state = dict(decision="event_choice", context=dict(act=1, floor=8), event_id=c.POTIONS)
    frame = SimpleNamespace(state=state, actions=[SimpleNamespace(kind="choose_option")] * 2)
    assert c.observe(frame, 1, set(), set())["POTION_FIRST"] == (
        dict(act=1, floor=8, position=1, size=2), 0, [])
    state["event_id"] = "EVENT.OTHER"
    assert not c.observe(frame, 1, set(), set())


def test_each_rule_keeps_the_whole_denominator_and_noop_is_checked():
    def row(i, finished):
        return dict(receipt=dict(win=finished, seed=i, step_limit=False), final=str(finished),
                    fights=[{}, {}] if finished else [])
    base = [row(i, i == 1) for i in range(192)]
    found = {i: {"BURST": {}} for i in range(3)}
    cases = {i: dict(baseline=base[i], rows={"BURST": row(i, i == 0)},
                     splits={"BURST": dict(marker={}, proof="z"*64, alternate=int(i != 2), chosen=0)})
             for i in range(3)}
    data = c.summarize(found, cases, base)["BURST"]
    assert data["eligible"] == 3 and data["changed"] == 2
    assert data["panel"]["n"] == 192 and data["panel"]["lost"] == data["panel"]["gained"] == 1
    cases[2]["rows"]["BURST"] = row(2, True)
    with pytest.raises(ValueError, match="Unmodified action"):
        c.summarize(found, cases, base)
