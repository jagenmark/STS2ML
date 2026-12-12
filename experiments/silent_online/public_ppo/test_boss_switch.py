"""No game process is used by these paired late-boss policy controls."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from boss_report import (FACTORS, MODES, effects, fight_effects, menu_effects, menu_stats,
                         paired_resources, resources, summarize)
from boss_switch import (Trace, boss_number, check_row, input_sha, menu_comparison, paused_at, restore,
                         seed, variants)


def row(code, i, *, first=True, last=True, win=False):
    a = [12, 3*int(first), 2*int(last)]
    boss = {}
    for j in (1, 2):
        if a[j]:
            boss[str(j)] = dict(step=sum(a[:j]), prefix="b"*64, inputs="i"*64, rng="r"*64,
                                enemy=f"enemy{j}", hp=29, max_hp=71, potions=["p"], relics=["r"],
                                deck=[["x", 1], ["x", 0], ["y", 0]])
    floor = 16 if last else (15 if first else 11)
    return dict(seed=seed(i), source=seed(i), status="terminal", start_floor=1,
                act1_name="Overgrowth", act=3, a1=True, a2=True, steps=sum(a), floor=33+floor,
                act_floor=floor, floors=[17, 16, floor], win=win, path="p"*64,
                actions=a, multi=a, openings=boss, top_changed=[0, 0, 0],
                substituted=[n if code[j] != code[0] else 0 for j, n in enumerate(a)])


def test_parent_changed_only_at_the_intervention():
    seen = set()
    for prefix in "AB":
        for name, parent, j in variants(prefix):
            assert name[0] == prefix
            if parent:
                assert parent in seen and [k for k in range(3) if name[k] != parent[k]] == [j]
            else:
                assert j == 0 and name == prefix*3
            seen.add(name)
    assert seen == set(MODES)


def test_no_boss_no_rerun():
    old = {seed(1): row("AAA", 1, last=False), seed(2): row("AAA", 2)}
    played = {seed(2): row("AAB", 2, win=True)}
    both = restore("AAB", "AAA", 2, [1, 2], old, played)
    assert both[seed(1)] is old[seed(1)] and both[seed(2)]["win"]
    with pytest.raises(ValueError, match="redundant"):
        restore("AAB", "AAA", 2, [1, 2], old, {})
    with pytest.raises(ValueError, match="redundant"):
        restore("AAB", "AAA", 2, [1, 2], old, dict(played, **{seed(1): row("AAB", 1, last=False)}))


@pytest.mark.parametrize("field", ["prefix", "inputs", "rng", "hp", "deck", "enemy", "potions", "step"])
def test_any_opener_change_fails(field):
    old = {seed(0): row("AAA", 0)}
    new = {seed(0): row("ABA", 0)}
    new[seed(0)]["openings"]["1"][field] = "changed"
    with pytest.raises(ValueError, match="Different entry"):
        restore("ABA", "AAA", 1, [0], old, new)


def test_no_missing_choices_or_policy_override_outside_combat():
    check_row(row("ABB", 1), "ABB", 1)
    for wrong in ("AAA", "ABA", "AAB"):
        with pytest.raises(ValueError):
            check_row(row(wrong, 1), "ABB", 1)
    x = row("ABB", 2)
    x["substituted"][0] += 1
    with pytest.raises(ValueError, match="coverage"):
        check_row(x, "ABB", 2)


def test_selector_follows_the_combat_flag_not_the_prompt_label():
    ep = SimpleNamespace(act=3, floors=[17, 16, 15], rng=np.random.default_rng(42))
    a = SimpleNamespace(kind="choose", args={})
    game = SimpleNamespace(phase="card_select", progress=lambda: (3, 15, "Boss"),
                           current_row=lambda: 1, _pending=(None, [a, a]))
    seen = Trace()
    seen.openings["1"] = {}
    p = np.array([1., 0.])
    assert seen.select(ep, game, p, False, "ABA", lambda r: p[::-1]) == 0
    assert seen.select(ep, game, p, True, "ABA", lambda r: p[::-1]) == 1
    assert seen.substituted == [0, 1, 0]
    ep.floors[2] = 16
    assert boss_number(ep, True) == 2 and boss_number(ep, False) == 0
    ep.act = 2
    assert boss_number(ep, True) == 0


def test_fingerprint_covers_boundaries_menu_order_and_priors():
    def code(state=b"s", actions=(b"a", b"b"), prior=0.):
        return input_sha((state, list(actions), np.array([prior], dtype=np.float32)))
    assert len({code(), code(b"sa", (b"", b"b")), code(actions=(b"b", b"a")), code(prior=.01)}) == 4


def test_contrast_splits_a_three_way_interaction_and_preserves_matching():
    wins = np.array([[int(k == "BBB") for k in MODES]]*3)
    out = effects(wins, draws=30)
    assert out["total"]["delta"] == 1.
    assert out["before"]["delta"] == out["late"]["delta"] == .5
    for name in FACTORS:
        assert out[name]["delta"] == pytest.approx(1/3)
    same = effects(np.array([[0]*8, [1]*8, [0]*8]), draws=50)
    for q in same.values():
        np.testing.assert_allclose(q["bootstrap95"], [0., 0.], atol=1e-14)


@pytest.mark.parametrize("factor", range(3))
def test_isolates_a_single_domain_and_direction(factor):
    games = [{k: row(k, i, win=k[factor] == "A") for k in MODES} for i in range(5)]
    out = summarize(games, draws=32)
    assert out["full"]["lost"] == 5 and out["full"]["gained"] == 0
    assert out["effects"][FACTORS[factor]]["delta"] == pytest.approx(-1)
    assert out["effects"]["before_minus_late"]["delta"] == (-1. if factor == 0 else 1.)
    assert out["fights"]["AAA-ABA"]["enemy_clear"]["enemy1"]["old"] == 5
    assert out["fights"]["AAA-AAB"]["enemy_clear"]["enemy2"]["lost"] == (5 if factor == 2 else 0)
    for j in range(3):
        if j != factor:
            assert out["effects"][FACTORS[j]]["delta"] == pytest.approx(0., abs=1e-10)
    assert out["fights"]["AAA-AAB"]["win"]["lost"] == (5 if factor == 2 else 0)


def test_missing_replay_cannot_contribute_a_win_or_different_action():
    d = {k: [row(k, 0, first=False, last=False)] for k in MODES}
    assert not fight_effects(d)
    d["ABB"][0]["path"] = "3"*64
    with pytest.raises(ValueError, match="Different result"):
        fight_effects(d)
    r = deepcopy(row("AAA", 0)["openings"]["1"])
    result = resources([r, dict(r, deck=None)])
    assert result["decks"] == 1 and result["cards"] == 3 and result["upgrades"] == 1
    assert result["decks_with_card"] == {"x": 1, "y": 1}


def test_last_boss_resources_require_two_playable_entries_against_the_same_enemy():
    a = row("AAA", 1)
    b = row("ABA", 1)
    b["openings"]["2"].update(hp=35, potions=[])
    mismatch = deepcopy(b)
    mismatch["openings"]["2"].update(enemy="other")
    drop = [(a, mismatch), (row("AAA", 1, last=False), b)]
    assert paired_resources(drop) is None
    stats = paired_resources([*drop, (a, b)])
    assert stats["n"] == stats["potions"]["lower"] == stats["hp"]["higher"] == 1
    assert stats["potions"]["difference"] == -1.
    assert stats["hp"]["bootstrap95"] == [6., 6.]


def test_offers_use_the_exact_menu_and_keep_donor_and_player_in_the_same_order():
    ep = SimpleNamespace(act=2)
    items = [SimpleNamespace(kind="choose_option", args={"option_index": j}) for j in (1, 0)]
    state = dict(player=dict(hp=24, max_hp=72), options=[dict(option_id=s) for s in ("HEAL", "SMITH")])
    game = SimpleNamespace(phase="rest_site", _state=state, _pending=(None, items), current_row=lambda: "public")
    a, b = np.array([.8, .2]), np.array([.3, .7])
    first = menu_comparison(ep, game, a, 1, "A", lambda x: b if x == "public" else None)
    second = menu_comparison(ep, game, b, 1, "B", lambda x: a)
    assert first == second and first["scores"]["HEAL"] == [.2, .7] and first["selected"] == "HEAL"
    opts = {"AAA": [dict(seed="one", menus=[first, first])], "BBB": [dict(seed="two", menus=[second])]}
    report = menu_effects(opts)
    assert report["AAA"]["HEAL"]["low_hp"] is None
    assert report["AAA"]["HEAL"]["mid_hp"]["chosen"] == 2
    assert report["AAA"]["HEAL"]["all"]["difference"] == pytest.approx(.5)
    assert report["BBB"]["SMITH"]["act2"]["difference"] == pytest.approx(-.5)
    state["options"][0]["option_id"] = "LEAVE"
    assert menu_comparison(ep, game, a, 1, "A", None) is None
    game.phase = "card_reward"
    items[0].kind = "skip_card_reward"
    r = menu_comparison(ep, game, b, 1, "B", lambda x: a)
    assert r["scores"] == dict(skip_card_reward=[.8, .3])
    items[1].kind = "skip_card_reward"
    with pytest.raises(ValueError):
        menu_comparison(ep, game, b, 1, "B", lambda x: a)


def test_menu_sources_separate_composition_and_pair_seeds():
    from boss_report import menu_sources

    def game(seed, pairs):
        return dict(seed=seed, menus=[dict(scores={"SMITH": pair}) for pair in pairs])

    first = [game(1, [(.4, .2), (.8, .6)]), game(2, []), game(3, [(.6, .4)])]
    other = [game(1, []), game(2, [(.1, .2)]), game(3, [(.3, .4)])]
    effects = menu_sources({"AAA": first, "BBB": other})
    assert effects["HEAL"] is None
    item = effects["SMITH"]
    assert item["offers"] == [3, 2] and item["seeds"] == [2, 2] and item["shared_seeds"] == 1
    assert item["same_menu"]["difference"] == pytest.approx(-.05)
    assert item["composition"]["difference"] == pytest.approx(-.25)
    assert item["own"]["difference"] == pytest.approx(-.3)
    assert item["composition"]["cluster95"] is None
    with pytest.raises(ValueError, match="paired"):
        menu_sources({"AAA": first, "BBB": other[::-1]})


def test_menu_source_intervals_respect_covariance_and_repeated_offers():
    from boss_report import menu_sources

    old = [dict(seed=i, menus=[dict(scores={"HEAL": [.2 + .01*i, .4 + .01*i]})])
           for i in range(50)]
    new = [dict(seed=i, menus=[dict(scores={"HEAL": [.1 + .01*i, .2 + .01*i]})]*7)
           for i in range(50)]
    # Matched changes are constant despite wide variation across seeds.
    q = menu_sources({"AAA": old, "BBB": new})["HEAL"]
    assert q["offers"] == [50, 350]
    assert q["own"]["cluster95"] == pytest.approx([0., 0.])
    assert q["composition"]["cluster95"] == pytest.approx([-.15, -.15])
    assert q["same_menu"]["cluster95"] == pytest.approx([.15, .15])
    new[0]["menus"][0]["scores"]["HEAL"][1] = .8
    q = menu_sources({"AAA": old, "BBB": new})["HEAL"]
    assert q["own"]["cluster95"][0] < 0 < q["own"]["cluster95"][1]


def test_rest_intervals_keep_exact_hp_thresholds_both_probabilities_and_seed_counts():
    def rest(hp, act):
        return dict(act=act, hp=hp, max_hp=90, scores={"SMITH": [.5, .2], "HEAL": [.4, .55]},
                    selected="HEAL", changed=True, max_gap=.3)

    rewards = dict(rest(81, 3), scores={"skip_card_reward": [.3, .4]})
    a = [dict(seed=i, menus=[rest(h, 2) for h in (29, 30, 60, 80, 81, 89, 90)] + [rewards])
         for i in range(30)]
    b = [dict(seed=7, menus=[rest(89, 1), rest(90, 3)])]
    r = menu_effects({"AAA": a, "BBB": b})
    first, second = [r[k]["rest_by_act_hp"] for k in ("AAA", "BBB")]
    assert first["all"] == first["act2"]
    assert first["act3"]["near_full"]["SMITH"] is None
    counts = [v["SMITH"]["menus"] for v in first["all"].values()]
    assert counts == [30, 30, 60, 60, 30] and sum(counts) == r["AAA"]["SMITH"]["all"]["menus"]
    for key, delta in (("SMITH", -.3), ("HEAL", .15)):
        near = first["act2"]["near_full"][key]
        assert near["seeds"] == 30
        np.testing.assert_allclose(near["cluster95"], [delta, delta])
        assert second["act1"]["near_full"][key]["cluster95"] is None
        assert second["act3"]["full"][key]["menus"] == 1
        assert second["act1"]["full"][key] is None


def test_probe_intervals_cluster_identical_offers_by_game():
    records = [(i, dict(scores={"HEAL": [.4, .4+(i%3)*.1]}, selected="SMITH", changed=False))
               for i in range(60)]
    one, copies = [menu_stats(log, "HEAL") for log in (records, records*10)]
    assert copies["seeds"] == one["seeds"] == 60 and copies["menus"] == 600
    np.testing.assert_allclose(one["cluster95"], copies["cluster95"])
    assert one["cluster95"][0] < .1 < one["cluster95"][1]


def test_pause_guard_is_read_only_and_rejects_later_segments(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    stop, log = tmp_path / "STOP", tmp_path / "segments.jsonl"
    assert not paused_at(21618, train)
    stop.write_text("Manual pause requested")
    data = dict(reason="user", event="end", end_generation=21618, emergency=False, returncode=0)
    log.write_text(json.dumps(data))
    assert paused_at(21618, train) and not paused_at(21619, train)
    log.write_text(json.dumps(data)+"\n"+json.dumps({"event": "start"}))
    assert not paused_at(21618, train) and stop.read_text() == "Manual pause requested"
