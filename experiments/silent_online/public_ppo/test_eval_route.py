from types import SimpleNamespace

from eval_route import EvalRoute, attach_choices
from eval_macro_choices import MacroChoices


def test_macro_potion_use_does_not_consume_a_map_or_card_choice():
    route = EvalRoute()
    ctx = dict(act=1, floor=1, act_name="Overgrowth", room_type="Monster")
    node = dict(row=1, col=1, type="Monster")
    view = dict(context=ctx, decision="map_select", map_rows=[[dict(node, children=[])]],
                choices=[node], map_boss=dict(row=16, col=3),
                player=dict(hp=34, max_hp=70, gold=99, potions=[dict(id="POTION.FRUIT_JUICE")]))
    route.observe_opening(dict(view, decision="event_choice"))
    move = SimpleNamespace(kind="select_map_node", args=dict(row=1, col=1))
    use = SimpleNamespace(kind="use_potion", args=dict(potion_index=0))
    route.enter(view, [move, use], [0.8, 0.2], use)
    assert not route.acts
    route.enter(view, [move, use], [0.8, 0.2], move)
    assert route.acts[1]["visits"][0]["next"]["options"] == [dict(node="1,1", p=0.8)]
    assert route.acts[1]["visits"][0]["next"]["non_route_probability"] == 0.2
    reward = dict(view, decision="card_reward", cards=[])
    route.after(reward, use, dict(reward, player=dict(view["player"], potions=[])))
    assert not route.visit["actions"] and route.visit["inventory"][-1]["potions"] == []


def test_unknown_room_keeps_its_map_symbol_and_separates_combat_from_room_hp():
    route = EvalRoute()
    ctx = dict(act=1, floor=1, act_name="Overgrowth", room_type="Event")
    start = dict(context=ctx, decision="event_choice", event_name="Neow", event_id="EVENT.NEOW",
                 player=dict(hp=56, gold=99, potions=[]), options=[dict(title="Golden Pearl")])
    route.observe_opening(start)
    point = dict(row=1, col=2, type="Unknown")
    view = dict(context=ctx, decision="map_select", map_rows=[[dict(point, children=[])]],
                choices=[point], map_boss=dict(row=16, col=3),
                player=dict(hp=56, max_hp=70, gold=200, potions=[dict(id="POTION.FIRE", name="Fire Potion")]))
    route.after(start, SimpleNamespace(kind="choose_option", args=dict(option_index=0)), view)
    action = SimpleNamespace(kind="select_map_node", args=dict(row=1, col=2))
    route.enter(view, [action], [1.0], action)
    fight = dict(context=dict(ctx, floor=2, room_type="Monster"), decision="combat_play", player=view["player"])
    route.after(view, action, fight)
    after = dict(fight, decision="map_select", player=dict(hp=52, gold=200, potions=[]))
    route.after(fight, SimpleNamespace(kind="end_turn", args={}), after)
    act = route.export(SimpleNamespace(encounters=[
        dict(act=1, floor=2, name="Nibbit", start_hp=56, end_hp=49)]))[1]
    opening, visit = act["visits"]
    assert act["nodes"]["0,3"]["children"] == ["1,2"]
    assert act["nodes"]["1,2"]["type"] == "Unknown"
    assert opening["actions"] == ["Golden Pearl"]
    assert opening["inventory"] == [dict(gold=99, potions=[]), dict(gold=200, potions=["Fire Potion"])]
    assert visit["inventory"] == [opening["inventory"][-1], dict(gold=200, potions=[])]
    assert opening["next"]["options"] == [dict(node="1,2", p=1.0)]
    assert (visit["hp_in"], visit["hp_out"], visit["fights"][0]["end_hp"]) == (56, 52, 49)


def test_archived_event_alternatives_preserve_observed_delta_only_for_chosen_option():
    act = dict(visits=[dict(floor=1, actions=["Golden Pearl"], event_id="EVENT.NEOW")])
    event = dict(id="EVENT.NEOW", act=1, ancient=True, options={"a": "Golden Pearl", "b": "Silken Tress"},
                 offered=["a", "b"], chosen=["a"], option_deltas=[["a", -0.058]])
    attach_choices({"1": act}, dict(events=[event], rest_site=[], card_reward=[]))
    chosen, other = act["visits"][0]["decisions"][0]["options"]
    assert chosen["chosen"] and chosen["observed"] == [-0.058]
    assert not other["chosen"] and other["observed"] == []


def test_macro_menus_preserve_sampled_option_and_each_successive_decision():
    recorder = MacroChoices()
    room = {}
    shop = dict(decision="shop", card_removal_cost=75)
    actions = [SimpleNamespace(kind=k, args={}) for k in ("remove_card", "leave_room")]
    for selected, value, after in [(0, 0.7, 0.6), (0, 0.7, 0.6), (1, 0.6, None)]:
        recorder.record(room, shop, actions, [0.2, 0.8], selected, value, None)
        recorder.finish(after)
    assert len(recorder.menus) == 1
    assert recorder.menus[0]["options"][0]["price"] == 75
    assert room["steps"] == [dict(menu=0, pick=0, p=[0.2, 0.8], delta=-0.1, count=2),
                             dict(menu=0, pick=1, p=[0.2, 0.8])]


def test_auto_room_tracks_relic_gains_without_inventing_a_choice():
    route = EvalRoute()
    route.visit = dict(inventory=[dict(gold=161, potions=[])], actions=[])
    player = dict(hp=48, gold=161, potions=[], relics=[dict(id="R", counter=2)])
    before = dict(context=dict(act=1, floor=7), decision="map_select", player=player)
    after = dict(before, context=dict(act=1, floor=8, room_type="Map"),
                 player=dict(player, gold=197, relics=[dict(id="R", counter=1),
                                                        dict(id="G", name="Game Piece")]))
    route.after(before, SimpleNamespace(kind="select_map_node"), after)
    assert route.visit["automatic"] and not route.visit["actions"]
    assert route.visit["relic_changes"] == [dict(change="added", id="G", name="Game Piece")]
    assert route.visit["inventory"][-1]["gold"] == 197


def test_silver_crucible_requires_first_confirmed_treasure_and_no_gold():
    player = dict(relics=[dict(id="RELIC.SILVER_CRUCIBLE")])
    marker = [b"[SIM] Treasure room - collecting rewards"]
    for gain in (0, 36):
        route = EvalRoute()
        route.visit = dict(room="Map", automatic=True, inventory=[dict(gold=147), dict(gold=147 + gain)])
        route.observe_treasure([b"[SIM] Moving to map coord (1,4)"], player)
        assert route.visit["room"] == "Map" and not route.treasure_seen
        route.observe_treasure(marker, player)
        assert route.visit["room"] == "Treasure"
        assert ("empty_chest" in route.visit) == (gain == 0)
        route.visit = dict(automatic=True, inventory=[dict(gold=147)])
        route.observe_treasure(marker, player)
        assert "empty_chest" not in route.visit
