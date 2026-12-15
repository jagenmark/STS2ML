"""Public projection parity and exact binding checks, no live engine."""
from copy import deepcopy
import pytest

from schema14_actions import encode_actions
from schema14_env import Lane
from schema14_macro import MapMemory, graph, routes, rest_info, vocabulary
from schema14_public import encode_public
from test_schema14_env import Host, state


def node(row, col, kind, *children):
    return dict(row=row, col=col, type=kind, children=[dict(row=row+1, col=k) for k in children])


def fork():
    root = node(1, 0, "Unknown", 0, 1)
    return state("map_select", choices=[root], map_rows=[
        [root], [node(2, 0, "RestSite", 0), node(2, 1, "Elite", 1)],
        [node(3, 0, "Elite", 0), node(3, 1, "Elite", 0)],
        [node(4, 0, "Shop", 0)]], map_boss=node(5, 0, "Boss"))


def test_route_vector():
    rows, reach = routes(graph(fork()), [(1, 0), (2, 1)], False)
    f = rows[1, 0]
    assert len(f) == 20
    assert list(f.values()) == pytest.approx([4, 1.5849625, 0, 2, 1, 1, 1, 0, 1, 0, 1, 1,
                                             -1, 1, 0, -1, 2, 4, 0, 0])
    assert len(reach[4, 0]) == 2 and len(reach[3, 0]) == 1
    assert rows[2, 1]["route.all_covered"] == -1
    assert rows[2, 1]["route.fights_to_fire"] == 2
    assert routes(graph(fork()), [(3, 0)], True)[0][3, 0]["route.all_covered"] == 1


def fire(*ids):
    s = state("rest_site", room="RestSite", options=[dict(index=2, option_id="HEAL"),
                                                       dict(index=5, option_id="SMITH")])
    s["player"].update(hp=70, relics=[dict(id="RELIC."+i) for i in ids])
    return s


def project(lane):
    frame = lane.frame
    public = encode_public(frame.state)
    menu = encode_actions(frame.state, frame.actions, public)
    return public, lane.macro_memory.project(frame.state, public, menu)


@pytest.mark.parametrize("relic", ["DREAM_CATCHER", "TINY_MAILBOX", "STONE_HUMIDIFIER", "REGAL_PILLOW"])
def test_fire_with_relic(relic):
    s = fire(relic)
    lane = Lane(Host(s))
    lane.macro_enabled = True
    frame = lane.reset("seed")
    public, menu = project(lane)
    assert len(menu["bindings"]) == (1 if relic == "REGAL_PILLOW" else 2)
    assert menu["bindings"][-1] is frame.actions[1]
    assert menu["refs"][-1][0] == public["refs"]["option", 5]
    assert len(frame.actions) == 2


def test_rest_saturation_and_no_smith():
    s = fire("PANTOGRAPH", "BLOOD_VIAL", "REGAL_PILLOW")
    s["player"].update(hp=65, deck=[dict(upgrades=0, max_upgrades=1), dict(upgrades=1, max_upgrades=1)])
    s["player"]["relics"][0]["status"] = "Active"
    assert rest_info(s["player"]) == pytest.approx({"rest.actual": 5/70, "rest.nominal": 36/70,
        "rest.upcoming": 27/70, "rest.marginal": 0, "rest.upgradeable": .5, "rest.extras": 0})
    s = fire()
    s["options"][1]["is_enabled"] = False
    lane = Lane(Host(s))
    lane.macro_enabled = True
    lane.reset("s")
    assert project(lane)[1]["bindings"][0].args["option_index"] == 2


def test_replay_and_unknown():
    s = fork()
    lane = Lane(Host(s, fire()))
    lane.macro_enabled = True
    frame = lane.reset("s")
    public, menu = project(lane)
    row = public["records"][public["refs"]["map", 1, 0]]
    assert row["odds.Monster"] == .1 and row["odds.Shop"] == .03
    lane.step(frame.actions[0])
    expected = project(lane)
    assert len([r for r in expected[0]["records"] if "route.covered" in r]) == 2
    assert len(expected[1]["bindings"]) == 1
    snapshot = lane.snapshot()
    lane.restore(snapshot)
    assert project(lane) == expected
    assert lane.snapshot() == snapshot


def test_history_modifiers_and_reset():
    s = fork()
    lane = Lane(Host(s, state("event_choice", room="Event", options=[dict(option_id="HEAL")])))
    lane.macro_enabled = True
    lane.reset("s")
    lane.step(lane.frame.actions[0])
    m = lane.macro_memory
    def odds():
        public = encode_public(s)
        m.project(s, public, {})
        return public["records"][public["refs"]["map", 1, 0]]
    assert odds()["odds.Monster"] == .2
    m.shop = True
    assert odds()["odds.Shop"] == 0
    s["player"]["relics"] = [dict(id="RELIC.JUZU_BRACELET")]
    assert odds()["odds.Monster"] == 0
    s["context"]["act"] = 2
    s["player"]["relics"] = []
    assert odds()["odds.Monster"] == .1
    s["player"]["deck"] = [dict(id="CARD.DOWSING")]
    assert "odds.Monster" not in odds()


def test_versioned_terms():
    from schema14_vocab import build_public_vocab
    from schema14_packed import Encoder
    vocab, info = vocabulary()
    assert len(vocab) == info["size"]
    assert build_public_vocab().items() <= vocab.items()
    enc = Encoder(vocab)
    for s in (fork(), fire()):
        lane = Lane(Host(deepcopy(s)))
        lane.macro_enabled = True
        lane.reset("s")
        enc(*project(lane))


def test_archived_route_coverage():
    import json
    from pathlib import Path
    from schema14_env import legal_actions
    from schema14_packed import Encoder
    root = Path(__file__).resolve().parents[3] / "artifacts/public-ppo-schema13-v114-main/ema-eval"
    enc = Encoder(vocabulary()[0])
    maps = roots = unknown = 0
    for v in (27696, 21293, 20630, 19903):
        path = root / f"v{v}/macro-states.json"
        if not path.exists():
            pytest.skip("Optional historical fixtures")
        for entry in json.loads(path.read_bytes()):
            s = entry["state"]
            if s["decision"] != "map_select":
                continue
            pub = encode_public(s)
            menu = MapMemory().project(s, pub, encode_actions(s, legal_actions(s), pub))
            enc(pub, menu)
            maps += 1
            for n in s["choices"]:
                row = pub["records"][pub["refs"]["map", n["row"], n["col"]]]
                assert "route.covered" in row
                roots += 1
                if n["type"] == "Unknown":
                    assert "odds.Event" in row
                    unknown += 1
    assert (maps, roots, unknown) == (340, 508, 99)
