"""Audit what the EMA actor actually saw, not just whether it chose to cancel."""

import json

import pytest

from check_smith_ema import audit, check_game
from policy_pilot import digest


def fixture(original=False):
    first = [dict(kind="choose_option", id=k) for k in ("HEAL", "SMITH")]
    picks = [dict(kind="select_cards", args=dict(indices=str(i)), id="CARD.STRIKE") for i in range(2)]
    if original:
        picks.append(dict(kind="skip_select", args={}))
    menus = [dict(phase="rest_site", options=first), dict(phase="card_select", purpose="smith", options=picks)]
    steps = [dict(menu=0, pick=1, p=[.1, .9]), dict(menu=1, pick=1, p=[.4, .5, .1] if original else [.4, .6])]
    visit = dict(room="RestSite", floor=2, steps=steps)
    route = dict(menus=menus, acts={"1": dict(visits=[visit])}, receipt=dict(status="terminal", act=1, act_floor=2))
    host = dict(rest_site=[dict(act=1, floor=2, offered=["HEAL", "SMITH"], chosen="SMITH")],
                smith=[dict(act=1, floor=2, max_select=1,
                            cards=[dict(index=i, id="CARD.STRIKE", picked=i == 1) for i in range(2)])])
    return route, host


def test_unused_cancel_option_is_also_detected():
    route, host = fixture(True)
    result = check_game(route, host, False)
    assert result["cancel_offered"] == result["upgraded"] == 1
    assert result["cancelled"] == 0
    with pytest.raises(ValueError, match="cancellation"):
        check_game(route, host, True)
    route["acts"]["1"]["visits"][0]["steps"][-1]["pick"] = 2
    host["smith"][0]["cards"][1]["picked"] = False
    assert check_game(route, host, False)["cancelled"] == 1


def test_duplicate_cards_need_matching_selection_indices_and_picks():
    route, host = fixture()
    assert check_game(route, host, True)["checked_card_options"] == 2
    host["smith"][0]["cards"].reverse()
    with pytest.raises(ValueError, match="card identity"):
        check_game(route, host, True)
    host["smith"][0]["cards"].reverse()
    route["acts"]["1"]["visits"][0]["steps"][1]["pick"] = 0
    with pytest.raises(ValueError, match="Selected upgrade"):
        check_game(route, host, True)


def test_cut_after_smith_is_not_a_cancellation_or_a_success():
    route, host = fixture()
    route["acts"]["1"]["visits"][0]["steps"].pop()
    for c in host["smith"][0]["cards"]:
        c["picked"] = None
    with pytest.raises(ValueError, match="follow-up"):
        check_game(route, host, True)
    route["receipt"]["status"] = "step_limit"
    result = check_game(route, host, True)
    assert result["capped_before_selection"] == 1
    assert result["cancelled"] == result["upgraded"] == result["cancel_offered"] == 0


def test_check_menu_coverage_and_probabilities_and_exclude_events():
    route, host = fixture()
    visits = route["acts"]["1"]["visits"]
    visits.insert(0, dict(room="Event", steps=[dict(menu=1, pick=0)]))
    assert check_game(route, host, True)["visits"] == 1
    host["rest_site"][0]["offered"].reverse()
    with pytest.raises(ValueError, match="Rest menu"):
        check_game(route, host, True)
    host["rest_site"][0]["offered"].reverse()
    visits[1]["steps"][0]["count"] = 2
    with pytest.raises(ValueError, match="smith menu"):
        check_game(route, host, True)
    visits[1]["steps"][0]["p"] = [1.]
    with pytest.raises(ValueError, match="probabilities"):
        check_game(route, host, True)


def test_mixed_panels_are_rejected_even_with_matching_totals(tmp_path):
    root = tmp_path / "v20"
    (root / "routes").mkdir(parents=True)
    ck = tmp_path / "v20.npz"
    ck.write_bytes(b"frozen")
    config = dict(schema=13, weights="ema", act_list="seeded", seeds=192, seed_start=0,
                  panel="TIME1129_EVAL", rng_entropy=[21129, 2, "index"], max_episode=3000,
                  action_selection="sample", search_gamma=None, long_diagnostic=False,
                  policy_options={"commit_smith": True}, checkpoint=ck.name, checkpoint_sha256=digest(ck),
                  host_sha256="host", actor_dll_sha256="dll")
    (root / "eval-protocol.json").write_text(json.dumps(config))
    rows, choices = [], {}
    for i in range(192):
        seed = f"TIME1129_EVAL_{i:07d}"
        route, choices[seed] = fixture()
        route.update(seed=seed, checkpoint="v20")
        route["receipt"].update(seed=seed, source=seed, start_floor=1, steps=50, win=False)
        rows.append(route["receipt"])
        path = root / "routes" / f"{seed}.json"
        path.write_text(json.dumps(route))
    (root / "receipts.json").write_text(json.dumps(rows))
    (root / "choices.json").write_text(json.dumps(choices))
    assert audit(root, committed=True, checkpoint=ck)["counts"]["upgraded"] == 192
    with pytest.raises(ValueError, match="configuration"):
        audit(root, committed=False)
    ck.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint contents"):
        audit(root, committed=True, checkpoint=ck)
    path.write_text(json.dumps(dict(route, checkpoint="v21")))
    with pytest.raises(ValueError, match="route identity"):
        audit(root, committed=True)
