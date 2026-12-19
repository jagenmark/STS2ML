"""Private fixture data is unnecessary. The example uses toy S14 combat decisions."""
import json
import sys
import pytest

import solver_distill as sd


def save(path, row):
    path.write_bytes(sd.canonical(dict(sha=sd.digest(row), row=row)))


@pytest.fixture
def sample(tmp_path):
    source = "S14_TRAIN_141_0_17"
    world = source + "_29"
    card = dict(id="CARD.A", cost=1, target_type="AnyEnemy", can_play=True)
    raw = dict(decision="combat_play", in_combat=True, round=1,
               runtime_identity=sd._IDENTITY, observation_version=2, pile_order="unordered",
               player=dict(hp=35, max_hp=70, deck=[card]), hand=[card],
               draw_pile=[dict(id="CARD.C"), dict(id="CARD.B")],
               enemies=[dict(id="MONSTER.A", hp=8, max_hp=12),
                        dict(id="MONSTER.B", hp=13, max_hp=15)],
               act1_search_support=dict(draw_knowledge_risks=[], supported=True),
               seed="private-runtime")
    cap = dict(id=world, history=[], raw=raw, save="private-save")
    key, _ = sd.project(cap)
    item = dict(id=world, source=source, split="train", opening=key, capture=sd.digest(cap))
    save(tmp_path / (world + ".json"), cap)
    save(tmp_path / "panel.json", [item])
    save(tmp_path / "held.json", [dict(source="private-eval", opening="b"*64)])
    draws = tmp_path / "draws"
    draws.mkdir()
    for i, action in enumerate([1, 0, 1, 2]):
        row = dict(index=i, world=world, verified=True, private_rng=True,
                   solver="CombatSolver v1.0.4", opening=key, planning=True,
                   entry_digest=sd.draw_id(sd.PLANNING, key, i),
                   trace=[[key, None, None, action, None], ["private-state", None, None, 0, None]],
                   alive=i != 0, hp=4 if i != 0 else 0, labels=["private-label"] * 2)
        save(draws / f"verified-{world}-{i:02}.json", row)
    return tmp_path, item, cap


def export(root):
    return sd.export(root, root / "targets.jsonl", 4, [root / "held.json"])


def test_soft_policy_keeps_ties_and_losses_without_private_inputs(sample):
    root, item, cap = sample
    assert export(root) == dict(rows=1, draws_per_root=4)
    path = root / "targets.jsonl"
    row = json.loads(path.read_bytes())
    assert set(row) == {"public", "menu", "policy"}
    assert row["policy"] == [.25, .50, .25]
    assert [r["kind"] for r in row["menu"]["records"]] == ["play_card", "play_card", "end_turn"]
    assert row["menu"]["refs"][0] != row["menu"]["refs"][1]
    assert row["menu"]["bindings"] == [None] * 3 and row["public"]["mode"] == 1
    assert "private" not in path.read_text() and item["source"] not in path.read_text()
    cap["raw"]["draw_pile"].reverse()
    assert sd.project(cap)[0] == item["opening"]
    with pytest.raises(FileExistsError):
        export(root)


def test_round_trip_public_collation(sample):
    pytest.importorskip("torch")
    sys.path.insert(0, str(sd.PPO))
    try:
        from schema14_tensor import build_vocab, collate_public
        root, _, _ = sample
        export(root)
        row = json.loads((root / "targets.jsonl").read_bytes())
        examples = [(row["public"], row["menu"])]
        batch = collate_public(examples, build_vocab(examples))
        assert not batch["macro"].item() and batch["mode"].item() == 1
        assert batch["refs"].shape == (len(row["policy"]), 2)
    finally:
        sys.path.pop(0)


@pytest.mark.parametrize("bad", ["reused", "held", "permuted", "unverified", "illegal", "bool",
                                  "wrong_key", "incomplete", "corrupt", "wrong_solver"])
def test_bad_draw_blocks_entire_export(sample, bad):
    root, item, _ = sample
    path = root / "draws" / f"verified-{item['id']}-03.json"
    r = sd.read(path)
    if bad == "reused":
        r["entry_digest"] = sd.draw_id(sd.PLANNING, r["opening"], 0)
    elif bad == "held":
        r["planning"] = False
        r["entry_digest"] = sd.draw_id(sd.EVAL, r["opening"], 3)
    elif bad == "permuted":
        r["index"] = 1
    elif bad == "unverified":
        r["verified"] = False
    elif bad == "wrong_solver":
        r["solver"] = "other"
    elif bad in ("illegal", "bool"):
        r["trace"][0][3] = 3 if bad == "illegal" else True
    elif bad == "wrong_key":
        r["trace"][0][0] = "0"*64
    elif bad == "incomplete":
        r["labels"].pop()
    save(path, r)
    if bad == "corrupt":
        path.write_bytes(path.read_bytes().replace(b"private-label", b"changed"))
    with pytest.raises(ValueError):
        export(root)
    assert not (root / "targets.jsonl").exists()


@pytest.mark.parametrize("bad", ["eval", "split", "same_opening", "same_game", "twice", "too_few"])
def test_no_split_leakage_or_incomplete_panels(sample, bad):
    root, item, _ = sample
    if bad in ("eval", "split"):
        changed = dict(source="S14_EVAL_0000001") if bad == "eval" else dict(split="search")
        save(root / "panel.json", [dict(item, **changed)])
    elif bad in ("same_opening", "same_game"):
        changed = dict(source="other") if bad == "same_opening" else dict(opening="a"*64)
        save(root / "held.json", [dict(item, **changed)])
    elif bad == "twice":
        save(root / "panel.json", [item, item])
    with pytest.raises(ValueError):
        sd.export(root, root / "targets.jsonl", 3 if bad == "too_few" else 4, [root / "held.json"])
    assert not (root / "targets.jsonl").exists()


def test_menu_change_or_draw_risk_blocks_projection(sample):
    root, item, cap = sample
    cap["raw"]["enemies"].reverse()
    item["capture"] = sd.digest(cap)
    save(root / (item["id"]+".json"), cap)
    with pytest.raises(ValueError, match="menu"):
        sd.opening(root, item)
    cap["raw"]["act1_search_support"]["draw_knowledge_risks"] = ["revealed"]
    with pytest.raises(ValueError, match="sensitive"):
        sd.project(cap)
