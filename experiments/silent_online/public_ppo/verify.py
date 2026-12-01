"""Exercise the actual actor documents, shard packing, learner and frozen checkpoint."""

import copy
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from settings import REPO
import numpy as np
from numeric import (
    SCHEMA,
    candidate,
    CHUNK,
    collate,
    encode_fields,
    encode,
    infer_np,
    pack,
    public_board,
    unpack,
)


def torch_check(folder):
    import torch
    from ppo_learner import DeviceCollator
    from service import Net, load

    net = Net().cuda()
    with np.load(folder / "weights.npz") as w:
        load(net, dict(w))
    with np.load(folder / "rows.npz") as shard:
        xs = unpack(shard["x"], shard["xo"])
        acts = unpack(shard["a"], shard["ao"])
        offsets = shard["offsets"]
        rows = [(x, acts[a:b], shard["p"][a:b]) for x, a, b in zip(xs, offsets, offsets[1:])]
        with torch.no_grad():
            packed = DeviceCollator()(rows)
            from entity import layout

            if SCHEMA == 9:
                from attention import collate as layout

            for reference, actual in zip(
                (layout if SCHEMA >= 8 else collate)(rows), packed, strict=True
            ):
                np.testing.assert_array_equal(reference, actual.cpu().numpy(), strict=True)
            lp, v = net(*packed)
            if SCHEMA == 9:
                ids, fields, mask, addr = packed[-4:]
                assert (~mask).any()
                modified = fields.masked_fill(~mask[..., None], 100)
                altered = net(*packed[:-4], ids, modified, mask, addr)
                torch.testing.assert_close(altered[0], lp)
                torch.testing.assert_close(altered[1], v)
        err = max(
            np.abs(lp.cpu().numpy() - shard["logits"]).max(),
            np.abs(v.cpu().numpy() - shard["value"]).max(),
        )
        assert err < 1e-4, err
        return float(err)


def verify(checkpoint):
    from rollout import Rollout, legal_view, native, certified_host
    from history import PublicHistory
    from ppo_timed import replay_public, original_fields
    from root_signals import root_signals
    from types import SimpleNamespace

    rng = np.random.default_rng(413)
    fake = SimpleNamespace(_observation_digest=lambda: "verification")

    def row(s):
        board = dict(s, root_signals=root_signals(public_board(s)))
        acts = legal_view(fake, s, [], 0)
        result = encode_fields(board, acts)
        if SCHEMA >= 8:
            from numeric import candidate

            view = public_board(board)
            evidence = [view, *[json.loads(candidate(view, a)) for a in acts]]
            return (*result[:3], evidence)
        return result

    def decoded(r):
        if SCHEMA >= 8:
            return r[3]
        x, owners, *_ = collate([r])
        return [
            json.loads(
                np.rint(x[owners == i, :CHUNK] * 128).astype(np.uint8).tobytes().rstrip(b"\0")
            )
            for i in range(len(r[1]) + 1)
        ]

    with np.load(checkpoint) as w:
        w = dict(w)
    samples = []
    results = {}
    frames = []
    for path in sorted((REPO / "NIGHT/phantom-shiv-carry/ordinary/traces").glob("*-v92.json.gz")):
        with gzip.open(path) as f:
            frames.extend(json.load(f)["frames"])
        if any(
            s["decision"] == "card_select" and s["max_select"] >= 2 and len(s["cards"]) >= 2
            for s in frames
        ):
            break

    def select(phase, predicate=lambda s: True):
        return next(s for s in frames if s["decision"] == phase and predicate(s))

    def check(label, base, changed):
        a, b = row(base), row(changed)
        assert a[0] != b[0]
        observation, *choices = decoded(b)
        for k, v in public_board(changed).items():
            assert observation[k] == v, (label, k)
        if SCHEMA == 7:
            assert choices == [json.loads(c) for c in b[1]]
        samples.extend((a, b))
        va = float(infer_np(w, [a], with_value=True)[1][0])
        vb = float(infer_np(w, [b], with_value=True)[1][0])
        delta = (
            float(np.max(np.abs(infer_np(w, [a]) - infer_np(w, [b]))))
            if len(a[1]) == len(b[1])
            else None
        )
        if SCHEMA >= 8:
            assert vb != va or delta != 0, label
        results[label] = dict(changed_input=True, value_delta=vb - va, logit_delta=delta)
        return choices

    combat = select("combat_play", lambda s: bool(s["player_powers"]))
    for label, base, where in [
        ("player power stacks", combat, lambda s: s["player_powers"][0]),
        (
            "enemy power stacks",
            select("combat_play", lambda s: any(e["powers"] for e in s["enemies"])),
            lambda s: next(e["powers"][0] for e in s["enemies"] if e["powers"]),
        ),
    ]:
        t = copy.deepcopy(base)
        where(t)["amount"] += 1
        check(label, base, t)
    base = select(
        "combat_play",
        lambda s: len(s["enemies"]) >= 2 and s["enemies"][0]["powers"] != s["enemies"][1]["powers"],
    )
    t = copy.deepcopy(base)
    e1, e2 = t["enemies"][:2]
    e1["powers"], e2["powers"] = e2["powers"], e1["powers"]
    for _, args, bound in check("swap enemy power owners", base, t):
        if "target_index" in args:
            assert bound["target"] == next(
                e for e in t["enemies"] if e["index"] == args["target_index"]
            )
    base = select("combat_play", lambda s: len(s["draw_pile"]) > 0)
    t = copy.deepcopy(base)
    t["discard_pile"].append(t["draw_pile"].pop())
    t["draw_pile_count"] -= 1
    t["discard_pile_count"] += 1
    check("move draw to discard", base, t)
    t = copy.deepcopy(base)
    t["draw_pile"].reverse()
    assert row(base)[0] == row(t)[0]
    for phase in ("combat_play", "map_select"):
        base = select(phase, lambda s: s["player"]["potions"] and s["player"]["relics"])
        for label in (
            "deck upgrade",
            "relic counter zero",
            "relic counter absent",
            "potion identity",
            "potion slot",
            "deck copy 40",
        ):
            t = copy.deepcopy(base)
            player = t["player"]
            if label == "deck upgrade":
                player["deck"][0]["upgrades"] += 1
            if label == "relic counter zero":
                player["relics"][0]["counter"] = 0 if player["relics"][0]["counter"] != 0 else 1
            if label == "relic counter absent":
                del player["relics"][0]["counter"]
            if label == "potion identity":
                player["potions"][0]["id"] += "_probe"
            if label == "potion slot":
                player["potions"][0]["index"] = max(p["index"] for p in player["potions"]) + 1
            if label == "deck copy 40":
                player["deck"] *= 40
                player["deck_size"] = len(player["deck"])
                player["deck"][-1]["upgrades"] += 1
            check(phase + " " + label, base, t)
    base = select("card_select", lambda s: s["max_select"] >= 2 and len(s["cards"]) >= 2)
    for k, args, links in decoded(row(base))[1:]:
        if k == "select_cards":
            assert [c["index"] for c in links["selected"]] == list(
                map(int, args["indices"].split(","))
            )
    t = copy.deepcopy(base)
    t["cards"] = [dict(t["cards"][0], index=i) for i in range(32)]
    t.update(min_select=4, max_select=24)
    selected = []
    for i in range(32):
        choices = legal_view(fake, t, selected, i)
        pick = next(
            (a for a in choices if a.kind == ("include_card" if i % 2 else "omit_card")), choices[0]
        )
        assert json.loads(candidate(t, pick))[2]["card"]["index"] == i
        if pick.kind == "include_card":
            selected.append(i)
    assert native.selected_cards(t, selected).args["indices"] == ",".join(map(str, range(1, 32, 2)))
    base = select(
        "combat_play",
        lambda s: (
            len(s["enemies"]) > 1
            and any(
                c.get("can_play") and len(c.get("damage_by_target") or []) >= 2 for c in s["hand"]
            )
        ),
    )
    if SCHEMA == 9:
        from attention import collate as board_collate, context

        original = row(base)
        target_action = next(
            i
            for i, (_, args, _) in enumerate(decoded(original)[1:])
            if "card_index" in args and "target_index" in args
        )
        target_index = decoded(original)[1 + target_action][1]["target_index"]
        # Freeze root projections and action documents. Alter just the other enemy record.
        from entity import entities, NUMERIC_KEYS, SKETCH

        board = decoded(original)[0]
        ordinal = next(i for i, e in enumerate(board["enemies"]) if e["index"] != target_index)
        position = next(
            i for i, (key, _) in enumerate(entities(board)) if key == ("enemies", ordinal)
        )

        def representations(change):
            *_, ids, fields, mask, addr = board_collate([original])
            if change:
                fields[0, position, SKETCH + NUMERIC_KEYS.index("hp")] += 1
            return context(w, ids, fields, mask)[0, addr[0, target_action]]

        diff = abs(representations(False) - representations(True)).max(axis=1)
        assert np.all(diff > 1e-6), diff
        results["other enemy changes contextual card and target"] = diff.tolist()
        short = row(select("card_reward"))
        packed = board_collate([short, original])
        ids, fields, mask, _ = packed[-4:]
        assert (~mask).any()
        before = context(w, ids, fields, mask)
        fields[~mask] = 100
        np.testing.assert_allclose(context(w, ids, fields, mask)[mask], before[mask], atol=1e-6)
        for i, one in enumerate([short, original]):
            batch_logits = infer_np(w, [short, original])[i, : len(one[1])]
            np.testing.assert_allclose(batch_logits, infer_np(w, [one])[0], atol=1e-5)
    t = copy.deepcopy(base)
    card = next(
        c for c in t["hand"] if c.get("can_play") and len(c.get("damage_by_target") or []) >= 2
    )
    target = card["damage_by_target"][0]
    target["damage"] += 2
    for kind, args, bound in check("card preview on one target", base, t):
        if (
            kind == "play_card"
            and args["card_index"] == card["index"]
            and args.get("target_index") == target["target_index"]
        ):
            assert bound["damage_on_target"] == target
    for old, new in zip(row(base)[1], row(t)[1]):
        k, args, _ = decoded(row(base))[1:][list(row(base)[1]).index(old)]
        assert (old != new) == (
            k == "play_card"
            and args.get("card_index") == card["index"]
            and args.get("target_index") == target["target_index"]
        )
    if SCHEMA >= 8:
        # Hold the state fixed and change only the preview on its bound action.
        original, modified = row(base), row(t)
        logits = infer_np(w, [original])[0]
        changed_logits = infer_np(w, [(original[0], modified[1], original[2])])[0]
        touched = [i for i, (old, new) in enumerate(zip(original[1], modified[1])) if old != new]
        assert touched and np.array_equal(np.flatnonzero(changed_logits != logits), touched)
        results["bound preview logits with fixed board"] = dict(
            indices=touched, delta=float(np.max(np.abs(changed_logits - logits)))
        )
    # The bundle receipt corpus can lack a bundle screen. Reuse two actual reward
    # cards to exercise its distinct list-based binding via the real native API.
    reward = select("card_reward")
    bundle = dict(
        reward, decision="bundle_select", bundles=[{"cards": [c]} for c in reward["cards"]]
    )
    for _, args, bound in decoded(row(bundle))[1:]:
        assert bound["bundle"] == bundle["bundles"][args["bundle_index"]]
    for phase in ("shop", "rest_site", "event_choice", "card_reward", "map_select"):
        s = select(phase)
        docs = decoded(row(s))
        assert docs[0]["player"]["deck"] == s["player"]["deck"]
        for kind, args, bound in docs[1:]:
            for key, collection in (
                ("buy_relic", "relics"),
                ("buy_potion", "potions"),
                ("buy_card", "cards"),
                ("choose_option", "options"),
                ("select_card_reward", "cards"),
            ):
                if kind == key:
                    arg, idx = next(iter(args.items()))
                    assert next(iter(bound.values())) == next(
                        c for c in s[collection] if c["index"] == idx
                    )
    from collections import Counter

    counts = Counter()
    for entry in sorted((REPO / "artifacts/silent-hallway-1130").glob("entry-*.json")):
        s = json.loads(entry.read_text())["state"]
        original = row(s)
        for label in (
            "energy",
            "upgrade",
            "damage_preview",
            "intent",
            "player_power",
            "relic_counter",
            "draw_upgrade",
            "draw_roles",
            "potion_usability",
        ):
            v = copy.deepcopy(s)
            if label == "energy":
                v["energy"] += 1
            if label == "upgrade":
                v["hand"][0]["upgrades"] += 1
            if label == "damage_preview":
                preview = next(
                    (c["damage_by_target"] for c in v["hand"] if c.get("damage_by_target")), None
                )
                if not preview:
                    continue
                preview[0]["damage"] += 1
            if label == "intent":
                v["enemies"][0]["intents"] = [dict(type="Attack", damage=37)]
            if label == "player_power":
                v["player_powers"] = [dict(id="POWER.STRENGTH_POWER", amount=7)]
            if label == "relic_counter":
                v["player"]["relics"][0]["counter"] = 19
            if label == "draw_upgrade":
                v["draw_pile"][0]["upgrades"] += 1
            if label == "draw_roles":
                c = copy.deepcopy(v["draw_pile"][0])
                c["id"] = "CARD.DEFEND_SILENT"
                v["draw_pile"].append(c)
                v["draw_pile_count"] += 1
            if label == "potion_usability":
                if not v["player"]["potions"]:
                    continue
                potion = v["player"]["potions"][0]
                potion["can_use"] = not potion["can_use"]
            perturbed = row(v)
            board = decoded(perturbed)[0]
            assert perturbed[0] != original[0]
            if label == "draw_roles":
                assert (
                    board["root_signals"]["draw_roles"][0]
                    == decoded(original)[0]["root_signals"]["draw_roles"][0] + 1
                )
            counts[label] += 1
    paths = {}

    def leaves(obj, path=()):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from leaves(v, path + (k,))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                yield from leaves(v, path + (i,))
        else:
            yield path, obj

    for s in frames:
        if s["decision"] == "game_over":
            continue
        for path, value in leaves(s):
            name = ".".join("[]" if isinstance(k, int) else k for k in path)
            key = s["decision"] + "/" + name
            if key in paths:
                continue
            t = copy.deepcopy(s)
            owner = t
            for keypart in path[:-1]:
                owner = owner[keypart]
            owner[path[-1]] = (
                not value
                if type(value) is bool
                else value + 1
                if isinstance(value, (int, float))
                else (value or "") + "~"
            )
            if value is None and path[-1] in ("powers", "player_powers"):
                owner[path[-1]] = [{"id": "POWER.STRENGTH_POWER", "amount": 1}]
            # Keep list of legal actions fixed. Candidate legality/binding is checked separately.
            base_actions = [SimpleNamespace(kind="end_turn", args={})]
            if path == ("pile_order",):
                continue
            for v in (t,):
                if v.get("combat_state") and v["combat_state"].get("pile_order") not in (
                    None,
                    "unordered",
                ):
                    break
                if SCHEMA == 7:
                    assert decoded(encode_fields(v, base_actions))[0] == public_board(v)
                assert encode_fields(s, base_actions)[0] != encode_fields(v, base_actions)[0]
                paths[key] = True
    if SCHEMA >= 8:
        from entity import EntityHistory

        path = REPO / "NIGHT/phantom-shiv-carry/ordinary/traces/TRAIN_V92_DEFAULT_0336-v92.json.gz"
        with gzip.open(path) as source:
            skewer_board = next(
                s
                for s in json.load(source)["frames"]
                if any(
                    c["id"] == "CARD.SKEWER" and c["upgrades"] and c.get("damage_by_target")
                    for c in s.get("hand", [])
                )
            )
        changed = copy.deepcopy(skewer_board)
        card = next(c for c in changed["hand"] if c["id"] == "CARD.SKEWER" and c["upgrades"])
        card["upgrades"] = 0
        check("Skewer+ physical hand copy", skewer_board, changed)
        combat = select("combat_play")
        a = EntityHistory()
        b = EntityHistory()
        a.observe(public_board(combat), {"kind": "play_card", "args": {"target_index": 0}})
        b.observe(public_board(combat), {"kind": "play_card", "args": {"target_index": 1}})
        ra = row(dict(combat, observed_history=a))
        rb = row(dict(combat, observed_history=b))
        assert ra[0] != rb[0] and ra[1] == rb[1]
        delta = float(np.max(np.abs(infer_np(w, [ra]) - infer_np(w, [rb]))))
        assert delta > 0
        results["historical target only"] = dict(logit_delta=delta)
        samples.extend((ra, rb))
    with tempfile.TemporaryDirectory() as dirname:
        folder = Path(dirname)
        g = Rollout(folder / "online")
        ref = Rollout(folder / "ref", reference=True)
        vanilla = Rollout(folder / "cert", reference=True, host_path=certified_host)
        live_checks = {}
        try:
            entry = json.loads((REPO / "artifacts/silent-hallway-1130/entry-08.json").read_text())
            replay_public(g, entry["fork"])
            assert original_fields(g._state) == entry["state"]
            action = next(
                a
                for a in native.legal_actions(g._state)
                if a.kind == "use_potion" and a.args["potion_index"] == 0
            )
            g.features()
            g.dispatch(action)
            slots = g._state["player"]["potion_slots"]
            assert slots[0] == -1 and slots[1] == 0, slots
            base = g._state
            modified = copy.deepcopy(base)
            modified["player"]["potion_slots"][:2] = [0, -1]
            for k, args, links in check(
                "physical slot with same potion and command index", base, modified
            ):
                if k == "use_potion" and args["potion_index"] == 0:
                    assert links["physical_slot"] == 0
            powers = [
                p for e in base.get("enemies", []) for p in (e.get("powers") or []) if p["visible"]
            ]
            if powers:
                t = copy.deepcopy(base)
                next(p for e in t["enemies"] for p in (e["powers"] or []) if p["visible"])[
                    "display_amount"
                ] += 1
                check("enemy displayed amount", base, t)
            live_checks["slot_hole"] = slots
            # Replay a real oversized prompt from a certified command trace.
            trace_path = (
                REPO / "NIGHT/phantom-shiv-carry/ordinary/traces/TRAIN_V92_DEFAULT_0500-v92.json.gz"
            )
            with gzip.open(trace_path) as f:
                trace = json.load(f)
            trace_index = 261
            original_dispatch = g.dispatch

            def observe_display(action):
                s = g._state
                if (
                    s["decision"] == "map_select"
                    and s["player"]["potions"]
                    and "map physical slot" not in results
                ):
                    t = copy.deepcopy(s)
                    slots = t["player"]["potion_slots"]
                    if -1 in slots:
                        occupied = next(i for i, v in enumerate(slots) if v >= 0)
                        empty = slots.index(-1)
                        slots[occupied], slots[empty] = slots[empty], slots[occupied]
                        check("map physical slot", s, t)
                if "explicit zero vs absent relic counter" not in results:
                    zero = copy.deepcopy(s)
                    zero["player"]["relics"][0]["counter"] = 0
                    absent = copy.deepcopy(zero)
                    del absent["player"]["relics"][0]["counter"]
                    check("explicit zero vs absent relic counter", zero, absent)
                if s["decision"] == "combat_play":
                    for label in ("player", "enemy"):

                        def powers(view):
                            return (
                                (view["player_powers"] or [])
                                if label == "player"
                                else [p for e in view["enemies"] for p in (e["powers"] or [])]
                            )

                        name = label + " visible icon amount"
                        if name not in results and any(p["visible"] for p in powers(s)):
                            changed = copy.deepcopy(s)
                            status = next(p for p in powers(changed) if p["visible"])
                            status["display_amount"] += 1
                            check(name, s, changed)
                            live_checks[name] = status["id"]
                return original_dispatch(action)

            g.dispatch = observe_display
            replay_public(
                g,
                dict(
                    specification=dict(seed=trace["receipt"]["seed"]),
                    history=[a["command"] for a in trace["actions"][:trace_index]],
                    expected_digest=trace["actions"][trace_index]["snapshot"],
                ),
            )
            g.dispatch = original_dispatch
            assert g.phase == "card_select" and len(g._state["cards"]) == 19
            selected_ids = {10, 12, 13, 17}
            for c in g._state["cards"]:
                ticket, encoded = g.features()
                idx = next(
                    i
                    for i, doc in enumerate(encoded[1])
                    if g._pending[1][i].kind
                    == ("include_card" if c["index"] in selected_ids else "omit_card")
                )
                command, _ = g.step(ticket, idx)
            assert json.loads(command) == trace["actions"][trace_index]["command"]
            assert original_fields(g._state) == trace["frames"][trace_index + 1]
            live_checks["real_subset"] = sorted(selected_ids)
            assert (
                "player visible icon amount" in results and "enemy visible icon amount" in results
            )
            # Map rows are a second public RPC, absent from the ordinary decision payload.
            map_i = int(next(iter(trace["maps"])))
            map_state = dict(trace["frames"][map_i], map_rows=trace["maps"][str(map_i)])
            if isinstance(map_state["map_rows"], dict):
                map_state["map_rows"] = map_state["map_rows"]["rows"]
            before = row(map_state)
            opts = decoded(before)[1:]
            match = next(
                b["map_node"]
                for _, _, b in opts
                if b.get("map_node") and b["map_node"].get("children")
            )
            changed = copy.deepcopy(map_state)
            node = next(
                n
                for level in changed["map_rows"]
                for n in level
                if n["row"] == match["row"] and n["col"] == match["col"]
            )
            node["children"] = []
            check("selected route children", map_state, changed)
            assert sum(a != b for a, b in zip(before[1], row(changed)[1])) == 1
            vanilla.reset("PUBLICPARITY1130")
            from macro import MacroMemory

            macro = MacroMemory(vanilla._state)
            memory = PublicHistory()
            previous = None
            g.reset("PUBLICPARITY1130")
            ref.reset("PUBLICPARITY1130")
            for step in range(64):
                t, a = g.features()
                u, b = ref.features()
                assert a[:2] == b[:2] and np.array_equal(a[2], b[2])
                assert original_fields(g._state) == vanilla._state
                view = dict(g._state)
                if g.phase == "map_select":
                    view["map_rows"] = ref._game.public_map()
                board = public_board(view)
                view.update(
                    root_signals=root_signals(board),
                    observed_history=memory.export(),
                    macro_context=macro.inputs(),
                )
                if g.phase == "card_select":
                    view["previous_choice"] = previous
                acts = legal_view(ref._game, ref._state, [], 0)
                acts = [a for a in acts if macro.purchases.corrected_view(board, a) is None]
                if SCHEMA >= 8:
                    view["observed_history"] = memory
                    view["macro_context"]["public_odds"] = macro.odds.inputs(view)
                if SCHEMA >= 8 and g.phase == "map_select" and "public prior" not in results:
                    odds = view["macro_context"]["public_odds"]
                    if odds["hallway_odds"]:
                        modified = dict(view)
                        altered = copy.deepcopy(view["macro_context"])
                        altered["public_odds"]["hallway_odds"] = dict.fromkeys(
                            odds["hallway_odds"], 0.0
                        )
                        modified["macro_context"] = altered
                        other = encode(modified, acts)
                        assert other[0] != a[0]
                        delta = float(np.max(np.abs(infer_np(w, [other]) - infer_np(w, [a]))))
                        assert delta > 0
                        results["public prior"] = dict(logit_delta=delta, source=odds["source"])
                offline = encode(view, acts)
                assert a[:2] == offline[:2] and np.array_equal(a[2], offline[2])
                if SCHEMA == 7:
                    assert decoded(a)[0] == json.loads(offline[0])
                assert np.array_equal(infer_np(w, [a]), infer_np(w, [(a[0], a[1], a[2])]))
                i = int(rng.integers(len(a[1])))

                previous = json.loads(candidate(board, acts[i]))
                memory.observe(board, acts[i].command())
                vt, _ = vanilla.features()
                assert vanilla.step(vt, i)[0] == native.canonical_json(acts[i].command())
                assert g.step(t, i) == ref.step(u, i)
                macro.observe(board, acts[i], ref._state)
                if g.phase == "game_over":
                    break
        finally:
            g.close()
            ref.close()
            vanilla.close()
        logits, value = infer_np(w, samples, with_value=True)
        x, xo = pack([r[0] for r in samples])
        a, ao = pack([c for r in samples for c in r[1]])
        np.savez(
            folder / "rows.npz",
            x=x,
            xo=xo,
            a=a,
            ao=ao,
            offsets=np.cumsum([0, *[len(r[1]) for r in samples]]),
            p=np.concatenate([r[2] for r in samples]),
            logits=logits,
            value=value,
        )
        np.savez(folder / "weights.npz", **w)
        got = subprocess.check_output(
            [str(REPO / ".venv/rocm/Scripts/python.exe"), __file__, "--torch", str(folder)],
            text=True,
        )
    return dict(
        opening_perturbations=dict(counts),
        cases=results,
        real_frames=len(frames),
        paths=sorted(paths),
        parity_steps=step + 1,
        torch_error=float(got),
        bridge_checks=live_checks,
        multi_select_32=selected,
    )


if __name__ == "__main__":
    if sys.argv[1] == "--torch":
        print(torch_check(Path(sys.argv[2])))
    else:
        with np.load(sys.argv[1]) as checkpoint:
            version = int(checkpoint["schema"])
        if version != SCHEMA:
            import os

            os.environ["PUBLIC_MODEL_SCHEMA"] = str(version)
            raise SystemExit(subprocess.call([sys.executable, __file__, *sys.argv[1:]]))
        report = verify(Path(sys.argv[1]))
        Path(sys.argv[2]).write_text(json.dumps(report, indent=2))
