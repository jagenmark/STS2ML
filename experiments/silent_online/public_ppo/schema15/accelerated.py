"""Opt-in CPU kernels. Address-dependent caches live for one public episode."""

from array import array
from functools import cache
import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

from . import projection as p
from . import calc, calc_macro, selection
from . import calc_combat as combat
from .fast_search import simple_fight, fixed_play
from .static_prior import variant
from .manifest import CATALOG, LAYOUTS, REFERENCES, VERBS, VOCAB, execution_fingerprint
from .row_cache import Rows
from .staging import CSR, Sparse

HERE = Path(__file__).parent
SPECS = tuple(
    (
        len(layout.fields),
        layout.fields.index(layout.designated) if layout.designated else -1,
        layout.designated == "payable_cost",
    )
    for layout in LAYOUTS
)


@cache
def kernels():
    """Build once per source and Python ABI, without writing into run artifacts."""
    src = HERE / "native.cpp"
    key = execution_fingerprint()[:20]
    folder = HERE / "__pycache__"
    folder.mkdir(exist_ok=True)
    lib = folder / f"_s15-{sys.implementation.cache_tag}-{key}.pyd"
    if not lib.exists():
        dll = Path(sys.base_prefix) / f"python{sys.version_info.major}{sys.version_info.minor}.dll"
        with tempfile.TemporaryDirectory(dir=folder) as work:
            target = Path(work) / "_s15.pyd"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O3",
                    "-ffp-contract=off",
                    "-shared",
                    "-static",
                    "-I",
                    sysconfig.get_path("include"),
                    str(src),
                    str(dll),
                    "-o",
                    str(target),
                ],
                check=True,
            )
            try:
                target.rename(lib)
            except FileExistsError:
                pass
    spec = importlib.util.spec_from_file_location("_s15", lib)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calc_spec(role):
    index = {}
    pages = []
    for layout in LAYOUTS:
        if layout.role != role or layout.group != "calc":
            continue
        tags = (
            p.tag("role", "overflow"),
            p.tag("verb" if role in VERBS else "role", role),
            p.tag("page", f"calc.{layout.page}"),
        )
        pages.append((layout.layout_id, "overflow", tags))
        for j, field in enumerate(layout.fields):
            index[field.removeprefix("calc.")] = 40 * layout.page + j
    return index, tuple(pages)


CALC = {role: calc_spec(role) for role in ("play_card", "use_potion", "end_turn", "context")}
MAP_COLUMNS = {
    key: p.MAIN["map_node"].fields.index(key) for key in ("col", "current", "row", "visited")
}
MAP_KEYS = {"col", "current", "row", "visited", "children", "type"}
MAP_TAGS = {
    kind: tuple(sorted((p.tag("role", "map_node"), p.tag("type", kind))))
    for kind in p.ENUMS["type"]
}
CONTEXT = p.MAIN["context"]
CONTEXT_INDEX = {k: j for j, k in enumerate(CONTEXT.fields)}


def numeric_spec():
    indices = {role: {} for role in p.MAIN}
    tags = []
    for layout in LAYOUTS:
        role = layout.role
        indices[role].update(
            {name: 40 * layout.layout_id + j for j, name in enumerate(layout.fields)}
        )
        tags.append(
            None
            if layout is p.MAIN[role]
            else (
                p.tag("role", "overflow"),
                p.tag("verb" if role in VERBS else "role", role),
                p.tag("page", f"{layout.group}.{layout.page}"),
            )
        )
    return indices, tuple(tags)


INDICES, PAGE_TAGS = numeric_spec()


class FastRows(Rows):
    # These frozen dataclasses have only positional init fields and no post-init.
    constructors = {
        cls: cls.__match_args__
        for cls in (p.Record, p.Decision, combat.Body, combat.Fight, combat.Play)
    }

    def numeric(self, role, fields):
        main = p.MAIN[role]
        return self.native.numeric(
            fields, INDICES[role], main.layout_id, main.designated, PAGE_TAGS, p.Record, Sparse
        )

    def __init__(self, encode, encode_actions=p.encode_actions, *, templates=None):
        super().__init__(encode)
        self.encode_actions = encode_actions
        self.native = kernels()
        self.payloads = self.native.new_cache()
        self.operations = {}
        self.timeline = {}
        self.templates = {} if templates is None else templates
        self.counted = {}
        self.counts = {}
        self.cards = {}
        self.commands = {}
        self.topology = None

    def lookup(self, key, fn, *args):
        if key not in self.records:
            if len(self.records) >= 8192:
                self.records.clear()
            self.records[key] = fn(*args)
        return self.records[key]

    def validate(self, decision):
        return self.native.validate(decision, REFERENCES, len(VOCAB), self.payloads)

    def pack_decision(self, decision):
        parts = self.native.pack(decision.board, decision.menu, SPECS, self.payloads)
        return CSR(*(array(code, data) for code, data in zip("IHBBf", parts, strict=True)))

    def annotated(self, row, fields, reasons, hp):
        if row.role not in CALC or any(c.role == "overflow" for c in row.children):
            return calc.annotated(row, fields, reasons, hp)
        if not fields:
            key = ("masked", id(row), tuple(reasons))
            if key not in self.records:
                self.records[key] = (row, calc.annotated(row, fields, reasons, hp))
            return self.records[key][1]
        data = dict(fields, valid=not reasons)
        if "hp_loss" in data:
            data["hp_loss_ratio"] = data["hp_loss"] / max(1, hp)
        pages = self.native.pages(data, *CALC[row.role], p.Record, Sparse)
        return p.Record(
            row.role,
            row.tags,
            row.live,
            row.prior,
            row.children + pages,
            row.relation,
            row.target,
            tuple(sorted(set(reasons))),
        )

    def make(self, role, fields, *, categories=(), children=()):
        key = ("make", role, self.encode(fields), tuple(categories), tuple(map(id, children)))
        if key not in self.records:
            value = p.record(role, fields, categories=categories, children=children)
            if len(self.records) >= 8192:
                self.records.clear()
            self.records[key] = value
        return self.records[key]

    def projectors(self, refs):
        addresses = tuple((k[1], v) for k, v in refs.items() if k[0] == "enemy")
        self.addresses = addresses

        def get(raw, role, refs, *, membership=None):
            # External addresses never enter a card record. Resolve the host
            # index independently even when two cards share all public fields.
            if "index" in raw:
                raw = raw.copy()
                del raw["index"]
            damage = raw.get("damage_by_target")
            targets = addresses if damage or (raw.get("sequence") or {}).get("target_plays") else ()
            key = ("card", role, membership, targets, self.encode(raw))
            # Only address-free, immutable card leaves can be shared across
            # episodes. Never memoize a complete pile, action or observation
            # outside its own episode.
            records = (
                self.templates if not targets and role not in ("potion", "relic") else self.records
            )
            if key not in records:
                if len(records) >= 2048:
                    records.clear()
                if role in ("relic", "potion"):
                    value = p.equipment(raw, role, refs)
                elif damage and not (raw.get("sequence") or {}).get("target_plays"):
                    plain = raw.copy()
                    del plain["damage_by_target"]
                    base_key = ("card", role, membership, (), self.encode(plain))
                    if base_key not in self.templates:
                        if len(self.templates) >= 2048:
                            self.templates.clear()
                        self.templates[base_key] = p.card(plain, role, refs, membership=membership)
                    base = self.templates[base_key]
                    previews = self.lookup(
                        ("previews", targets, self.encode(damage)), self.previews, raw, refs
                    )
                    offset = next(
                        (i for i, c in enumerate(base.children) if c.extra), len(base.children)
                    )
                    value = p.Record(
                        role,
                        base.tags,
                        base.live,
                        base.prior,
                        base.children[:offset] + previews + base.children[offset:],
                    )
                else:
                    value = p.card(raw, role, refs, membership=membership)
                records[key] = value
            return records[key]

        def grouped(cards, role):
            return self.card_batch(cards, role, refs, get, None)

        def pile(cards, role, refs):
            return self.lookup(("pile", role, addresses, self.encode(cards)), grouped, cards, role)

        return get, pile

    def card_batch(self, cards, role, refs, build, board):
        if len(self.cards) >= 128 or len(self.counted) >= 2048:
            self.cards.clear()
            self.counted.clear()
            self.counts.clear()
        memo = self.cards.setdefault((role, self.addresses), {})
        if len(memo) >= 512:
            memo.clear()
        return self.native.cards(
            cards,
            role,
            refs,
            self.encode,
            build,
            memo,
            self.counts,
            self.counted,
            insert_main,
            board,
        )

    def hand(self, cards, board, refs, build):
        self.card_batch(cards, "hand", refs, build, board)

    def previews(self, raw, refs):
        rows = []
        seen = set()
        for preview in raw["damage_by_target"]:
            idx = preview["target_index"]
            if type(idx) is not int or idx in seen or ("enemy", idx) not in refs:
                raise ValueError("Missing or ambiguous preview target")
            seen.add(idx)
            key = ("preview", refs["enemy", idx], self.encode(preview))
            if key not in self.records:
                self.records[key] = next(p.previews({"damage_by_target": [preview]}, refs))
            rows.append(self.records[key])
        return tuple(rows)

    def enemy(self, raw):
        return self.lookup(("enemy", self.encode(raw)), self.enemy_template, raw)

    def enemy_template(self, raw):
        # HP changes do not change powers, intents or ownership. Preserve
        # the alive/dead distinction for targetability and forecast rules.
        if type(raw.get("hp")) is not int or type(raw.get("max_hp")) is not int:
            return p.enemy(raw)
        shape = dict(raw, hp=int(raw["hp"] > 0))
        base = self.lookup(("foe_shape", self.encode(shape)), p.enemy, shape)
        return with_stats(base, hp=raw["hp"], hp_fraction=raw["hp"] / max(1, raw["max_hp"]))

    def predict_all(self, state, board, forecast):
        if not state.get("enemies"):
            return
        history = self.encode(state.get("public_combat_history"))
        encoded = self.encode(state["enemies"])
        for i in range(len(state["enemies"])):
            board[i + 1] = self.predicted(state, i, board[i + 1], forecast, history, encoded)

    def predicted(self, state, i, original, forecast, history, encoded):
        enemies = state["enemies"]
        key = ("forecast", i, state.get("round"), encoded, history)
        if key not in self.records:
            # The displayed move depends on intents, species, life status
            # and uninterrupted history. Damage taken does not advance it.
            signature = tuple(
                (
                    e["id"],
                    e.get("is_reviving"),
                    "hp" in e,
                    e.get("hp", 1) > 0,
                    self.encode(e.get("intents")),
                )
                for e in enemies
            )
            candidates = self.lookup(
                ("moves", i, state.get("round"), signature, history), forecast, state, i
            )
            if candidates is None:
                self.records[key] = original
            else:
                children = tuple(
                    self.lookup(
                        ("forecast_child", f.move, f.intent, self.encode(f.fields)),
                        self.forecast_child,
                        f,
                    )
                    for f in candidates
                )
                j = p.MAIN["enemy"].fields.index("forecast_valid")
                live = original.live
                pairs = tuple((k, 1 if k == j else x) for k, x in live.pairs)
                self.records[key] = p.Record(
                    "enemy",
                    original.tags,
                    Sparse(live.layout_id, pairs),
                    original.prior,
                    original.children + children,
                )
        return self.records[key]

    @staticmethod
    def forecast_child(f):
        return p.record(
            "enemy_forecast",
            f.fields,
            identity=p.resolve(f.intent, "INTENT"),
            categories=[("move", f.move)],
        )

    def history(self, history):
        return self.native.timeline(
            history, self.timeline, self.encode, self.history_row, p.Record, Sparse
        )

    def history_row(self, kind, raw, age):
        if type(raw.get("round")) is not int:
            return p.history_row(kind, raw, age)
        shape = dict(raw, round=0)
        base = self.lookup(
            ("history_template", kind, self.encode(shape)), p.history_row, kind, shape, age
        )
        return with_stats(base, round=raw["round"])

    def pairs(self, state, actions, board, refs, source, progress):
        purpose = source.get("purpose") or state.get("selection_purpose")
        if not purpose:
            raise ValueError("Missing verified selection purpose")
        choices = []
        for i, card in enumerate(state["cards"]):
            index = p.public._index(card, i)
            j = refs["selectable", index]
            choices.append((index, j, board[j].public_key()))
        pairs = self.native.pairs(tuple(choices), actions)
        template = p.record("select_cards", progress, categories=[("selection_purpose", purpose)])
        return (template,) * len(pairs), pairs

    def histogram(self, deck):
        key = ("deck", tuple(map(id, deck)))
        if key not in self.records:
            self.records[key] = (deck, calc_macro.histogram(deck))
        return self.records[key][1]

    @staticmethod
    def removals(source, row, board, pairs):
        # Each pair has identical action metadata. Check each selectable
        # address once, before grouping equivalent removal consequences.
        kinds = {}
        for j in {j for pair in pairs for j in pair}:
            card = board[j]
            fields = card.fields
            if (
                fields.get("is_unremovable")
                or fields.get("is_removable") == 0
                or "Eternal" in variant(card.identity, card.prior.level)["keywords"]
            ):
                raise ValueError("Ineligible removal")
            kind = CATALOG[card.identity]["type"]
            kinds[j] = kind if kind in ("Curse", "Status") else "other"
        results = {}
        menu = []
        for a, b in pairs:
            key = kinds[a], kinds[b]
            if key not in results:
                fields, children, reasons = selection.delta(source, [board[a], board[b]], "", {})
                results[key] = calc_macro.attach(
                    row, "selection", fields, children=children, reasons=reasons
                )
            menu.append(results[key])
        return tuple(menu)

    def player(self, info, player, powers):
        key = ("player", self.encode((info, player.get("name"), powers)))
        if key not in self.records:
            self.records[key] = p.record(
                "player",
                info,
                categories=p.cats(player, "name"),
                children=p.powers(powers, "player_power"),
            )
        return self.records[key]

    def pool(self, items, size):
        # The pool owns all children, so ids in this key cannot be reused.
        return self.lookup(("pool", tuple(map(id, items)), size), p.deck_pool, items, size)

    def combat_menu(self, menu, board):
        if len(self.commands) >= 2048:
            self.commands.clear()
        return self.native.commands(
            menu["records"], menu["refs"], board, self.encode, self.commands, self.command
        )

    def command(self, kind, raw, card, target):
        fields = p.pick(raw, ("preview_damage",))
        if "cost" in raw:
            fields["price"] = raw["cost"]
        if kind in ("play_card", "use_potion"):
            fields.update(
                p.pick(
                    card.fields,
                    (
                        "pre_waiver_cost",
                        "payable_cost",
                        "free_by_waiver",
                        "charges_consumed",
                        "charges_granted",
                        "play_count",
                    ),
                )
            )
            if target >= 0:
                for child in card.children:
                    if child.target == target:
                        fields.update(child.fields)
        return self.make(kind, fields)

    def poison(self, row, fields):
        key = ("poison", id(row), tuple(fields.items()))
        if key not in self.records:
            self.records[key] = (row, insert_main(row, fields))
        return self.records[key][1]

    def discard(self, row):
        return self.lookup(("discard", row), calc_macro.attach, row, "shop", {"potion_delta": -1})

    @staticmethod
    def simple(fight):
        return simple_fight(fight)

    @staticmethod
    def fixed(fight, v):
        return fixed_play(v, len(fight.enemies), fight.player.strength, fight.player.weak)

    def operation(self, row, target, indices, fight, relics):
        # simple_fight excludes all other variable modifiers. Retain the
        # source to keep its identity alive even after the row cache rotates.
        key = (
            id(row),
            target,
            tuple(indices),
            fight.energy if row.identity == "CARD.SKEWER" else None,
            fight.player.weak,
            fight.player.strength,
            "RELIC.PEN_NIB" in relics,
            "RELIC.CHEMICAL_X" in relics,
        )
        entry = self.operations.get(key)
        if entry is None:
            op = calc.operation(row, target, indices, fight, relics)
            if len(self.operations) >= 2048:
                self.operations.clear()
            entry = self.operations[key] = (row, op)
        return entry[1]

    @staticmethod
    def end(fight):
        hits = incoming = 0
        hp, guard = fight.player.hp, fight.player.block
        for stream in fight.intents:
            for hit in stream:
                if incoming >= hp + guard:
                    break
                hits += 1
                incoming += hit.amount
        unblocked = max(0, incoming - guard)
        return dict(
            incoming_hits=hits,
            incoming_damage=incoming,
            unblocked_damage=unblocked,
            hp_loss=min(hp, unblocked),
            hp_after=max(0, hp - unblocked),
            lethal=unblocked >= hp,
        )

    def player_body(self, board, facts):
        sources = tuple(r for r in board if r.role in ("player", "relic", "osty"))
        key = ("body", tuple(map(id, sources)), facts.hp_hooks, facts.hp_losses)
        if key not in self.records:
            self.records[key] = (sources, calc.player_body(sources, facts))
        return self.records[key][1]

    def snapshot(self, board, state, facts):
        # All combat dependencies are on current player, enemy and inventory
        # roots. Prior turns, observed commands and counted piles have none.
        active, status, hand = self.native.combat_rows(board, TICKS, *HAND_FLAGS)
        unsupported = sorted(set(calc.unmodeled_hooks(active)))
        player, powers, relics = self.player_body(active, facts)
        if (
            facts.attack_order != ()
            or facts.status_order is not None
            or relics.keys()
            & {"RELIC.VELVET_CHOKER", "RELIC.PEN_NIB", "RELIC.NUNCHAKU", "RELIC.HAPPY_FLOWER"}
            or status
        ):
            fight, indices, relics = calc.snapshot(board, state, facts)
        else:
            ctx = board[0].fields
            indices, enemies, streams = [], [], []
            for i, row in enumerate(active, 1):
                if row.role != "enemy":
                    continue
                fields = row.fields
                if "hp" not in fields:
                    raise combat.Unknown("enemy_hp")
                if fields["hp"] > 0 and not fields.get("is_reviving"):
                    indices.append(i)
                    enemies.append(self.body(row))
                    streams.append(self.stream(row, facts.intent_stage))
            fight = combat.Fight(
                player,
                tuple(enemies),
                tuple(streams),
                energy=calc.scalar(ctx.get("energy", 0)),
                stars=calc.scalar(ctx.get("stars", 0)),
                free=(powers["free_skill"], powers["free_attack"], powers["free_power"]),
                burst=powers["burst"],
                vigor=powers["vigor"],
                hand_size=len(state["hand"]),
                fan_of_knives=bool(powers["fan_of_knives"]),
            )
        return unsupported, fight, indices, relics, powers, hand

    def body(self, row):
        key = ("enemy_body", id(row))
        if key not in self.records:
            self.records[key] = (row, calc.body(row))
        return self.records[key][1]

    def stream(self, row, stage):
        key = ("stream", id(row), stage)
        if key not in self.records:
            self.records[key] = (row, calc.stream(row, stage))
        return self.records[key][1]

    def outcome(self, fight, v, base):
        payload = self.fixed(fight, v)
        if payload is None or v.cost > fight.energy or not base:
            return
        return self.native.fixed_outcome(fight, v, payload, base)

    def map_link(self, role, point):
        key = (role, point)
        if key not in self.records:
            pairs = ((MAP_COLUMNS["col"], point[1]), (MAP_COLUMNS["row"], point[0]))
            self.records[key] = p.Record(
                role, (p.tag("role", role),), Sparse(p.MAIN[role].layout_id, pairs)
            )
        return self.records[key]

    @staticmethod
    def map_node(node, children):
        if (
            node.keys() == MAP_KEYS
            and type(node["visited"]) is bool
            and type(node["current"]) is bool
        ):
            tags = MAP_TAGS.get(node["type"])
            if tags:
                pairs = (
                    (MAP_COLUMNS["col"], node["col"]),
                    (MAP_COLUMNS["current"], int(node["current"])),
                    (MAP_COLUMNS["row"], node["row"]),
                    (MAP_COLUMNS["visited"], int(node["visited"])),
                )
                return p.Record(
                    "map_node",
                    tags,
                    Sparse(p.MAIN["map_node"].layout_id, pairs),
                    children=tuple(children),
                )
        layout = p.MAIN["map_node"]
        p.check(node, (*layout.fields, "children", "type", "id"))
        return p.record(
            "map_node",
            p.pick(node, layout.fields),
            categories=p.cats(node, "type"),
            children=children,
        )

    def summaries(self, roots, memory):
        from math import log2
        from . import routes
        from .route_odds import ODDS, Topology

        graph = self.graph
        odds = memory.odds
        if odds is None and not memory.event_only:
            if memory.fire is not None:
                ids = {pos: i for i, pos in enumerate(graph)}
                types = {k: i for i, k in enumerate(routes.KINDS)}
                nodes = tuple(
                    (types.get(kind, -1), tuple(sorted(ids[t] for t in edges)))
                    for kind, edges in graph.values()
                )
                rows = self.native.routes(
                    nodes,
                    tuple(ids[t] for t in roots),
                    routes.KINDS,
                    routes.PREFIX,
                    routes.ROOMS,
                    memory.fire,
                )
                if rows is not None:
                    for row in rows:
                        if row:
                            row["route.log_paths"] = log2(row["route.paths"] + 1)
                    return {root: row for root, row in zip(roots, rows, strict=True) if row}
            return routes.summaries(graph, roots, memory)
        if (
            type(memory) is not routes.Memory
            or (memory.fire is not None and type(memory.fire) is not bool)
            or routes.BASE != (10, 2, 3)
            or len(graph) > 256
            or (
                not memory.event_only
                and (
                    type(odds) is not tuple
                    or len(odds) != 3
                    or any(type(n) is not int or n < 0 for n in odds)
                )
            )
        ):
            return routes.summaries(graph, roots, memory)
        signature = tuple(
            (k, kind, tuple(edges)) for k, (kind, edges) in sorted(graph.items())
        )
        plan = self.topology
        if plan is None or plan.signature != signature:
            self.topology = plan = Topology(signature, self.native)
        if plan.handle is not None:
            points = tuple(pt for pt in roots if pt in plan.ids)
            ids = tuple(plan.ids[pt] for pt in points)
            values = self.native.route_odds(
                plan.handle,
                ids,
                (0, 0, 0) if memory.event_only else tuple(min(n, 100) for n in odds),
                memory.shop,
                memory.no_monster,
                memory.event_only,
            )
            if values is not None:
                suffixes, self.route_hits, self.route_misses = values
                plan.structural(ids, memory.fire)
                return {
                    point: {**plan.static[i, memory.fire], **dict(zip(ODDS, suffix, strict=True))}
                    for point, i, suffix in zip(points, ids, suffixes, strict=True)
                    if suffix is not None
                }
            # The bounded memo can decline a query after consuming a one-shot iterator.
            return routes.summaries(graph, points, memory)
        return routes.summaries(graph, roots, memory)

    def context(self, state, combat, source):
        if (
            state["decision"] != "combat_play"
            or combat is not state
            or source
            or any(
                k in state for k in ("map_boss", "event_id", "subset_progress", "card_selection")
            )
        ):
            return p.context(state, combat, source)
        # Reuse the immutable binding and enum portion while counters change.
        key = ("ctx", self.encode(state.get("context")), state.get("act_name"))
        if key not in self.records:
            template = {k: state[k] for k in ("decision", "act_name", "context") if k in state}
            self.records[key] = p.context(template, template, {})[0]
        base = self.records[key]
        fields = base.fields
        fields.update(p.pick(state, CONTEXT.fields))
        if "play_pile" in state:
            fields.setdefault("play_pile_count", len(state["play_pile"] or ()))
        if not all(type(v) in (bool, int) for v in fields.values()):
            return p.context(state, combat, source)
        pairs = tuple(sorted((CONTEXT_INDEX[k], int(v)) for k, v in fields.items()))
        mask = int(fields["energy"] == 0) if "energy" in fields else 16
        live = Sparse(CONTEXT.layout_id, pairs, mask)
        return p.Record("context", base.tags, live, children=base.children), {}

    def past_rows(self, history):
        if not history:
            return ()
        key = ("past_rows", self.encode(history))
        if key not in self.records:
            self.records[key] = tuple(
                self.past(raw, len(history) - i, turn["round"])
                for i, turn in enumerate(history)
                for raw in turn["enemies"]
            )
        return self.records[key]

    def past(self, raw, age, turn):
        encoded = self.encode(raw)
        key = ("past", age, turn, encoded)
        if key not in self.records:
            # Combat history has the same intent and power projection as a
            # current enemy, but its primary page carries age and round.
            if "forecast_valid" in raw or type(turn) is not int:
                return super().past(raw, age, turn)
            base = self.lookup(("enemy", encoded), self.enemy_template, raw)
            fields = base.fields
            fields.pop("forecast_valid")
            fields.update(age=age, round=turn)
            live, extra = p.numeric("past_enemy", fields)
            tags = tuple(sorted((p.tag("role", "past_enemy"), p.tag("id", base.identity))))
            self.records[key] = p.Record(
                "past_enemy", tags, live, base.prior, base.children + tuple(extra)
            )
        return self.records[key]


def with_stats(base, **changes):
    names = LAYOUTS[base.live.layout_id].fields
    pairs = tuple((j, changes.get(names[j], x)) for j, x in base.live.pairs)
    live = Sparse(base.live.layout_id, pairs, base.live.mask)
    return p.Record(base.role, base.tags, live, base.prior, base.children)


HAND_FLAGS = tuple(p.MAIN["hand"].fields.index(k) for k in ("can_play", "is_unplayable"))
TICKS = frozenset(
    "CARD." + name for name in "REGRET BURN DECAY WITHER INFECTION TOXIC BECKON BAD_LUCK".split()
)


def insert_main(row, fields):
    """Add integer counters only, leaving designated fields and overflow unchanged."""
    layout = LAYOUTS[row.live.layout_id]
    additions = [(layout.fields.index(k), int(v)) for k, v in fields.items()]
    if any(j == k for k, _ in additions for j, _ in row.live.pairs):
        raise ValueError("Calc field collision")
    live = Sparse(layout.layout_id, tuple(sorted((*row.live.pairs, *additions))), row.live.mask)
    children = tuple(sorted(row.children, key=lambda child: child.role == "overflow"))
    return p.Record(
        row.role, row.tags, live, row.prior, children, row.relation, row.target, row.reasons
    )
