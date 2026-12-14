"""Versioned Schema 14 public vocabulary, independent of archives and training.

build_public_vocab() returns a fresh schema14_tensor-compatible dictionary.
Persist public_vocab_manifest() alongside the mapping and require equality on
restore. SHA-256 covers canonical JSON (ASCII, sorted keys, compact separators).
No fitting, unknown bucket, runtime import, simulator call or vocabulary growth.

The checked-in supplement is derived by extract_content(runtime) from pinned
v0.114.0 English localization keys and the two public model registries. Verify
it against a staged host with the optional test. The registries retain historical
IDs. Membership does not imply a legal action or reachable offer. String-valued
variables have explicit domains. New host terms, unsupported menu strings and
structural limits are errors, never implicit zero embeddings. Live coverage
still requires auditing actual menus, including generated event options, and
the host's visible variable names against the reviewed observation contract.
Only allowlisted numeric DynamicVars enter the model. The first contract
accepts up to eight intents, seven child edges and two instances of the same
power per enemy. These are explicit encoding limits, not gameplay assertions.
Modified bundles need a separate binding. Summed upgrade levels in combat
can merge distributions with the same copy count, upgraded count and sum.
"""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import schema14_public as public


VERSION = 7
_HERE = Path(__file__).resolve().parent
_CONTENT = _HERE / "schema14_vocab_content.json"
_GAME = "179030d0ea0026883465f6ab9dd6c3f2393871a7e96592ea6d9ec0b505ed40f0"
_RUNTIME = "2402dac3d8d7c7b5a33cc53385f976b7589de49f8be6a105e4c859dfaa36ba8e"
_REGISTRIES = {
    "schema10_ids.json": "942bd4222349db15d038c72d70f1eb6b61921fe414609ca14bf7afc818ea6d01",
    "schema10_ids_v0114.json": "91f18e49e1c6070037d63e938a87f640ade14492a86e39df49cb28f9cd74fb8b",
}
_SUPPLEMENT = "db69f7856f97d53580dbc7ce597b0a36b8d3adfec0790e8d000208b6293eda87"


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _pinned(path, digest, *, normalize=False):
    data = path.read_bytes()
    if normalize:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unrecognized public content: {path.name}")
    return json.loads(data)


def _models():
    base, patch = [_pinned(_HERE / k, v, normalize=True) for k, v in _REGISTRIES.items()]
    if patch["base_version"] != base["version"] or patch["game_sha256"] != _GAME:
        raise ValueError("Mismatched public model registries")
    return set(base["models"] + patch["append_models"]), set(base["actions"])


@lru_cache(maxsize=1)
def potion_titles():
    """Translate displayed English potion names to frozen public title keys."""
    return displayed_titles("potions")


@lru_cache(maxsize=4)
def displayed_titles(table):
    """Only unambiguous English labels may stand in for public model keys."""
    if table not in ("potions", "relics", "cards", "enchantments"):
        raise ValueError("Unexpected title table")
    runtime = _HERE.parents[2] / "artifacts/public-ppo-schema13-v114-fast18b"
    meta = _pinned(runtime / "runtime.json", _RUNTIME, normalize=True)
    key = f"localization_eng/{table}.json"
    labels = _pinned(runtime / key, meta["files"][key])
    grouped = {}
    for k, v in labels.items():
        if v and k.endswith(".title") and k.count(".") == 1:
            grouped.setdefault(v, []).append(k)
    return {v: keys[0] for v, keys in grouped.items() if len(keys) == 1}


def extract_content(runtime):
    """Regenerate the small portable supplement from a verified staged host."""
    runtime = Path(runtime)
    meta = _pinned(runtime / "runtime.json", _RUNTIME, normalize=True)
    if meta["patch"] != "v0.114.0" or meta["files"]["lib/sts2.dll"] != _GAME:
        raise ValueError("Unexpected game version")

    def read(name):
        key = f"localization_eng/{name}.json"
        return _pinned(runtime / key, meta["files"][key])

    def titles(name):
        return {k.split(".")[0]: v for k, v in read(name).items()
                if k.count(".") == 1 and k.endswith(".title")}

    models, _ = _models()
    extra = set()
    for family in ("card", "power", "potion", "relic", "encounter", "monster", "event"):
        suffix = ".name" if family == "monster" else ".title"
        for key in read(family + "s"):
            if key.count(".") == 1 and key.endswith(suffix):
                extra.add(family.upper() + "." + key.split(".")[0])
    options = {k.rsplit(".", 1)[0] for table in ("events", "ancients")
               for k in read(table) if ".options." in k and k.endswith((".title", ".description"))}
    return dict(extra_models=sorted(extra - models), options=sorted(options),
                characters=sorted(titles("characters").values()), acts=sorted(titles("acts").values()),
                enchantments=titles("enchantments"), afflictions=titles("afflictions"),
                keywords=sorted(titles("card_keywords")), orbs=sorted(titles("orbs")),
                intents=sorted(titles("intents")), card_names=sorted(set(titles("cards").values())))


def _pascal(key):
    return "".join(part.title() for part in key.split("_"))


_NUMERIC = """
act age alive amount block can_discard can_leave can_play can_procure can_skip can_use
card_cost card_removal_available card_removal_cost chosen_order col cost costs_x count
counter deck_size discard_pile_count display_amount draw_pile_count draw_rank energy
evoke evoke_rank exhaust_on_next_play exhaust_pile_count floor form from_event gold
gold_earned hp hp_fraction intends_attack is_enabled is_locked is_reviving is_stocked
is_used_up max_elites_on_path max_energy max_hp max_select max_stars max_upgrades
min_elites_on_path min_monsters_before_elite min_select on_sale orb_slots passive
paths_to_boss potion_capacity preview_damage retain_this_turn round row selection_step
show_counter sly_this_turn stack_count star_cost stars stars_x targetable upgrades
affliction_amount enchantment_amount rule.threshold rule.remaining rule.effect_amount
selection.amount upgrade.cost before_elite.neither before_elite.rest before_elite.shop
before_elite.shop_rest
""".split()
_ROLES = """
alternative bundle context deck deck_modifier deck_pool enemy hand history known_draw map map_node
option orb osty past_enemy player player_power potion relic reward selectable shop_card shop_potion
shop_relic
""".split()
_ROOMS = "Ancient Boss Elite Event Map Monster RestSite Shop Treasure Unknown".split()
_STATUS = "Normal Active Disabled Inactive UsedUp".split()


def _contract(content, models, actions):
    """Enumerate finite categorical domains and coefficient names separately."""
    models |= set(content["extra_models"])

    def family(name):
        return {k for k in models if k.startswith(name + ".")}

    def entries(name):
        return {k.split(".", 1)[1] for k in family(name)}

    fields = set(_NUMERIC)
    strings = {}

    def categories(key, values):
        strings.setdefault(key, set()).update(values)

    categories("role", [*_ROLES, *public._PILES])
    categories("id", models)
    categories("target_id", family("MONSTER"))
    categories("source.id", family("CARD") | family("POTION"))
    categories("kind", actions | {"choose_card_reward_alternative"})
    categories("source.kind", ["play_card", "use_potion", "end_turn"])
    categories("selection.kind", "unknown discard retain smith remove duplicate transform enchant".split())
    categories("selection.enchantment_id", ("ENCHANTMENT." + k for k in content["enchantments"]))
    for key in ("phase", "decision"):
        categories(key, public._PHASES)
    categories("name", content["characters"])
    categories("act_name", content["acts"])
    categories("room_type", _ROOMS)
    categories("event_id", family("EVENT"))
    categories("option_id", "CLONE COOK DIG EVOLVE HATCH HEAL KINDLE LIFT MEND RESTORE SMITH REMOVE_CARD RECALL REROLL SACRIFICE POTION_KEEP POTION_REPLACE".split())
    categories("text_key", [*content["options"], "PROCEED"])
    categories("initial_option", entries("CARD") | entries("RELIC") | entries("POTION"))
    categories("initial_option", (k.split(".pages.INITIAL.options.", 1)[1] for k in content["options"]
                                  if ".pages.INITIAL.options." in k))
    for key in ("boss.id", "map_boss.id", "second_boss_id"):
        categories(key, entries("ENCOUNTER"))
    categories("type", "Attack Skill Power Status Curse Quest Token None ?".split() + _ROOMS)
    categories("type", (_pascal(k.removesuffix("_ORB")) for k in content["orbs"]))
    categories("target_type", "Self AnyEnemy AnyPlayer None All AllEnemies RandomEnemy TargetedNoCreature".split())
    categories("rarity", "? None Basic Common Uncommon Rare Ancient Event Special Status Curse Token Quest".split())
    categories("status", _STATUS)
    categories("stats_mode", ["base"])
    categories("rule.unit", ["attack_played", "player_turn_started"])
    categories("rule.effect", ["gain_energy", "attack_damage_multiplier"])

    for prefix in ("stats", "upgrade.stats", "vars", "enchantment_state.vars", "affliction_state.vars"):
        fields.update(f"{prefix}.{k}" for k in public._VARS)
    for name in ("enchantment", "affliction"):
        names = content[name + "s"]
        categories(name, names.values())
        categories(name + "_state.id", (name.upper() + "." + k for k in names))
        categories(name + "_state.status", _STATUS)
        fields.update(f"{name}_state.{k}" for k in ("amount", "show_counter", "counter"))
    for key, names in (("curse", entries("CARD")), ("relic", entries("RELIC")),
                       ("potion", entries("POTION")), ("enchantment", content["enchantments"])):
        categories("vars." + key, (k + ".title" for k in names))
    categories("vars.randomcard", content["card_names"])
    for key in ("enchantment1", "enchantment2", "enchantment3", "snakeenchantment"):
        categories("vars." + key, (name + ".title" for name in content["enchantments"]))
    categories("vars.birdcard", ["PECK.title"])
    # Endless Conveyor, pinned English events.json. The host can expose either
    # the title key or its visible text. Do not admit arbitrary event strings.
    dishes = ("Caviar", "Clam Roll", "Fried Eel", "Golden Fysh", "Jelly Liver",
              "Seapunk Salad", "Spicy Snappy", "Suspicious Condiment")
    keys = tuple("ENDLESS_CONVEYOR.DISHES." + d.upper().replace(" ", "_") + ".title"
                 for d in dishes)
    for key in ("currentdishtitle", "lastdishtitle"):
        categories("vars." + key, dishes + keys)
    # fast18b exposes an empty previous dish before any selection (speed6).
    categories("vars.lastdishtitle", [""])
    categories("vars.toriccard", ["TORIC_TOUGHNESS.title"])
    # Event placeholders use model title keys, independent of the displayed locale.
    for key in ("card", "card1", "card2", "cursetitle", "weapontitle", "wingstitle",
                "shieldtitle", "resistcurse"):
        categories("vars." + key, (name + ".title" for name in entries("CARD")))
    for key in ("drinkrelicname", "relicname", "randomrelic", "toprelicnew", "toprelicowned",
                "middlerelicnew", "middlerelicowned", "bottomrelicnew", "bottomrelicowned"):
        categories("vars." + key, (name + ".title" for name in entries("RELIC")))
    for tea in ("BATH_ROBES", "BATH_TOWEL", "BONE_TEA", "EMBER_TEA", "TEA_OF_DISCOURTESY"):
        categories("vars." + tea.lower().replace("_", "") + "description", [tea + ".description"])
    for prefix in ("keywords", "added_keywords", "removed_keywords"):
        fields.update(f"{prefix}.{_pascal(word)}" for word in content["keywords"])
    for prefix in ("copies", "upgraded", "levels"):
        fields.update(f"{prefix}.{k}" for k in family("CARD"))
    for i in range(public.MAX_CHILDREN):
        fields.update((f"child.{i}.row", f"child.{i}.col"))
    for i in range(public.MAX_INTENTS):
        categories(f"intent.{i}.type", [_pascal(k) for k in content["intents"]] + ["StatusCard", "MultiAttack"])
        fields.update(f"intent.{i}.{k}" for k in ("damage", "hits", "total_damage", "status_count"))
    for name in family("POWER"):
        for i in range(public.MAX_SAME_POWER):
            prefix = f"power.{name}.{i}."
            categories(prefix + "id", [name])
            fields.update((prefix + "amount", prefix + "display_amount"))
    return sorted(fields), {k: sorted(v) for k, v in strings.items()}


@lru_cache(maxsize=1)
def _freeze():
    content = json.loads(_CONTENT.read_bytes())
    if _digest(content) != _SUPPLEMENT:
        raise ValueError("Unrecognized Schema 14 content supplement")
    fields, strings = _contract(content, *_models())
    # Match schema14_tensor._terms without importing Torch in the content builder.
    terms = [json.dumps([tag, k]) for k in fields for tag in ("present", "number")]
    terms.extend(json.dumps(["str", k, v]) for k, values in strings.items() for v in values)
    vocab = {"<pad>": 0, **{term: i for i, term in enumerate(sorted(terms), 1)}}
    contract = dict(fields=fields, strings=strings, format="schema14_tensor/str-present-number-log1p-v1")
    source = dict(registries=_REGISTRIES, supplement=_SUPPLEMENT, runtime=_RUNTIME)
    manifest = dict(version=VERSION, schema=14, patch="v0.114.0", game_sha256=_GAME,
                    content_sha256=_digest(source), contract_sha256=_digest(contract),
                    vocab_sha256=_digest(vocab), size=len(vocab))
    return vocab, manifest


def build_public_vocab():
    """Return a dense dictionary for collate_public. Never infer entries from samples."""
    return _freeze()[0].copy()


def public_vocab_manifest():
    """Return the versioned content, feature and embedding identity for a checkpoint."""
    return _freeze()[1].copy()
