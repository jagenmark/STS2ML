"""S14-01 content reproducibility, strict term coverage and archive memory checks.

Run with CPU Torch, one thread and -s for the local archive report. Only public
states and command bindings are consumed. Rebuild the old fixture-only baseline
at 6284261 per docs/schema14_interfaces.md to reproduce the v27696 row indices.
No evaluation results, outcomes or learned weights enter this audit.
"""

from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import pytest

from schema14_actions import encode_actions
from schema14_public import encode_public, MAX_INTENTS
import schema14_vocab as vocab


ART = Path(__file__).resolve().parents[3] / "artifacts"
_ARCHIVES = {
    21293: "87d980bef2503ab6b641d5d04167ddcae80cfabfe9e66f2c77ac545a8795ee21",
    20630: "677f47a4cb5b67068861e5757b00ca34232f6ad58439611b149325305cf55f7b",
    19903: "211778114ac310ddb1f99db82104b3926f977259190ca3265f59b3629a64a884",
    27696: "b06d5320d6ade99b11b1710491dea8ad9d8bcd2ff10d312c1ac20467b7c8af99",
}
# Absolute indices in the SHA-pinned v27696 JSON, not the ordinal in the reward subset.
_PRIOR_FAILURES = {
    6, 12, 15, 24, 30, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 78, 81, 87, 90, 93,
    102, 105, 111, 114, 120, 123, 132, 141, 156, 159, 168, 195, 204, 210, 213, 219, 222, 228, 249, 252,
}


def test_pinned_contract_and_independent_copies():
    first = vocab.build_public_vocab()
    meta = vocab.public_vocab_manifest()
    assert first["<pad>"] == 0 and list(first.values()) == list(range(len(first)))
    assert list(first)[1:] == sorted(list(first)[1:])
    assert meta["vocab_sha256"] == vocab._digest(first) == (
        "ad565b7a220c594e416f6cbe655fadb7dbd5eaad0bcbb9a1d5ebfe52f27422a4")
    assert meta["size"] == len(first)
    assert json.dumps(["str", "vars.lastdishtitle", ""]) in first
    assert json.dumps(["str", "vars.lastdishtitle", "unknown"]) not in first
    assert meta["version"] == 7 and meta["schema"] == 14
    print("python_table_bytes", sys.getsizeof(first) + sum(
        sys.getsizeof(k) + sys.getsizeof(v) for k, v in first.items()),
        "compact_json_bytes", len(json.dumps(first, sort_keys=True, separators=(",", ":")).encode()))
    first.clear()
    meta.clear()
    vocab._freeze.cache_clear()
    assert vocab.public_vocab_manifest()["vocab_sha256"] == vocab._digest(vocab.build_public_vocab())
    print(vocab.public_vocab_manifest())


def test_content_supplement():
    runtime = ART / "public-ppo-schema13-v114-fast18b"
    if not runtime.exists():
        pytest.skip("Requires the pinned v0.114.0 English localization files")
    assert vocab.extract_content(runtime) == json.loads(vocab._CONTENT.read_bytes())


def test_tampered_content_rejected(tmp_path, monkeypatch):
    bogus = tmp_path / "untrusted.json"
    bogus.write_text("{}", encoding="ascii")
    vocab._freeze.cache_clear()
    monkeypatch.setattr(vocab, "_CONTENT", bogus)
    with pytest.raises(ValueError, match="content supplement"):
        vocab.build_public_vocab()


def test_all_declared_terms_match_tensor_codec():
    pytest.importorskip("torch")
    from schema14_tensor import _terms

    fields, strings = vocab._contract(json.loads(vocab._CONTENT.read_bytes()), *vocab._models())
    keys = {k for k, _ in _terms(dict.fromkeys(fields, 0))}
    for field, names in strings.items():
        for value in names:
            keys.update(k for k, _ in _terms({field: value}))
    assert keys | {"<pad>"} == set(vocab.build_public_vocab())


def test_bounded_keys_preserve_modifiers_and_strict_ids():
    pytest.importorskip("torch")
    from schema14_tensor import collate_public

    table = vocab.build_public_vocab()
    one = dict(id="CARD.STRIKE_SILENT", upgrades=1, enchantment_state=dict(id="ENCHANTMENT.NIMBLE", amount=2))
    two = dict(id="CARD.DEFEND_SILENT", upgrades=3, affliction_state=dict(id="AFFLICTION.HEXED", amount=4))
    state = dict(decision="combat_play", player=dict(deck=[one, one, two]), hand=[], enemies=[])

    def example():
        p = encode_public(state)
        return p, encode_actions(state, [SimpleNamespace(kind="end_turn", args={})], p)

    base = example()
    mods = [row for row in base[0]["records"] if row["role"] == "deck_modifier"]
    assert len(mods) == 2 and any(m.get("copies.CARD.STRIKE_SILENT") == 2 for m in mods)
    state["player"]["deck"].reverse()
    assert example()[0] == base[0]
    one["upgrades"] = 1000000
    a = collate_public([base], table)
    b = collate_public([example()], table)
    assert a["public_ids"].equal(b["public_ids"])
    assert not a["public_weights"].equal(b["public_weights"])
    for item, name in ((one, "CARD.NOT_IN_CATALOG"), (one["enchantment_state"], "ENCHANTMENT.NEW")):
        old = item["id"]
        item["id"] = name
        with pytest.raises(ValueError, match="Unknown frozen"):
            collate_public([example()], table)
        item["id"] = old
    with pytest.raises(ValueError, match="intent count"):
        encode_public(dict(state, enemies=[dict(id="MONSTER.TEST_SUBJECT",
                                                intents=[dict(type="Attack")] * (1 + MAX_INTENTS))]))
    with pytest.raises(ValueError, match="string variable"):
        encode_public(dict(state, player=dict(relics=[dict(id="RELIC.PEN_NIB", vars={"NewRelic": "x"})])))


def _mixed(path):
    from audit_schema13 import CACHE_SHA

    class Archive(pickle.Unpickler):
        def find_class(self, module, name):
            return {("sts2rl.native", "Action"): SimpleNamespace, ("collections", "deque"): deque,
                    ("schema12_features", "CommandHistory"): SimpleNamespace}[module, name]

    with path.open("rb") as stream:
        assert sha256(stream.read()).hexdigest() == CACHE_SHA
        stream.seek(0)
        for _ in range(500):
            (state, actions), _ = Archive(stream).load()
            state["observed_history"] = [(k, v) for k, v, _ in state["observed_history"]._commands]
            yield state, actions
        assert not stream.read(1)


def _macro(path, version, legal):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == _ARCHIVES[version]
    for entry in json.loads(raw):
        state = entry["state"]
        yield state, legal(state)


@pytest.mark.parametrize("version", [16916, *_ARCHIVES])
def test_archive_coverage_and_bytes(version, monkeypatch):
    pytest.importorskip("torch")
    from schema14_tensor import _terms, collate_public
    import strategy_cases as cases

    path = (ART / "pimc-tuning-v16916/inputs.pkl" if version == 16916 else
            ART / f"public-ppo-schema13-v114-main/ema-eval/v{version}/macro-states.json")
    if not path.exists() or (version != 16916 and not cases.SOURCE.exists()):
        pytest.skip("Requires pinned local decision archive and offline legal command bridge")
    table = vocab.build_public_vocab()
    if version == 16916:
        menus = _mixed(path)
    else:
        monkeypatch.syspath_prepend(str(cases.SOURCE))
        menus = _macro(path, version, cases.legal_actions())

    counts = Counter()
    seen = set()
    largest = []
    peak = 0
    for i, (state, actions) in enumerate(menus):
        public = encode_public(state)
        menu = encode_actions(state, actions, public)
        dims = []
        for side in (public, menu):
            width = 0
            for record in side["records"]:
                terms = list(_terms(record))
                seen.update(k for k, _ in terms)
                width = max(width, len(terms))
            dims.append((len(side["records"]), width))
        (t, f), (n, a) = dims
        # CPU collate_public single-menu layout: int64 IDs, FP32 weights,
        # validity, int64 history age, macro, int64 mode, owner and two references.
        size = 12 * (t*f + n*a) + 9*t + 1 + 8 + 24*n
        if size > peak:
            largest, peak = [(public, menu)], size
        counts.update(menus=1, commands=n, bytes=size)
        if state["decision"] == "card_reward" and not state.get("reward_alternatives"):
            counts["rewards"] += 1
            if version == 27696 and i in _PRIOR_FAILURES:
                counts["previous_failures"] += 1
    assert not seen.difference(table), sorted(seen.difference(table))[:25]
    batch = collate_public(largest, table)
    assert sum(t.numel() * t.element_size() for t in batch.values()) == peak
    assert counts["menus"] == (500 if version == 16916 else 256)
    if version != 16916:
        assert counts["rewards"] == 86
    if version == 27696:
        assert counts["previous_failures"] == 40
    print(version, dict(counts), "distinct_terms", len(seen), "peak_bytes", peak,
          "embedding_fp32_bytes_at_256", len(table)*256*4)


def test_pinned_rest_site_options():
    runtime = ART / "public-ppo-schema13-v114-fast18b"
    if not runtime.is_dir():
        pytest.skip("Requires the pinned game tables")
    labels = json.loads((runtime / "localization_eng/rest_site_ui.json").read_bytes())
    table = vocab.build_public_vocab()
    options = [k[7:-5] for k in labels if k.startswith("OPTION_") and k.endswith(".name")]
    assert "RESTORE" in options
    for option in options:
        assert json.dumps(["str", "option_id", option]) in table

def test_event_catalog_coverage():
    """Exercise all pinned event option keys and generated title families offline."""
    from schema14_public import _menu, _variables
    from schema14_tensor import _encode, _term_key, _TITLE_TABLE
    table = vocab.build_public_vocab()
    failures = []
    count = 0

    def check(field, label, expected=None):
        nonlocal count
        count += 1
        try:
            terms = next(_encode([_variables({"vars": {field: label}})], table))
            if expected:
                assert terms == [(table[_term_key(*expected)], 1.0)]
        except (ValueError, KeyError, AssertionError) as error:
            failures.append((field, label, str(error)))

    content = json.loads(vocab._CONTENT.read_bytes())
    for key in content["options"]:
        rows = []
        _menu({"decision": "event_choice", "event_id": "EVENT." + key.split(".")[0],
               "options": [{"text_key": key}]}, lambda role, row, index: rows.append(row))
        list(_encode(rows, table))
    for field, family in _TITLE_TABLE.items():
        name = field.removeprefix("vars.")
        for label, title in vocab.displayed_titles(family).items():
            if _term_key("str", field, title) in table:
                check(name, label, ("str", field, title))
    for label in content["card_names"] + ["Fine Dagger", "Dingy Dagger", "Pristine Dagger"]:
        for suffix in ("", "+", "+2"):
            check("RandomCard", label + suffix)
    check("WingsTitle", "MIGHTY_WINGS.title", ("str", "vars.relic", "MIGHTY_WINGS.title"))
    for name in ("BATH_ROBES", "BATH_TOWEL"):
        check(name.replace("_", "") + "Description", name + ".eventDescription")
    for field in ("Potion", "Relic"):
        check(field, field, ("present", "vars." + field.lower()))
    for field, value in (("WingsTitle", "TOY_BOX.title"), ("RandomRelic", "No such relic"),
                         ("Card", ""), ("BathRobesDescription", "BATH_TOWEL.eventDescription")):
        with pytest.raises(ValueError):
            next(_encode([_variables({"vars": {field: value}})], table))
    print("options", len(content["options"]), "event variants", count)
    assert not failures, failures[:12]


def test_event_source_declarations():
    """Check actual event DynamicVars, excluding Trial's local story template."""
    import re
    from schema14_public import _variables
    from schema14_tensor import _encode
    root = ART / "v114-parity-inspect/MegaCrit.Sts2.Core.Models.Events"
    if not root.is_dir():
        pytest.skip("Optional pinned v0.114 event source")
    table = vocab.build_public_vocab()
    failures = []
    count = 0
    for path in root.glob("*.cs"):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip().startswith("new StringVar("):
                continue
            field = line.split('"')[1]
            model = re.search(r'ModelDb\.\w+<([\w.]+)>', line)
            if model:
                name = model[1].split(".")[-1]
                title = re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper()
                label = title + (".description" if "DynamicDescription" in line else ".title")
            else:
                label = line.split('"')[3] if line.count('"') >= 4 else ""
            count += 1
            try:
                next(_encode([_variables({"vars": {field: label}})], table))
            except ValueError as error:
                failures.append((path.name, field, label, str(error)))
    print("StringVar declarations", count)
    assert count == 48
    assert not failures, failures
