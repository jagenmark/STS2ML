"""Regression cases for continuous Schema 14 training."""
import pytest

from schema14_main import block_sizes


def test_checkpoint_grid_on_resume():
    for start in (0, 4, 16, 48, 240, 256, 512):
        counts = list(block_sizes(start))
        assert start + sum(counts) == (start // 256 + 1) * 256
        assert all(0 < n <= 16 for n in counts)
    assert list(block_sizes(4))[0] == 12


def test_rendered_upgrade_uses_existing_vocabulary():
    from schema14_vocab import build_public_vocab
    from schema14_tensor import _encode
    vocab = build_public_vocab()
    def encode(name, **extra):
        return next(_encode([{"vars.randomcard": name, **extra}], vocab))
    assert encode("Sucker Punch+") == encode("Sucker Punch", upgrades=1)
    assert encode("Sucker Punch+2") == encode("Sucker Punch", upgrades=2)
    assert encode("Sucker Punch+") != encode("Sucker Punch")
    with pytest.raises(ValueError):
        encode("NOT A KNOWN TITLE+")
    names = ("Dingy Dagger", "Fine Dagger", "Pristine Dagger")
    assert len({tuple(encode(name)) for name in names}) == 3
    assert encode("Pristine Dagger+2") != encode("Pristine Dagger")


def test_stone_potion_label():
    from schema14_public import _variables
    from schema14_vocab import build_public_vocab
    from schema14_tensor import _encode
    vocab = build_public_vocab()
    def encode(label):
        return next(_encode([_variables({"vars": {"DrinkRandomPotion": label}})], vocab))
    assert encode("Swift Potion") == encode("SWIFT_POTION.title")
    with pytest.raises(ValueError):
        encode("unknown potion")


def test_relic_wax_prefix():
    from schema14_public import _variables
    from schema14_vocab import build_public_vocab
    from schema14_tensor import _encode
    vocab = build_public_vocab()

    def encode(field, label):
        return next(_encode([_variables({"vars": {field: label}})], vocab))

    assert encode("Relic", "TOY_BOX.waxRelicPrefix") == encode("Relic", "TOY_BOX.title")
    with pytest.raises(ValueError, match="Unknown frozen public feature"):
        encode("Relic", "TOY_BOX.unknown")
    for slot in ("Top", "Middle", "Bottom"):
        field = slot + "RelicOwned"
        assert encode(field, "TOY_BOX.waxRelicPrefix") == encode(field, "TOY_BOX.title")
        with pytest.raises(ValueError, match="Unknown frozen public feature"):
            encode(field, "TOY_BOX.unknown")
        with pytest.raises(ValueError, match="Unknown frozen public feature"):
            encode(slot + "RelicNew", "TOY_BOX.waxRelicPrefix")


def test_event_model_title():
    from schema14_public import _menu
    from schema14_vocab import build_public_vocab
    from schema14_tensor import _encode
    vocab = build_public_vocab()

    def encode(title):
        rows = []
        _menu({"decision": "event_choice", "options": [{"text_key": title}]},
              lambda role, row, index: rows.append(row))
        return next(_encode(rows, vocab))

    assert encode("MR_STRUGGLES.title") == next(_encode([{"initial_option": "MR_STRUGGLES"}], vocab))
    with pytest.raises(ValueError, match="Unknown frozen public feature"):
        encode("UNKNOWN_MODEL.title")
