import schema15_eval_milestone as ev


def test_entry_rarities_count_copies_and_upgraded_cards():
    deck = [
        dict(id="CARD.STRIKE_SILENT"),
        dict(id="CARD.DAGGER_SPRAY"),
        dict(id="CARD.NOXIOUS_FUMES"),
        dict(id="CARD.BURST", upgrades=2),
        dict(id="CARD.BURST", upgraded=True),
        dict(id="CARD.BURST"),
        dict(rarity="CARD_RARITY.RARE", upgrade_level=1),
        dict(rarity="Curse"),
    ]
    expected = dict(common=1, uncommon=1, rare=4, rare_upgraded=3)
    assert ev.entry_rarities(dict(player=dict(deck=deck, deck_size=len(deck)))) == expected
    assert ev.entry_rarities(dict(deck=deck)) == expected
    assert ev.entry_rarities(dict(player=dict(deck=deck, deck_size=10))) == {}
    assert ev.entry_rarities(dict(deck=[dict(id="CARD.MISSING")])) == {}
    assert ev.entry_rarities({}) == {}


def test_mixed_legacy_panel_does_not_invent_zeroes():
    entry = ev.deck_summary(dict(player=dict(deck=[dict(id="CARD.BURST")])))
    current = dict(entry, common=0, uncommon=0, rare=1, rare_upgraded=0)
    game = dict(won=False, act2_entry=current, act3_entry=None, rest_smith=0, rest_heal=0,
                card_reward_skip=0, card_reward_total=1, map_elite=0, rest_total=0, steps=1)
    assert ev.summarize([game])["act2_entry"]["rare"] == 1
    assert "rare" not in ev.summarize([game, dict(game, act2_entry=entry)])["act2_entry"]
