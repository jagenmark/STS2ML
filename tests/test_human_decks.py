import unittest

from scripts import human_decks as h


def point(kind, **changes):
    stats = dict(player_id=1, current_hp=56, max_hp=70, hp_healed=56,
                 max_hp_gained=0, is_affected_by_fur_coat=False)
    stats.update(changes)
    return dict(map_point_type=kind, player_stats=[stats],
                rooms=[dict(room_type="event" if kind == "ancient" else kind)])


class HumanDeckTests(unittest.TestCase):
    def test_prefix_independent_of_fight_and_terminal(self):
        points = [point("ancient"), point("monster", current_hp=15,
                  cards_gained=[dict(id="CARD.X", current_upgrade_level=1)]),
                  point("elite", current_hp=0)]
        run = dict(map_point_history=[points], win=False)
        first, second = h.snapshots(run)
        self.assertEqual((first["floor"], first["hp"], len(first["deck"])), (1, 56, 13))
        self.assertEqual(second["deck"][-1], dict(id="CARD.X", upgrades=1))
        self.assertEqual(second["hp"], 15)
        points[1].pop("player_stats")
        run.update(win=True, players=[dict(deck=["future"])])
        stream = h.snapshots(run)
        self.assertEqual(first, next(stream))
        with self.assertRaises(KeyError):
            next(stream)

    def test_shop_and_transform(self):
        potion = dict(choice="POTION.X", was_picked=True)
        change = dict(original_card=dict(id="CARD.NEUTRALIZE"), final_card=dict(id="CARD.X"))
        points = [point("ancient", cards_transformed=[change]),
                  point("shop", bought_potions=["POTION.X"], potion_choices=[potion]),
                  point("monster", potion_used=["POTION.X"]), point("boss")]
        first, second = h.snapshots(dict(map_point_history=[points]))
        self.assertEqual(first["potions"], ["POTION.X"])
        self.assertEqual(second["potions"], [])
        self.assertEqual(len(first["deck"]), 13)
        self.assertEqual(first["deck"][-1]["id"], "CARD.X")

    def test_bad_prefix(self):
        for changes in [dict(current_hp=True), dict(hp_healed=70), dict(current_hp=0),
                        dict(cards_enchanted=[{}]), dict(potion_used=["POTION.X"]),
                        dict(cards_gained=[dict(id="CARD.X", props={})]),
                        dict(relic_choices=[dict(choice="RELIC.X", was_picked=1)])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                list(h.snapshots(dict(map_point_history=[[point("ancient", **changes), point("boss")]])))

    def test_joint_disjoint_mutations(self):
        target = dict(id="CARD.DEFEND_SILENT", enchantment=dict(id="ENCHANTMENT.NIMBLE", amount=2))
        points = [point("ancient", cards_enchanted=[dict(card=target, enchantment="ENCHANTMENT.NIMBLE")],
                        cards_gained=[dict(id="CARD.X")], cards_removed=[dict(id="CARD.STRIKE_SILENT")],
                        upgraded_cards=["CARD.SURVIVOR"]), point("elite")]
        row, = h.snapshots(dict(map_point_history=[points]))
        self.assertEqual(len(row["deck"]), 13)
        self.assertEqual([x.get("enchantment") for x in row["deck"] if "enchantment" in x], [target["enchantment"]])
        self.assertIn(dict(id="CARD.SURVIVOR", upgrades=1), row["deck"])
        points[0]["player_stats"][0]["upgraded_cards"] = ["CARD.X"]
        with self.assertRaisesRegex(ValueError, "mutation_order"):
            list(h.snapshots(dict(map_point_history=[points])))

    def test_dynamic_enchantment(self):
        with self.assertRaisesRegex(ValueError, "dynamic_enchantment"):
            h.card(dict(id="CARD.X", enchantment=dict(id="ENCHANTMENT.GOOPY", amount=2)))

    def test_prior_only(self):
        records = [(str(i), 1, i*10+1, i*10+5, i < 12) for i in range(20)]
        records += [("overlap", 1, 101, 201, True), ("now", 1, 201, 202, False),
                    ("tie", 1, 201, 203, True), ("unknown", None, 300, 301, True)]
        ratings = dict(h.ratings(records[::-1]))
        self.assertEqual(ratings["now"], dict(prior_runs=20, prior_wins=12, strong=True))
        self.assertEqual(ratings["now"], ratings["tie"])
        self.assertIsNone(ratings["19"]["strong"])
        self.assertIsNone(ratings["unknown"]["strong"])
        self.assertFalse(h.strong(20, 8))
