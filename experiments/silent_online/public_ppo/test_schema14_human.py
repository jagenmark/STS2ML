"""Only an injected Python host. No process, model, or training."""
import json
from types import SimpleNamespace
import unittest

from schema14_env import Frame, Lane, legal_actions
from schema14_human import HumanPractice, PATCH, read_snapshots
from schema14_human_eval import Offers, compare, compare_traces


ROW = dict(schema="human-deck-v1", patch=PATCH, run_id="anon", act=1, floor=2,
           deck=[dict(id="CARD.A", upgrades=1), dict(id="CARD.A", upgrades=0)],
           hp=25, max_hp=50, potions=["POTION.B"], relics=["RELIC.C"],
           verified=True, issues=[], extra="preserved")
KEY = "anon", 1, 2


class Host:
    context = dict(act=1, floor=2)

    def reset(self, seed):
        self.player = dict(hp=25, max_hp=50, deck=ROW["deck"], deck_size=2,
                           relics=[dict(id="RELIC.C")], potions=[dict(id="POTION.B", can_use=False)])
        return dict(decision="map_select", context=self.context, player=self.player,
                    choices=[dict(row=1, col=1)])

    def request(self, payload):
        return dict(type="map", context=self.context, rows=[])

    def step(self, command):
        if command["action"] == "select_map_node":
            return dict(decision="combat_play", context=dict(act=1, floor=3, room_type="Elite"),
                        player=dict(self.player, hp=24), enemies=[dict(hp=8, max_hp=8, id="M")],
                        hand=[])
        return dict(decision="card_reward", player=dict(self.player, hp=20),
                    cards=ROW["deck"], can_skip=True)


def collector():
    return SimpleNamespace(env=Lane(Host()), practice=None, capture_private=False,
                           lane=0, private_vocab=(), _trajectory=0, _step=0, _frame=None)


def replay():
    lane = Lane(Host())
    lane.step(lane.reset("seed").actions[0])
    return lane.snapshot()


class HumanTests(unittest.TestCase):
    def test_corpus(self):
        line = json.dumps(ROW)
        self.assertEqual(read_snapshots([line]), {KEY: ROW})
        for change in (dict(deck=[dict(ROW["deck"][0], enchantment={"amount": 1})]), dict(verified=1), dict(issues=["uncertain"]), dict(act=True),
                       dict(floor=-1), dict(hp=51), dict(relics=[None]), dict(ascension=9),
                       dict(deck=[dict(id="A", upgrades=False)]), dict(patch="v0.115.0")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read_snapshots([json.dumps(dict(ROW, **change))])
        for lines in ([], [line, line], [line[:-1] + ', "verified": true}']):
            with self.assertRaises(ValueError):
                read_snapshots(lines)

    def test_real_lane_and_reward(self):
        c = collector()
        adapter = HumanPractice(c, {KEY: ROW}, {KEY: replay()})
        self.assertTrue(adapter.draw())
        before = c._frame
        self.assertEqual(before.steps, 0)
        self.assertEqual(before.state["observed_history"][0][0], "select_map_node")
        after = adapter.transition(before, c.env.step(before.actions[0]))
        self.assertTrue(after.done and after.won)
        self.assertEqual(after.steps, 1)
        self.assertAlmostEqual(after.reward, 1 - 4 / 50)
        with self.assertRaises(RuntimeError):
            adapter.checkpoint()

    def test_refuse_divergence(self):
        for change in (dict(deck=ROW["deck"][::-1]), dict(potions=[]),
                       dict(relics=["RELIC.D"]), dict(hp=24), dict(max_hp=55), dict(room="boss")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                HumanPractice(collector(), {KEY: dict(ROW, **change)}, {KEY: replay()}).draw()
        for proof in ({}, {KEY: dict(replay(), choices=[])}, {KEY: dict(replay(), digest="x")},
                      {KEY: dict(replay(), choices=[["x", 0]])}):
            with self.assertRaises(ValueError):
                HumanPractice(collector(), {KEY: ROW}, proof).draw()
        c = collector()
        c.overlap_restore = True
        with self.assertRaises(ValueError):
            HumanPractice(c, {KEY: ROW}, {KEY: replay()})

    def test_conditional_transfer(self):
        a, b = Offers(patch=PATCH), Offers(patch=PATCH)
        s = dict(decision="card_reward", cards=[dict(card, index=i+4)
                                               for i, card in enumerate(ROW["deck"])],
                 can_skip=True, reward_alternatives=["REROLL"])
        frame = Frame(s, legal_actions(s), 0., False, False, False, 2)
        for arm, index in [(a, 2), (b, 1), (b, 3)]:
            arm.observe(frame, frame.actions[index], practice=False)
        self.assertEqual(compare(a, b)["delta"], {"CARD.A": .5})
        self.assertEqual(b.report()["alternatives"], 1)
        self.assertEqual(a.report()["skips"], 1)
        self.assertEqual(compare(a, Offers(patch=PATCH))["delta"], {"CARD.A": None})
        with self.assertRaises(ValueError):
            a.observe(frame, frame.actions[0], practice=True)
        with self.assertRaises(ValueError):
            a.observe(frame, legal_actions(s)[0], practice=False)
        with self.assertRaises(ValueError):
            Offers(patch="other")

    def test_matched_natural_panels(self):
        def panel(seed, pick):
            entry = dict(seed=seed, skip=not pick, cards=[dict(id="CARD.A", picked=pick)])
            return [(dict(seed=seed), SimpleNamespace(rewards=[entry]))]

        a, b = panel("s", False), panel("s", True)
        self.assertEqual(compare_traces(a, b, patch=PATCH)["delta"], {"CARD.A": 1.})
        for bad in (panel("t", False), b + b):
            with self.assertRaises(ValueError):
                compare_traces(a, bad, patch=PATCH)
