import json
import unittest

from schema14_human_pool import HumanPool, PATCH


class PoolTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(schema="human-deck-v1", patch=PATCH, verified=True, issues=[],
                        run_id="a", act=2, room="elite", floor=27, hp=42, max_hp=73,
                        deck=[dict(id="CARD.SURVIVOR", upgrades=1),
                              dict(id="CARD.REFLEX", upgrades=0)],
                        relics=["RELIC.RING_OF_THE_SNAKE"], potions=["POTION.FIRE_POTION"])
        data = dict(current_act_index=1, ascension=10, players=[dict(deck=[], gold=50)])
        self.ticket = dict(group=[2, "Elite", 0], synthetic="mix/9/0/1",
                           synthetic_save=dict(load=dict(json=json.dumps(data)), prefix=[1]))

    def test_inventory(self):
        pool = HumanPool([self.row], [])
        before = json.dumps(self.ticket)
        request, pin = pool.scenario(self.ticket, 25)
        self.assertEqual((request, pin), pool.scenario(self.ticket, 25))
        self.assertEqual(json.dumps(self.ticket), before)
        p, = json.loads(request["load"]["json"])["players"]
        self.assertEqual([(c["id"], c["current_upgrade_level"]) for c in p["deck"]],
                         [("CARD.SURVIVOR", 1), ("CARD.REFLEX", 0)])
        self.assertEqual((p["current_hp"], p["max_hp"], p["gold"]), (42, 73, 50))
        self.assertEqual(p["potions"][0]["id"], "POTION.FIRE_POTION")
        self.assertEqual(request["map_relics"], (("RELIC.RING_OF_THE_SNAKE", "Normal"),))

    def test_exclusion(self):
        for pool in (HumanPool([self.row], ["a"]), HumanPool([self.row], [], ["a"]),
                     HumanPool([dict(self.row, deck=[dict(self.row["deck"][0], enchantment={})])], [])):
            self.assertIsNone(pool.scenario(self.ticket, 27))
        with self.assertRaises(ValueError):
            HumanPool([dict(self.row, patch="v0.115.0")], [])

    def test_slot(self):
        pool = HumanPool([self.row], [])
        self.assertIsNone(pool.scenario({}, 27))
        self.assertIsNone(pool.scenario(self.ticket, 24))
        for group in ([2, "Boss", 0], [1, "Elite", 0], [2, "Elite", 2]):
            self.assertIsNone(pool.scenario(dict(self.ticket, group=group), 27))

    def test_chain_only_first_inventory_and_original_fallback(self):
        from schema14_bank import pack
        from schema14_save import MapSave, SaveCache
        from schema14_human_pool import replacement_report, source_slot
        from hashlib import sha256

        run = next(str(i) for i in range(500) if source_slot(str(i)) == 0)
        row = dict(self.row, act=3, room="boss", floor=47, run_id=run)
        spent = dict(row, floor=48, hp=1)
        command = {"cmd":"map"}
        save = MapSave(json.dumps(dict(ascension=10, current_act_index=2,
                                       map_point_history=[list(range(47))], players=[{}])),
                       (), "s", command, 0)
        def draw(rows, number=1, enabled=True, shell=save):
            pool = HumanPool(rows, [], bounded=True, lane=0, reset=True)
            report = replacement_report(pool)
            if enabled:
                report.chain_generation = 0
            entry = dict(group=[3,"Boss",number], seed="s", boss=True, digest="k", prefix=[command])
            report.reset_batch([("k",3,pack(entry,shell),"uniform",None,0,0,0)]*32)
            cache = SaveCache()
            tickets = [report.take(cache) for _ in range(32)]
            self.assertEqual(report.used, ["k"]*32)
            return tickets
        hits = [i for i in range(32) if sha256(f"boss/mix/0/0/{i}".encode()).digest()[0]<64]
        tickets = draw([spent,row])
        self.assertEqual([i for i,t in enumerate(tickets) if "human_source" in t], hits[:1])
        t = tickets[hits[0]]
        self.assertTrue(t["chain"])
        self.assertIsNone(t["digest"])
        self.assertEqual(json.loads(t["synthetic_save"]["load"]["json"])["players"][0]["current_hp"],42)
        for originals in (draw([spent]),draw([row],2),draw([row],enabled=False),draw([row],shell=None)):
            self.assertTrue(all(x["digest"]=="k" and "synthetic" not in x for x in originals))

    def test_planned_only(self):
        from schema14_bank import pack
        from schema14_save import MapSave
        from schema14_human_pool import replacement_report

        player = dict(max_hp=80)
        save = MapSave(json.dumps(dict(ascension=10, current_act_index=1,
                                       map_point_history=[list(range(27))], players=[player])),
                       (), "s", {}, 0)
        payload = pack(dict(group=[2, "Elite", 0]), save)
        report = replacement_report(HumanPool([self.row], []))
        for mode in ("mix", "generated_fallback"):
            report.reset_batch([("mix/7/2/0", 0, payload, mode, None, 0, 0, 0)])
            ticket = report.take(None)
            self.assertEqual("human_source" in ticket, mode == "mix")
            self.assertEqual(report.used, ["mix/7/2/0"])
            self.assertEqual(report.metrics["draws"], 1)

    def test_limit_across_workers(self):
        from schema14_human_pool import source_slot
        run = next(str(i) for i in range(500) if source_slot(str(i)) == 0)
        row = dict(self.row, run_id=run, relics=["RELIC.POTION_BELT", "RELIC.PHIAL_HOLSTER"])
        pool = HumanPool([row], [], bounded=True)
        for generation in range(5):
            for lane in range(6):
                ticket = dict(self.ticket, synthetic=f"mix/{generation}/{lane}/0")
                result = pool.scenario(ticket, 27)
                self.assertEqual(result is not None, lane == 0 and generation in (0, 4))
                if result:
                    player, = json.loads(result[0]["load"]["json"])["players"]
                    self.assertEqual(player["max_potion_slot_count"], 5)
                    self.assertIsNone(pool.scenario(dict(ticket, synthetic=f"mix/{generation}/{lane}/1"), 27))

    def test_holdout_and_rewind(self):
        from schema14_human_pool import source_slot
        run = next(str(i) for i in range(500) if source_slot(str(i)) is None)
        pool = HumanPool([dict(self.row, run_id=run)], [], bounded=True, lane=0)
        self.assertFalse(pool.index)
        self.assertIsNone(pool.scenario(self.ticket, 27))
        for key in ("mix/8/0/1", "mix/9/1/1", "mix/9/0/128"):
            with self.assertRaises(ValueError):
                pool.scenario(dict(self.ticket, synthetic=key), 27)

    def test_pinned_or_rejected(self):
        from schema14_human_pool import roster, ROSTERS
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / f"roster-{ROSTERS[0]}.jsonl").write_bytes(b"edited")
            with self.assertRaises(ValueError):
                roster(root, 0)

    def test_no_human_boss_chain(self):
        pool = HumanPool([dict(self.row, act=3, room="boss")], [])
        for n in (1, 2):
            self.assertIsNone(pool.scenario(dict(self.ticket, group=[3, "Boss", n]), 27))

    def test_static_modifier_opt_in(self):
        mod = dict(id="ENCHANTMENT.NIMBLE", amount=2)
        row = dict(self.row, deck=[dict(self.row["deck"][0], enchantment=mod)])
        self.assertIsNone(HumanPool([row], []).scenario(self.ticket, 27))
        pool = HumanPool([row], [], static_ids={mod["id"]})
        request, _ = pool.scenario(self.ticket, 27)
        card = json.loads(request["load"]["json"])["players"][0]["deck"][0]
        self.assertEqual(card["enchantment"], mod)
        for bad in (dict(mod, amount=True), dict(mod, amount=0), dict(mod, id="ENCHANTMENT.GOOPY"),
                    dict(mod, extra=1)):
            other = dict(row, deck=[dict(row["deck"][0], enchantment=bad)])
            pool = HumanPool([other], [], static_ids={bad["id"]})
            self.assertIsNone(pool.scenario(self.ticket, 27))

    def test_reset_preserves_known_mod_and_drops_only_unknown(self):
        mod = dict(id="ENCHANTMENT.NIMBLE", amount=2)
        deck = [dict(self.row["deck"][0], enchantment=mod),
                dict(self.row["deck"][1], enchantment=dict(id="ENCHANTMENT.UNKNOWN", amount=1))]
        row = dict(self.row, deck=deck, relics=["RELIC.PEN_NIB", "RELIC.LIZARD_TAIL",
                                              "RELIC.WUPPY", "RELIC.PUMPKIN_CANDLE"])
        pool = HumanPool([row], [], static_ids={mod["id"]}, reset=True)
        request, _ = pool.scenario(self.ticket, 27)
        player, = json.loads(request["load"]["json"])["players"]
        a, b = player["deck"]
        self.assertEqual(a["enchantment"], mod)
        self.assertEqual(a["current_upgrade_level"], 1)
        self.assertEqual(b["id"], "CARD.REFLEX")
        self.assertNotIn("enchantment", b)
        self.assertIn("enchantment", deck[1])
        pen, tail, pet, candle = player["relics"]
        self.assertNotIn("props", pen)
        self.assertNotIn("props", tail)
        self.assertEqual({i["name"]:i["value"] for i in pet["props"]["ints"]}, {"MaxHp":60,"CurrentHp":60})
        self.assertEqual(candle["props"]["ints"], [{"name":"KindleCount","value":5}])
