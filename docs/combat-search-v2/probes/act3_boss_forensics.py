"""Forensic Act 3 Boss 1 diagnostics on real v72_v5e runs.

Harvests seeds that previously reached Act 3 from saved CSV28DEV / CSV29DEV / CSV30CONF
eval logs, replays them with v72_v5e, and records detailed turn-by-turn mechanics,
search fallback rates, phase transitions (TEST_SUBJECT ADAPTABLE, QUEEN + TORCH_HEAD_AMALGAM,
AEONGLASS WITHERING_PRESENCE / WITHER damage), potion usage, and death causes.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from overnight_v68 import MAIN_REPO
from sts2rl.combat_search_v2.planner import search as v2_search
from sts2rl.combat_search_v2.state import END_TURN, project
from sts2rl.combat_search_v2.transitions import legal
from sts2rl.deployed_controller import DeployedController
from sts2rl.host_pool import lease_native_session
from v72_resilient_csv32 import build_v72_bundle

WT = Path(r"C:\Users\gosee\.t3\worktrees\STS2ML\codex-a10-v68-human-ml--fe7a6f56de75ee4e")
HOST_DLL = str(
    MAIN_REPO
    / "artifacts"
    / "a10-conversion-20261121"
    / "runtime"
    / "src"
    / "Sts2Headless"
    / "bin"
    / "Curriculum"
    / "net9.0"
    / "Sts2Headless.dll"
)


def harvest_act3_seeds(max_seeds: int = 90) -> list[tuple[str, str]]:
    """Find (seed, mode) pairs that reached Act 3 Boss 1 (or Act 3) in saved v70 eval archives."""
    boss_seeds: dict[str, str] = {}
    act3_seeds: dict[str, str] = {}
    search_dirs = [
        MAIN_REPO / "artifacts" / "v70-act3-wins-wave2-20261126" / "csv30conf",
        MAIN_REPO / "artifacts" / "v70-act3-wins-wave2-20261126" / "csv29dev",
        MAIN_REPO / "artifacts" / "v70-act3-overnight-20261126" / "csv28dev",
    ]
    for root in search_dirs:
        if not root.exists():
            continue
        for sub in root.iterdir():
            if not sub.is_dir() or sub.name == "bundles":
                continue
            for p in sub.glob("*.json.gz"):
                seed = p.stem[:-5] if p.stem.endswith(".json") else p.stem
                if seed in boss_seeds:
                    continue
                try:
                    r = json.loads(gzip.decompress(p.read_bytes()))
                except Exception:
                    continue
                mode = "seeded" if "SEEDED" in seed else "default"
                b3 = [b for b in (r.get("boss_fights") or []) if b[0] == 3]
                if b3:
                    boss_seeds[seed] = mode
                elif r.get("a2_clear") and seed not in act3_seeds:
                    act3_seeds[seed] = mode
    out = list(boss_seeds.items())
    if len(out) < max_seeds:
        for s, m in act3_seeds.items():
            if s not in boss_seeds:
                out.append((s, m))
            if len(out) >= max_seeds:
                break
    return out[:max_seeds]


def _run_forensic_seed(args: tuple[Path, str, str, int]) -> list[dict]:
    bundle_path, seed, mode, idx = args
    fights: list[dict] = []
    with TemporaryDirectory() as td:
        with lease_native_session(
            MAIN_REPO, Path(td) / "sess", ascension=10, host_path=HOST_DLL, act_list=mode
        ) as game:
            ctrl = DeployedController.from_bundle(bundle_path, macro_seed=7000 + idx)
            if ctrl.combat_v2 is not None:
                ctrl.combat_v2.records = []
            st = game.reset(seed)

            cur_fight: dict | None = None
            cur_turn_actions: list[str] = []
            last_round = -1
            fake_victories = 0

            for _ in range(2500):
                dec = st.get("decision")
                ctx = st.get("context") or {}
                act_num = int(ctx.get("act", 1))
                floor_num = int(ctx.get("floor", 0))
                room = ctx.get("room_type", "")
                in_a3_boss = act_num == 3 and room == "Boss" and st.get("in_combat")

                if dec == "game_over":
                    if cur_fight is not None:
                        cur_fight["won"] = False
                        cur_fight["end_hp"] = 0
                        cur_fight["end_potions"] = [p["id"] for p in st["player"]["potions"]]
                        cur_fight["fake_victories"] = fake_victories
                        fights.append(cur_fight)
                        cur_fight = None
                    break

                if cur_fight is not None and not in_a3_boss:
                    cur_fight["won"] = True
                    cur_fight["end_hp"] = st["player"]["hp"]
                    cur_fight["end_potions"] = [p["id"] for p in st["player"]["potions"]]
                    cur_fight["fake_victories"] = fake_victories
                    fights.append(cur_fight)
                    cur_fight = None
                    fake_victories = 0

                if in_a3_boss and cur_fight is None:
                    cur_fight = {
                        "seed": seed,
                        "mode": mode,
                        "floor": floor_num,
                        "enemies_init": [
                            {
                                "id": e["id"],
                                "hp": e["hp"],
                                "max_hp": e["max_hp"],
                                "powers": [(p["id"], p["amount"]) for p in (e.get("powers") or [])],
                            }
                            for e in st.get("enemies", [])
                        ],
                        "start_hp": st["player"]["hp"],
                        "max_hp": st["player"]["max_hp"],
                        "start_potions": [p["id"] for p in st["player"]["potions"]],
                        "relics": [r["id"] for r in st["player"].get("relics", [])],
                        "deck_size": len(st["player"].get("deck", [])),
                        "turns": [],
                        "fallbacks": Counter(),
                        "search_decisions": 0,
                        "fallback_decisions": 0,
                        "potions_used": [],
                        "phase_events": [],
                    }
                    last_round = -1
                    cur_turn_actions = []

                if in_a3_boss and dec == "combat_play":
                    rnd = int(st.get("round", 1))
                    if rnd != last_round:
                        if cur_turn_actions and cur_fight["turns"]:
                            cur_fight["turns"][-1]["actions"] = cur_turn_actions
                        cur_turn_actions = []
                        last_round = rnd
                        wither_in_hand = [
                            (c.get("id"), c.get("stats"))
                            for c in st.get("hand", [])
                            if "WITHER" in (c.get("id") or "")
                        ]
                        cur_fight["turns"].append(
                            {
                                "round": rnd,
                                "hp": st["player"]["hp"],
                                "block": st["player"].get("block", 0),
                                "energy": st.get("energy", 0),
                                "potions": [p["id"] for p in st["player"]["potions"]],
                                "p_powers": [(p["id"], p["amount"]) for p in (st.get("player_powers") or [])],
                                "enemies": [
                                    {
                                        "id": e["id"],
                                        "hp": e["hp"],
                                        "max_hp": e["max_hp"],
                                        "block": e.get("block", 0),
                                        "powers": [(p["id"], p["amount"]) for p in (e.get("powers") or [])],
                                        "intents": [
                                            (i.get("type"), i.get("damage"), i.get("hits", 1))
                                            for i in (e.get("intents") or [])
                                        ],
                                    }
                                    for e in st.get("enemies", [])
                                ],
                                "wither_hand": wither_in_hand,
                                "actions": [],
                            }
                        )

                    # Check if search predicts a fake VICTORY while TEST_SUBJECT has ADAPTABLE
                    if any("TEST_SUBJECT" in e["id"] and any("ADAPTABLE" in p["id"] for p in (e.get("powers") or [])) for e in st.get("enemies", [])):
                        try:
                            proj = project(st, late_prompts=True, silent_cards_v66=True, silent_cards_v67=True, resilient_v72=True)
                            res = v2_search(proj, legal(proj.state), END_TURN, ctrl.combat_v2.config)
                            if res.line is not None and res.line.state.outcome == "victory":
                                fake_victories += 1
                                cur_fight["phase_events"].append(
                                    f"R{rnd}: FAKE_VICTORY predicted on TEST_SUBJECT with ADAPTABLE! hp={st['player']['hp']} enemy_hp={st['enemies'][0]['hp']} choice={res.choice}"
                                )
                        except Exception:
                            pass

                rec_before = len(ctrl.combat_v2.records) if (ctrl.combat_v2 and ctrl.combat_v2.records is not None) else 0
                act = ctrl.choose(st, game)
                if cur_fight is not None and in_a3_boss:
                    # Record search stats from last combat_v2 record
                    if ctrl.combat_v2 and ctrl.combat_v2.records and len(ctrl.combat_v2.records) > rec_before:
                        rec = ctrl.combat_v2.records[-1]
                        fb = rec.get("fallback") or ""
                        if fb:
                            cur_fight["fallback_decisions"] += 1
                            cur_fight["fallbacks"][fb] += 1
                        else:
                            cur_fight["search_decisions"] += 1
                    # Compact action label
                    if act.kind == "play_card" and dec == "combat_play":
                        c = next((x for x in st["hand"] if x["index"] == act.args["card_index"]), None)
                        cname = (c["id"].removeprefix("CARD.") if c else "?")
                        t = act.args.get("target_index")
                        cur_turn_actions.append(f"{cname}->{t}" if t is not None else cname)
                    elif act.kind == "use_potion":
                        p = next((x for x in st["player"]["potions"] if x["index"] == act.args["potion_index"]), None)
                        pname = (p["id"].removeprefix("POTION.") if p else "?")
                        cur_turn_actions.append(f"POT:{pname}")
                        cur_fight["potions_used"].append((st.get("round", 0), pname))
                    elif act.kind == "end_turn":
                        cur_turn_actions.append("END")

                nxt = game.step(act)
                ctrl.observe(st, act, nxt)

                # Detect live phase transitions (e.g. TEST_SUBJECT hitting 0 HP & reviving, QUEEN/TORCH death!)
                if cur_fight is not None and in_a3_boss and nxt.get("in_combat") and nxt.get("decision") == "combat_play":
                    old_e = {e["index"]: e for e in st.get("enemies", [])}
                    new_e = {e["index"]: e for e in nxt.get("enemies", [])}
                    for ei, ne in new_e.items():
                        oe = old_e.get(ei)
                        if oe is None:
                            cur_fight["phase_events"].append(
                                f"R{st.get('round')}: SPAWN {ne['id']} hp={ne['hp']}/{ne['max_hp']}"
                            )
                        elif oe["hp"] > 0 and ne["hp"] == 0:
                            cur_fight["phase_events"].append(
                                f"R{st.get('round')}: ZERO_HP {ne['id']} powers_now={[(p['id'],p['amount']) for p in (ne.get('powers') or [])]} intents_now={ne.get('intents')} all_enemies={[(x['id'],x['hp']) for x in nxt.get('enemies',[])]}"
                            )
                        elif oe["hp"] == 0 and ne["hp"] > 0:
                            cur_fight["phase_events"].append(
                                f"R{st.get('round')}: REVIVED {ne['id']} hp={ne['hp']}/{ne['max_hp']} powers={[(p['id'],p['amount']) for p in (ne.get('powers') or [])]} intents={ne.get('intents')}"
                            )
                        elif ne["max_hp"] != oe["max_hp"]:
                            cur_fight["phase_events"].append(
                                f"R{st.get('round')}: MAX_HP_CHANGE {ne['id']} {oe['hp']}/{oe['max_hp']} -> {ne['hp']}/{ne['max_hp']} powers={[(p['id'],p['amount']) for p in (ne.get('powers') or [])]}"
                            )
                st = nxt

            if cur_fight is not None:
                if cur_turn_actions and cur_fight["turns"]:
                    cur_fight["turns"][-1]["actions"] = cur_turn_actions
                cur_fight["fallbacks"] = dict(cur_fight["fallbacks"])
                fights.append(cur_fight)
    for f in fights:
        if isinstance(f.get("fallbacks"), Counter):
            f["fallbacks"] = dict(f["fallbacks"])
    return fights


def main() -> None:
    t0 = time.perf_counter()
    seeds = harvest_act3_seeds(max_seeds=90)
    print(f"Harvested {len(seeds)} Act 3 seeds from saved archives ({time.perf_counter()-t0:.1f}s)", flush=True)

    out_dir = WT / "artifacts" / "act3-boss-forensics-20261126"
    out_dir.mkdir(parents=True, exist_ok=True)
    bpath = build_v72_bundle(
        out_dir / "bundles", "v72_v5e", resilient=True, use_smith=True, use_remove_strike=True
    )

    all_fights: list[dict] = []
    tasks = [(bpath, s, m, i) for i, (s, m) in enumerate(seeds)]
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_run_forensic_seed, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            done += 1
            all_fights.extend(fut.result())
            if done % 15 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] A3 boss fights captured: {len(all_fights)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    (out_dir / "fights.json").write_text(json.dumps(all_fights, indent=2), encoding="utf-8")

    # Summarize by boss!
    by_boss: dict[str, list[dict]] = {}
    for f in all_fights:
        key = "+".join(sorted(e["id"].removeprefix("MONSTER.") for e in f["enemies_init"]))
        by_boss.setdefault(key, []).append(f)

    print(f"\n=== ACT 3 BOSS FORENSICS SUMMARY ({len(all_fights)} fights, {(time.perf_counter()-t0):.1f}s) ===")
    for boss, flist in sorted(by_boss.items(), key=lambda kv: -len(kv[1])):
        wins = sum(1 for f in flist if f.get("won"))
        avg_turns = sum(len(f["turns"]) for f in flist) / max(1, len(flist))
        avg_start_hp = sum(f["start_hp"] for f in flist) / max(1, len(flist))
        tot_s = sum(f["search_decisions"] for f in flist)
        tot_fb = sum(f["fallback_decisions"] for f in flist)
        fb_c = Counter()
        for f in flist:
            fb_c.update(f["fallbacks"])
        unused_pots_on_loss = [len(f.get("end_potions") or []) for f in flist if not f.get("won")]
        avg_unused = sum(unused_pots_on_loss) / max(1, len(unused_pots_on_loss))
        fakes = sum(f.get("fake_victories", 0) for f in flist)
        print(
            f"\n[{boss}] n={len(flist)} | W={wins}/{len(flist)} ({100*wins/max(1,len(flist)):.1f}%) | "
            f"avg_start_hp={avg_start_hp:.1f} | avg_turns={avg_turns:.1f} | "
            f"coverage={tot_s}/{tot_s+tot_fb} ({100*tot_s/max(1,tot_s+tot_fb):.1f}%) | "
            f"unused_pots_at_death={avg_unused:.2f} | fake_victories={fakes}"
        )
        if fb_c:
            print("  Top fallbacks:", fb_c.most_common(5))
        # Print phase events from first 3 fights
        ev_shown = 0
        for f in flist:
            if f["phase_events"] and ev_shown < 4:
                print(f"  Phase events ({f['seed']}, won={f.get('won')}, turns={len(f['turns'])}):")
                for ev in f["phase_events"][:6]:
                    print("    ", ev)
                ev_shown += 1
        # Print final state of losses (remaining enemy HP!)
        rem_hps = []
        for f in flist:
            if not f.get("won") and f["turns"]:
                last_t = f["turns"][-1]
                rem_hps.append(
                    (
                        f["seed"],
                        f["start_hp"],
                        len(f["turns"]),
                        [(e["id"].removeprefix("MONSTER."), e["hp"], e["max_hp"]) for e in last_t["enemies"]],
                        f.get("end_potions", []),
                    )
                )
        if rem_hps:
            print("  Sample losses (seed, start_hp, turns, last_enemy_hps, unused_pots):")
            for row in rem_hps[:6]:
                print("    ", row)


if __name__ == "__main__":
    main()
