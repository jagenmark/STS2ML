import builtins
import json
import random
import sys

import pytest

import schema14_progress_audit as audit


def receipt(v, **changes):
    base = dict(version=v, lane=12, trajectory=v, offset=0, status="terminal", step_limit=False,
                win=False, a1=True, a2=True, act1_name="Overgrowth", floor=48, act=3, act_floor=15,
                reached_a3_boss=True, act3_boss1_clear=False)
    return base | changes


def metric(v):
    return dict(version=v, stage=2, mode="full", gamma=1.0, rows=98304, terminal=3, practice_episodes=1,
                seed_replay_episodes=1, step_limits=0, practice_lanes=6, horizon=4096,
                native_abi=6, epochs=2, policy_lag=1, behavior_version=v - 1,
                save_bundle="perf06-events-v3" if v >= audit.EVENT else "perf06-sequence-v1",
                memory_mode="full", active_groups=8, micro_rows=512, target_rows=1024,
                native_precision="bf16", effective_rows=8192, optimizer_steps=24, rate=5e-5,
                manifest="new" if v >= audit.EVENT else "old", solver_mix="gap-v4",
                actor_backend="native", native_overlap=True, human_mix="human-mix-v3",
                practice_bank="silent-mix-v2", ema_decay=2 ** (-98304 / 4e7),
                decisions=(v + 1) * 98304, mode_full_rows=79000, mode_practice_rows=19304,
                practice_rows=19304, loss=.2, gradient_norm_max=.4, timestamp=v * 20,
                macro_start_kl=.002, macro_behavior_kl=.002, combat_start_kl=.01, combat_behavior_kl=.01,
                practice_selection=dict(gap_target_rows=19000, gap_opening_X=19000,
                                        gap_explore_rows=576, gap_seed_rows=5000))


def test_publication_discards_superseded_branch_and_tails(tmp_path, monkeypatch):
    train = tmp_path / "train"
    train.mkdir()
    start = audit.EVENT - 1
    monkeypatch.setattr(audit, "START", start)

    def write(path, *rows):
        path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))

    write(train / "event-start.json", dict(decisions=audit.EVENT * 98304))
    write(train / "latest.json", dict(version=audit.EVENT + 1, manifest="new"))
    write(train / "protocol.json", dict(schema=14, manifest="new"))
    write(tmp_path / "segments.jsonl",
          dict(event="start", generation=start, segment="before"),
          dict(event="start", generation=audit.EVENT, segment="abandoned"),
          dict(event="start", generation=audit.EVENT, segment=audit.LIVE_RESTART))
    write(train / f"metrics-{start}-before.jsonl", metric(start), {"ignored": True})
    write(train / f"episodes-{start}-before.jsonl", receipt(start), receipt(audit.EVENT, practice=True))
    suffix = f"{audit.EVENT}-{audit.LIVE_RESTART}.jsonl"
    games = train / ("episodes-" + suffix)
    write(train / ("metrics-" + suffix), metric(audit.EVENT))
    write(games, receipt(audit.EVENT, lane=2))
    with games.open("ab") as stream:
        stream.write(b'{"unfinished":')

    def read(stop=audit.EVENT + 1, superseded=None):
        return audit.training(tmp_path, stop, {0: "old", audit.EVENT: "new"}, superseded=superseded)

    skipped = []
    rows = read(superseded=skipped)
    assert skipped == [dict(resumed_at=audit.EVENT, excluded_updates=1)]
    assert list(rows) == [start, audit.EVENT]
    assert rows[audit.EVENT][1]["reserved_fresh"] == 1
    assert rows[audit.EVENT][1]["last_pair_floor"] == 1
    assert rows[audit.EVENT][1]["capped_at_pair"] == 0
    with pytest.raises(ValueError, match="Incorrect event branch"):
        audit.training(tmp_path, audit.EVENT + 1, {0: "new"}, retired=True)
    with pytest.raises(ValueError, match="Unpublished"):
        read(audit.EVENT + 2)
    write(games, receipt(audit.EVENT), receipt(audit.EVENT))
    with pytest.raises(ValueError, match="Extra published"):
        read()
    games.write_bytes(b'{"unfinished":')
    with pytest.raises(ValueError, match="Terminal count"):
        read()
    write(games, receipt(audit.EVENT))
    write(train / ("metrics-" + suffix), metric(audit.EVENT) | dict(memory_mode="eval"))
    with pytest.raises(ValueError, match="Unexpected layout"):
        read()
    write(train / ("metrics-" + suffix), metric(audit.EVENT) | dict(behavior_version=audit.EVENT))
    with pytest.raises(ValueError, match="Contract mismatch"):
        read()
    write(train / ("metrics-" + suffix), metric(audit.EVENT) | dict(ema_decay=.9))
    with pytest.raises(ValueError, match="learner metrics"):
        read()


@pytest.mark.parametrize("changes", [dict(practice=True), dict(seed_replay=True), dict(trajectory=0),
                                     dict(version=0), dict(win=True), dict(lane=24), dict(offset=4096),
                                     dict(act=2, act_floor=16, act3_boss1_clear=True),
                                     dict(step_limit=True, status="step_limit", win=True, act3_boss1_clear=True)])
def test_rejects_invalid_fresh_games(changes):
    with pytest.raises(ValueError):
        audit.fresh_counts(iter([receipt(1) | changes]), metric(1), {12: 0}, [])


@pytest.mark.parametrize("changes", [dict(gap_target_rows=0), dict(gap_opening_X=1),
                                     dict(human_chain_requests=1), dict(human_rows=1)])
def test_reconciles_practice_and_restored_sources(changes):
    row = metric(audit.EVENT)
    audit.check_selection(row)
    row["practice_selection"].update(changes)
    with pytest.raises(ValueError, match="Decision accounting"):
        audit.check_selection(row)


def test_panel_requires_fixed_seeds_complete_receipts_and_matching_reports(tmp_path):
    v = 30208
    pair = tmp_path / "paired-evals" / f"v{v}-192.json"
    pair.parent.mkdir()
    doc = dict(schema=14, checkpoint=f"v{v}", weights="ema", act_list="seeded", decisions=123,
               menu_rules="s14-fast18b-seeded-a10-v2", games=192, manifest="new", half_life=40000000,
               summary={})
    for policy, suffix in (("greedy", "-greedy"), ("sampled", "")):
        games = [receipt(v, seed=f"S14_EVAL_{i:07d}") for i in range(192)]
        games[0].update(act_floor=16, win=True, act3_boss1_clear=True)
        games[-1].update(act_floor=13, reached_a3_boss=False, status="step_limit", step_limit=True)
        doc[policy] = games
        doc["summary"][policy] = dict(wins=1, caps=1)
        receipts = tmp_path / "ema-eval" / f"v{v}{suffix}" / "receipts.json"
        receipts.parent.mkdir(parents=True)
        receipts.write_text(json.dumps(games))
        report = tmp_path / f"ema-eval-v{v}{suffix}.json"
        strength = {k: dict(count=191) for k in ("act1_clear", "act2_clear", "act3_boss")}
        strength.update(act3_boss1_clear=dict(count=1), wins=dict(count=1))
        stats = dict(schema=14, checkpoint=f"v{v}", weights="ema", panel="S14_EVAL", act_list="seeded",
                     runtime="schema14-combat-v2", policy=policy, seeds=192, terminal_runs=191,
                     host_errors=0, step_limits=1, strength=strength,
                     value_calibration={k: dict(win_auc=.6) for k in ("act1_mid", "act2_start")})
        report.write_text(json.dumps(stats))

    def read_panel():
        pair.write_text(json.dumps(doc))
        return audit.panel(tmp_path, v, {0: "new"})[1]

    greedy = read_panel()["greedy"]
    assert greedy["reached_a3_boss"] == 191 and greedy["a2"] == 192
    assert greedy["milestone_points"] == 116.7 and greedy["victory_points"] == 4
    report.write_text(json.dumps(stats | dict(strength=strength | dict(act2_clear=dict(count=192)))))
    with pytest.raises(ValueError, match="Milestone totals disagree"):
        read_panel()
    doc["weights"] = "raw"
    with pytest.raises(ValueError, match="Incompatible panel"):
        read_panel()
    doc["weights"] = "ema"
    report.write_text(json.dumps(stats | dict(host_errors=1)))
    with pytest.raises(ValueError, match="reports disagree"):
        read_panel()
    report.write_text(json.dumps(stats))
    games[-1]["seed"] = games[0]["seed"]
    with pytest.raises(ValueError, match="receipts disagree"):
        read_panel()
    receipts.write_text(json.dumps(games))
    with pytest.raises(ValueError, match="Incomplete seed panel"):
        read_panel()
    games[-1].update(seed="S14_EVAL_0000191", reached_a3_boss=True)
    receipts.write_text(json.dumps(games))
    with pytest.raises(ValueError, match="Incomplete seed panel"):
        read_panel()


def reference_interval(values):
    rng = random.Random(audit.SWITCH)
    n = len(values)
    boot = sorted(sum(rng.choices(values, k=n)) / n for _ in range(10000))
    return [round(boot[i], 3) for i in (249, 9749)]


def test_paired_interval_exact_integer_panels(monkeypatch):
    np = pytest.importorskip("numpy")
    audit._panel_draws.cache_clear()
    values = [float((i % 9 - 4) * 25) for i in range(192)]
    for data in (values, [-100.] * 192, [100.] * 192, [-0.] * 192,
                 [-100., 100.] * 96, [1.] + [0.] * 191, [float(i - 96) for i in range(192)]):
        assert json.dumps(audit.paired_interval(data)) == json.dumps(reference_interval(data))
    assert audit._panel_draws.cache_info().hits > 0
    assert not audit._panel_draws(np, audit.draws.DRAW_SHA256).flags.writeable

    # Even a warm cache must not mask a failed verification.
    monkeypatch.setattr(audit.draws, "DRAW_SHA256", "0" * 64)
    assert audit.paired_interval(values) == reference_interval(values)
    assert audit._panel_draws(np, audit.draws.DRAW_SHA256) is None


def test_paired_interval_keeps_python_inputs_and_errors(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(audit, "_panel_draws", lambda *args: pytest.fail("unexpected fast path"))
    values = [0.] * 191
    fractional = values + [0.125]
    assert audit.paired_interval(fractional) == reference_interval(fractional)
    with pytest.raises(ZeroDivisionError):
        audit.paired_interval([])
    with pytest.raises(TypeError):
        audit.paired_interval(values + [None])
    monkeypatch.setattr(audit, "SWITCH", 28833)
    assert audit.paired_interval(values + [100.]) == reference_interval(values + [100.])


def test_paired_interval_passes_other_values_untouched_to_sampler(monkeypatch):
    pytest.importorskip("numpy")

    class Panel(list):
        pass

    class Score(float):
        pass

    class Sampled(Exception):
        pass

    def choices(self, population, *, k):
        assert population is data and k == len(data)
        raise Sampled

    monkeypatch.setattr(random.Random, "choices", choices)
    values = [0.] * 191
    for data in (values, tuple(values + [1.]), Panel(values + [1.]), values + [Score(1.)],
                 values + [1], values + [101.], values + [-101.], values + [0.125],
                 values + [float("inf")], values + [float("nan")]):
        with pytest.raises(Sampled):
            audit.paired_interval(data)


def test_paired_interval_does_not_load_numpy(monkeypatch):
    original_import = builtins.__import__

    def forbid_numpy(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            pytest.fail("cold interval attempted to import NumPy")
        return original_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "numpy", raising=False)
    monkeypatch.setattr(builtins, "__import__", forbid_numpy)
    values = [float(i - 96) for i in range(192)]
    assert audit.paired_interval(values) == reference_interval(values)


def test_fixed_seed_decomposition_and_repeated_observations():
    a = [receipt(1, seed=f"S14_EVAL_{i:07d}", reached_a3_boss=i < 144,
                 act3_boss1_clear=i < 96, win=i < 96) for i in range(192)]
    b = [dict(g, reached_a3_boss=i >= 48, act3_boss1_clear=i >= 96, win=i >= 96)
         for i, g in enumerate(a)]
    comp = audit.paired_progress(a, list(reversed(b)))
    assert comp["win"]["delta_pp"] == 0
    assert comp["reached_chain"]["both"] == dict(n=96, old=48, new=48)
    assert comp["reached_chain"]["old_only"]["old"] == comp["reached_chain"]["new_only"]["new"] == 48
    panels = {v: dict(greedy=games, decisions=v * 10**8) for v, games in enumerate((a, a, b, b))}
    group = audit.panel_groups(panels, (0, 1), (2, 3), "greedy")
    assert group["paired_bootstrap_95_pp"] == comp["win"]["paired_bootstrap_95_pp"]
    assert audit.trend(panels, (0, 1, 2, 3), "win")["pp_per_100m"] == 0
    result = audit.repeated_results(panels, (0, 1, 2, 3))
    assert result["wins_per_seed"] == {2: 192}
    assert result["latest_first_wins"] == 0
    assert result["latest_nonwins_won_before"] == {"earlier": 48, "first": 48}
    repeat = audit.repeated_results(panels, (0, 1))
    assert repeat["boss_entries_per_never_won_seed"] == {"first": {2: 48, 0: 48}, "second": {0: 96}}
    panels[1] = dict(greedy=list(reversed(a)))
    with pytest.raises(ValueError, match="seed order"):
        audit.repeated_results(panels, (0, 1))


def test_fresh_comparison_weights_games_and_keeps_blocks_intact():
    data = {i: (None, dict(n=30 if i % 2 else 10, win=10 if i % 2 else i // 4), None)
            for i in range(8)}
    result = audit.fresh_contrast(data, 0, 4, 4, 2)
    assert result["delta_pp"] == 2.5
    assert result["block_bootstrap_95_pp"] == [2.5, 2.5]
    for _, counts, _ in data.values():
        counts["reached"] = counts["n"] // 2
    conditional = audit.fresh_contrast(data, 0, 4, 4, 2, "win", "reached")
    assert conditional["rates_pct"] == [50, 55] and conditional["delta_pp"] == 5
    with pytest.raises(ValueError, match="Invalid block"):
        audit.fresh_contrast(data, 0, 3, 4, 2)


@pytest.mark.parametrize("k", [8, 16, 32])
def test_fresh_bootstrap_matches_every_python_delta(k):
    pytest.importorskip("numpy")
    a = [(i % 7, 17 + i % 4) for i in range(k)]
    b = [(i * 3 % 11, 19 + i % 5) for i in range(k)]
    rng = random.Random(audit.SWITCH)

    def rate(blocks):
        sample = rng.choices(blocks, k=k)
        return 100 * sum(w for w, _ in sample) / sum(n for _, n in sample)

    expected = sorted(rate(b) - rate(a) for _ in range(10000))
    assert audit._fresh_bootstrap(a, b) == expected


def test_fresh_contrast_without_numpy_or_with_changed_stream(monkeypatch):
    data = [(i, dict(hit=i % 7, seen=20 + i % 3)) for i in range(32)]

    def contrast():
        return audit.fresh_contrast(data, 0, 16, 16, 2, "hit", "seen")

    result = contrast()
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "numpy", None)
        assert contrast() == result
    monkeypatch.setitem(audit._FRESH_DRAWS, 8, "mismatch")
    assert audit._fresh_bootstrap([(1, 2)] * 8, [(2, 3)] * 8) is None
    assert contrast() == result


@pytest.mark.parametrize("counts", [(1.5, 3), (-1, 3), (2**63, 2**64), (1, -3)])
def test_fresh_contrast_preserves_python_arithmetic(counts):
    assert audit._fresh_bootstrap([counts] * 8, [counts] * 8) is None
    w, n = counts
    data = [(i, dict(win=w, n=n)) for i in range(16)]
    result = audit.fresh_contrast(data, 0, 8, 8, 1)
    assert result["rates_pct"] == [round(100 * w / n, 3)] * 2
    assert result["block_bootstrap_95_pp"] == [0, 0]


def test_fresh_contrast_zero_denominator_in_resample():
    # The right window has a positive total but some draws miss its only game.
    data = [(i, dict(win=0, n=int(i <= 8))) for i in range(16)]
    with pytest.raises(ZeroDivisionError, match="division by zero"):
        audit.fresh_contrast(data, 0, 8, 8, 1)

    # A single empty block is harmless when no draw selects only that block.
    data = [(i, dict(win=i % 5, n=10 + i if i else 0)) for i in range(16)]
    result = audit.fresh_contrast(data, 0, 8, 8, 1)
    assert result["block_bootstrap_95_pp"] == [-12.215, 5.195]


def test_fresh_bootstrap_guards_repeated_counts_before_scaling():
    ordinary = [(1, 2)] * 8
    for counts in [(2**53 // 800 + 1, 2**50), (1, 2**50 + 1)]:
        assert audit._fresh_bootstrap(ordinary, ordinary[:-1] + [counts]) is None


def test_chain_supply_counts_each_eligible_game_once_in_its_slot():
    first, depleted = b'{"floor":47}', b'{"floor":48}'
    index = {(6, 3, "boss", 47): [("a", [first, first]), ("b", [depleted]), ("c", [depleted, first])],
             (7, 3, "boss", 47): [("d", [depleted])], (8, 2, "boss", 47): [("e", [first])]}
    row = dict(practice_selection=dict(human_chain_requests=3, human_a3_boss=1, human_chain_no_match=2))
    counts = audit.chain_supply(index, {v: (row, {}, None) for v in (audit.SWITCH - 3, audit.SWITCH + 1)})
    assert counts[1]["supply_per_lane"] == [2, 0, 0, 0, 0, 0]
    assert counts[1]["requests"] == 3 and counts[1]["matched"] == 1
    assert sum(p["requests"] for p in counts) == 3


def test_unfinished_bosses_are_not_deaths(tmp_path):
    with pytest.raises(ValueError, match="Unfinished chain"):
        audit.resources(tmp_path, 1, [receipt(1, step_limit=True, status="step_limit")])


def test_same_order_flips_with_close_starting_hp():
    a = dict(order="A -> B", first_hp=70, belt=0, cost=30, second_hp=40, win=False)
    b = dict(a, first_hp=75, belt=2, cost=15, second_hp=60, win=True)
    comparison = audit.shared_second({1: a, 2: a, 3: b}, {1: b, 2: dict(b, first_hp=76)})
    assert comparison["shared"] == 2 and comparison["after_wins"] == 2
    assert comparison["close_entry_flips"] == comparison["close_entry_cost_lower"] == 1
    with pytest.raises(ValueError, match="Boss order changed"):
        audit.shared_second({1: a}, {1: dict(b, order="B -> A")})


def test_reward_screen_uses_terminal_telemetry_and_deduplicates_skips(tmp_path):
    folder = tmp_path / "ema-eval" / "v1-greedy" / "routes"
    folder.mkdir(parents=True)
    terminal = receipt(1, seed="completed")
    games = [terminal, receipt(1, seed="cap", status="step_limit", step_limit=True)]
    pool = {"ACROBATICS", "TACTICIAN", "REFLEX"}
    cards = [dict(kind="select_card_reward", id="CARD." + name) for name in sorted(pool)]
    menu = dict(phase="card_reward", options=cards + [dict(kind="skip_card_reward")])
    steps = [dict(menu=0, p=[.6, .1, .1, .2], pick=i) for i in (0, 3, 3)]
    route = dict(receipt=terminal, checkpoint="v1-greedy", menus=[menu],
                 acts={"1": dict(visits=[dict(room="Elite", steps=steps)])})
    (folder / "completed.json").write_text(json.dumps(route))
    totals = [dict(id=c["id"], offered=3, picked=int(i == 0)) for i, c in enumerate(cards)]
    summary = tmp_path / "ema-eval-v1-greedy.json"
    summary.write_text(json.dumps(dict(terminal_runs=1, card_reward=dict(decisions=3, all_cards=totals))))
    result = audit.reward_screen(tmp_path, 1, games, pool)
    assert result["matches"]["TACTICIAN_offered"] == result["matches"]["REFLEX_offered"] == 2
    assert result["skipped_runs"] == result["lost_skips"] == result["lost_skips_at_bosses"] == 1
    totals[0]["offered"] -= 1
    summary.write_text(json.dumps(dict(terminal_runs=1, card_reward=dict(decisions=3, all_cards=totals))))
    with pytest.raises(ValueError, match="Reward totals disagree"):
        audit.reward_screen(tmp_path, 1, games, pool)
