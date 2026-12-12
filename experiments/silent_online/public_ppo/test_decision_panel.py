"""Statistical and action-selection contracts without a live game."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from decision_panel import MODES, choose
from decision_report import compare_rules, factorial, load_panel, report
from policy_pilot import digest, write


@pytest.mark.parametrize("ram,commit,expected", [
    (8, 5, "commit"), (5, 8, "ram"), (6, 6, None), (6, 7, None), (5, 4, "commit"),
])
def test_windows_memory_limits(monkeypatch, ram, commit, expected):
    import decision_panel as panel

    def status(pointer):
        data = pointer._obj
        assert data[0] == 64
        data[2], data[4] = ram * 2**30, commit * 2**30
        return True

    kernel = SimpleNamespace(GlobalMemoryStatusEx=status)
    monkeypatch.setattr(panel, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(panel.ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    assert panel.memory_pressure(6) == expected


@pytest.mark.parametrize("remaining", [1, 2, 3, 10, 123, 3000])
def test_virtual_campfire_preserves_menu_exits_step_cap_and_rng(remaining):
    from campfire_cycle import jump
    for seed in range(12):
        rng = np.random.default_rng(seed)
        actual = np.random.default_rng(seed)
        high = seed % 3
        s = (1., .998, .8)[high]
        c = (1., .999, .75)[high]
        rest, cards = [1-s, s], [(1-c)/2, c, (1-c)/2]
        n = 0
        while True:
            action = int(rng.choice(2, p=rest))
            pick = None if action == 0 or n + 1 == remaining else int(rng.choice(3, p=cards))
            if pick != 1 or n + 2 == remaining:
                break
            n += 2
        assert jump(actual, rest, cards, 1, 1, remaining) == (action, pick, n)
        assert actual.random() == rng.random()


def test_frozen_campfire_resets_on_changed_menu_and_preserves_a_second_service():
    from types import SimpleNamespace as Obj
    from campfire_cycle import FrozenCycle
    ep = Obj(steps=0, rng=np.random.default_rng(42))
    site = Obj(cycle_digest="site", phase="rest_site", _game=Obj(_observation_digest=lambda: "public"),
               _state={"options": [{"option_id": "HEAL"}, {"option_id": "SMITH"}]},
               _pending=(None, [Obj(kind="choose_option", args={"option_index": i}) for i in (0, 1)]))
    card = Obj(cycle_digest="card", phase="card_select", _game=site._game,
               _state={"context": {"room_type": "RestSite"}, "card_selection": {"kind": "smith"}},
               _pending=(None, [Obj(kind="select_cards", args={}), Obj(kind="skip_select", args={})]))
    cycle = FrozenCycle(100, 16)
    repeat = np.array([0., 1.])
    for _ in range(10):
        assert cycle.choose(ep, site, repeat) == 1
        assert cycle.choose(ep, card, repeat) == 1
        ep.steps += 2
    assert cycle.skip == 0
    site.cycle_digest = "changed"
    assert cycle.choose(ep, site, repeat) == 1 and cycle.skip == 0
    assert cycle.choose(ep, card, repeat) == 1
    assert cycle.choose(ep, site, np.array([1., 0.])) == 0
    assert cycle.choose(ep, site, repeat) == 1
    assert cycle.choose(ep, card, np.array([1., 0.])) == 0
    assert cycle.skip == 0 and not cycle.pending


def test_panel_keeps_an_independent_verified_copy_after_main_pruning(monkeypatch, tmp_path):
    import decision_panel as panel
    main = tmp_path / "main/train"
    main.mkdir(parents=True)
    monkeypatch.setattr(panel, "MAIN", main)
    source, folder = main / "v42.npz", tmp_path / "panel"
    source.write_bytes(b"weights")
    with pytest.raises(ValueError, match="private"):
        panel.pin_policy(main / "accidental", source)
    local = panel.pin_policy(folder, source)
    assert not local.samefile(source)
    write(folder / "manifest.json", dict(checkpoint_sha256=digest(local)))
    source.unlink()
    assert panel.pin_policy(folder, source).read_bytes() == b"weights"
    local.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        panel.pin_policy(folder, source)


def test_smith_repeats_are_consecutive_and_allow_mid_prompt():
    from check_smith_boundary import repetitions
    smith = dict(action="choose_option", args={"option_index": 1})
    skip = dict(action="skip_select")
    other = dict(action="choose_option", args={"option_index": 0})
    history = [smith, skip, other, skip] + [smith, skip] * 8
    assert repetitions(history) == repetitions(history + [smith]) == 8
    assert repetitions(history + [dict(action="select_cards")]) == 0
    assert repetitions([]) == 0


def test_smith_reopening_does_not_count_changing_service_or_end_of_visit():
    from decision_training import menu_visits
    menus = [dict(phase="rest_site", options=[dict(id="SMITH"), dict(id="HEAL")]),
             dict(phase="card_select", purpose="smith", options=[dict(kind="skip_select")])]
    smith, rest, cancel = dict(menu=0, pick=0), dict(menu=0, pick=1), dict(menu=1, pick=0)
    counts = menu_visits([smith, cancel, smith, cancel, rest, smith, cancel], menus)
    assert counts["paired"] == 3 and counts["reopened"] == counts["changed"] == counts["ended"] == 1
    assert counts["visits_with_cancel"] == counts["after_cancel_HEAL"] == 1
    assert menu_visits([smith, {}, cancel], menus)["paired"] == 0


def test_fresh_receipts_are_counted_once_and_closed_windows_stay_fixed(tmp_path):
    from decision_training import audit
    episodes = tmp_path / "episodes-4-example.jsonl"
    metrics = tmp_path / "metrics-4-example.jsonl"

    def episode(v, seed, status, steps, **kwargs):
        return dict(version=v, seed=seed, source=seed, status=status, steps=steps, win=False,
                    start_floor=1, floor=8, **kwargs)

    def lines(rows):
        return "".join(json.dumps(row) + "\n" for row in rows)

    metrics.write_text(lines([dict(version=v, macro_decisions=25, combat_decisions=75, unique=100,
                                   dispatch=v, learner_end=v+1) for v in range(4, 7)]))
    sample = [episode(4, "a", "terminal", 500), episode(5, "a", "terminal", 50, replayed=True),
              episode(5, "b", "step_limit", 3000)]
    episodes.write_text(lines(sample))
    report = audit(tmp_path, [4, 6], tail=1)
    window, = report["segments"]
    assert (window["caps"], window["games"], window["above_1500"]) == (1, 2, 1)
    assert "diagnosed_caps" not in window
    assert window["macro_fraction"] == .25 and window["tail"]["games"] == 1
    episodes.write_text(lines(sample + [episode(6, "c", "terminal", 500)]))
    assert audit(tmp_path, [4, 6], tail=1) == report
    examples = sample[:-1] + [
        episode(5, "b", "step_limit", 3000, step_limit_context={"room": "Elite"}),
        episode(5, "c", "step_limit", 3000, step_limit_context={"room": "Shop"},
                replayed=True, replay_kind="seed")]
    episodes.write_text(lines(examples))
    with_caps, = audit(tmp_path, [4, 6], tail=1)["segments"]
    assert (with_caps["caps"], with_caps["games"]) == (1, 2)
    assert [(r["origin"], r["context"]["room"]) for r in with_caps["diagnosed_caps"]] == [
        ("fresh", "Elite"), ("seed", "Shop")]
    episodes.write_text(lines(sample + [episode(5, "a", "terminal", 100)]))
    with pytest.raises(ValueError, match="Repeated"):
        audit(tmp_path, [4, 6])


@pytest.mark.parametrize("p", [[1.], [.05, .5, 0., .45], [.5, .5]])
def test_uniform_alignment_and_sample_parity(p):
    p = np.array(p)
    original = np.random.default_rng([21129, 2, 60000])
    rng = np.random.default_rng([21129, 2, 60000])
    for temp in (1, 0, .5, 1, 0, 1):
        baseline = original.choice(len(p), p=p)
        actual = choose(p, temp, rng)
        assert p[actual] > 0
        if temp == 1:
            assert actual == baseline
        elif temp == 0:
            assert actual == int(p.argmax())
    assert original.random() == rng.random()


def create_panel(path):
    modes = {k: MODES[k] for k in ("sample", "macro", "combat", "greedy")}
    cfg = path / "manifest.json"
    write(cfg, dict(seed_start=0, seeds=2, block=1, action_selection=modes, lanes=2, weights="ema",
                    schema=13, actor_dll_sha256="dll", host_sha256="host", runtime_sha256="files",
                    checkpoint_sha256="ck", act_list="seeded", panel="eval", max_episode=3000, rng_entropy=[42]))
    for i in range(2):
        seed = f"TIME1129_EVAL_{i:07d}"
        for mode in modes:
            win = mode in ("combat", "greedy") and i == 0
            row = dict(seed=seed, source=seed, status="terminal" if not i else "step_limit",
                       steps=500 if not i else 3000, phases={"combat_play": 500 if not i else 3000},
                       floor=49, start_floor=1, a1=True, a2=True, act1_name="Overgrowth", win=win,
                       bosses=[dict(key=[3, 15]), dict(key=[3, 16])], first_repeat=None,
                       choices={}, last=["combat_play", "Boss", "end_turn"])
            write(path / f"{mode}-{i:07d}.json", dict(manifest=digest(cfg), mode=mode, rows=[row]))


def test_factorial_effect_separates_combat_from_macro_and_counts_caps(tmp_path):
    create_panel(tmp_path)
    result = report(tmp_path)
    assert result["modes"]["greedy"]["win"] == 1
    assert result["modes"]["greedy"]["boss2"] == 2
    assert len(result["modes"]["greedy"]["caps"]) == 1
    assert result["paired"]["greedy"]["gained"] == 1
    effects = result["factorial"]["win"]
    assert effects["combat"]["delta"] == .5
    assert effects["macro"]["delta"] == effects["interaction"]["delta"] == 0
    assert effects["combat"]["bootstrap95"] == [0, 1]
    assert report(tmp_path, export=True)["seed_rows"]["greedy"][0][:6] == [0, 1, 1, 1, 1, 1]
    assert all(r["changed"] == 0 for r in compare_rules(tmp_path, tmp_path).values())


def test_menu_pair_requires_same_encoder_and_trajectory_settings(tmp_path, monkeypatch):
    import decision_report as report_module
    create_panel(tmp_path)
    cfg, panel = load_panel(tmp_path)
    for edit, message in ((dict(block=9), "block"), (dict(source={"ppo_actor.py": "changed"}), "source"),
                          (dict(policy_options={"no_type_prior": True}), "non-menu")):
        both = iter(((cfg, panel), (dict(cfg, **edit), panel)))
        monkeypatch.setattr(report_module, "load_panel", lambda _: next(both))
        with pytest.raises(ValueError, match=message):
            compare_rules(tmp_path, tmp_path)
    both = iter(((cfg, panel), (dict(cfg, source={"ppo_actor.py": "new"}), panel)))
    assert compare_rules(tmp_path, tmp_path, allow_source_change=True)["sample"]["changed_source"] == {
        "ppo_actor.py": [None, "new"]}


def test_archived_ema_compares_every_seed_and_original_policy(tmp_path, monkeypatch):
    import decision_report

    create_panel(tmp_path)
    cfg, panel = load_panel(tmp_path)
    cfg.update(policy_options={}, search_gamma=None)
    for row in panel["sample"]:
        row.update(act=3, act_floor=15, floors=[17, 17, 15], reached_a1_boss=True)
    monkeypatch.setattr(decision_report, "load_panel", lambda _: (cfg, panel))
    archive = tmp_path / "ema"
    archive.mkdir()
    protocol = dict(cfg, action_selection="sample")
    receipts = [dict(r, deck_size=30) for r in reversed(panel["sample"])]
    write(archive / "eval-protocol.json", protocol)
    write(archive / "receipts.json", receipts)
    assert decision_report.verify_ema(tmp_path, archive)["matched"] == 2
    for edit in (dict(policy_options={"commit_smith": True}), dict(host_sha256="changed"),
                 dict(action_selection="greedy"), dict(search_gamma=1.), dict(long_diagnostic=True)):
        write(archive / "eval-protocol.json", dict(protocol, **edit))
        with pytest.raises(ValueError):
            decision_report.verify_ema(tmp_path, archive)
    write(archive / "eval-protocol.json", protocol)
    receipts[0]["floor"] -= 1
    write(archive / "receipts.json", receipts)
    with pytest.raises(ValueError, match="at floor"):
        decision_report.verify_ema(tmp_path, archive)
    write(archive / "receipts.json", [receipts[1], receipts[1]])
    with pytest.raises(ValueError, match="repeated"):
        decision_report.verify_ema(tmp_path, archive)


def test_partial_analysis_only_includes_complete_pairs(tmp_path):
    create_panel(tmp_path)
    _, panel = load_panel(tmp_path)
    panel["combat"][1]["seed"] = "unpaired"
    with pytest.raises(ValueError, match="Unpaired"):
        factorial(panel)
    (tmp_path / "macro-0000001.json").unlink()
    with pytest.raises(FileNotFoundError):
        report(tmp_path)
    assert all(arm["seeds"] == 1 for arm in report(tmp_path, True)["modes"].values())
    wrong = tmp_path / "greedy-0000000.json"
    wrong.write_bytes((tmp_path / "sample-0000000.json").read_bytes())
    with pytest.raises(ValueError, match="protocol"):
        report(tmp_path, True)
