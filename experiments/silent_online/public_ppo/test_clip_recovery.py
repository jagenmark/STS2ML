"""Small receipt-only tests for REG-04. No simulator, trainer or local evidence required."""
import numpy as np
import pytest

import clip_recovery as audit
from clip_recovery_menus import paired_change, rest_case


def test_onset_requires_a_positive_suffix_and_excludes_zero():
    pos, touch, wide = (1, 2), (0, 3), (-1, 1)
    assert audit.onset([pos]*5) == 1
    assert audit.onset([pos, touch, pos, pos, pos]) == 3
    assert audit.onset([pos, pos, pos, wide, pos]) == 5
    assert audit.onset([pos, pos, pos, pos, touch]) is None


def test_lag_follows_the_actor_two_publications_before_output():
    ms = [dict(version=i, rollout_id=i, behavior_version=i-1, sha=str(i+1), behavior_sha=str(i-1),
               optimizer_steps=48, unique=24576, ema_steps=48*(i+1), segment_restore_resets=0)
          for i in range(10, 14)]
    audit.check_lag(ms)
    ms[2]["behavior_sha"] = ms[1]["sha"]
    with pytest.raises(ValueError, match="lag"):
        audit.check_lag(ms)


def test_lanes_split_replayed_decisions_and_keep_open_starts(monkeypatch):
    monkeypatch.setattr(audit, "LANES", 1)
    monkeypatch.setattr(audit, "HORIZON", 10)
    monkeypatch.setattr(audit, "replay_draw", lambda s: "seed" if s.endswith("1") else "fresh")
    seed = "TIME1129_TRAIN_0000000"
    old = dict(seed=seed, source=seed, steps=3)
    end = dict(seed=seed[:-1]+"2", source=seed[:-1]+"2", steps=2)
    events = [dict(old, status="terminal", steps=10, version=100, win=False),
              dict(old, seed=seed[:-1]+"1", replayed=True, replay_kind="seed", steps=11,
                   version=101, status="terminal", win=True)]
    ms = [dict(version=100+i, unique=10, seed_decision_fraction=k, fresh_decision_fraction=1-k,
               encounter_decision_fraction=0.) for i, k in enumerate((.3, .8))]

    def reconstruct():
        return audit.reconstruct(ms, events, [(1, old)], [(3, end)])

    games, proof = reconstruct()
    assert games["fresh"][seed][0] == 99
    assert games["seed"][seed[:-1]+"1"][0] == 100
    assert audit.cohort(games["fresh"], 100, 102, proof) == dict(
        start=100, completed_games_wins=[0, 0], pending=1, spanning_end=0)
    ms[1]["seed_decision_fraction"] = .7
    with pytest.raises(ValueError, match="accounting"):
        reconstruct()
    events[1]["seed"] = seed
    with pytest.raises(ValueError, match="stream"):
        reconstruct()


def receipt(i, won, observed):
    bosses = [dict(key=[act, floor], hp=51, potions=1, enemy="same")
              for act, floor in [(1, 17), (2, 16), (3, 15), (3, 16)]]
    return dict(seed=str(i), act1_name="Overgrowth", act=3, act_floor=16, floors=[17, 16, 16],
                a1=True, a2=True, win=won, bosses=bosses if observed else bosses[:-1],
                choices={"rest_SMITH": 1})


def test_floor_and_first_observed_choice_are_different_partitions():
    a = [receipt(1, False, False), receipt(2, True, True)]
    b = [receipt(1, True, True), receipt(2, False, True)]
    result = audit.paired_panel(a, b)
    assert result["final_entry"]["floor"]["both"] == [2, 1, 1]
    assert result["final_entry"]["observed"]["both"] == [1, 0, 1]
    assert result["final_entry"]["observed"]["only_endpoint"] == [1, 1, 0]
    assert np.isclose(sum(result["transition_pp"]), 0)
    with pytest.raises(ValueError, match="assignments"):
        audit.paired_panel(a, b[::-1])
    b[0]["bosses"][0]["enemy"] = "different"
    with pytest.raises(ValueError, match="Enemy"):
        audit.paired_panel(a, b)


def test_cluster_bootstrap_weights_menus_and_resamples_entire_seeds():
    result = paired_change([0, 0, 0, .5], [1, 1, 1, 0], ["a", "a", "a", "b"])
    assert result["delta_pp"] == 62.5
    assert result["higher_seeds"] == 1
    assert result["cluster95_pp"] == [-50, 100]
    with pytest.raises(ValueError, match="Unpaired"):
        paired_change([0], [1], ["a", "b"])


def test_rest_reconstruction_rejects_an_extra_option_or_changed_first_action(monkeypatch):
    import schema13_features as wire
    from schema10_features import transform
    from schema12_features import FIELD_INDEX

    board = np.zeros(4, dtype=wire.DTYPE)
    board["ids"][:, 0] = [wire.ROLE_IDS[k] for k in ("phase/rest_site", "player", "macro_choice", "macro_choice")]
    for location, name, n in ((0, "act", 2), (1, "hp", 60), (1, "max_hp", 80)):
        board[location]["fields"][FIELD_INDEX[name]] = transform(n)
    monkeypatch.setattr(wire, "decode", lambda raw: (0, None, None, raw))
    template = board[2:].tobytes(), [b"heal", b"smith"], np.array([0., -.015])
    assert rest_case(board, b"heal", template)[1:] == (2, .75)
    assert rest_case(np.concatenate([board, board[-1:]]), b"heal", template) is False
    with pytest.raises(ValueError, match="binding"):
        rest_case(board, b"smith", template)


def test_committed_blocks_reproduce_timing_without_private_logs():
    data = audit.read(audit.EVIDENCE / "ppo-recovery-v21618.json")
    history = data["history"]
    before = np.array(history["pre_pause_32"])
    assert before.sum(0).tolist() == [11952, 733]
    for arm in "AB":
        windows = history[arm]["windows"]
        counts = np.asarray([w["counts"] for w in windows])
        assert counts.sum(0).tolist() == history[arm]["all_eligible"]["counts"]
        assert counts[2:5].sum(0).tolist() == history[arm]["late"]["counts"]
        assert "delta95_pp" not in windows[-1]
        for w in windows[:-1]:
            after = np.array(w["block32_games_wins"])
            assert after.sum(0).tolist() == [w["counts"][0], w["counts"][-1]]
            assert audit.interval(before, after, block=1) == pytest.approx(w["delta95_pp"], abs=1e-6)
        assert audit.onset([w["delta95_pp"] for w in windows[:-1]]) == 1
        change = data["frozen"][arm]
        delta = change["counts"][-1] - data["frozen"]["start"]["counts"][-1]
        assert sum(change["transition_pp"]) == pytest.approx(100*delta/4096, abs=3e-6)
        for group in change["final_entry"].values():
            assert sum(n for n, _, _ in group.values()) == 4096
            assert sum(g-l for _, g, l in group.values()) == delta
