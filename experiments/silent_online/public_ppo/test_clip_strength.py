"""Receipt-only REG-02 tests. No game, model or GPU required."""
import pytest

from clip_strength import FIRST, SEEDS, START, Window, compare, ess_streak


def fixture(v, end, ess=.92):
    return dict(version=v, rollout_id=v, behavior_version=v-1, sha=f"{v+1:064x}",
                behavior_sha=f"{v-1:064x}", unique=24576, combat_decisions=22576,
                macro_decisions=2000, epochs=2, optimizer_steps=48, minibatch=1024, horizon=1024,
                gamma=1., gae_lambda=.95, learning_rate=.00005, shared_shards=8,
                learner_fast_packed=True, learner_gather_plans=0, actor_panel_status=["reader"]*7+["publisher"],
                reply_readers=["TextIOWrapper"]*24, segment_restore_resets=0, replay_save_capture_failures=0,
                replay_save_restore_failures=0, gradient_norm_max=1., loss_mean=.1, entropy=.4, hl_gauss_loss=3.,
                policy_grad_norm=.3, value_grad_norm=.4, update_seconds=1., ema_steps=(v+1)*48,
                learner_start=end-2, learner_end=end, barrier=end-3, dispatch=100+(v-START)*3,
                minibatch_order_sha256="b"*64,
                clip_reference=dict(rows=24576, actor=v-1, learner=v, relative_ess=ess,
                                    seconds=.1, minimum=.1, mean=1., maximum=2., outside=.05))


def window(arm="B"):
    return Window(arm, {f"v{v}.npz": f"{v:064x}" for v in (START-1, START)})


def test_closed_cutoff_includes_exact_boundary_and_excludes_all_drain():
    w = window()
    for i, t in enumerate([110, 3696, 3700, 3704, 3708]):
        w.append(fixture(START+i, t))
        if i == 2:
            with pytest.raises(ValueError, match="Incomplete"):
                w.result()
    assert w.result() == dict(version=START+3, updates=3, decisions=3*24576,
                              previous=f"{START+2:064x}", current=f"{START+3:064x}", drained=2)


def test_ess_thresholds():
    assert ess_streak(.60, 0) == 1
    assert ess_streak(.79, 1) == 2
    assert ess_streak(.80, 2) == 0
    for x in (.599999, float("nan"), 1.2):
        with pytest.raises(ValueError):
            ess_streak(x, 0)
    w = window()
    for i in range(2):
        w.append(fixture(START+i, 110+i*8, .79))
    with pytest.raises(ValueError, match="Three consecutive"):
        w.append(fixture(START+2, 126, .79))


@pytest.mark.parametrize("change", [dict(behavior_sha="a"*64), dict(rollout_id=START+1),
                                    dict(ema_steps=0), dict(shared_shards=9), dict(learner_start=91),
                                    dict(more=[0., float("inf")]), dict(gradient_norm_max=float("nan"))])
def test_bad_publication_does_not_count(change):
    with pytest.raises(ValueError):
        window().append(dict(fixture(START, 110), **change))


def test_wrong_treatment_and_disk_fallback():
    r = fixture(START, 110)
    with pytest.raises(ValueError):
        window("A").append(r)
    r.pop("clip_reference")
    r["shared_shards"] = 6
    assert window("A").append(r) == 10
    with pytest.raises(ValueError):
        window().append(r)


def games(wins):
    def game(i):
        name = f"TIME1129_EVAL_{i+FIRST:07d}"
        return dict(seed=name, source=name, start_floor=1, act1_name="shared", floor=1,
                    status="terminal", steps=100, win=i < wins)
    return [game(i) for i in range(SEEDS)]


def test_paired_eligibility_and_direction():
    a, b = games(24), games(120)[::-1]
    result = compare(a, b)
    assert (result["gained"], result["lost"], result["both"], result["neither"]) == (96, 0, 24, SEEDS-120)
    assert result["decision"] == "propose_replication"
    assert compare(b, a)["decision"] == "reject"
    assert compare(a, a)["decision"] == "inconclusive"
    with pytest.raises(ValueError):
        compare(a, b[:-1])
    b[0]["status"] = "host_error"
    with pytest.raises(ValueError):
        compare(a, b)


def test_offline_audit_rejects_later_weight_or_incomplete_clock():
    from clip_strength_report import verify_window
    data = [fixture(START+i, t) for i, t in enumerate([110, 3699, 3703])]
    w = window()
    for row in data:
        w.append(row)
    source = {f"v{v}.npz": w.chain[v] for v in (START-1, START)}
    info = dict(complete=True, tag="B", last=3599, after=3603, endpoint=w.result())
    _, selected = verify_window(data, "B", source, info)
    assert selected["version"] == START+2
    with pytest.raises(ValueError):
        verify_window(data, "B", source, dict(info, endpoint=dict(selected, current=w.chain[START+3])))
    with pytest.raises(ValueError):
        verify_window(data[:-1], "B", source, info)
    with pytest.raises(ValueError):
        verify_window(data, "B", source, dict(info, after=3600))


def test_recount_checks_direction_and_both_off_diagonals():
    from clip_strength_report import double_check
    a, b = games(3), games(4)
    b[0]["win"] = False
    b[8]["win"] = True
    result = compare(a, b)
    double_check(a, b[::-1], result)
    assert (result["both"], result["gained"], result["lost"]) == (2, 2, 1)
    with pytest.raises(ValueError):
        double_check(b, a, result)
