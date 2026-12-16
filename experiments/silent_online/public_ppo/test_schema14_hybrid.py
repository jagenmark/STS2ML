import json
import numpy as np
import pytest

import schema14_hybrid as h
import schema14_eval as ev


@pytest.mark.parametrize("arm,macro,expected", [
    ("greedy_combat", False, 0), ("greedy_combat", True, 1),
    ("greedy_macro", False, 1), ("greedy_macro", True, 0)])
def test_sampling(arm, macro, expected):
    rng = np.random.default_rng(0)
    assert h.pick(np.array([0.1, 0.0]), arm, macro, rng) == expected
    assert h.pick(np.array([0.]), arm, macro, rng) == 0
    assert rng.random() == np.random.default_rng(0).random(3)[2]


def test_pairs():
    rows = {name:[dict.fromkeys(h.METRICS,x) for x in values] for name,values in
            zip(h.BASE+h.CROSS, [(1,2),(4,5),(3,1),(2,2)])}
    result = h.compare(rows,2)["floor"]
    assert result["combat_given_sampled"] == dict(mean=.5, higher=1, lower=1, paired_se=1.5)
    assert result["macro_given_greedy"]["mean"] == 2.5
    assert result["interaction"] == 2
    with pytest.raises(ValueError):
        h.compare(rows,3)


def test_reference_and_sentinels(tmp_path):
    pair = tmp_path/"paired-evals"
    pair.mkdir()
    arc = tmp_path/"ema-archive"
    arc.mkdir()
    (arc/"v12560.json").write_text(json.dumps(dict(sha256="test")))
    games = [dict(seed=f"S14_EVAL_{i:07d}",status="terminal", **dict.fromkeys(h.METRICS,0)) for i in range(192)]
    report = dict(games=192, decisions=123, half_life=10, manifest=h.MODE_MANIFEST, schema=14,
                  checkpoint="v12560", act_list="seeded", weights="ema")
    path = pair/"v12560-192.json"
    path.write_text(json.dumps(dict(report,sampled=games,greedy=games)))
    panel = h.Hybrid(tmp_path,12560)
    panel.validate(report)
    assert panel.modes(0) == panel.modes(97) == h.BASE+h.CROSS
    assert panel.modes(1) == h.CROSS
    with pytest.raises(ValueError):
        panel.validate(dict(report,decisions=124))
    with pytest.raises(ValueError):
        panel.accept("greedy",0,dict(games[0],floor=2))
    with pytest.raises(ValueError):
        panel.accept("greedy_macro",0,games[1])
    panel.folder.mkdir(parents=True)
    for i,game in enumerate(games):
        for arm in panel.modes(i):
            panel.accept(arm,i,game)
    panel.publish(192)
    assert json.loads((panel.folder/"finished.json").read_bytes())["completed"] == 192
    path.write_text(json.dumps(dict(report,sampled=games,greedy=games,menu_rules="wrong")))
    with pytest.raises(ValueError):
        h.Hybrid(tmp_path,12560)


def test_policy_version_authentication(tmp_path):
    def read(rules):
        return ev.game_result(tmp_path,b"test",12672,"sampled",0,lambda: 7,
                              ev.journal_identity(h.MODE_MANIFEST,12672,rules))
    assert read("a") == 7
    with pytest.raises(ValueError,match="signature"):
        read("b")
