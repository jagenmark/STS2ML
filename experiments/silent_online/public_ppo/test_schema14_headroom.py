"""No trainer, eval, or GPU required."""
import os
import subprocess
import sys
import pytest

from schema14_headroom import Schedule, WindowTimeout, evaluation_window

GOOD = dict(ram=7, commit=14)


def test_eval_lease_and_release(tmp_path):
    schedule = Schedule(tmp_path, False)
    assert not schedule.choose(GOOD)
    def step():
        assert schedule.choose(GOOD)
        assert schedule.reason == "eval"
        for key in ("active_groups", "micro_rows", "target_rows"):
            row = dict(active_groups=4, micro_rows=256, target_rows=256)
            row[key] *= 2
            schedule.acknowledge(row)
            assert not list(tmp_path.glob("*.ready"))
        schedule.acknowledge(dict(active_groups=4, micro_rows=256, target_rows=256))

    with pytest.raises(ValueError):
        with evaluation_window(tmp_path, step):
            assert schedule.choose(GOOD)
            raise ValueError("simulated failure")
    assert not schedule.choose(GOOD)
    assert not list(tmp_path.iterdir())


def test_no_ack(tmp_path):
    with pytest.raises(WindowTimeout):
        with evaluation_window(tmp_path, lambda: None, timeout=0):
            pytest.fail("no permission")
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name != "nt", reason="Windows delete-on-close")
def test_dead_eval_drops_request(tmp_path):
    code = ("from schema14_headroom import evaluation_window; import os,sys,pathlib;"
            "evaluation_window(pathlib.Path(sys.argv[1]), lambda:os._exit(42)).__enter__()")
    result = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)],
                            cwd=os.path.dirname(__file__), timeout=10)
    assert result.returncode == 42
    assert not list(tmp_path.iterdir())


def test_pressure_and_desktop(tmp_path):
    s = Schedule(tmp_path, False)
    assert s.choose(dict(GOOD, commit=9.9))
    assert s.reason == "pressure"
    assert s.choose(GOOD)
    assert s.choose(dict(GOOD, ram=5.8))
    assert s.choose(GOOD)
    assert not s.choose(GOOD)
    assert s.choose(dict(GOOD, ram=5.4))
    assert Schedule(tmp_path, True).choose(GOOD)
