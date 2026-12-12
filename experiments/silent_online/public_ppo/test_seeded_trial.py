"""Regression test for the display-only number in The Trial (v0.114)."""

from contextlib import closing
import json
import os
from pathlib import Path

import pytest


def test_trial_matches_seeded_pimc_across_processes_and_resets(tmp_path, monkeypatch):
    folder = os.environ.get("PUBLIC_PATCH_RUNTIME")
    if not folder:
        pytest.skip("Set PUBLIC_PATCH_RUNTIME to an isolated Training -SeedTrial or PIMC v2 build")
    runtime = json.loads((Path(folder) / "runtime.json").read_bytes())
    if runtime.get("pimc_v2") == 1:
        monkeypatch.setenv("STS2_PIMC_V2", "1")
    elif runtime.get("seeded_trial") != 1:
        pytest.skip("This training host predates -SeedTrial")
    from rollout import Rollout, PATCH_RUNTIME

    assert Path(folder).resolve() == PATCH_RUNTIME.resolve()
    # Values from the existing PIMC host. A constant number would also
    # reproduce across resets, but would break cross-host feature parity.
    expected = {70: 678, 105: 188, 117: 651}
    for process in range(2):
        with closing(Rollout(tmp_path / str(process), act_list="seeded")) as game:
            for i in (*expected, *reversed(expected)):
                game.reset(f"TIME1129_EVAL_{i:07d}")
                trial = game._game._request(dict(cmd="enter_room", type="event", event="TRIAL"))
                assert trial["decision"] == "event_choice"
                assert [o["vars"]["EntrantNumber"] for o in trial["options"]] == [expected[i]] * 2
