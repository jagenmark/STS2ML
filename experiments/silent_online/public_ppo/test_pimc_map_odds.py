"""A real A10 unknown node must stay a combat when cloning a map checkpoint."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_unknown_room_is_restored(tmp_path):
    if os.name != "nt" or sys.version_info[:2] != (3, 14):
        pytest.skip("Requires the pinned Windows CPython 3.14 observation kernels")
    from pimc_v2 import ARTIFACTS
    runtime = Path(os.getenv("PUBLIC_PIMC_ODDS_RUNTIME", ARTIFACTS / "pimc-restore-fast5-map"))
    manifest = runtime / "runtime.json"
    if not manifest.exists() or not json.loads(manifest.read_bytes()).get("pimc_map_odds"):
        pytest.skip("Stage a PIMC host with -RestoreMapOdds")
    # Keep training and search hosts, model selection and native DLLs isolated.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PUBLIC_", "SILENT_", "STS2_"))}
    subprocess.run([sys.executable, "-B", __file__, str(runtime), str(tmp_path)],
                   check=True, timeout=120, env=env)


def replay(runtime, folder):
    from contextlib import closing
    from pimc_v2 import ARTIFACTS, Lane, Profile, Root, configure_runtime

    configure_runtime(ARTIFACTS / "public-ppo-schema13-fp32/warm-start-s13-from-s12.npz", runtime)
    from rollout import Rollout
    # Public menu indices up to the second question mark. No training logs,
    # hidden draw order, external save file or current checkpoint required.
    sequence = (0, 1, 1, 0, 4, 1, 0, 2, 4, 3, 0, 0, 0, 6, 4, 4, 0, 2, 4, 1, 2, 1, 0,
                0, 2, 0, 1, 0, 3, 1, 2, 0, 4, 1, 2, 0, 0, 2, 2, 1, 0, 0, 1, 2, 1, 1)
    with closing(Rollout(folder / "game", act_list="seeded")) as game:
        game.reset("TIME1129_TRAIN_0597059")
        for index in sequence:
            game.step(game.features(include_teacher=False)[0], index)
        assert game.phase == "map_select"
        path = folder / "map.json"
        assert game._game._request(dict(cmd="pimc_v2_checkpoint", path=str(path)))["success"]
        save = json.loads(json.loads(path.read_bytes())["Save"])
        assert save["odds"]["unknown_map_point_monster_odds_value"] > .1
        game.step(game.features(include_teacher=False)[0], 0)
        prefix = game._game.history[-1:]
        assert prefix[0]["args"] == {"col": 4, "row": 3}
        assert game.phase == "combat_play" and game._state["context"]["room_type"] == "Monster"
        root = Root.capture(game, game.features(include_teacher=False)[1], None, path, prefix)
        lane = Lane(game, Profile())
        lane.restore(root, 1)
        lane.restore(root, 2)


if __name__ == "__main__":
    replay(*map(Path, sys.argv[1:]))
