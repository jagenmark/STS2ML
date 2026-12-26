"""CPU-only checkpoint selection and BF16 export parity."""

import pytest

import schema15_eval_milestone as ev


def test_mapped_export_matches_original_actor(tmp_path):
    actor = ev.Actor(ev.SHAPES[1]).eval()
    state = {"actor." + k: v for k, v in actor.state_dict().items()}
    path = tmp_path / "v1.pt"
    ev.torch.save({"raw": {}, "ema": dict(state, **{"critic.x": ev.torch.zeros(1)})}, path)
    assert ev.extract_actor_blob(path, "ema") == ev.export_actor(actor, bf16=True)
    with pytest.raises(RuntimeError, match="Missing key"):
        ev.extract_actor_blob(path, "raw")
    with pytest.raises(KeyError):
        ev.extract_actor_blob(path, "absent")
