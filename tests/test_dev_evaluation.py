from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from sts2rl import human_ml_draft
from sts2rl.dev_evaluation import DevBaselineCache, _options_identity
from sts2rl.native import canonical_json, legal_actions
from sts2rl.run_bundle import load_bundle
from sts2rl.run_evaluation import play_episode
from sts2rl.run_policy import RunWeights

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
HOST = ARTIFACTS / "a10-conversion-20261121/runtime/src/Sts2Headless/bin/Curriculum/net9.0/Sts2Headless.dll"
POLICY = ARTIFACTS / "v85-csv43dev-20261127/bundles/v85_pass_guard/policy.json"


def test_blind_panel_cannot_use_development_cache(tmp_path):
    with pytest.raises(ValueError, match="explicit development panel"):
        DevBaselineCache(tmp_path, root=ROOT, host=HOST, panel_kind="blind", audit_protocol="test-v1")


def test_development_identity_includes_deck_model_dependencies(tmp_path, monkeypatch):
    draft, macro, deck = (tmp_path / name for name in ("draft.npz", "macro.npz", "deck.json"))
    draft.write_bytes(b"draft")
    macro.write_bytes(b"macro")
    deck.write_text(json.dumps({"human_ml_draft_v68": True, "human_ml_macro_model": str(macro)}))
    monkeypatch.setattr(human_ml_draft, "DEFAULT_MODEL_PATH", draft)
    options = {"deck_model": deck}
    hashes = _options_identity(options)["effective_deck_models"]
    assert hashes["draft"]["sha256"] == hashlib.sha256(b"draft").hexdigest()
    assert hashes["macro"]["sha256"] == hashlib.sha256(b"macro").hexdigest()
    macro.write_bytes(b"changed macro")
    assert _options_identity(options)["effective_deck_models"]["macro"] != hashes["macro"]


@pytest.mark.skipif(not (HOST.is_file() and POLICY.is_file()), reason="requires the frozen v85 host and policy")
def test_development_cache_shares_exact_prefix_and_forks_on_divergence(tmp_path):
    role, options = load_bundle(POLICY)
    options.update(compact_combat_summary=True, audit_compact=True)
    weights = asdict(RunWeights.load(options["weights"]))

    def task(folder):
        return ROOT, HOST, tmp_path / folder, "CSV43DEV_DEFAULT_0018", 18, role, weights, None, options

    cache = DevBaselineCache(tmp_path / "cache", root=ROOT, host=HOST, panel_kind="development",
                             audit_protocol="test-v1")
    baseline = cache.baseline(task("baseline"))
    assert baseline["status"] == "complete"
    assert baseline == cache.baseline(task("cache-hit"))
    assert not (tmp_path / "cache-hit").exists()
    same = cache.challenger(task("baseline"), task("same"))
    assert same.pop("shared_native_steps") == baseline["steps"]
    assert {**same, "seconds": baseline["seconds"]} == baseline
    assert not (tmp_path / "same/game").exists()

    def alternate(commands):
        def choose(public, action):
            if len(commands) >= 5 and public["decision"] == "combat_play" and not changed[0]:
                other = next((choice for choice in legal_actions(public) if choice != action), None)
                if other is not None:
                    changed[0] = len(commands)
                    action = other
            commands.append(action.command())
            return action

        changed = [0]
        return changed, choose

    independent_commands, shared_commands = [], []
    break_step, choose = alternate(independent_commands)
    independent = play_episode(task("independent"), decision_hook=choose)
    _, choose = alternate(shared_commands)
    forked = cache.challenger(task("baseline"), task("forked"), decision_hook=choose)
    assert independent["status"] == forked["status"] == "complete"
    assert break_step[0] >= 5 and forked.pop("shared_native_steps") == break_step[0]
    assert shared_commands == independent_commands
    sha = hashlib.sha256(b"".join(canonical_json(c) + b"\n" for c in independent_commands)).hexdigest()
    assert forked.pop("commands_sha256") == sha
    assert {**forked, "seconds": independent["seconds"]} == independent
