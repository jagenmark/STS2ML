"""Compare raw v0.114 host replies and save old-encoder regression fixtures."""

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import re
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = ROOT / "experiments/silent_online/public_ppo"


def original_line(session):
    queue_get = session.responses.get
    last = []

    def get(*args, **kwargs):
        line = queue_get(*args, **kwargs)
        last[:] = [line]
        return line

    session.responses.get = get
    return last


@contextmanager
def paired(before, sandbox, evidence):
    from rollout import PATCH_ASSEMBLY, PrivateSession, Rollout

    game = Rollout(sandbox / "cached")
    try:
        with PrivateSession(before / "client", sandbox / "original",
                            host_path=before / "src/Sts2Headless/bin/Curriculum/net9.0/Sts2Headless.dll") as original:
            original.identity["assembly_version"] = PATCH_ASSEMBLY
            left = original_line(original)
            right = original_line(game._game)
            request = game._game._request

            def compare(command):
                original._request(command)
                state = request(command)
                if left != right:
                    (HERE / "host-mismatch-before.json").write_text(left[0], encoding="utf-8")
                    (HERE / "host-mismatch-after.json").write_text(right[0], encoding="utf-8")
                    raise AssertionError((command, sandbox.name))
                evidence["responses"][command["cmd"]] += 1
                if phase := state.get("decision"):
                    evidence["phases"][phase] += 1
                if state.get("decision") == "combat_play":
                    for card in state["player"]["deck"]:
                        if card["after_upgrade"] is not None:
                            evidence["combat_upgrade_previews"][card["id"]] += 1
                return state

            game._game._request = compare
            yield game
    finally:
        game.close()


def install(game, command):
    from macro import MacroMemory

    game._state, fingerprint = game._game._request_observation(command)
    game._game._install_observation(game._state, fingerprint)
    game.macro = MacroMemory(game._state)


def capture(game, samples, label):
    from schema10_features import ADDRESS

    map_layout = game.public_map_layout() if game.phase == "map_select" else None
    ticket, (board, docs, prior, _) = game.features(include_teacher=False)
    sample = dict(label=label, state=game._state, macro=game.macro.snapshot(),
                  history=game.observed_history.export(), selected=game.selected,
                  cursor=game.cursor, previous=game.previous_choice, map_layout=map_layout,
                  order=[[a.kind, a.args] for a in game._pending[1]],
                  refs=[ADDRESS.unpack_from(doc) for doc in docs],
                  board=base64.b64encode(board).decode(),
                  candidates=[base64.b64encode(doc).decode() for doc in docs],
                  prior=base64.b64encode(prior.tobytes()).decode())
    # Freeze this observation even if the same live list is modified on the next step.
    samples.append(json.loads(json.dumps(sample, ensure_ascii=False, allow_nan=False)))
    return ticket


def step(game, predicate, ticket=None):
    if ticket is None:
        ticket, _ = game.features()
    index = next(i for i, action in enumerate(game._pending[1]) if predicate(action))
    return game.step(ticket, index)


def fight(game, samples, label, deck, encounter, language):
    if language == "zh":
        install(game, dict(cmd="start_run", character="Silent", ascension=10,
                           seed=f"STEP1-{label}", lang=language))
    else:
        game.reset(f"STEP1-{label}")
    game._game._request(dict(cmd="set_player", hp=70, deck=deck))
    install(game, dict(cmd="enter_room", type="combat", encounter=encounter))
    if label == "starter":
        ticket = capture(game, samples, "combat")
        step(game, lambda a: a.kind == "play_card" and "target_index" in a.args, ticket)
    for _ in range(18):
        if game.phase != "combat_play":
            break
        # Host parity does not require the policy to support every catalog card.
        install(game, dict(cmd="action", action="end_turn", args={}))


def subset(game, samples):
    game.reset("STEP1-SUBSET")
    deck = ["STRIKE_SILENT", "DEFEND_SILENT", "CALCULATED_GAMBLE", "PREPARED",
            *["DEFEND_SILENT"] * 15]
    game._game._request(dict(cmd="set_player", deck=deck))
    install(game, dict(cmd="enter_room", type="event", event="TEZCATARA"))
    assert game.phase == "event_choice"
    ticket = capture(game, samples, "macro_event")
    (cookie,) = [item["index"] for item in game._state["options"] if "YUMMY_COOKIE" in item["text_key"]]
    step(game, lambda a: a.kind == "choose_option" and a.args["option_index"] == cookie, ticket)
    assert game.phase == "card_select" and len(game._state["cards"]) == len(deck)
    for i in range(len(deck)):
        ticket = capture(game, samples, f"sequential_{i:02}")
        select = "include_card" if i < 4 else "omit_card"
        step(game, lambda a: a.kind == select, ticket)
    if game.phase == "map_select":
        capture(game, samples, "macro_map")
    install(game, dict(cmd="enter_room", type="combat", encounter="SHRINKER_BEETLE_WEAK"))
    assert sum(c["upgraded"] for c in game._state["player"]["deck"]) == 4
    for _ in range(3):
        step(game, lambda a: a.kind == "end_turn")


def live_keywords(game):
    game.reset("STEP1-LIVE-KEYWORDS")
    game._game._request(dict(cmd="set_player", gold=150,
                            deck=["CALCULATED_GAMBLE"] * 2 + ["STRIKE_SILENT"] * 6))
    install(game, dict(cmd="enter_room", type="event", event="WATERLOGGED_SCRIPTORIUM"))
    (option,) = [item["index"] for item in game._state["options"] if "TENTACLE_QUILL" in item["text_key"]]
    step(game, lambda a: a.kind == "choose_option" and a.args["option_index"] == option)
    (index, *_) = [card["index"] for card in game._state["cards"] if card["id"] == "CARD.CALCULATED_GAMBLE"]
    step(game, lambda a: a.kind == "select_cards" and a.args["indices"] == str(index))
    install(game, dict(cmd="enter_room", type="combat", encounter="SHRINKER_BEETLE_WEAK"))
    cards = [c for c in game._state["player"]["deck"] if c["id"] == "CARD.CALCULATED_GAMBLE"]
    assert len(cards) == 2 and not any(c["upgraded"] for c in cards)
    previews = {bool(c.get("enchantment")): c["after_upgrade"]["added_keywords"] for c in cards}
    assert previews == {False: ["Retain"], True: None}
    return {"ordinary": previews[False], "steady": previews[True]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("baseline_source", type=Path)
    args = parser.parse_args()
    os.environ.update(PUBLIC_MODEL_SCHEMA="10", PUBLIC_PATCH_RUNTIME=str(args.runtime.resolve()))
    sys.path.insert(0, str(args.baseline_source.resolve() / "experiments/silent_online/public_ppo"))
    patch = (CODE / "patch-v0114/headless-upgrade-preview.patch").read_text()
    allowlist, = re.findall(r'HasStaticUpgradePreview\(string id\) => id is\s+([^;]+);', patch)
    static = re.findall(r'"([A-Z_]+)"', allowlist)
    dynamic = ["FINISHER", "FLECHETTES", "KNIFE_TRAP", "MIRAGE", "MURDER", "PRECISE_CUT", "SKEWER"]
    samples = []
    evidence = {k: Counter() for k in ("responses", "phases", "combat_upgrade_previews")}
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        for label, deck, encounter, language in (
            ("starter", ["NEUTRALIZE", "SURVIVOR", *["STRIKE_SILENT"] * 5, *["DEFEND_SILENT"] * 5],
             "SHRINKER_BEETLE_WEAK", "en"),
            ("catalog", static + dynamic, "KAISER_CRAB_BOSS", "en"),
            ("localized", static + dynamic, "SHRINKER_BEETLE_WEAK", "zh"),
        ):
            sandbox = work / label
            with paired(args.baseline.resolve(), sandbox, evidence) as game:
                fight(game, samples, label, deck, encounter, language)
        with paired(args.baseline.resolve(), work / "subset", evidence) as game:
            subset(game, samples)
        with paired(args.baseline.resolve(), work / "live-keywords", evidence) as game:
            evidence["live_keyword_preview"] = live_keywords(game)
    assert all(evidence["combat_upgrade_previews"]["CARD." + name] >= 2 for name in static + dynamic)
    evidence["cached_card_models"] = len(static)
    evidence["excluded_card_models"] = dynamic
    evidence["feature_fixtures"] = [s["label"] for s in samples]
    (HERE / "host-parity.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    with gzip.GzipFile(CODE / "test_speed_step1_observations.json.gz", "w", mtime=0) as archive:
        archive.write(json.dumps(samples, ensure_ascii=False, separators=(",", ":")).encode())
    print(json.dumps({key: value for key, value in evidence.items() if key != "combat_upgrade_previews"}))


if __name__ == "__main__":
    main()
