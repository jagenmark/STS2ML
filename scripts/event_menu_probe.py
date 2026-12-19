"""One CPU fixture per ordinary event. Direct entry bypasses all eligibility checks."""
import json
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import torch

from event_sensitivity import model, BASE, RELICS, encode_actions, legal_actions
from schema14_env import _Fast18b
from schema14_eval import budget


def probe(host, event, actor, encoder):
    host.reset("EVENT-MAP")
    host.request(dict(cmd="set_player", hp=50, gold=350,
                      deck=BASE + ["DASH", "LEG_SWEEP", "NOXIOUS_FUMES", "BACKFLIP", "PIERCING_WAIL"],
                      relics=["RING_OF_THE_SNAKE"] + RELICS, potions=["FLEX_POTION", "FAIRY_IN_A_BOTTLE"]))
    s = host.request(dict(cmd="enter_room", type="event", event=event))
    if s.get("decision") != "event_choice":
        return {"decision": s.get("decision", "unsupported")}
    assert s["event_id"] == "EVENT." + event
    public = encoder.compiled.encode_public(s)
    public["mode"] = 1
    menu = encode_actions(s, legal_actions(s), public)
    rows = [public["records"][a] for a, _ in menu["refs"]]
    result = actor.forward(encoder(public, menu))
    return dict(decision="event_choice", raw=[s["options"][a.args["option_index"]].get("vars", {}) for a in menu["bindings"]], rows=rows, logits=result["logits"].tolist())


if __name__ == "__main__":
    assert not torch.version.cuda and not torch.version.hip
    torch.set_num_threads(1)
    budget()
    actor, encoder = model(29440)
    loc = json.loads(Path("artifacts/perf06-sequence-v1/localization_eng/events.json").read_bytes())
    skip = {"PROCEED", "ERROR", "MOCK_EVENT_MODEL", "DEPRECATED_EVENT"}
    with tempfile.TemporaryDirectory() as tmp, closing(_Fast18b(
            Path(tmp), combat_v2=True, save_bundle=Path("artifacts/perf06-sequence-v1").resolve())) as host:
        with Path(sys.argv[1]).open("w", encoding="utf8") as out:
            for key in loc:
                if key.count(".") != 1 or not key.endswith(".title") or key[:-6] in skip:
                    continue
                budget()
                event = key[:-6]
                print(event, flush=True)
                print(json.dumps(dict(event=event, **probe(host, event, actor, encoder))), file=out, flush=True)
