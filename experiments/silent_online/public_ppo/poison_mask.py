"""Optional acquisition constraint for the isolated Silent training experiment."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


@lru_cache(maxsize=1)
def blocked_ids():
    config = json.loads(Path(__file__).with_name("poison_card_mask_v114.json").read_text(encoding="utf-8-sig"))
    return frozenset(config["blocked_card_ids"])


def assigned(mode, split, seed, fresh):
    if mode == "half":
        return split == "TRAIN" and fresh and hashlib.sha256(seed.encode()).digest()[0] < 128
    if mode == "eval":
        return split == "EVAL"
    if mode:
        raise ValueError(f"Unknown poison mask mode {mode!r}")
    return False


def filter_acquisitions(state, legal):
    forbidden = {card["index"] for card in state["cards"] if card["id"] in blocked_ids()}
    remaining = [a for a in legal if a.kind not in ("select_card_reward", "buy_card")
                 or a.args["card_index"] not in forbidden]
    # Some event rewards are compulsory. Preserve host legality when every option is blocked.
    return remaining or legal
