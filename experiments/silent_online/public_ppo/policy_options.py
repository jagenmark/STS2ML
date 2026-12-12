"""Schema 13 experiments. Set before launching actors, learner and evaluation."""

import os


OPTIONS = (
    "direct_smith", "map_context", "potion_choices", "no_type_prior", "no_position_prior",
    "unordered_rewards", "hand_damage", "end_turn_projection", "extended_deck", "route_options",
)


def experiment_protocol():
    enabled = {}
    for name in OPTIONS:
        key = "PUBLIC_" + name.upper()
        value = os.getenv(key, "0")
        if value not in ("0", "1"):
            raise ValueError(f"{key} must be 0 or 1")
        if value == "1":
            enabled[name] = True
    if "route_options" in enabled and "map_context" not in enabled:
        raise ValueError("PUBLIC_ROUTE_OPTIONS requires PUBLIC_MAP_CONTEXT=1")
    return enabled


# Static for the hot encoding and inference paths, including native role binding.
ACTIVE = experiment_protocol()
