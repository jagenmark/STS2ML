"""Schema 13 experiments. Set before launching actors, learner and evaluation."""

import os


OPTIONS = (
    "direct_smith", "map_context", "potion_choices", "no_type_prior", "no_position_prior",
    "unordered_rewards", "hand_damage", "end_turn_projection", "extended_deck", "route_options",
    "turn_hp_fraction", "commit_smith", "commit_removal", "retry_smith",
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
    if "turn_hp_fraction" in enabled and "end_turn_projection" in enabled:
        raise ValueError("Select just one end-of-turn representation")
    if len({"commit_smith", "direct_smith", "retry_smith"}.intersection(enabled)) > 1:
        raise ValueError("Select just one campfire menu")
    return enabled


def enable_smith_at_boundary(previous, expected, resume):
    """Allow one explicit menu-only transition, pinned to a saved generation."""
    origin = os.environ.get("PUBLIC_COMMIT_SMITH_FROM")
    if not origin or previous == expected:
        return False
    # A host migration can change the protocol without changing the menu.
    # Leave validation of the host and all other fields to the normal path.
    if previous.get("commit_smith") is True and expected.get("commit_smith") is True:
        return False
    if not resume or origin != str(resume) or previous.get("schema") != 13:
        raise ValueError("PUBLIC_COMMIT_SMITH_FROM must match the resumed Schema 13 generation")
    if ({"commit_smith", "direct_smith", "retry_smith"}.intersection(previous)
            or expected != {**previous, "commit_smith": True}):
        raise ValueError("The campfire migration only accepts adding PUBLIC_COMMIT_SMITH=1")
    return True


# Static for the hot encoding and inference paths, including native role binding.
ACTIVE = experiment_protocol()
