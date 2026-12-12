"""Certified root projection and native feature reductions. No simulated transition."""

import hashlib
import json
import os
import sys
from pathlib import Path
from settings import REPO
from sts2rl.combat_search_v2 import _kernels
from sts2rl.combat_search_v2.planner import Config
from sts2rl.combat_search_v2.state import Unsupported, project as _project, _variant
from public_cache import reuse_public, with_session_globals

# Cache frozen card variants, including every projection flag and living
# target slot. Keep the certified module and its original globals intact.
project = with_session_globals(_project, _variant=reuse_public(_variant))

CERT = REPO / "artifacts/csv44dev-v92-certification"
cfg_path = CERT / "bundles/candidate/combat_search_v2_config.json"
arm = json.loads((CERT / "frozen-manifest.json").read_text())["arms"]["candidate"]
for module in (_kernels._state, _kernels._features):
    path = Path(module.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != arm["compiled_kernels_sha256"][path.name]:
        raise RuntimeError("Unexpected v92 kernel")
if hashlib.sha256(cfg_path.read_bytes()).hexdigest() != arm["bundle_sha256"][cfg_path.name]:
    raise RuntimeError("Unexpected v92 config")
config = Config(**json.loads(cfg_path.read_text()))


# Only this reviewed source and feature configuration support the shortcut.
# All original hash checks run first. Other revisions retain the full projection.
_role_board = None
if (arm["commit"] == "9fa35b1986a8e689bbd4b1040bb30c621738a9be" and
        arm["bundle_sha256"][cfg_path.name] == "77ce94f44ccc3b3310c1deb2a791aeaa32b3c799afbd2abbda3fb1a5be8162bc"):
    from root_roles import role_board as _role_board

    # Compile the same Python source with typed Cython helpers. Never use a
    # stale shortcut or bypass the certified source, kernel and config gates.
    if (sys.version_info[:2] == (3, 14) and os.getenv("PUBLIC_MODEL_SCHEMA") == "13"
            and os.getenv("PUBLIC_SCHEMA13_FASTWIRE") == "1"):
        try:
            import _root_roles_v3
        except ModuleNotFoundError as exc:
            if exc.name != "_root_roles_v3":
                raise
        else:
            source = Path(__file__).with_name("root_roles.py")
            if hashlib.sha256(source.read_bytes()).hexdigest() == getattr(_root_roles_v3, "SOURCE_SHA256", None):
                _role_board = _root_roles_v3.role_board


def root_signals(state):
    view = state.get("combat_state") or state
    if view["decision"] != "combat_play":
        return None
    ctx = view["context"]
    board = None
    if _role_board is not None:
        board = _role_board(view) if state is view else _role_board(view, state)
    if board is None:
        try:
            board = project(
                state,
                late_prompts=config.late_root(ctx["act"], ctx["room_type"]),
                silent_cards_v67=config.silent_cards_v67,
                resilient_v72=config.resilient_search_v72,
                encounters_complete_v91=config.encounters_complete_v91,
                combat_bugs_v91b=config.combat_bugs_v91b,
                card_fidelity_v91b=config.card_fidelity_v91b,
                draw_select_v91b_v2=config.draw_select_v91b_v2,
            ).state
        except Unsupported as exc:
            return {"unsupported": str(exc)}
    return dict(
        draw_roles=_kernels.draw_role_counts(board.draw),
        pile_roles={
            name: _kernels.pile_role_counts(getattr(board, name))
            for name in ("draw", "discard", "exhaust", "play")
        },
        hand_roles=_kernels.retained_role_counts(board.hand),
        enemies=[
            dict(
                slot=e.slot,
                moves=e.v91_moves,
                previous=e.v91_previous,
                slow_plays=e.slow_plays,
                stolen_gold=e.stolen_gold,
                shell_damage=e.shell_damage,
            )
            for e in board.enemies
        ],
        counts={
            name: getattr(board, name)
            for name in (
                "attacks_this_turn",
                "discards_this_turn",
                "draws_this_combat",
                "shivs_this_turn",
            )
        },
    )
