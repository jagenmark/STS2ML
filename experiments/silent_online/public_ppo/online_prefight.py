"""Training-only map labels, kept outside policy observations and native weights."""
from base64 import b64decode, b64encode
import os

import numpy as np


ENABLED = os.getenv("PUBLIC_PREFIGHT_HEAD") == "1"


def observe(ep, game, row, picked, before, room, finished):
    from ppo_actor import combat_active
    from schema10_features import MODEL_IDS

    if room in ("Elite", "Monster") and combat_active(game):
        reply = game._game._request({"cmd": "training_encounter_label"})
        ident = MODEL_IDS["ENCOUNTER." + reply["encounter_id"]]
        ep.prefight_pending = (b64encode(row[0]).decode(), b64encode(row[1][picked]).decode(),
                               ident, before["player"]["max_hp"])
    pending = getattr(ep, "prefight_pending", None)
    if pending and (finished or not combat_active(game)):
        ep.prefight_pending = None
        state, action, ident, maximum = pending
        died = finished and not game._state.get("victory")
        return (b64decode(state), b64decode(action), ident, int(died),
                0 if died else game._state["player"]["hp"] / maximum)
    return None


def pack_labels(entries):
    from numeric import pack
    states, actions, identities, deaths, hp = zip(*entries, strict=True)
    x, xo = pack(states)
    a, ao = pack(actions)
    return dict(pf_x=x, pf_xo=xo, pf_a=a, pf_ao=ao, pf_id=np.asarray(identities, np.int32),
                pf_dead=np.asarray(deaths, np.float32), pf_hp=np.asarray(hp, np.float32))


def unpack_labels(data):
    from numeric import unpack
    states = unpack(data["pf_x"], data["pf_xo"])
    actions = unpack(data["pf_a"], data["pf_ao"])
    prior = np.zeros(1, np.float32)
    return [((s, (a,), prior), i, d, h) for s, a, i, d, h in zip(
        states, actions, data["pf_id"], data["pf_dead"], data["pf_hp"], strict=True)]


def setup_head(net, opt, saved):
    import torch
    from torch import nn
    head = nn.Sequential(nn.Linear(net.width * 2, 32), nn.Tanh(), nn.Linear(32, 2)).to(net.identity.device)
    opt.prefight = head
    opt.prefight_adam = torch.optim.Adam(head.parameters(), lr=opt.param_groups[0]["lr"], eps=1e-5)
    if saved and "prefight" in saved:
        head.load_state_dict(saved["prefight"])
        opt.prefight_adam.load_state_dict(saved["prefight_adam"])


def head_loss(head, context, encounter, dead, hp):
    import torch
    from torch.nn import functional as F
    risk, prediction = head(torch.cat((context, encounter), dim=1)).unbind(1)
    survival = 1 - dead
    return (0.01 * F.binary_cross_entropy_with_logits(risk, dead)
            + 0.01 * (F.smooth_l1_loss(prediction, hp, reduction="none") * survival).sum()
            / survival.sum().clamp_min(1))
