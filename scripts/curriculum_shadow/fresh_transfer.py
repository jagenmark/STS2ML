"""Passive fresh-win surrogate on the rollout collected during the preceding update."""

import numpy as np


def measure(batch, version, start_logp):
    if batch.version != version - 1 or batch.count != 4096:
        return {"status": "ineligible"}
    # The 3,000 step cap ensures inclusion does not depend on game length.
    # A constant 0.5 baseline is independent of every action and checkpoint.
    if np.shape(start_logp) != (24 * batch.count,):
        return {"status": "invalid_shape"}
    scores = []
    paths = []
    splits = [[], []]
    macro_total = combat_total = 0.0
    tail_rows = 0
    wins = rows = faults = 0
    peak = 0.0
    for lane in range(6, 24):
        data = batch.lanes[lane]
        seen = set()
        for game in data["episodes"]:
            if game.get("host_error") or game.get("status") == "host_error":
                faults += 1
                continue
            end = game["offset"] + 1
            start = end - game["steps"]
            if end in seen:
                return {"status": "invalid_trajectory"}
            seen.add(end)
            if not 0 <= start <= 1096:
                continue
            if (
                game["lane"] != lane
                or game.get("practice")
                or game.get("seed_replay")
                or not start < end <= 4096
                or end - start > 3000
                or not data["terminal"][end - 1]
                or data["terminal"][start : end - 1].any()
            ):
                return {"status": "invalid_trajectory"}
            offset = lane * batch.count
            delta = (
                start_logp[offset + start : offset + end].astype(np.float64)
                - data["logp"][start:end]
            )
            if not np.isfinite(delta).all() or np.max(delta) > 600:
                return {"status": "invalid_ratio"}
            win = int(bool(game["win"]) and not game.get("step_limit"))
            wins += win
            rows += end - start
            peak = max(peak, float(np.max(np.abs(delta))))
            values = np.expm1(delta) * (win - 0.5)
            macro = data["macro"][start:end]
            macro_total += float(values[macro].sum())
            combat_total += float(values[~macro].sum())
            tail_rows += int(np.count_nonzero(np.abs(delta) > np.log(2.0)))
            paths.append((float(delta.sum()), win))
            scores.append(float(values.sum()))
            splits[lane % 2].append(scores[-1])
    # Whole-game likelihood ratios include interactions, but can concentrate
    # almost all mass on one game. Report overlap before interpreting the sign.
    path_check = None
    if paths and not faults:
        log_weights, outcomes = np.array(paths).T
        largest = float(log_weights.max())
        scaled = np.exp(log_weights - largest)
        normalized = scaled / scaled.sum()
        ess = float(1 / (normalized @ normalized))
        path_mean = None
        if largest < 600:
            path_mean = float(np.mean(np.expm1(log_weights) * (outcomes - 0.5)))
        path_check = dict(
            mean=path_mean,
            effective_games=ess,
            largest_share=float(normalized.max()),
            log_mean_weight=largest + float(np.log(scaled.mean())),
            max_log_weight=largest,
        )
    return dict(
        path_check=path_check,
        status="ok" if scores and not faults else "incomplete",
        measured_update=version,
        games=len(scores),
        wins=wins,
        rows=rows,
        host_faults=faults,
        max_abs_log_ratio=peak,
        ratio_outside_half_to_two=tail_rows,
        split_means=[sum(s) / len(s) if s else None for s in splits],
        macro_mean=macro_total / len(scores) if scores else None,
        combat_mean=combat_total / len(scores) if scores else None,
        mean=sum(scores) / len(scores) if scores else None,
    )
