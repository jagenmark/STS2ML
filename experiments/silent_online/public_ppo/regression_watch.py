"""Replay RL-04 on small, completed win_trend summaries. Read-only, CPU only."""

import argparse
from dataclasses import asdict, dataclass
import json
from math import isclose, sqrt
from random import Random
import sys

from regression_watch_panels import MAX_BYTES, archived, panels


ARCHIVE = "decision-win-trend-v21594.json"
STAGES = ("games", "act1_clear", "act2_clear", "act3_boss1", "act3_boss2", "win")
WIDTH, REFERENCE, TEST = 128, 8, 2
MIN_GAMES, MIN_EXPOSURE, MIN_EXPECTED = 500, 100, 30
CONTROLS = (17114, 18522, 19546)
AUDIT = 20570
DRAWS = 256


@dataclass(frozen=True)
class Rule:
    name: str
    numerator: int
    denominator: int
    min_loss: float
    min_score: float


# Indices are in the original history row, including the first update at index 0.
WIN = Rule("fresh_win", 6, 1, .01, 2.)
RULES = (WIN, *(Rule("conditional_" + name, i, i-1, .02, 3.)
                for i, name in enumerate(STAGES[1:], 2)))


def history(data, as_of=None):
    """The cut is exclusive. Never inspect counts in unfinished or later blocks."""
    if (not isinstance(data, dict) or data.get("stages") != list(STAGES)
            or not isinstance(data.get("history"), list)):
        raise ValueError("Expected win_trend stages and history")
    rows = []
    for row in data["history"]:
        if not isinstance(row, list) or not row or type(row[0]) is not int or row[0] < 0:
            raise ValueError("Invalid history start")
        v = row[0]
        if as_of is not None and v + WIDTH > as_of:
            break
        if rows and (v <= rows[-1][0] or (v - rows[-1][0]) % WIDTH):
            raise ValueError(f"Unordered, repeated or misaligned block at v{v}")
        if (len(row) != 8 or any(type(x) is not int or not 0 <= x < 2**53 for x in row[1:])
                or any(x < y for x, y in zip(row[1:6], row[2:7]))
                or row[6] + row[7] > row[1]):
            raise ValueError(f"Invalid fresh counts or caps at v{v}")
        rows.append(tuple(row))
    return rows


def totals(rows):
    return [sum(row[j] for row in rows) for j in range(1, 8)]


def compare(reference, test, rule):
    """Predict variability from the reference alone, retaining a sampling-noise floor."""
    i, j = rule.numerator, rule.denominator
    old = sum(r[i] for r in reference)
    n = sum(r[j] for r in reference)
    new = sum(r[i] for r in test)
    m = sum(r[j] for r in test)
    p = old/n
    result = dict(before=[old, n], after=[new, m], delta=new/m-p)
    # A true collapse to zero should still be observable.
    if min(n, m)*min(p, 1-p) < MIN_EXPECTED:
        return dict(result, score=None, se=None)
    residuals = [r[i]-p*r[j] for r in reference]
    pairs = [a+b for a, b in zip(residuals[::2], residuals[1::2])]

    def variance(errors):
        k = len(errors)
        return k/(k-1)*sum(e*e for e in errors)/(n*n)

    # Reference cluster sandwich variance scaled for the shorter test horizon.
    # A pair is one consecutive 256-update unit. Do not treat games as iid.
    se = sqrt(max(p*(1-p)*(1/n+1/m),
                  (1+REFERENCE/TEST)*max(variance(residuals), variance(pairs))))
    return dict(result, score=-result["delta"]/se, se=se)


def monitor(rows, rule):
    """One independent state machine per metric, with a locked baseline per episode."""
    trace = []
    run = []
    reference = None
    state = "warming_up"
    due = None
    for row in rows:
        first = row[0]
        end = first + WIDTH
        gap = bool(run) and first != run[-1][0] + WIDTH
        sparse = row[1] < MIN_GAMES or row[rule.denominator] < MIN_EXPOSURE
        if gap or sparse:
            trace.append(dict(at=end, event="gap" if gap else "sparse", state="warming_up"))
            run, state, reference, due = [], "warming_up", None, None
        if sparse:
            continue
        run.append(row)
        if len(run) < REFERENCE + TEST or (due is not None and end < due):
            continue
        if reference is None:
            reference = run[-REFERENCE-TEST:-TEST]
        test = run[-TEST:]
        stats = compare(reference, test, rule)
        loss = -stats["delta"]
        # Preserve inclusive percentage-point thresholds under rate subtraction.
        hit = (stats["score"] is not None
               and (loss >= rule.min_loss or isclose(loss, rule.min_loss, rel_tol=1e-12))
               and stats["score"] >= rule.min_score)
        if stats["score"] is None:
            event, state = "insufficient_expected", "insufficient"
        elif state == "confirmed":
            if loss < rule.min_loss/2 and not isclose(loss, rule.min_loss/2, rel_tol=1e-12):
                event, state = "recovered", "clear"
            else:
                event = "ongoing"
        elif state == "watch":
            event, state = ("confirmed", "confirmed") if hit else ("unconfirmed", "clear")
        else:
            event, state = ("watch", "watch") if hit else ("clear", "clear")
        trace.append(dict(at=end, reference_start=reference[0][0],
                          test_start=test[0][0], event=event, state=state, **stats))
        if state in ("watch", "confirmed"):
            due = end + TEST*WIDTH
        else:
            reference, due = None, None
    return dict(state=state, next_locked_check=due, trace=trace)


def confirmations(result):
    return [r["at"] for r in result["trace"] if r["event"] == "confirmed"]


def summary(rows):
    counts = totals(rows)
    games, *stages, caps = counts
    return dict(start=rows[0][0], end_exclusive=rows[-1][0]+WIDTH, counts=counts[:-1],
                caps=caps, per_game=[v/games if games else None for v in stages],
                conditional=[v/n if n else None for v, n in zip(stages, counts)])


def replay(rows):
    watches = {r.name: monitor(rows, r) for r in RULES}
    # Include the last matched 1,024-update periods for the manual audit.
    last = rows[-2*REFERENCE:]
    matched = None
    if (len(last) == 2*REFERENCE and last[-1][0]-last[0][0] == (len(last)-1)*WIDTH
            and min(r[1] for r in last) >= MIN_GAMES):
        matched = [summary(last[:REFERENCE]), summary(last[REFERENCE:])]
    return dict(blocks=len(rows), through_exclusive=rows[-1][0]+WIDTH if rows else None,
                games=totals(rows)[0], columns=["start", *STAGES, "caps"], history=rows,
                confirmed_at={k: confirmations(v) for k, v in watches.items()},
                watches=watches, last_matched_periods=matched)


def controls(rows, watches):
    """Apply historical labels only after replay. No reset at a label boundary."""
    periods = []
    for a, b in zip(CONTROLS, CONTROLS[1:]):
        period = summary([r for r in rows if a <= r[0] < b])
        events = {}
        for name, result in watches.items():
            looks = [r for r in result["trace"] if a < r["at"] <= b and r.get("score") is not None]
            events[name] = dict(looks=len(looks),
                                watches=[r["at"] for r in looks if r["event"] == "watch"],
                                confirmed=[r["at"] for r in looks if r["event"] == "confirmed"])
        periods.append(dict(period, checks=events))
    return periods


def _can_screen(sample):
    # calibrate has already checked the control grid. Resampling reindexes every
    # path contiguously, so checking the source counts once covers every draw.
    return ((WIDTH, REFERENCE, TEST) == (128, 8, 2)
            and (MIN_GAMES, MIN_EXPOSURE, MIN_EXPECTED) == (500, 100, 30)
            and RULES == (WIN, *(Rule("conditional_" + name, i, i-1, .02, 3.)
                                 for i, name in enumerate(STAGES[1:], 2)))
            and WIN == Rule("fresh_win", 6, 1, .01, 2.)
            and all(type(r) in (tuple, list) and len(r) == 8
                    and all(type(x) is int and 0 <= x < 2**53 for x in r)
                    and r[1] >= MIN_GAMES and r[1] >= r[2] >= r[3] >= r[4] >= r[5] >= r[6]
                    and r[5] >= MIN_EXPOSURE and r[6] + r[7] <= r[1] for r in sample))


def _possible_confirmation(path, rule):
    """A first confirmation needs two losses against the same locked reference."""
    i, j = rule.numerator, rule.denominator
    old = sum(r[i] for r in path[:REFERENCE])
    n = sum(r[j] for r in path[:REFERENCE])
    # Absolute slack covers monitor's relative isclose tolerance for unit rates.
    cutoff = rule.min_loss - 1e-12
    for k in range(REFERENCE, len(path) - 2*TEST + 1):
        a, b = path[k], path[k+1]
        p = old/n
        if p - (a[i]+b[i])/(a[j]+b[j]) >= cutoff:
            c, d = path[k+2], path[k+3]
            if p - (c[i]+d[i])/(c[j]+d[j]) >= cutoff:
                return True
        outgoing = path[k-REFERENCE]
        old += a[i] - outgoing[i]
        n += a[j] - outgoing[j]
    return False


def calibrate(rows, draws=DRAWS):
    """Historical pseudo-null only. Preserve joint milestones and short serial dependence."""
    sample = [r for r in rows if CONTROLS[0] <= r[0] < CONTROLS[-1]]
    if ([r[0] for r in sample] != list(range(CONTROLS[0], CONTROLS[-1], WIDTH))
            or any(r[1] < MIN_GAMES or r[5] < MIN_EXPOSURE for r in sample)):
        raise ValueError("Missing or sparse control blocks")
    screen = _can_screen(sample)

    def confirmed(path, rule):
        if screen and not _possible_confirmation(path, rule):
            return False
        return bool(confirmations(monitor(path, rule)))

    out = []
    for size in (2, 4):
        seed = 17114 + size
        rng = Random(seed)
        primary = milestone = either = 0
        for _ in range(draws):
            path = []
            while len(path) < len(sample):
                i = rng.randrange(len(sample)-size+1)
                path.extend(sample[i:i+size])
            path = [(j*WIDTH, *r[1:]) for j, r in enumerate(path[:len(sample)])]
            loss = confirmed(path, WIN)
            local = any(confirmed(path, rule) for rule in RULES[1:])
            primary += loss
            milestone += local
            either += loss or local
        out.append(dict(seed=seed, paths=draws, length=len(sample), run_blocks=size,
                        win=primary, any_milestone=milestone, either=either))
    return out


def audit(rows, result):
    """Separate retrospective scoring from signals that were available at each look."""
    if [r[0] for r in rows] != list(range(CONTROLS[0], 21594, WIDTH)):
        raise ValueError("Unexpected REG-01 archive grid")
    periods = controls(rows, result["watches"])
    after = [v for v in result["confirmed_at"][WIN.name] if v > CONTROLS[-1]]
    control_alerts = sum(len(p["checks"][WIN.name]["confirmed"]) for p in periods)
    trials = calibrate(rows)
    passes = (bool(after) and after[0] <= AUDIT + TEST*WIDTH and not control_alerts
              and all(t["win"] <= .1*t["paths"] for t in trials))
    return dict(control_periods=periods, possible_false_win_alarms=control_alerts,
                first_post_control=after[0] if after else None,
                updates_from_v20570=after[0]-AUDIT if after else None,
                control_resampling=trials, offline_triage_criterion_met=passes)


def follow_up(data, result):
    """Check that the plotted blocks reproduce the published REG-01 comparison."""
    saved = data["windows"]["1024"]
    for actual, name in zip(result["last_matched_periods"], ("previous", "recent"), strict=True):
        if any(saved[name][k] != actual[k] for k in ("start", "end_exclusive", "counts", "caps")):
            raise ValueError(f"History disagrees with REG-01 {name} period")
    return dict(delta=saved["delta"], block_bootstrap95=saved["block_bootstrap95"],
                contributions=saved["stage_contributions"],
                games_outside_grid=data["fresh"]-result["games"])


def report(*, data=None, as_of=None):
    """Only a full default replay can access retrospective comparisons and labels."""
    standard = data is None
    if standard:
        data = archived(ARCHIVE)
    rows = history(data, as_of)
    result = replay(rows)
    summary = dict(
        schema="RL-04/v1", source=ARCHIVE if standard else "stdin",
        through_exclusive=result["through_exclusive"], blocks=len(rows), games=result["games"],
        caps=totals(rows)[-1], width=WIDTH, reference_blocks=REFERENCE, test_blocks=TEST,
        confirmed_at=result["confirmed_at"],
        states={key: rec["state"] for key, rec in result["watches"].items()},
        fresh_events=[r for r in result["watches"][WIN.name]["trace"] if r["event"] != "clear"],
        next_fresh_check_if_locked=result["watches"][WIN.name]["next_locked_check"],
    )
    out = dict(summary=summary, rules=[asdict(r) for r in RULES], replay=result,
               limits=dict(min_games=MIN_GAMES, min_exposure=MIN_EXPOSURE,
                           min_expected=MIN_EXPECTED, recovery_fraction=.5),
               interpretation=[
                   "Rates and deltas are fractions. Positive scores indicate a loss.",
                   "Adjacent looks overlap. Loss scores have no calibrated p-values.",
                   "Conditional changes can reflect selection into the next stage.",
                   "Only fresh wins drive the primary signal. No intervention follows.",
               ])
    if standard and as_of is None:
        review = audit(rows, result)
        review["published_follow_up"] = follow_up(data, result)
        out["retrospective"] = review
        summary["validation"] = {k: v for k, v in review.items() if k != "control_periods"}
        summary["validation"]["control_looks"] = [
            p["checks"][WIN.name]["looks"] for p in review["control_periods"]]
        out["diagnostics_only"] = panels()
        out["interpretation"].extend([
            "Control labels, resampling, follow-up and frozen panels are retrospective only.",
            "Resampling counts paths with at least one confirmation.",
            "AAA and BBB mean v19903 and v21618 EMA. Shared seeds and menus are dependent.",
            "Switch one boss on identical entries. Do not pool overlapping enemy cells.",
            "Card and resource summaries are descriptive. Potion use is not recorded here.",
        ])
    return out


def render(out):
    s = out["summary"]
    lines = [f"RL-04   {s['games']:,} fresh games   {s['blocks']} complete blocks"
             f"   end (exclusive) {s['through_exclusive']}",
             f"Fresh wins   {s['states'][WIN.name]}"]
    for row in s["fresh_events"]:
        text = f"  v{row['at']}  {row['event']}"
        if row.get("score") is not None:
            text += f"  {row['delta']*100:+.2f} pp  loss score {row['score']:.2f}"
        lines.append(text)
    for name, events in s["confirmed_at"].items():
        if name != WIN.name and events:
            lines.append(f"Exploratory   {name}   confirmed at {events}")
    if "retrospective" in out:
        audit_result = out["retrospective"]
        lines.append(f"Possible false win alarms   {audit_result['possible_false_win_alarms']}"
                     f" in {sum(s['validation']['control_looks'])} overlapping control looks")
        for t in audit_result["control_resampling"]:
            lines.append(f"Resampled controls ({t['run_blocks']} blocks)   wins {t['win']}/{t['paths']}"
                         f"   any milestone {t['any_milestone']}/{t['paths']}")
        lines.append(f"Offline triage criterion met   {audit_result['offline_triage_criterion_met']}")
        for key, value in out["diagnostics_only"].items():
            if "unavailable" in value:
                lines.append(f"Unavailable   {key}   {value['unavailable']}")
    lines.append("Diagnostic only. Use --json for counts, uncertainty and available panels.")
    return "\n".join(lines)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--as-of", type=int, help="exclusive update cutoff, suppress all later panels")
    cli.add_argument("--stdin", action="store_true", help="read a completed win_trend JSON instead")
    fmt = cli.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="write the full structured report to stdout")
    fmt.add_argument("--brief-json", action="store_true", help="write the compact audit to stdout")
    args = cli.parse_args(argv)
    try:
        if args.as_of is not None and args.as_of < 0:
            raise ValueError("Expected a nonnegative cutoff")
        data = None
        if args.stdin:
            raw = sys.stdin.buffer.read(MAX_BYTES+1)
            if len(raw) > MAX_BYTES:
                raise ValueError("Expected a summary of at most 256 KiB")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
        out = report(data=data, as_of=args.as_of)
        if args.json or args.brief_json:
            print(json.dumps(out["summary"] if args.brief_json else out, indent=2, allow_nan=False))
        else:
            print(render(out))
    except (OSError, KeyError, TypeError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
