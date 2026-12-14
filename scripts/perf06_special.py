"""Two archived map-only fixtures. No full-game prefix or actor timing claims."""
import hashlib
from types import SimpleNamespace

from perf06_save_cost import ARCHIVE, read

SOURCES = (
    ("chip", "feedback-v18560/inputs2/root-18063-current-d836f5a00db*.z",
     "3b8313a1e73e398b92fabcb36b8f223648210a85692753e9d7b07d99ba734316"),
    ("second", "feedback-v18816/inputs/root-18688-entry-adfcd841*.z",
     "164171ae8ab8a614a78418fcbf2d350f4e3f700bb01d0a5a9b31b7e209a49126"),
)


def special_cases():
    from schema14_save import validate
    for kind, pattern, expected in SOURCES:
        path, = ARCHIVE.glob(pattern)
        digest, job, raw, args = read(path)
        if digest != expected:
            raise ValueError("Archived opening changed")
        saved = validate(*args)
        if saved is None or raw["current_act_index"] != 2:
            raise ValueError("Unsupported special map")
        if kind == "chip":
            if "RELIC.GAMBLING_CHIP" not in {r[0] for r in saved.relics}:
                raise ValueError("Missing Gambling Chip")
            if job["prefix"][1]["action"] != "select_cards":
                raise ValueError("Missing card selection")
        elif (not job["episode"]["act3_boss1_paid"]
              or raw["acts"][2]["rooms"]["boss_encounters_visited"] != 1):
            raise ValueError("Missing verified first boss")
        yield kind, digest, saved, job


def compare_special(lane, case, budget, trace):
    from schema14_env import _Progress, _canonical
    from schema14_private import from_initial_save
    from schema14_practice import Practice
    from schema14_save import SaveCache, SavedPractice
    from schema14_selection import Selection

    kind, digest, saved, job = case
    chip = kind == "chip"
    picks = list(map(int, job["prefix"][1]["args"]["indices"].split(","))) if chip else None
    # The archive has no full historical S14 sidecar. Mark every field missing
    # and keep the last map action only, identically in all four replays.
    record = from_initial_save(None, lane=0, trajectory=0, vocab=())
    roster = SimpleNamespace(env=lane, lane=0, seed=141, _trajectory=0, private_vocab=(), _record=record)
    selector, pool, cache = Selection(), [], SaveCache()
    direct = SavedPractice(roster, pool, selector, cache=cache, openings=True)
    budget.limit()
    state = lane._decision(lane._host.request(saved.request()))
    if state["decision"] != ("card_select" if chip else "combat_play"):
        raise ValueError("Unexpected first decision")
    context = state["context"]
    if context["act"] != 3 or context["room_type"] != ("Monster" if chip else "Boss"):
        raise ValueError("Unexpected room")
    lane._seed, lane._choices, lane.commands = saved.seed, [], [saved.command]
    lane._fresh, lane._paid, lane._smith = False, set(), False
    lane._history = [["select_map_node", dict(phase="map_select", round=None, **saved.command["args"])]]
    lane._progress = _Progress()
    lane._progress.act = 3
    lane._progress.paid_first = job["episode"]["act3_boss1_paid"]
    lane._progress.bosses = {tuple(p) for p in job["episode"]["bosses"]
                             if p != [3, context["floor"]]}
    frame = lane._publish(state)
    direct.pending = saved
    direct.transition(SimpleNamespace(state={"decision": "map_select"}), frame)
    ticket, = pool
    if direct.take() is not ticket or pool:
        raise ValueError("Opening was not offered exactly once")
    if not chip and (ticket["group"][:3] != [3, "Boss", 2] or
                     ticket["boss_progress"]["bosses"] != job["episode"]["bosses"]):
        raise ValueError("Original boss history lost")

    reference = None
    budget.limit()
    # Compare direct host loads against cache consumption, in both orders.
    # A full prefix does not exist in these earlier map-only fixtures.
    for index, cached in enumerate((False, True, True, False)):
        if cached:
            if index == 2:
                cache.put(ticket, saved)
            practice = SavedPractice(roster, pool, selector, cache=cache, openings=True)
            if not practice.start(ticket) or cache.stats["restores"] != index:
                raise ValueError("Short opening rejected or fallback taken")
        else:
            practice = Practice(roster, pool, selector, openings=True)
            if not practice.start(ticket, lane._host.request(saved.request())):
                raise ValueError("Direct opening rejected")
        progress = lane._progress
        if not chip and (not progress.paid_first or len([a for a, _ in progress.bosses if a == 3]) != 2):
            raise ValueError("Missing second boss proof")
        reference = trace(lane, practice, None, budget, reference, picks=picks)
        if chip and (not lane.commands or lane.commands[0] != job["prefix"][1]):
            raise ValueError("Wrong first card selection")
        if pool or selector.history:
            raise ValueError("Duplicate ticket or practice leakage")
    return dict(case=kind, source=digest, sampled_private_fields=False,
                phase=state["decision"], witnesses=len(reference), repeated=4,
                reference=hashlib.sha256(_canonical(reference)).hexdigest(),
                boss_entries=sum(a == 3 for a, _ in lane._progress.bosses),
                first_action_checked=chip, terminal=reference[-1]["outcome"][1])
