"""Count natural reward decisions by offered card, once per menu and identity."""
from collections import Counter

from schema14_env import legal_actions
from schema14_human import PATCH, _name


class Offers:
    def __init__(self, *, patch):
        if patch != PATCH:
            raise ValueError("Incompatible evaluation patch")
        self.menus = self.skips = 0
        self.offered = Counter()
        self.picked = Counter()

    def observe(self, frame, selected, *, practice):
        """Call before dispatch on fresh evaluation lanes. Ignore unrelated decisions."""
        s = frame.state
        if practice is not False:
            raise ValueError("Expected a fresh evaluation lane")
        if s["decision"] != "card_reward":
            return
        if (frame.done or s.get("in_combat") or not s["cards"]
                or not all(_name(c.get("id")) for c in s["cards"])
                or frame.actions != legal_actions(s)
                or not any(a is selected for a in frame.actions)):
            raise ValueError("Invalid reward choice")
        cards = {card.get("index", i): card["id"] for i, card in enumerate(s["cards"])}
        if selected.kind == "select_card_reward":
            self.picked[cards[selected.args["card_index"]]] += 1
        elif selected.kind == "skip_card_reward":
            self.skips += 1
        elif selected.kind != "choose_card_reward_alternative":
            raise ValueError("Unexpected reward binding")
        self.menus += 1
        self.offered.update(set(cards.values()))

    def report(self):
        return dict(patch=PATCH, menus=self.menus, skips=self.skips,
                    alternatives=self.menus - self.skips - self.picked.total(),
                    cards={key: dict(offered=n, picked=self.picked[key], rate=self.picked[key] / n)
                           for key, n in sorted(self.offered.items())})


def compare(control, candidate):
    """Candidate minus control, undefined without exposure in both arms."""
    a, b = control.report(), candidate.report()
    delta = {}
    for key in sorted(a["cards"].keys() | b["cards"].keys()):
        delta[key] = (b["cards"][key]["rate"] - a["cards"][key]["rate"]
                      if key in a["cards"] and key in b["cards"] else None)
    return dict(control=a, candidate=b, delta=delta)


def compare_traces(control, candidate, *, patch):
    """Consume two same-mode fresh schema14_report panels before aggregation."""
    def panel(results):
        counts = Offers(patch=patch)
        seeds = set()
        for receipt, trace in results:
            seed = receipt["seed"]
            if not _name(seed) or seed in seeds or receipt.get("practice"):
                raise ValueError("Expected distinct fresh seeds")
            seeds.add(seed)
            for entry in trace.rewards:
                cards = entry["cards"]
                picked = [c["id"] for c in cards if c["picked"]]
                if (entry["seed"] != seed or not cards or type(entry["skip"]) is not bool
                        or any(type(c["picked"]) is not bool or not _name(c["id"]) for c in cards)
                        or len(picked) + entry["skip"] + ("alternative" in entry) != 1):
                    raise ValueError("Inconsistent natural reward trace")
                counts.menus += 1
                counts.skips += entry["skip"]
                counts.offered.update({c["id"] for c in cards})
                counts.picked.update(picked)
        return seeds, counts

    seeds, a = panel(control)
    other, b = panel(candidate)
    if not seeds or seeds != other:
        raise ValueError("Expected the same nonempty seed panel")
    return dict(compare(a, b), seeds=len(seeds))
