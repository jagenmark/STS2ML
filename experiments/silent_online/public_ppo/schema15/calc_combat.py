"""Pure integer reference transitions for reviewed public combat operations.

A raw Hit carries base damage. Apply public attack modifiers before passing
it to damage(), where raw means the cap is still outstanding. A capped Hit
is a final preview and needs its base to survive a change of modifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque

from .dispatch import replace


class Unknown(ValueError):
    """The named dependency is not publicly established."""


@dataclass(frozen=True, slots=True)
class Body:
    hp: int
    block: int = 0
    maximum: int = 0
    buffer: int = 0
    intangible: int = 0
    slippery: int = 0
    hard: int | None = None
    shell: int | None = None
    shell_max: int | None = None
    hooks: tuple[str, ...] = ()
    remnant: int | None = None
    wuppy: int = 0
    osty: Body | None = None
    poison: int = 0
    accelerant: int = 0
    regen: int = 0
    doom: int = 0
    plating: int = 0
    orichalcum: bool = False
    thorns: int = 0
    flame: int = 0
    strangle: int = 0
    artifact: int = 0
    weak: int = 0
    vulnerable: int = 0
    strength: int = 0
    dexterity: int = 0
    frail: int = 0
    accuracy: int = 0
    paper_krane: bool = False
    paper_phrog: bool = False
    revives: bool = False
    is_secondary: bool = False


def remaining_cap(losses, *, complete):
    if not complete:
        return None
    if any(type(n) is not int or n < 0 for n in losses) or sum(losses) > 20:
        raise ValueError("Invalid public HP loss history")
    return 20 - sum(losses)


def post_osty(body, amount):
    """ModifyHpLostAfterOsty in semantic order, then late Buffer."""
    if not amount:
        return body, 0
    hooks = body.hooks
    if body.intangible and "intangible" not in hooks:
        # CombatState.IterateHookListeners visits powers before relics.
        hooks = ("intangible", *hooks)
    if body.slippery:
        amount = min(amount, 1)
    for hook in hooks:
        if hook == "rod":
            amount = max(0, amount - 1)
        elif hook == "remnant":
            if body.remnant is None and amount:
                raise Unknown("remnant_history")
            amount = min(amount, body.remnant or 0)
        elif hook == "intangible":
            if body.intangible:
                amount = min(amount, 1)
        else:
            raise ValueError("Unreviewed HP hook")
    if amount and body.buffer:
        return replace(body, buffer=body.buffer - 1), 0
    loss = min(amount, body.hp)
    if loss and loss == body.hp and body.revives:
        raise Unknown("revival")
    return replace(
        body,
        hp=body.hp - loss,
        slippery=max(0, body.slippery - int(loss > 0)),
        remnant=None if body.remnant is None else max(0, body.remnant - loss),
        shell=None if body.shell is None else max(0, body.shell - loss),
    ), amount - loss


def damage(body, amount, *, stage="raw", powered=True, unblockable=False):
    """Return receiver, incoming damage and pre-prevention unblocked amount."""
    if stage not in ("raw", "capped"):
        raise Unknown(
            stage
            if stage in {"missing_intent", "unknown_intent", "missing_hits", "changed_preview"}
            else "preview_stage"
        )
    if type(amount) is not int or amount < 0:
        raise ValueError("Invalid damage")
    if body.intangible and amount > 1:
        if stage == "capped":
            raise Unknown("inconsistent_cap")
        amount = 1
    incoming = amount
    # No BeforeWuppy modifiers in the pinned catalog.
    if powered and body.wuppy:
        intercepted = min(amount, body.wuppy)
        body = replace(body, wuppy=body.wuppy - intercepted)
        amount -= intercepted
    if not unblockable and amount and body.block:
        absorbed = min(amount, body.block)
        body = replace(body, block=body.block - absorbed)
        amount -= absorbed
    unblocked = amount
    for limit in (body.hard, body.shell):
        if limit is not None:
            amount = min(amount, limit)
    if powered and body.osty and body.osty.hp:
        pet, amount = post_osty(body.osty, amount)
        body = replace(body, osty=pet)
    return post_osty(body, amount)[0], incoming, unblocked


def poison_tick(body, accelerant):
    for _ in range(min(body.poison, 1 + accelerant)):
        if not body.hp:
            break
        body = damage(body, body.poison, powered=False, unblockable=True)[0]
        body = replace(body, poison=body.poison - 1)
    return body


def finish_side(body):
    if not (body.regen or body.doom or body.plating or body.orichalcum):
        return body
    if body.regen and not body.maximum:
        raise Unknown("max_hp")
    hp = min(body.maximum, body.hp + body.regen) if body.regen else body.hp
    if body.doom >= hp and hp:
        if body.revives:
            raise Unknown("revival")
        hp = 0
    block = body.block + body.plating + 6 * int(body.orichalcum and not body.block)
    return replace(body, hp=hp, block=block, regen=max(0, body.regen - 1))


@dataclass(frozen=True, slots=True)
class Hit:
    amount: int
    stage: str = "raw"
    base: int | None = None


@dataclass(frozen=True, slots=True)
class Fight:
    player: Body
    enemies: tuple[Body, ...]
    intents: tuple[tuple[Hit, ...], ...]
    energy: int = 0
    free: tuple[int, int, int] = (0, 0, 0)
    stars: int = 0
    burst: int = 0
    vigor: int = 0
    nib: int | None = None
    nunchaku: int | None = None
    flower: int | None = None
    plays_left: int | None = None
    next_energy: int = 0
    order_known: bool = True
    status_ticks: tuple[tuple[int, bool], ...] = ()
    hand_size: int = 0
    fan_of_knives: bool = False

    @property
    def over(self):
        return not self.player.hp or not any(e.hp for e in self.enemies)


@dataclass(frozen=True, slots=True)
class Outcome:
    player: Body
    enemies: tuple[Body, ...]
    after_poison: tuple[Body, ...]
    incoming_hits: int = 0
    incoming_damage: int = 0
    unblocked_damage: int = 0

    def fields(self, hp):
        return dict(
            incoming_hits=self.incoming_hits,
            incoming_damage=self.incoming_damage,
            unblocked_damage=self.unblocked_damage,
            hp_loss=hp - self.player.hp,
            hp_after=self.player.hp,
            lethal=not self.player.hp,
        )


def attack(attacker, target, amount, stage):
    # BeforeDamageReceived can kill the dealer. The already started hit
    # resolves, then the dealer's life is checked before any subsequent hit.
    if target.thorns:
        attacker = damage(attacker, target.thorns, powered=False)[0]
    target, value, unblocked = damage(target, amount, stage=stage)
    if target.hp and target.flame and attacker.hp:
        attacker = damage(attacker, target.flame, powered=False)[0]
    return attacker, target, value, unblocked


def resolve_enemy(enemies, i, after):
    """CreatureCmd.Kill cascades only on a living primary's death."""
    before = enemies[i]
    enemies[i] = after
    if after.hp or not before.hp or before.is_secondary:
        return
    if any(e.hp and not e.is_secondary for e in enemies):
        return
    for j, ally in enumerate(enemies):
        if ally.hp:
            if ally.revives:
                raise Unknown("revival")
            enemies[j] = replace(ally, hp=0)


def start_enemy_turn(fight):
    player, enemies = fight.player, fight.enemies
    if fight.over:
        return player, ()
    doom = player.doom
    player = finish_side(replace(player, doom=0) if doom else player)
    for amount, unblockable in fight.status_ticks:
        if not player.hp:
            break
        player = damage(
            player,
            fight.hand_size if amount == -1 else amount,
            powered=False,
            unblockable=unblockable,
        )[0]
    if doom >= player.hp and player.hp:
        if player.revives:
            raise Unknown("revival")
        player = replace(player, hp=0)
    if not player.hp:
        return player, ()
    # Enemy Block expires on their turn start. Poison is unblockable.
    poisoned = list(enemies)
    for i, e in enumerate(poisoned):
        if e.hp and (e.block or e.shell != e.shell_max or e.poison):
            resolve_enemy(
                poisoned, i, poison_tick(replace(e, block=0, shell=e.shell_max), player.accelerant)
            )
    return player, tuple(poisoned)


def end_turn(fight):
    player, poisoned = start_enemy_turn(fight)
    if not poisoned:
        return Outcome(player, fight.enemies, ())
    if (
        not fight.order_known
        and sum(bool(e.hp and h) for e, h in zip(poisoned, fight.intents, strict=True)) > 1
    ):
        raise Unknown("attack_order")
    final = list(poisoned)
    hits = total = unblocked = 0
    for i, (foe, stream) in enumerate(zip(final, fight.intents, strict=True)):
        for hit in stream:
            if not player.hp or not foe.hp:
                break
            amount = modified(hit.amount, foe, player) if hit.stage == "raw" else hit.amount
            foe, player, n, u = attack(foe, player, amount, hit.stage)
            hits += 1
            total += n
            unblocked += u
        resolve_enemy(final, i, foe)
    if player.hp and any(e.hp for e in final):
        for i, e in enumerate(final):
            if e.hp:
                resolve_enemy(final, i, finish_side(e))
        if any(e.hp for e in final) and (
            player.intangible
            or player.remnant is not None
            or "remnant" in player.hooks
            or player.shell != player.shell_max
            or player.poison
        ):
            player = replace(
                player,
                intangible=max(0, player.intangible - 1),
                remnant=20 if "remnant" in player.hooks else None,
                shell=player.shell_max,
            )
            player = poison_tick(player, sum(e.accelerant for e in final if e.hp))
    return Outcome(player, tuple(final), poisoned, hits, total, unblocked)


@dataclass(frozen=True, slots=True)
class Play:
    """One target variant of a physical card. Axes 0/1/2 = Skill/Attack/Power."""

    cost: int
    axis: int
    block: int = 0
    targets: tuple[int, ...] = ()
    amounts: tuple[int, ...] = ()
    hits: int = 1
    repeats: int = 1
    energy: int = 0
    next_energy: int = 0
    stars: int = 0
    grant: tuple[int, int, int] = (0, 0, 0)
    replay: int = 0
    statuses: tuple[tuple[str, int], ...] = ()
    x: str = ""
    bonus: int = 0
    heal: int = 0
    hp_cost: int = 0
    draw: int = 0
    discard: int = 0
    shivs: int = 0
    remove_block: bool = False
    strip_artifact: bool = False
    block_base: bool = False
    block_basis: int | None = None
    dexterity: int = 0
    thorns: int = 0
    preview: bool = False
    # Explicit public basis for checking reuse of a modified target preview.
    basis: tuple = ()
    potion: bool = False
    key: str = ""


def additive_dp(cards, energy, free=(0, 0, 0)):
    """Exact separate additive maxima. Only the prior frontier may spend a card."""
    if len(free) != 3 or min(energy, *free) < 0:
        raise ValueError("Invalid resources")
    frontier = {(energy, *free): (0, 0)}
    for variants in cards:
        nxt = frontier.copy()
        for v in variants:
            if (
                v.axis not in range(3)
                or v.cost < 0
                or v.x
                or v.energy
                or any(v.grant)
                or v.stars
                or v.replay
                or v.potion
                or v.statuses
                or v.dexterity
                or v.thorns
                or v.block_base
                or v.hp_cost
                or v.shivs
                or v.discard
                or v.repeats != 1
            ):
                raise ValueError("Requires coupled search")
            for resources, (block, dmg) in frontier.items():
                for j, price in ((0, v.cost), (1 + v.axis, 1)):
                    if resources[j] < price:
                        continue
                    target = resources[:j] + (resources[j] - price,) + resources[j + 1 :]
                    b, d = nxt.get(target, (0, 0))
                    nxt[target] = (max(b, block + v.block), max(d, dmg + sum(v.amounts) * v.hits))
        frontier = nxt
    return tuple(map(max, zip(*frontier.values())))


def modified(base, attacker, defender, vigor=0, nib=False):
    n = max(0, base + attacker.strength + vigor)
    weak = (60 if defender.paper_krane else 75) if attacker.weak else 100
    vulnerable = (175 if attacker.paper_phrog else 150) if defender.vulnerable else 100
    return n * weak * vulnerable * (2 if nib else 1) // 10_000


def basis(fight, i):
    p = fight.player
    return p.strength, p.weak, fight.vigor, fight.nib == 1, fight.enemies[i].vulnerable


def play(fight, v):
    """Pay once. Resolve each play, including forced zero-cost waiver consumption."""
    if fight.over or (not v.potion and fight.plays_left == 0) or v.stars > fight.stars:
        return None
    if v.targets and not any(fight.enemies[i].hp for i in v.targets):
        return None
    free = list(fight.free)
    charge = not v.potion and free[v.axis] > 0
    # CardEnergyCost.GetAmountToSpend handles X before cost modifiers.
    spend = fight.energy if v.x else 0 if charge else v.cost
    if spend > fight.energy:
        return None
    player = fight.player
    enemies = list(fight.enemies)
    streams = list(fight.intents)
    burst = fight.burst
    replay = int(not v.potion and v.axis == 0 and burst > 0)
    burst -= replay
    energy = fight.energy - spend
    nib, nunchaku, vigor = fight.nib, fight.nunchaku, fight.vigor
    effects = dict(
        block_gained=0,
        block_removed=0,
        artifact_spent=0,
        charges_consumed=0,
        charges_granted=0,
        play_count=0,
        damage=0,
        draw=0,
        discard=0,
        shivs_created=0,
        replay_granted=0,
        energy_next_turn=0,
    )
    for _ in range(v.repeats + replay):
        if not player.hp or not any(e.hp for e in enemies):
            break
        if len(v.targets) == 1 and not enemies[v.targets[0]].hp:
            raise Unknown("replay_target")
        if not v.potion and free[v.axis]:
            free[v.axis] -= 1
            effects["charges_consumed"] += 1
        effects["play_count"] += 1
        for k in ("draw", "discard"):
            effects[k] += getattr(v, k)
        slots = max(0, 10 - max(0, fight.hand_size - int(not v.potion)) - effects["shivs_created"])
        effects["shivs_created"] += min(slots, v.shivs)
        effects["replay_granted"] += v.replay
        effects["energy_next_turn"] += v.next_energy
        if v.hp_cost:
            player = damage(player, v.hp_cost, powered=False, unblockable=True)[0]
            if not player.hp:
                break
        if v.heal and not player.maximum:
            raise Unknown("max_hp")
        hp = min(player.maximum, player.hp + v.heal) if v.heal else player.hp
        if v.block_basis is not None and player.dexterity != v.block_basis:
            raise Unknown("changed_block_preview")
        block = v.block
        if v.block_base:
            block = max(0, block + player.dexterity) * (3 if player.frail else 4) // 4
        if hp != player.hp or block or v.dexterity or v.thorns:
            player = replace(
                player,
                hp=hp,
                block=player.block + block,
                dexterity=player.dexterity + v.dexterity,
                thorns=player.thorns + v.thorns,
            )
        effects["block_gained"] += block
        if v.dexterity:
            effects["dexterity"] = effects.get("dexterity", 0) + v.dexterity
        if v.thorns:
            effects["thorns"] = effects.get("thorns", 0) + v.thorns
        energy += v.energy
        burst += v.replay
        for j, g in enumerate(v.grant):
            free[j] += g
            effects["charges_granted"] += g
        n = spend + v.bonus
        statuses = (("strength", -n), ("weak", n)) if v.x == "malaise" else v.statuses
        # BeforeCardPlayed captures the old amount, including on reapplication.
        strangles = tuple(e.strangle for e in enemies)
        for j, i in enumerate(v.targets):
            foe = enemies[i]
            if not foe.hp or not player.hp:
                continue
            if v.remove_block:
                effects["block_removed"] += foe.block
                foe = replace(foe, block=0)
            if v.strip_artifact:
                effects["artifact_spent"] += foe.artifact
                foe = replace(foe, artifact=0)
            enemies[i] = foe
        # AttackCommand snapshots the target set once per hit. Retaliation
        # may cancel the next hit, but cannot interrupt this one's targets.
        for _hit in range((n if v.x == "skewer" else v.hits) if v.amounts else 0):
            if not player.hp:
                break
            eligible = [(j, i) for j, i in enumerate(v.targets) if enemies[i].hp]
            for j, i in eligible:
                foe = enemies[i]
                if not foe.hp:  # killed by a primary's death during this hit
                    continue
                amount = v.amounts[j]
                if v.preview:
                    if v.basis and v.basis[j] != (
                        player.strength,
                        player.weak,
                        vigor,
                        nib == 1,
                        foe.vulnerable,
                    ):
                        raise Unknown("changed_preview")
                elif not v.potion:
                    extra = player.accuracy if v.key == "CARD.SHIV" else 0
                    amount = modified(amount, player, foe, vigor + extra, nib == 1)
                if v.potion:
                    foe, dealt, _ = damage(foe, amount, powered=False)
                else:
                    player, foe, dealt, _ = attack(player, foe, amount, "raw")
                effects["damage"] += dealt
                resolve_enemy(enemies, i, foe)
        for i in v.targets:
            foe = enemies[i]
            changed = False
            for kind, value in statuses:
                if not value or not foe.hp:
                    continue
                if foe.artifact:
                    foe = replace(foe, artifact=foe.artifact - 1)
                    effects["artifact_spent"] += 1
                    continue
                changed |= kind == "strength" or (kind == "weak" and not foe.weak)
                foe = replace(foe, **{kind: getattr(foe, kind) + value})
                effects[kind] = effects.get(kind, 0) + value
            if changed:
                updated = []
                for hit in streams[i]:
                    if hit.stage == "raw":
                        updated.append(hit)
                    elif hit.base is None:
                        # Keep proved action effects. An unresolved intent only
                        # invalidates a projection if the attacker survives.
                        updated.append(Hit(0, "changed_preview"))
                    else:
                        updated.append(Hit(hit.base, "raw", hit.base))
                streams[i] = tuple(updated)
            enemies[i] = foe
        if not v.potion:
            for i, foe in enumerate(enemies):
                if player.hp and foe.hp and strangles[i]:
                    resolve_enemy(
                        enemies, i, damage(foe, strangles[i], powered=False, unblockable=True)[0]
                    )
            if v.axis == 1:
                vigor = 0
                if nib is not None:
                    nib = 10 if nib == 1 else nib - 1
                if nunchaku is not None:
                    energy += int(nunchaku == 1)
                    nunchaku = 10 if nunchaku == 1 else nunchaku - 1
    effects.update(
        energy_now=energy,
        aoe_kills_count=sum(
            bool(a.hp and not b.hp) for a, b in zip(fight.enemies, enemies, strict=True)
        ),
    )
    return replace(
        fight,
        player=player,
        enemies=tuple(enemies),
        intents=tuple(streams),
        free=tuple(free),
        energy=energy,
        stars=fight.stars - v.stars,
        burst=burst,
        nib=nib,
        nunchaku=nunchaku,
        vigor=vigor,
        next_energy=fight.next_energy + effects["energy_next_turn"],
        hand_size=max(
            0,
            fight.hand_size
            - int(not v.potion)
            + effects["shivs_created"]
            + effects["draw"]
            - effects["discard"],
        ),
        plays_left=None
        if fight.plays_left is None
        else max(0, fight.plays_left - (0 if v.potion else effects["play_count"])),
    ), effects


CAP = 192


@dataclass(frozen=True)
class Search:
    fields: dict
    witnesses: dict
    nodes: int
    reasons: tuple


def coupled_search(fight, cards, *, cap=CAP, unknown=()):
    """Canonical breadth first traversal. Stop states share one expansion budget."""
    if not 1 <= cap <= 256:
        raise ValueError("Invalid search budget")
    cards = tuple(sorted((tuple(sorted(group, key=repr)) for group in cards), key=repr))
    queue = deque([(fight, cards, 0, 0, ())])
    seen = set()
    reasons = set(unknown)
    values, witnesses = {}, {}
    positive = (
        "hand_can_full_block",
        "hand_can_kill_all",
        "hand_can_survive",
        "hand_can_kill_and_survive",
        "hand_can_block_and_kill",
    )
    initial = sum(bool(e.hp) for e in fight.enemies)
    while queue:
        state, remaining, block, dealt, path = queue.popleft()
        key = state, remaining, block, dealt
        if key in seen:
            continue
        if len(seen) >= cap:
            reasons.add("search_cap")
            break
        seen.add(key)
        for k, x in (
            ("hand_max_block", block),
            ("hand_max_damage", dealt),
            ("hand_max_kills", initial - sum(bool(e.hp) for e in state.enemies)),
        ):
            if k not in values or x > values[k]:
                values[k], witnesses[k] = x, path
        try:
            end = end_turn(state)
            loss = fight.player.hp - end.player.hp
            if loss < values.get("hand_min_hp_loss", float("inf")):
                values["hand_min_hp_loss"], witnesses["hand_min_hp_loss"] = loss, path
            survives = end.player.hp > 0
            killed = not any(e.hp for e in end.enemies)
            # Avoidance is separate from blocking the original hit stream.
            full = (
                survives
                and end.unblocked_damage == 0
                and end.incoming_hits
                == sum(len(h) for e, h in zip(fight.enemies, fight.intents) if e.hp)
            )
            for k, yes in zip(
                positive, (full, killed, survives, killed and survives, full and killed)
            ):
                if yes and k not in witnesses:
                    values[k], witnesses[k] = True, path
        except Unknown as exc:
            reasons.add(str(exc))
        if state.over:
            continue
        for i, variants in enumerate(remaining):
            if i and variants == remaining[i - 1]:
                continue
            for v in variants:
                try:
                    step = play(state, v)
                except Unknown as exc:
                    reasons.add(str(exc))
                    continue
                if step is None:
                    continue
                after, delta = step
                rest = remaining[:i] + remaining[i + 1 :]
                if delta["draw"] or delta["discard"]:
                    reasons.add("hidden_draw" if delta["draw"] else "discard_choice")
                    continue
                if delta["shivs_created"]:
                    living = tuple(j for j, e in enumerate(after.enemies) if e.hp)
                    choices = (living,) if after.fan_of_knives else tuple((j,) for j in living)
                    shiv = tuple(
                        Play(0, 1, targets=t, amounts=(4,) * len(t), key="CARD.SHIV")
                        for t in choices
                    )
                    rest = tuple(sorted(rest + (shiv,) * delta["shivs_created"], key=repr))
                queue.append(
                    (
                        after,
                        rest,
                        block + delta["block_gained"],
                        dealt + delta["damage"],
                        path + (v,),
                    )
                )
    if reasons:
        values = {k: v for k, v in values.items() if k in positive and v}
        witnesses = {k: witnesses[k] for k in values}
    else:
        for k in positive:
            values.setdefault(k, False)
    return Search(values, witnesses, len(seen), tuple(sorted(reasons)))
