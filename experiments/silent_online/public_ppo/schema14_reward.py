"""ARCH-11 offline CPU reference for ordinary public card rewards only."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Card:
    identity: str
    upgrades: int
    cost: int
    enchantment: str
    amount: int

    @classmethod
    def read(cls, row):
        return cls(row["id"], row["upgrades"], row["cost"], row.get("enchantment") or "",
                   row.get("enchantment_amount") or 0)


@dataclass(frozen=True)
class Offer:
    deck: tuple[Card, ...]
    choices: tuple[Card | None, ...]
    health: float


def encode(state, actions):
    """Return model input and the original command objects in matching order."""
    if (state["decision"] != "card_reward" or state.get("in_combat")
            or state.get("reward_alternatives")):
        raise ValueError("Expected ordinary card reward")
    player, cards = state["player"], state["cards"]
    if (not 0 < player["hp"] <= player["max_hp"]
            or len(player["deck"]) != player["deck_size"]):
        raise ValueError("Invalid public player")
    if [c["index"] for c in cards] != list(range(len(cards))):
        raise ValueError("Invalid offer indices")
    remaining = {("select_card_reward", i): Card.read(c) for i, c in enumerate(cards)}
    if state["can_skip"]:
        remaining["skip_card_reward", None] = None
    bindings = tuple(actions)
    choices = []
    for action in bindings:
        key = action.kind, action.args.get("card_index")
        if key not in remaining or set(action.args) != ({"card_index"} if key[1] is not None else set()):
            raise ValueError("Unexpected or duplicate reward binding")
        choices.append(remaining.pop(key))
    if remaining or not choices:
        raise ValueError("Incomplete reward menu")
    return Offer(tuple(map(Card.read, player["deck"])), tuple(choices),
                 player["hp"] / player["max_hp"]), bindings


class RewardReference(nn.Module):
    """One public menu at a time. Vocabulary comes from the caller, never menu order."""

    def __init__(self, card_ids, enchantments=(), width=32):
        super().__init__()
        self.cards = {k: i for i, k in enumerate(sorted(set(card_ids)))}
        self.enchants = {k: i for i, k in enumerate(sorted(set(enchantments) | {""}))}
        self.card = nn.Embedding(len(self.cards), width)
        self.enchant = nn.Embedding(len(self.enchants), width)
        self.numbers = nn.Linear(3, width)
        self.skip = nn.Parameter(torch.randn(width))
        self.query = nn.Linear(width + 1, width)
        self.score = nn.Sequential(nn.Linear(2 * width + 1, width), nn.GELU(), nn.Linear(width, 1))
        self.value = nn.Linear(2 * width + 1, 1)

    def entity(self, item):
        if item is None:
            return self.skip
        features = self.skip.new_tensor([item.upgrades, item.cost, item.amount])
        return (self.card.weight[self.cards[item.identity]]
                + self.enchant.weight[self.enchants[item.enchantment]] + self.numbers(features))

    def forward(self, offer):
        choices = torch.stack([self.entity(c) for c in offer.choices])
        hp = choices.new_full((len(choices), 1), offer.health)
        query = self.query(torch.cat((choices, hp), dim=1))
        if offer.deck:
            deck = torch.stack([self.entity(c) for c in offer.deck])
            attention = (query @ deck.T / deck.size(1) ** 0.5).softmax(dim=1)
            read = attention @ deck
        else:
            attention = choices.new_empty(len(choices), 0)
            read = torch.zeros_like(choices)
        features = torch.cat((choices, read, hp), dim=1)
        return self.score(features).squeeze(-1), self.value(features.mean(0)).squeeze(-1), attention
