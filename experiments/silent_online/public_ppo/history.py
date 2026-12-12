"""Intern immutable JSON subtrees to retain public history without duplicating whole boards."""

from entity import EntityHistory
from numeric import SCHEMA, wire


class DocumentHistory:
    def __init__(self, saved=None):
        self.nodes, self.steps = saved if saved is not None else ([], [])
        self.index = {wire(node): i for i, node in enumerate(self.nodes)}

    def intern(self, value):
        if isinstance(value, dict):
            node = ["object", *[[k, self.intern(v)] for k, v in sorted(value.items())]]
        elif isinstance(value, list):
            node = ["array", *map(self.intern, value)]
        else:
            node = value
        key = wire(node)
        if key not in self.index:
            self.index[key] = len(self.nodes)
            self.nodes.append(node)
        return self.index[key]

    def observe(self, state, command):
        self.steps.append([self.intern(state), self.intern(command)])

    def export(self):
        return [self.nodes, self.steps]


if SCHEMA == 13:
    from schema13_features import CommandHistory as PublicHistory
elif SCHEMA == 12:
    from schema12_features import CommandHistory as PublicHistory
elif SCHEMA == 11:
    from schema11_features import CommandHistory as PublicHistory
elif SCHEMA == 10:
    from schema10_features import CommandHistory as PublicHistory
else:
    PublicHistory = EntityHistory if SCHEMA >= 8 else DocumentHistory
