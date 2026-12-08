"""Train the Schema 12 scalar PPO model with the shared FP32 transformer."""

from schema11_torch import Net11
from schema12_model import configuration, layer_count, shapes


class Net12(Net11):
    def __init__(self, width=None, heads=None, *, layers=None):
        self._initialize(*configuration(width, heads), layer_count(layers), shapes)
