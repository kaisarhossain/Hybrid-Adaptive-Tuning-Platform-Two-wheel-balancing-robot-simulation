import numpy as np
from core.optimizer_base import Optimizer, register

@register
class RandomSearch(Optimizer):
    name = "Random Search"
    summary = "Uniform random sampling (the baseline any smart method must beat)"
    explanation = ("Draws gain sets uniformly at random and keeps the best. It has no memory and no learning, "
                   "so it is the fair yardstick: if an adaptive method cannot beat random search at the same "
                   "budget, it is not adding value.")
    param_schema = {}
    supports_screening = False

    def ask(self): return self.rng.random((self.pop_size, self.dim))
    def tell(self, X, costs): self._track(X, np.asarray(costs, float))
