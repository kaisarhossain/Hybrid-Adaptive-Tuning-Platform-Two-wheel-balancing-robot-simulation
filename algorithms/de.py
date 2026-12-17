import numpy as np
from core.optimizer_base import Optimizer, register

@register
class DE(Optimizer):
    name = "DE"
    summary = "Differential Evolution"
    explanation = ("A population of candidate gain sets. Each generation, every member gets a challenger built "
                   "by taking a random member and adding F times the difference of two other random members "
                   "(so the step size automatically follows the population's spread), then mixing some "
                   "coordinates with the original (CR). The challenger replaces its own parent only if it is "
                   "better, so no member ever gets worse. It is robust and needs few settings, but is slower than PSO at tiny budgets.")
    param_schema = {
        "F":  dict(default=0.5, min=0.1, max=1.5, label="Differential weight F", help="Size of the mutation step. Larger = bolder jumps."),
        "CR": dict(default=0.9, min=0.0, max=1.0, label="Crossover rate CR", help="Fraction of coordinates taken from the mutant. Low CR changes few gains at a time."),
        "strategy": dict(default="rand1", min=None, max=None, label="Strategy", help="rand1 = explore around a random member; best1 = exploit around the current best.",
                         choices=["rand1", "best1"]),
    }
    arms = [dict(label="rand/1 F=0.5 CR=0.9", strategy="rand1", F=0.5, CR=0.9),
            dict(label="best/1 F=0.5 CR=0.9", strategy="best1", F=0.5, CR=0.9),
            dict(label="rand/1 F=0.8 CR=0.3", strategy="rand1", F=0.8, CR=0.3)]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.pop = None; self.fit = None; self._first = True

    def ask(self):
        n, d = self.pop_size, self.dim
        if self._first:
            self.pop = self.rng.random((n, d)); return self.pop.copy()
        old = self.pop; trials = np.empty_like(old); p = self.params
        for i in range(n):
            idx = [k for k in range(n) if k != i]
            r1, r2, r3 = self.rng.choice(idx, 3, replace=False)               # distinct from each other and from i
            base = old[int(np.argmin(self.fit))] if p["strategy"] == "best1" else old[r1]
            donor = base + p["F"] * (old[r2] - old[r3])
            mask = self.rng.random(d) < p["CR"]; mask[self.rng.integers(d)] = True   # forced j_rand
            trials[i] = np.clip(np.where(mask, donor, old[i]), 0, 1)
        return trials

    def tell(self, X, costs):
        costs = np.asarray(costs, float)
        if self._first:
            self.fit = costs.copy(); self._first = False
        else:
            win = costs < self.fit                                            # one-to-one selection
            self.pop[win], self.fit[win] = X[win], costs[win]
        self._track(X, costs)
