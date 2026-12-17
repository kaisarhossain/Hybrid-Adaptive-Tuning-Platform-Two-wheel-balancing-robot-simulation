import numpy as np
from core.optimizer_base import Optimizer, register

@register
class ES(Optimizer):
    name = "ES (mu+lambda)"
    summary = "Evolution Strategy with 1/5-success step-size rule"
    explanation = ("Keeps the best mu gain sets as parents, creates lambda children by adding Gaussian noise "
                   "to them, and keeps the best mu of parents plus children. The noise size sigma adapts by the "
                   "1/5 rule: if more than a fifth of children beat their parents, take bigger steps, otherwise smaller. "
                   "This file is the 'new algorithm' example: it was added without changing any other file.")
    param_schema = {
        "mu": dict(default=4, min=1, max=20, label="Parents mu", help="Number of survivors kept each generation."),
        "sigma": dict(default=0.2, min=0.01, max=0.5, label="Initial step sigma", help="Initial mutation size (fraction of each gain's range)."),
    }

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.par = None; self.parf = None; self.sig = self.params["sigma"]; self._first = True

    def ask(self):
        if self._first: return self.rng.random((self.pop_size, self.dim))
        mu = int(self.params["mu"])
        idx = self.rng.integers(0, len(self.par), self.pop_size)
        self._pidx = idx
        return np.clip(self.par[idx] + self.sig * self.rng.normal(size=(self.pop_size, self.dim)), 0, 1)

    def tell(self, X, costs):
        costs = np.asarray(costs, float); mu = int(self.params["mu"])
        if self._first:
            self._first = False; allx, allf = X, costs
        else:
            succ = np.mean(costs < self.parf[self._pidx])
            self.sig = float(np.clip(self.sig * (1.22 if succ > 0.2 else 0.82), 0.005, 0.5))
            allx = np.vstack([self.par, X]); allf = np.concatenate([self.parf, costs])
        keep = np.argsort(allf)[:mu]; self.par, self.parf = allx[keep].copy(), allf[keep].copy()
        self._track(X, costs)
