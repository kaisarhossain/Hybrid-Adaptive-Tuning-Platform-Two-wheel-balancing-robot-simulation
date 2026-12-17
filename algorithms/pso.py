import numpy as np
from core.optimizer_base import Optimizer, register

@register
class PSO(Optimizer):
    name = "PSO"
    summary = "Particle Swarm Optimization"
    explanation = ("A swarm of particles flies through the space of gain values. Each particle remembers "
                   "the best place it has personally found and knows the best place the whole swarm has found. "
                   "Every step its velocity blends three things: momentum (w), a pull toward its own best (c1) "
                   "and a pull toward the swarm's best (c2). The swarm converges quickly, but a swarm that "
                   "collapses too early can get stuck in a mediocre set of gains.")
    param_schema = {
        "w":  dict(default=0.7, min=0.1, max=1.0, label="Inertia w", help="Momentum. High = keeps exploring, low = settles quickly."),
        "c1": dict(default=1.4, min=0.0, max=3.0, label="Personal pull c1", help="Attraction to the particle's own best position."),
        "c2": dict(default=1.4, min=0.0, max=3.0, label="Swarm pull c2", help="Attraction to the swarm's best position."),
    }
    arms = [dict(label="explore (w=0.9,c1=2.0,c2=1.0)", w=0.9, c1=2.0, c2=1.0),
            dict(label="balanced (w=0.7,c1=1.4,c2=1.4)", w=0.7, c1=1.4, c2=1.4),
            dict(label="exploit (w=0.5,c1=1.0,c2=2.0)", w=0.5, c1=1.0, c2=2.0)]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.x = self.rng.random((self.pop_size, self.dim)); self.v = np.zeros_like(self.x)
        self.pb = self.x.copy(); self.pbf = np.full(self.pop_size, np.inf)
        self.g = self.x[0].copy(); self.gf = np.inf

    def ask(self):
        if np.isfinite(self.pbf).any():                           # not the first generation
            r1 = self.rng.random(self.x.shape); r2 = self.rng.random(self.x.shape)
            p = self.params
            self.v = p["w"] * self.v + p["c1"] * r1 * (self.pb - self.x) + p["c2"] * r2 * (self.g - self.x)
            self.x = np.clip(self.x + self.v, 0, 1)
        return self.x.copy()

    def tell(self, X, costs):
        costs = np.asarray(costs, float)
        better = costs < self.pbf
        self.pb[better], self.pbf[better] = X[better], costs[better]
        i = int(np.argmin(self.pbf))
        if self.pbf[i] < self.gf: self.gf, self.g = self.pbf[i], self.pb[i].copy()
        self._track(X, costs)
