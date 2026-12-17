"""Adaptive operator selection: UCB1 bandit over an optimizer's 'arms' (alternative settings)."""
import numpy as np

class UCB1:
    def __init__(self, n_arms, c=0.7, seed=0):
        self.n, self.c = n_arms, c
        self.count = np.zeros(n_arms); self.reward = np.zeros(n_arms); self.t = 0
        self.rng = np.random.default_rng(seed)

    def select(self):
        for i in range(self.n):                         # try every arm once first
            if self.count[i] == 0: return i
        mean = self.reward / self.count
        score = mean + self.c * np.sqrt(2 * np.log(self.t + 1) / self.count)
        return int(self.rng.choice(np.flatnonzero(score >= score.max() - 1e-12)))

    def update(self, arm, r):
        self.count[arm] += 1; self.reward[arm] += r; self.t += 1
