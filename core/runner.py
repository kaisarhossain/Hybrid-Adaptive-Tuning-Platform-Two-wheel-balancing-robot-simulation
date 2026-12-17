"""Runner: owns evaluation, the budget, the stopping rule, surrogate screening and adaptation.

Budget rule (same as Homework 2): every method gets exactly the same number of REAL simulations.
Surrogate-screened candidates cost nothing but are never reported as results.
"""
import time
import numpy as np
from .surrogate import GPSurrogate
from .bandit import UCB1

class StopRule:
    def __init__(self, budget, patience=0, tol=1e-3, target=None):
        self.budget, self.patience, self.tol, self.target = budget, patience, tol, target

class Runner:
    def __init__(self, plant, optimizer, bounds, stop, use_surrogate=False, adapt=False,
                 keep_fraction=0.5, kappa=1.0, on_progress=None, should_cancel=None, seeds=None):
        self.plant, self.opt, self.bounds, self.stop = plant, optimizer, bounds, stop
        self.use_surrogate = use_surrogate and optimizer.supports_screening
        self.adapt = adapt and len(optimizer.arms) > 0
        self.keep, self.kappa = keep_fraction, kappa
        self.cb = on_progress or (lambda *a: None); self.cancel = should_cancel or (lambda: False)
        self.seeds = seeds or plant.tune_seeds
        self.gp = GPSurrogate(min_points=max(24, 2 * optimizer.pop_size))
        self.bandit = UCB1(len(optimizer.arms), seed=0) if self.adapt else None
        self.X_real, self.y_real = [], []; self.history = []; self.arm_log = []
        self.spent = 0; self.skipped = 0; self.best_f = np.inf; self.best_x = None; self.reason = ""

    def _real(self, x_unit):
        lo, hi = self.bounds
        f = self.plant.evaluate(self.plant.to_dict(lo + np.clip(x_unit, 0, 1) * (hi - lo)), self.seeds)
        self.spent += 1; self.X_real.append(x_unit.copy()); self.y_real.append(f)
        if f < self.best_f: self.best_f, self.best_x = f, x_unit.copy(); self._last_improve = self.spent
        self.history.append((self.spent, self.best_f))
        return f

    def run(self):
        st = self.stop; self._last_improve = 0; t0 = time.time(); gen = 0
        while True:
            if self.cancel(): self.reason = "stopped by user"; break
            if self.spent >= st.budget: self.reason = "budget used up"; break
            if st.target is not None and self.best_f <= st.target: self.reason = "target cost reached"; break
            if st.patience and self.spent - self._last_improve >= st.patience: self.reason = f"no improvement for {st.patience} evaluations"; break
            arm = None
            if self.adapt: arm = self.bandit.select(); self.opt.set_arm(arm)
            X = self.opt.ask(); n = len(X); prev_best = self.best_f
            costs = np.full(n, np.inf); real_idx = list(range(n))
            if self.use_surrogate and self.gp.ready:
                m, s = self.gp.predict(X)
                k = max(1, int(round(self.keep * n)))
                real_idx = list(np.argsort(m - self.kappa * s)[:k])           # optimistic ranking (lower confidence bound)
                for i in range(n):                                            # pessimistic stand-in for skipped candidates
                    if i not in real_idx: costs[i] = np.exp(m[i] + self.kappa * s[i])
                self.skipped += n - k
            for i in real_idx:
                if self.spent >= st.budget: costs[i] = np.inf; continue
                costs[i] = self._real(X[i])
            self.opt.tell(X, costs); gen += 1
            if self.use_surrogate and len(self.X_real) >= self.gp.min_points:
                self.gp.fit(np.array(self.X_real), np.array(self.y_real))
            if self.adapt:
                r = 0.0 if not np.isfinite(prev_best) else float(np.clip((prev_best - self.best_f) / max(abs(prev_best), 1e-9), 0, 1))
                self.bandit.update(arm, r); self.arm_log.append(arm)
            self.cb(self.spent, self.best_f, gen, arm, time.time() - t0)
        return dict(best_f=self.best_f, best_x=self.best_x, spent=self.spent, skipped=self.skipped,
                    history=self.history, reason=self.reason, arm_counts=None if not self.adapt else self.bandit.count.tolist(),
                    arm_labels=[a["label"] for a in self.opt.arms] if self.adapt else [])
