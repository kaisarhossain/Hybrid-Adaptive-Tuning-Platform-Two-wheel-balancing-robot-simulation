"""Learned surrogate: Gaussian-process regression (RBF kernel) on log-cost, in pure numpy.

It learns from every real simulation done so far and predicts the cost (and its uncertainty)
of new candidates, so only the most promising ones are simulated for real.
"""
import numpy as np

class GPSurrogate:
    def __init__(self, min_points=24, length=0.35, noise=1e-3):
        self.min_points, self.ls, self.noise = min_points, length, noise
        self.X = np.zeros((0, 0)); self.y = np.zeros(0); self.L = None

    def _k(self, A, B):
        d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-0.5 * d / self.ls**2)

    def fit(self, X, costs):
        self.X = np.asarray(X, float); y = np.log(np.maximum(np.asarray(costs, float), 1e-9))
        self.mu, self.sd = y.mean(), y.std() + 1e-9
        self.y = (y - self.mu) / self.sd
        K = self._k(self.X, self.X) + self.noise * np.eye(len(self.X))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y))

    @property
    def ready(self): return self.L is not None and len(self.X) >= self.min_points

    def predict(self, Xs):
        """Return mean and std of the predicted log-cost (in log-cost units)."""
        Ks = self._k(np.asarray(Xs, float), self.X)
        mean = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(1.0 - (v**2).sum(0), 1e-9)
        return mean * self.sd + self.mu, np.sqrt(var) * self.sd
