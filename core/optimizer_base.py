"""Optimizer plugin interface (ask/tell). Optimizers work in the unit cube [0,1]^d and MINIMIZE.

The framework (runner) owns evaluation, the budget and the stopping rule, so an optimizer only
proposes candidates (ask) and receives their costs (tell). This is what lets the surrogate,
the adaptive operator selection, the live plot and the budget check work with ANY algorithm.
To add an algorithm: create one file in algorithms/, subclass Optimizer, use @register.
"""
from abc import ABC, abstractmethod
import numpy as np

REGISTRY = {}

def register(cls):
    REGISTRY[cls.name] = cls
    return cls

class Optimizer(ABC):
    name = "base"
    summary = ""            # one line shown next to the dropdown
    explanation = ""        # plain-language description shown in the GUI
    param_schema = {}       # {key: dict(default, min, max, label, help)} -> GUI builds a form from it
    supports_screening = True   # may the surrogate skip real evaluations of some candidates?
    arms = []               # list of {"label":..., **param overrides}: options for adaptive selection

    def __init__(self, dim, pop_size=12, seed=0, **params):
        self.dim, self.pop_size = dim, int(pop_size)
        self.rng = np.random.default_rng(seed)                  # same seeding rule as Homework 2
        self.params = {k: v["default"] for k, v in self.param_schema.items()}
        self.params.update(params)
        self.best_x, self.best_f = None, np.inf

    @abstractmethod
    def ask(self) -> np.ndarray:
        """Return the next batch of candidates, shape (n, dim), inside [0,1]."""
    @abstractmethod
    def tell(self, X: np.ndarray, costs: np.ndarray) -> None:
        """Receive the cost of every candidate returned by the last ask()."""

    def set_arm(self, i):                                       # used by the adaptive operator selector
        if self.arms: self.params.update({k: v for k, v in self.arms[i].items() if k != "label"})

    def _track(self, X, f):
        i = int(np.argmin(f))
        if f[i] < self.best_f: self.best_f, self.best_x = float(f[i]), X[i].copy()
