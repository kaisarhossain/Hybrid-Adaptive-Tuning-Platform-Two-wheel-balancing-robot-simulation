"""Plant plugin interface: everything the platform needs to know about a system to tune.

A plant describes (1) the specification fields the user fills in, (2) the controller
parameters to tune (with bounds and plain-language explanations), (3) how to simulate a
scenario, and (4) how a scenario's signals become one cost number (to MINIMIZE).
Add a new system by writing one file that subclasses Plant and using @register_plant.
"""
from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np

PLANTS = {}

def register_plant(cls):
    PLANTS[cls.key] = cls
    return cls

@dataclass
class Field:                       # one specification input shown in the GUI
    key: str; label: str; unit: str; default: float; lo: float; hi: float; help: str
    group: str = "General"

@dataclass
class Param:                       # one tuned controller parameter
    key: str; label: str; unit: str; lo: float; hi: float; help: str
    default: float = 0.0           # typical hand-tuned value (used as the baseline)

class Plant(ABC):
    key = "base"; title = "Base plant"; description = ""
    spec_fields: list = []
    params: list = []
    cost_terms: dict = {}          # key -> (label, default weight, help)
    tune_seeds = (1000, 1001, 1002)            # scenarios used while tuning (fixed => deterministic cost)
    valid_seeds = tuple(range(2000, 2010))     # held-out scenarios, never seen by the optimizer

    def __init__(self, spec=None, weights=None):
        self.spec = {f.key: f.default for f in self.spec_fields}
        self.spec.update(spec or {})
        self.weights = {k: v[1] for k, v in self.cost_terms.items()}
        self.weights.update(weights or {})

    @property
    def dim(self): return len(self.params)

    def bounds(self, overrides=None):
        lo = np.array([p.lo for p in self.params], float)
        hi = np.array([p.hi for p in self.params], float)
        for i, p in enumerate(self.params):
            if overrides and p.key in overrides: lo[i], hi[i] = overrides[p.key]
        return lo, hi

    def to_dict(self, x): return {p.key: float(v) for p, v in zip(self.params, x)}
    def baseline(self): return {p.key: p.default for p in self.params}

    @abstractmethod
    def simulate(self, params: dict, scenario_seed: int, record=False, **kw) -> dict:
        """Run one scenario -> {'cost_terms':..., 'fell': bool, 'trace': {...}}"""
    @abstractmethod
    def cost_of(self, sim: dict) -> float: ...

    def evaluate(self, params: dict, seeds=None) -> float:
        seeds = seeds or self.tune_seeds
        return float(np.mean([self.cost_of(self.simulate(params, s)) for s in seeds]))
