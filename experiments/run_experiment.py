"""Headless, reproducible experiment:  python experiments/run_experiment.py [--budget 200 --seeds 5 --pop 12]
Writes results/experiment_<plant>.json and .csv  (raw per-run results + summary)."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, algorithms, plants                       # noqa: loads the plugins
from core.optimizer_base import REGISTRY
from core.experiment import make_variants, run_experiment, summarize, verdict
from plants.base import PLANTS

ap = argparse.ArgumentParser()
ap.add_argument("--plant", default="balancer"); ap.add_argument("--budget", type=int, default=200)
ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--pop", type=int, default=12)
ap.add_argument("--adaptive", action="store_true"); ap.add_argument("--out", default="results")
a = ap.parse_args()
plant = PLANTS[a.plant](); bounds = plant.bounds()
variants = make_variants(list(REGISTRY), plain=True, surrogate=True, adaptive=a.adaptive)
res = run_experiment(plant, bounds, variants, list(range(a.seeds)), a.budget, a.pop,
                     progress=lambda d, t, m: print(f"[{d}/{t}] {m}", flush=True))
target = 0.5 * plant.evaluate(plant.baseline())
rows = summarize(res, a.budget, target)
from core.experiment import save_experiment
meta = dict(plant=a.plant, spec=plant.spec, weights=plant.weights, budget=a.budget, pop=a.pop, seeds=a.seeds, target=target)
print("saved:", *save_experiment(a.out, f"experiment_{a.plant}", meta, res, rows))
for r in rows: print(f"{r['label']:28s} mean {r['mean']:8.2f} std {r['std']:7.2f}  {verdict(r)}")
