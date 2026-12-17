"""Reproducible experiments: every variant x seed gets the SAME number of real simulations."""
import numpy as np
from .optimizer_base import REGISTRY
from .runner import Runner, StopRule

def make_variants(algos, plain=True, surrogate=True, adaptive=False):
    out = []
    for a in algos:
        cls = REGISTRY[a]
        if plain: out.append(dict(label=a, algo=a, sur=False, adapt=False))
        if surrogate and cls.supports_screening: out.append(dict(label=f"{a} + surrogate", algo=a, sur=True, adapt=False))
        if adaptive and cls.arms: out.append(dict(label=f"{a} + surrogate + adaptive" if surrogate and cls.supports_screening else f"{a} + adaptive",
                                                  algo=a, sur=bool(surrogate and cls.supports_screening), adapt=True))
    return out

def run_experiment(plant, bounds, variants, seeds, budget, pop, progress=None, cancel=None, hyper=None):
    results, total, done = [], len(variants) * len(seeds), 0
    for v in variants:
        for s in seeds:
            if cancel and cancel(): return results
            opt = REGISTRY[v["algo"]](plant.dim, pop_size=pop, seed=s, **((hyper or {}).get(v["algo"], {})))
            r = Runner(plant, opt, bounds, StopRule(budget), use_surrogate=v["sur"], adapt=v["adapt"]).run()
            assert r["spent"] == budget, f"budget mismatch: {r['spent']} != {budget}"      # equal-budget guarantee
            results.append(dict(label=v["label"], algo=v["algo"], seed=s, best_f=r["best_f"], spent=r["spent"],
                                skipped=r["skipped"], history=r["history"], best_x=list(map(float, r["best_x"]))))
            done += 1
            if progress: progress(done, total, f"{v['label']} seed {s}: {r['best_f']:.2f}")
    return results

def evals_to_target(history, target):
    for spent, best in history:
        if best <= target: return spent
    return None

def perm_p(a, b, n=5000, seed=0):
    rng = np.random.default_rng(seed); a, b = np.asarray(a), np.asarray(b); d = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b]); c = 0
    for _ in range(n):
        rng.shuffle(allv); c += abs(allv[len(a):].mean() - allv[:len(a)].mean()) >= d
    return (c + 1) / (n + 1)

def summarize(results, budget, target=None, reference="Random Search"):
    labels = list(dict.fromkeys(r["label"] for r in results)); rows = []
    ref = [r["best_f"] for r in results if r["label"] == reference]
    for L in labels:
        v = np.array([r["best_f"] for r in results if r["label"] == L]); row = dict(
            label=L, runs=len(v), budget=budget, best=v.min(), worst=v.max(), mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else 0.0)
        if target is not None:
            ev = [evals_to_target(r["history"], target) for r in results if r["label"] == L]
            row["reached"] = sum(e is not None for e in ev); row["mean_evals_to_target"] = float(np.mean([e if e is not None else budget for e in ev]))
        if ref and L != reference and len(v) > 1 and len(ref) > 1:
            sp = np.sqrt((v.var(ddof=1) + np.var(ref, ddof=1)) / 2) or 1e-9
            row["effect_vs_ref"] = float((np.mean(ref) - v.mean()) / sp); row["p_vs_ref"] = perm_p(v, ref)
        rows.append(row)
    return rows

def verdict(row):
    """Plain-language reading of one row versus the reference, so claims match the evidence."""
    if "p_vs_ref" not in row: return "reference"
    d, p = row["effect_vs_ref"], row["p_vs_ref"]
    if p < 0.05 and d > 0: return f"better than reference (effect {d:.2f} std, p={p:.3f})"
    if p < 0.05 and d < 0: return f"worse than reference (effect {d:.2f} std, p={p:.3f})"
    return f"cannot tell from this data (effect {d:.2f} std, p={p:.2f})"

def save_experiment(out_dir, tag, meta, results, rows):
    """Write raw per-run results (JSON) and the summary table (CSV). Returns the two paths."""
    import csv, json, os
    os.makedirs(out_dir, exist_ok=True)
    jp, cp = os.path.join(out_dir, f"{tag}.json"), os.path.join(out_dir, f"{tag}.csv")
    json.dump(dict(meta, runs=results, summary=rows), open(jp, "w"))
    with open(cp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "runs", "budget", "best", "worst", "mean", "std", "reached_target", "mean_evals_to_target", "verdict_vs_random"])
        for r in rows: w.writerow([r["label"], r["runs"], r["budget"], f"{r['best']:.3f}", f"{r['worst']:.3f}", f"{r['mean']:.3f}", f"{r['std']:.3f}", r.get("reached"), f"{r.get('mean_evals_to_target', 0):.0f}", verdict(r)])
    return jp, cp
