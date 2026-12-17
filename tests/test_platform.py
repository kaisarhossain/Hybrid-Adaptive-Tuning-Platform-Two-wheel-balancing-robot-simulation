"""Run:  python -m pytest -q tests      (from the project folder)"""
import os, subprocess, shutil, sys
import numpy as np, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import algorithms, plants
from core.optimizer_base import REGISTRY
from core.runner import Runner, StopRule
from core.surrogate import GPSurrogate
from core.bandit import UCB1
from plants.base import PLANTS
from codegen.generator import DEFAULT_PINS, build_sketch, offline_hardware_block
from codegen.checks import run_checks, all_passed
from codegen.template import CONTROL

def sphere(x): return float(np.sum((x - 0.3) ** 2))

@pytest.mark.parametrize("name", list(REGISTRY))
def test_interface_every_algorithm(name):
    """Any registered algorithm: stays in [0,1], deterministic per seed, converges on a sphere."""
    def run(seed):
        o = REGISTRY[name](4, pop_size=10, seed=seed); out = []
        for _ in range(25):
            X = o.ask(); assert X.shape[1] == 4 and X.min() >= 0 and X.max() <= 1
            c = np.array([sphere(x) for x in X]); o.tell(X, c); out.append(o.best_f)
        return out
    a, b = run(3), run(3)
    assert a == b and a[-1] <= a[0]
    if name != "Random Search": assert a[-1] < 0.05

class Fake:                                   # cheap plant so runner tests are fast
    dim = 3
    def evaluate(self, params, seeds=None): return sum((v - 0.3) ** 2 for v in params.values())
    def to_dict(self, x): return {f"p{i}": float(v) for i, v in enumerate(x)}
    tune_seeds = (0,)

@pytest.mark.parametrize("name", list(REGISTRY))
@pytest.mark.parametrize("sur,ada", [(False, False), (True, False), (True, True)])
def test_equal_budget_always(name, sur, ada):
    o = REGISTRY[name](3, pop_size=8, seed=1)
    r = Runner(Fake(), o, (np.zeros(3), np.ones(3)), StopRule(100), use_surrogate=sur, adapt=ada).run()
    assert r["spent"] == 100 and r["reason"] == "budget used up"

def test_stopping_rules():
    o = REGISTRY["PSO"](3, pop_size=8, seed=1)
    r = Runner(Fake(), o, (np.zeros(3), np.ones(3)), StopRule(500, target=0.5)).run(); assert r["reason"] == "target cost reached"
    o = REGISTRY["Random Search"](3, pop_size=8, seed=1)
    r = Runner(Fake(), o, (np.zeros(3), np.ones(3)), StopRule(2000, patience=40)).run(); assert "no improvement" in r["reason"]

def test_surrogate_reported_best_is_real():
    o = REGISTRY["DE"](3, pop_size=8, seed=0); f = Fake()
    r = Runner(f, o, (np.zeros(3), np.ones(3)), StopRule(80), use_surrogate=True).run()
    x = r["best_x"]; assert abs(f.evaluate(f.to_dict(x)) - r["best_f"]) < 1e-12 and r["skipped"] > 0

def test_gp_learns():
    rng = np.random.default_rng(0); X = rng.random((60, 3)); y = 1 + ((X - 0.5) ** 2).sum(1) * 10
    g = GPSurrogate(); g.fit(X, y); Xt = rng.random((20, 3)); m, s = g.predict(Xt)
    assert np.corrcoef(m, np.log(1 + ((Xt - 0.5) ** 2).sum(1) * 10))[0, 1] > 0.9

def test_bandit_prefers_rewarded_arm():
    b = UCB1(3, seed=0)
    for _ in range(200):
        a = b.select(); b.update(a, 1.0 if a == 1 else 0.0)
    assert b.count[1] > b.count[0] and b.count[1] > b.count[2]

def test_balancer_physics_sign_and_determinism():
    pl = PLANTS["balancer"](); good = pl.baseline()
    a, b = pl.evaluate(good), pl.evaluate(good); assert a == b                     # deterministic
    assert not pl.simulate(good, 1000)["fell"]                                     # baseline balances
    zero = dict(good, Kp=0.0, Ki=0.0, Kd=0.0)
    assert pl.simulate(zero, 1000)["fell"]                                         # no control => falls (unstable plant)
    assert pl.cost_of(pl.simulate(zero, 1000)) > 5 * a                             # fall penalty dominates

def test_second_plant_needs_no_other_changes():
    pl = PLANTS["dc_motor"](); c = pl.evaluate(pl.baseline()); assert np.isfinite(c)
    o = REGISTRY["DE"](pl.dim, pop_size=8, seed=0)
    r = Runner(pl, o, pl.bounds(), StopRule(40)).run(); assert r["best_f"] <= c * 3 and r["spent"] == 40

# ------------------------------- code generation
def _sketch():
    pl = PLANTS["balancer"](); v = pl.baseline()
    return pl, v, build_sketch(v, pl.spec, offline_hardware_block(DEFAULT_PINS), dict(algo="t", cost=1, budget=1))

def _checks(sk, pl, v, pins=DEFAULT_PINS):
    return run_checks(sk, v, {p.key: (p.lo, p.hi) for p in pl.params}, pins, pl.spec, try_compile=False)

def test_generated_code_passes_checks():
    pl, v, sk = _sketch(); assert all_passed(_checks(sk, pl, v))

def test_tampered_control_block_is_rejected():
    pl, v, sk = _sketch()
    bad = sk.replace("if (fabs(angle) > MAX_TILT_DEG)", "if (fabs(angle) > 999)")
    assert not all_passed(_checks(bad, pl, v))

def test_llm_cannot_smuggle_gains_or_blocking_calls():
    pl, v, _ = _sketch()
    evil = offline_hardware_block(DEFAULT_PINS).replace("hwMotorWrite(0, 0);\n}", "hwMotorWrite(0, 0); delay(500);\n}\n#define KP 500.0f", 1)
    assert not all_passed(_checks(build_sketch(v, pl.spec, evil, {}), pl, v))

def test_bad_pins_rejected():
    pl, v, _ = _sketch(); pins = dict(DEFAULT_PINS, left_in1=4)               # 4 is not a PWM pin
    assert not all_passed(_checks(build_sketch(v, pl.spec, offline_hardware_block(pins), {}), pl, v, pins))

def test_out_of_bounds_gain_rejected():
    pl, v, _ = _sketch(); v2 = dict(v, Kp=500.0)
    assert not all_passed(_checks(build_sketch(v2, pl.spec, offline_hardware_block(DEFAULT_PINS), {}), pl, v2))

@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_sketch_is_valid_cpp_against_arduino_stub(tmp_path):
    """Syntax-checks the generated sketch with g++ and a minimal Arduino stub (not a real AVR build)."""
    pl, v, sk = _sketch(); stub = os.path.join(os.path.dirname(__file__), "stub")
    src = '#include "Arduino.h"\n' + sk.replace("#include <Wire.h>", '#include "Wire.h"') + "\nSerialT Serial; WireT Wire;\nint main(){setup();loop();}\n"
    p = tmp_path / "t.cpp"; p.write_text(src)
    r = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", f"-I{stub}", str(p)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:800]
