"""Second project (pure Python, no PyBullet): speed control of a DC motor with a PID controller.
It exists to show the platform is multipurpose: no other file had to change to add it."""
import math
import numpy as np
from .base import Plant, Field, Param, register_plant

SPEC = [
 Field("inertia", "Rotor + load inertia", "kg*m^2", 2e-4, 1e-6, 1e-2, "Total inertia the motor must accelerate."),
 Field("friction", "Viscous friction", "N*m*s", 2e-4, 0.0, 1e-2, "Friction torque per rad/s."),
 Field("kt", "Torque constant", "N*m/A", 0.05, 0.005, 1.0, "Motor torque per ampere (equals back-EMF constant in SI units)."),
 Field("resistance", "Winding resistance", "ohm", 2.0, 0.1, 50.0, "Armature resistance."),
 Field("supply_v", "Supply voltage", "V", 12.0, 3.0, 48.0, "Maximum voltage the controller can apply."),
 Field("setpoint", "Target speed", "rad/s", 100.0, 1.0, 1000.0, "Speed the step response must reach."),
 Field("load_torque", "Load disturbance", "N*m", 0.02, 0.0, 1.0, "Extra load torque applied halfway through the test."),
 Field("noise", "Speed sensor noise", "rad/s", 0.5, 0.0, 10.0, "RMS noise on the measured speed."),
]
PARAMS = [
 Param("Kp", "P gain", "V/(rad/s)", 0.0, 2.0, "Reacts to the present speed error.", 0.1),
 Param("Ki", "I gain", "V/rad", 0.0, 20.0, "Removes steady-state error and rejects the load disturbance.", 1.0),
 Param("Kd", "D gain", "V*s/rad", 0.0, 0.05, "Damps fast changes; amplifies sensor noise.", 0.0),
]
COST = {"iae": ("Tracking error", 1.0, "Integral of the absolute speed error (normalised)."),
        "overshoot": ("Overshoot", 10.0, "Percent the speed exceeds the target."),
        "effort": ("Control effort", 1.0, "Mean squared voltage fraction (x100).")}

@register_plant
class DCMotorPlant(Plant):
    key = "dc_motor"; title = "DC motor speed control"
    description = "A first-order electro-mechanical system with a load disturbance. A small, fast second project."
    spec_fields, params, cost_terms = SPEC, PARAMS, COST
    T = 1.0; dt = 1e-3

    def simulate(self, params, scenario_seed, record=False, **kw):
        s = self.spec; rng = np.random.default_rng(scenario_seed)
        J, b, kt, R, V = s["inertia"], s["friction"], s["kt"], s["resistance"], s["supply_v"]
        Jscale = rng.uniform(0.85, 1.2); J *= Jscale
        w = 0.0; integ = 0.0; prev_e = 0.0; iae = eff = 0.0; peak = 0.0
        n = int(self.T / self.dt); tr = {"t": [], "tilt": [], "u": []} if record else None
        for k in range(n):
            meas = w + rng.normal(0, s["noise"]); e = s["setpoint"] - meas
            integ = max(-V / max(params["Ki"], 1e-9), min(V / max(params["Ki"], 1e-9), integ + e * self.dt))
            u = max(-V, min(V, params["Kp"] * e + params["Ki"] * integ + params["Kd"] * (e - prev_e) / self.dt)); prev_e = e
            load = s["load_torque"] if k * self.dt > 0.5 else 0.0
            torque = kt * (u - kt * w) / R
            w += self.dt * (torque - b * w - load) / J
            iae += abs(s["setpoint"] - w) * self.dt / s["setpoint"]; eff += (u / V) ** 2; peak = max(peak, w)
            if record: tr["t"].append(k * self.dt); tr["tilt"].append(w); tr["u"].append(u)
        return dict(fell=False, t_fall=self.T, sc={}, trace=tr, terms=dict(
            iae=100 * iae / self.T, overshoot=max(0.0, 100 * (peak / s["setpoint"] - 1)), effort=100 * eff / n))

    def cost_of(self, sim): return sum(self.weights[k] * sim["terms"][k] for k in self.weights)
