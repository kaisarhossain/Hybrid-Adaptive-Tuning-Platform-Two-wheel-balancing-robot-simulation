# Hybrid Adaptive Tuning Platform

A multipurpose, simulator-based controller-tuning platform. You describe a system (a *project*), the app
simulates it in **PyBullet**, searches for the best controller parameters with a **pluggable algorithm**
(PSO, DE, Evolution Strategy, Random Search, ...), speeds the search up with a **learned surrogate** and an
**adaptive operator selector**, then generates **Arduino code** for you to approve and test on the real robot.

The default project is a **two-wheel self-balancing robot** (Arduino Uno, MPU6050, dual H-bridge, gear motors with encoders).
A second project (DC motor speed control) ships with it to show the platform is not tied to one robot.

## Install and run (Windows, macOS, Linux)

```
python -m venv .venv          # use Python 3.10 - 3.12 if you can
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_app.py
```
PyBullet needs a C++ compiler if no pre-built wheel exists for your Python version (on Windows: "Build Tools for Visual Studio", C++ workload).

## Using the app (details are also in the app's **Guide** tab)

| Tab | What you do |
|---|---|
| 1 Project | Enter your robot's measurements (every field has a plain-language explanation and how to measure it). Save them. |
| 2 Tune | Pick the algorithm, the budget (real simulations), optional helpers (surrogate, adaptive), parameter bounds and cost weights. Press **Start**. |
| 3 Results | Tuned vs baseline gains on 10 held-out tests, tilt and motor traces, and **Watch in 3D** (PyBullet window). |
| 4 Experiments | Many seeds x many variants at an equal budget, with effect size and p-value against random search. Saves raw runs (JSON) and a summary (CSV) to `results/`. |
| 5 Code and approve | Generate the Arduino sketch, read the automatic safety checks, tick the approval box, export the `.ino`. |
| 6 Real robot | Load the robot's serial log and overlay it on the simulation; if they disagree, correct the specification and tune again. |

### The loop with the real robot
1. Project tab: enter measurements. 2. Tune. 3. Code tab: generate, check, approve, export. 4. Arduino IDE: Verify, then Upload with the robot on a stand (wheels free).
5. Follow the first-run checklist at the top of the sketch (wheel direction, angle sign). 6. Log the serial monitor to a file and load it on the Real robot tab.
7. If real and simulated behavior differ, fix the specification (mass, center of mass, dead-band, friction, battery voltage) and repeat.

## How it meets the project requirements

| Requirement | Where |
|---|---|
| At least two interacting intelligence mechanisms | Evolutionary/swarm search (`algorithms/`) **interacts with** a Gaussian-process surrogate that screens its candidates (`core/surrogate.py`) and a UCB1 bandit that switches the algorithm's settings (`core/bandit.py`). The runner (`core/runner.py`) wires them together. |
| Conventional baseline | Your hand-tuned gains (editable defaults in `plants/balancer.py`), **random search**, and every algorithm without the helpers. |
| Explicit objective | Weighted cost over randomised tests: tilt error, control effort, drift speed, command chatter, plus a fall penalty (`plants/balancer.py`; weights editable in the Tune tab). |
| Constraints | Parameter bounds (Tune tab), safety tilt cut-off, motor limit, ramp-up and arming logic in the firmware. |
| Budget | Number of real simulations; enforced in one place (`Runner`) and asserted equal for every variant in experiments. |
| Stopping condition | Budget, patience (no improvement), target cost, or the Stop button. |
| Human oversight | Export is blocked until all safety checks pass **and** you tick the approval box; first run on a stand; serial `s` = emergency stop. |
| Reproducible experiments | Fixed seeds, fixed tuning scenarios, held-out validation scenarios, deterministic simulator (tested), raw results saved. |

## What the LLM does (and does not do)
Only one thing: it can write the **hardware block** of the Arduino sketch (IMU, motor-driver and encoder code). It is optional (off by default;
a verified built-in hardware block is used otherwise). The control logic, safety limits and tuned numbers are never written by the model: the app inserts
them and verifies by comparison that the protected block is unchanged, that the gains equal the tuner's values, that pins are valid, and that the hardware block
contains no control logic or blocking calls. LLM output that fails any check is rejected and replaced by the built-in code.
The LLM is therefore a tool in the pipeline, not one of the adaptive mechanisms.

## Adding your own algorithm (one file)
```python
# algorithms/my_algo.py
from core.optimizer_base import Optimizer, register
@register
class MyAlgo(Optimizer):
    name = "My algorithm"; summary = "..."; explanation = "..."
    param_schema = {"step": dict(default=0.1, min=0.0, max=1.0, label="Step", help="...")}   # the GUI builds the form from this
    def ask(self):  ...   # return an (n, dim) array of candidates in [0, 1]
    def tell(self, X, costs): ...   # receive their costs (lower is better)
```
It then appears in the Tune and Experiments tabs automatically; `algorithms/es.py` (evolution strategy) is the worked example and
was added without changing any other file. Set `supports_screening = False` if the algorithm cannot accept surrogate-estimated costs for some candidates, and list `arms` to make it eligible for adaptive selection.

## Adding your own system (one file)
Subclass `Plant` in `plants/` (see `plants/dc_motor.py`, about 60 lines): declare the specification fields, the parameters to tune and their bounds with
explanations, the cost terms, and implement `simulate` and `cost_of`. Add a YAML file to `config/projects/`. The GUI, runner, algorithms, surrogate and experiments work with it unchanged.

## Command line (headless, reproducible)
```
python experiments/run_experiment.py --budget 200 --seeds 6 --pop 12 --adaptive     # writes results/experiment_balancer.json/.csv
python -m pytest -q tests                                                           # 28 tests
```

## Folder map
`core/` runner, surrogate, bandit, experiment engine | `algorithms/` plug-in optimizers | `plants/` plug-in systems (balancer uses PyBullet) |
`codegen/` firmware template, generator, safety checks | `gui/` the app | `config/projects/` project files | `experiments/` CLI | `tests/` tests | `results/` outputs

## Simulator model, and its limits (read before trusting a result)
* PyBullet rigid bodies (chassis box + two cylinder wheels, built from your measurements); x forward, tilt positive when leaning forward.
* Motors: linear DC torque-speed curve from stall torque and no-load speed, scaled by battery/rated voltage, with a PWM dead-band and one control-sample delay. Gearbox backlash, reflected rotor inertia, motor inductance and battery sag are **not** modelled.
* Sensors: gyro noise and bias, accelerometer noise, complementary filter, quantized encoders with a low-pass speed estimate, at your loop rate.
* The controller in the simulator is the same arithmetic as the firmware, except the firmware also arms only when upright for 1 s and ramps the motors in over 0.5 s (so it starts gently), and it calibrates the gyro bias at power-up.
* The default measurements are **placeholders** for a small TT-motor robot. Replace them with yours. The simulator cannot know your robot until you do, and expect to repeat the loop several times.
* Wiring defaults in the Code tab (pins) are guesses; check them against your robot. The built-in sketch assumes an MPU6050, a dual H-bridge with two PWM inputs per motor and quadrature encoders on interrupt pins 2 and 3.
* Not included: Ziegler-Nichols tuning (an unstable plant has no meaningful ultimate gain), automatic fitting of the simulator to a real log (the overlay is manual), and parallel simulation.
* The generated sketch was syntax-checked with g++ against an Arduino stub in the tests and, if `arduino-cli` is installed, compiled for the Uno by the checks. **It has not been run on a real robot by the author.** The first upload must be done with the wheels free.
