"""Automatic safety checks run on every generated sketch BEFORE the human approval step."""
import os, re, shutil, subprocess, tempfile
from .template import CONTROL, HW_BEGIN, HW_END
from .generator import PWM_PINS, INT_PINS

def _block(text, begin, end):
    a, b = text.find(begin), text.find(end)
    return None if a < 0 or b < 0 else text[a:b + len(end)]

def run_checks(sketch, values, bounds_by_key, pins, spec, try_compile=True):
    """Return a list of (name, status, detail); status in {'pass','fail','skip'}."""
    out = []
    add = lambda n, ok, d="": out.append((n, "pass" if ok else "fail", d))
    ctrl = _block(sketch, "// ===== CONTROL BLOCK", "// ===== CONTROL BLOCK END =====")
    add("Control block (safety logic, filter, PID) is unchanged", ctrl is not None and ctrl.strip() == CONTROL.strip(),
        "The protected block must match the verified template byte for byte.")
    hw = _block(sketch, HW_BEGIN, HW_END)
    add("Hardware block present", hw is not None, "Missing BEGIN/END markers." if hw is None else "")
    if hw:
        for fn in ("void hwInit()", "bool hwReadImu(float &accAngleDeg, float &gyroRateDps)",
                   "void hwMotorWrite(int pwmLeft, int pwmRight)", "long hwEncoderCounts()"):
            add(f"Hardware function defined: {fn.split('(')[0]}", fn in hw)
        bad = [t for t in ("delay(", "while(1", "while (1", "void setup", "void loop", "#define KP", "#define KI", "#define KD", "#define KV", "#define ALPHA", "#define DB_COMP") if t in hw]
        add("Hardware block contains no control logic, tuned constants or blocking calls", not bad, ", ".join(bad))
        add("Hardware block does not define the safety constants", all(s not in hw for s in ("MAX_TILT_DEG", "MOTOR_LIMIT")))
    for k, v in values.items():
        macro = {"Kp": "KP", "Ki": "KI", "Kd": "KD", "Kv": "KV", "alpha": "ALPHA", "db_comp": "DB_COMP"}[k]
        m = re.search(r"#define %s ([-0-9.]+)f" % macro, sketch)
        add(f"Gain {k} equals the tuner's value", bool(m) and abs(float(m.group(1)) - v) < 1e-3 * max(1, abs(v)), f"tuner {v:.5g}")
    for k, v in values.items():
        lo, hi = bounds_by_key[k]; add(f"{k} inside your safe bounds [{lo:g}, {hi:g}]", lo - 1e-9 <= v <= hi + 1e-9)
    add("Tilt cut-off constant matches the specification", re.search(r"#define MAX_TILT_DEG ([0-9.]+)f", sketch) is not None and
        abs(float(re.search(r"#define MAX_TILT_DEG ([0-9.]+)f", sketch).group(1)) - spec["max_tilt_deg"]) < 1e-6)
    used = [pins[k] for k in ("left_in1", "left_in2", "right_in1", "right_in2")]
    add("Motor pins are PWM-capable on an Uno (3,5,6,9,10,11) and distinct", all(u in PWM_PINS for u in used) and len(set(used)) == 4, str(used))
    add("Encoder channel-A pins are interrupt pins (2,3) and distinct", pins["encL_a"] in INT_PINS and pins["encR_a"] in INT_PINS and pins["encL_a"] != pins["encR_a"])
    allp = list(pins.values()); add("No pin is used twice", len(set(allp)) == len(allp))
    cli = shutil.which("arduino-cli")
    if try_compile and cli:
        with tempfile.TemporaryDirectory() as d:
            sk = os.path.join(d, "chk"); os.makedirs(sk); open(os.path.join(sk, "chk.ino"), "w").write(sketch)
            r = subprocess.run([cli, "compile", "--fqbn", "arduino:avr:uno", sk], capture_output=True, text=True)
            add("Compiles with arduino-cli (Arduino Uno)", r.returncode == 0, (r.stderr or r.stdout)[-400:])
    else:
        out.append(("Compiles with arduino-cli", "skip", "arduino-cli not installed: press Verify in the Arduino IDE, which compiles it."))
    return out

def all_passed(results): return all(s != "fail" for _, s, _ in results)
