import datetime, hashlib, json, os, re, shutil, subprocess, urllib.request
from .template import HEADER, CONTROL, HW_BEGIN, HW_END, HW_CONTRACT

DEFAULT_PINS = dict(left_in1=5, left_in2=6, right_in1=9, right_in2=10,
                    encL_a=2, encL_b=4, encR_a=3, encR_b=7)
PWM_PINS = {3, 5, 6, 9, 10, 11}; INT_PINS = {2, 3}

def offline_hardware_block(pins, imu="MPU6050"):
    """Verified hardware code for an MPU6050 + dual H-bridge (2 PWM pins per motor) + 2 quadrature encoders."""
    p = pins
    return f'''{HW_BEGIN}
#define LEFT_IN1 {p["left_in1"]}
#define LEFT_IN2 {p["left_in2"]}
#define RIGHT_IN1 {p["right_in1"]}
#define RIGHT_IN2 {p["right_in2"]}
#define ENCL_A {p["encL_a"]}
#define ENCL_B {p["encL_b"]}
#define ENCR_A {p["encR_a"]}
#define ENCR_B {p["encR_b"]}
#define MPU_ADDR 0x68
volatile long encL = 0, encR = 0;
void isrL() {{ if (digitalRead(ENCL_B)) encL--; else encL++; }}
void isrR() {{ if (digitalRead(ENCR_B)) encR++; else encR--; }}   // mirrored mounting: flip if counts go the wrong way
void hwInit() {{
  Wire.begin(); Wire.setClock(400000);
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x6B); Wire.write(0); Wire.endTransmission(true);   // wake up
  pinMode(LEFT_IN1, OUTPUT); pinMode(LEFT_IN2, OUTPUT); pinMode(RIGHT_IN1, OUTPUT); pinMode(RIGHT_IN2, OUTPUT);
  pinMode(ENCL_A, INPUT_PULLUP); pinMode(ENCL_B, INPUT_PULLUP); pinMode(ENCR_A, INPUT_PULLUP); pinMode(ENCR_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENCL_A), isrL, RISING);
  attachInterrupt(digitalPinToInterrupt(ENCR_A), isrR, RISING);
  hwMotorWrite(0, 0);
}}
bool hwReadImu(float &accAngleDeg, float &gyroRateDps) {{
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, 14, true) != 14) return false;
  int16_t ax = (Wire.read() << 8) | Wire.read(); int16_t ay = (Wire.read() << 8) | Wire.read();
  int16_t az = (Wire.read() << 8) | Wire.read(); Wire.read(); Wire.read();
  int16_t gx = (Wire.read() << 8) | Wire.read(); int16_t gy = (Wire.read() << 8) | Wire.read();
  int16_t gz = (Wire.read() << 8) | Wire.read();
  accAngleDeg = ANGLE_SIGN * atan2((float)ax, (float)az) * 57.29578f;   // sensor X axis points forward
  gyroRateDps = ANGLE_SIGN * (gy / 131.0f);                              // rotation about the sensor Y (axle) axis
  return true;
}}
static void driveOne(int in1, int in2, int pwm) {{
  pwm = constrain(pwm, -255, 255);
  if (pwm >= 0) {{ analogWrite(in1, pwm); analogWrite(in2, 0); }} else {{ analogWrite(in1, 0); analogWrite(in2, -pwm); }}
}}
void hwMotorWrite(int pwmLeft, int pwmRight) {{ driveOne(LEFT_IN1, LEFT_IN2, pwmLeft); driveOne(RIGHT_IN1, RIGHT_IN2, pwmRight); }}
long hwEncoderCounts() {{ noInterrupts(); long a = encL, b = encR; interrupts(); return (a + b) / 2; }}
{HW_END}
'''

def _fmt(v, digits=4): return f"{float(v):.{digits}f}f"

def build_sketch(values, spec, hw_block, meta):
    s = spec
    head = HEADER
    rep = {"ROBOT": meta.get("robot", "balancer"), "DATE": datetime.date.today().isoformat(),
           "ALGO": meta.get("algo", "?"), "COST": f"{meta.get('cost', 0):.3g}", "BUDGET": str(meta.get("budget", "?")),
           "KP": _fmt(values["Kp"]), "KI": _fmt(values["Ki"]), "KD": _fmt(values["Kd"]), "KV": _fmt(values["Kv"]),
           "ALPHA": _fmt(values["alpha"], 5), "DB_COMP": _fmt(values["db_comp"], 2),
           "LOOP_HZ": str(int(s["loop_hz"])), "ENCODER_CPR": _fmt(s["encoder_cpr"], 1),
           "WHEEL_R": _fmt(s["wheel_radius"], 4), "MAX_TILT": _fmt(s["max_tilt_deg"], 1)}
    for k, v in rep.items(): head = head.replace("{{%s}}" % k, v)
    return f"{head}\n{CONTRACT_DECL}\n{hw_block.strip()}\n\n{CONTROL}"

CONTRACT_DECL = """// Hardware contract (the control block below depends only on these four functions)
void hwInit();
bool hwReadImu(float &accAngleDeg, float &gyroRateDps);
void hwMotorWrite(int pwmLeft, int pwmRight);
long hwEncoderCounts();
"""

# ----- optional LLM writer (hardware block only) -------------------------------------------------
def llm_hardware_block(pins, hardware, api_key, model, timeout=60):
    prompt = f"""Write ONLY the hardware layer of an Arduino sketch. Target: {hardware.get('board','Arduino Uno')}, IMU {hardware.get('imu','MPU6050')}, \
motor driver: {hardware.get('driver','dual H-bridge, two PWM pins per motor')}, two quadrature encoders.
Pins: {json.dumps(pins)}.
Implement exactly these functions with these signatures:
{HW_CONTRACT}
Rules: the macros ANGLE_SIGN and MOTOR_DIR already exist (use ANGLE_SIGN for the angle and gyro sign). Do NOT define setup(), loop(), \
KP/KI/KD/KV/ALPHA/DB_COMP, or any control logic. Do not use delay() or blocking loops. Start with the line '{HW_BEGIN}' \
and end with the line '{HW_END}'. Return a single ```cpp code block and nothing else."""
    body = json.dumps({"model": model, "max_tokens": 3000, "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, method="POST",
        headers={"content-type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        txt = "".join(b.get("text", "") for b in json.loads(r.read())["content"])
    m = re.search(r"```(?:cpp|c\+\+|arduino)?\n(.*?)```", txt, re.S)
    return (m.group(1) if m else txt).strip() + "\n"

def export_sketch(sketch, out_dir, name="balancer_tuned"):
    d = os.path.join(out_dir, name); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name + ".ino"); open(path, "w").write(sketch); return path
