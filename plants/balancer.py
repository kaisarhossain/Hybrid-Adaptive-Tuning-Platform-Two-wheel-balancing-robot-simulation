"""Two-wheel self-balancing robot, simulated in PyBullet.

Physics   : PyBullet rigid bodies (chassis box + two wheels, URDF generated from the user's spec).
Actuation : DC-motor torque/speed model applied as joint torques (PyBullet's own motors are off).
Sensing   : MPU6050-like gyro + accelerometer (noise, bias), complementary filter, wheel encoders.
Control   : the same cascade the generated Arduino code runs: speed loop (encoders) -> tilt
            set-point -> PID on tilt (gyro as D term) -> dead-band compensation -> PWM.
Axes      : x forward, y along the axle, z up. Tilt (pitch) is positive when leaning forward.
"""
import math, os, tempfile
import numpy as np
import pybullet as p
import pybullet_data
from .base import Plant, Field, Param, register_plant

G = 9.81

SPEC = [
 Field("body_mass", "Chassis mass", "kg", 0.35, 0.05, 5.0, "Mass of everything above the wheels (frame, Arduino, driver, battery, IMU). Weigh the robot and subtract the wheels.", "Chassis"),
 Field("body_height", "Chassis height", "m", 0.14, 0.05, 0.6, "Height of the chassis above the wheel axle.", "Chassis"),
 Field("body_width", "Chassis width", "m", 0.07, 0.02, 0.4, "Side-to-side width of the chassis.", "Chassis"),
 Field("body_depth", "Chassis depth", "m", 0.05, 0.02, 0.4, "Front-to-back depth of the chassis.", "Chassis"),
 Field("com_height", "Centre-of-mass height", "m", 0.07, 0.01, 0.5, "Height of the centre of mass above the axle. Balance the robot on a ruler edge to find it. Higher = slower and easier to balance.", "Chassis"),
 Field("wheel_radius", "Wheel radius", "m", 0.033, 0.01, 0.2, "Radius of one wheel including the tyre (a 66 mm wheel = 0.033).", "Wheels"),
 Field("wheel_width", "Wheel width", "m", 0.026, 0.005, 0.1, "Tyre width.", "Wheels"),
 Field("wheel_mass", "Wheel mass (each)", "kg", 0.035, 0.005, 0.5, "Mass of one wheel plus its gearbox share.", "Wheels"),
 Field("friction", "Floor friction", "-", 1.0, 0.2, 2.0, "Tyre-on-floor friction coefficient. 1.0 is rubber on a hard floor.", "Wheels"),
 Field("battery_v", "Battery voltage", "V", 7.4, 3.0, 24.0, "Voltage at the motor driver while running (two LiPo cells in series = 7.4 V).", "Motor and power"),
 Field("motor_rated_v", "Motor rated voltage", "V", 6.0, 3.0, 24.0, "Voltage at which the motor datasheet gives its no-load speed and stall torque.", "Motor and power"),
 Field("motor_noload_rpm", "Motor no-load speed (wheel)", "rpm", 200.0, 20.0, 1000.0, "Wheel shaft speed with no load at the rated voltage.", "Motor and power"),
 Field("motor_stall_torque", "Motor stall torque (each)", "N*m", 0.08, 0.005, 5.0, "Wheel torque at standstill at the rated voltage (0.8 kg*cm = 0.078 N*m).", "Motor and power"),
 Field("motor_deadband_pwm", "Motor dead-band", "PWM 0-255", 35.0, 0.0, 120.0, "PWM value below which the wheels do not turn (static friction). Raise a PWM command slowly on the real robot until the wheels just move.", "Motor and power"),
 Field("encoder_cpr", "Encoder counts per wheel turn", "counts", 360.0, 20.0, 5000.0, "Encoder counts per full wheel revolution (pulses x edges x gear ratio).", "Sensors"),
 Field("loop_hz", "Control loop rate", "Hz", 200.0, 50.0, 500.0, "How often the Arduino runs the control loop. 200 Hz is realistic for an Uno reading an MPU6050.", "Sensors"),
 Field("gyro_noise_dps", "Gyro noise (RMS)", "deg/s", 0.4, 0.0, 5.0, "Random noise on the gyro. Log the stationary gyro and take its standard deviation.", "Sensors"),
 Field("gyro_bias_dps", "Gyro bias (max)", "deg/s", 1.0, 0.0, 5.0, "Largest constant gyro offset. Each test draws a random bias up to this value.", "Sensors"),
 Field("acc_noise_deg", "Accelerometer angle noise (RMS)", "deg", 0.5, 0.0, 5.0, "Noise of the tilt computed from the accelerometer, including motor vibration.", "Sensors"),
 Field("max_tilt_deg", "Safety tilt cut-off", "deg", 30.0, 10.0, 60.0, "The Arduino code switches the motors off beyond this tilt. In simulation, tilting beyond it counts as a fall.", "Safety"),
]

PARAMS = [
 Param("Kp", "Angle P gain", "PWM/deg", 0.0, 80.0, "Pushes back in proportion to the tilt. Too low: the robot falls. Too high: it shakes violently.", 25.0),
 Param("Ki", "Angle I gain", "PWM/(deg*s)", 0.0, 80.0, "Removes a steady lean caused by an off-centre mass. Too high: slow wobble.", 15.0),
 Param("Kd", "Angle D gain", "PWM/(deg/s)", 0.0, 3.0, "Damps motion using the gyro rate. Too low: overshoot and oscillation. Too high: amplifies gyro noise (buzzing).", 0.9),
 Param("Kv", "Speed loop gain", "deg per m/s", 0.0, 30.0, "Uses the wheel encoders: leans the robot against its own drift so it stops creeping across the floor. 0 disables the speed loop.", 4.0),
 Param("alpha", "Filter weight alpha", "-", 0.90, 0.999, "Complementary filter: angle = alpha*(angle + gyro*dt) + (1-alpha)*accelerometer. Near 1 trusts the gyro (smooth but drifts); lower trusts the accelerometer (noisy, never drifts).", 0.98),
 Param("db_comp", "Dead-band compensation", "PWM", 0.0, 80.0, "Adds a fixed PWM kick to every non-zero command to jump over the motor dead-band. Too low: sluggish near upright. Too high: jitter.", 30.0),
]

COST_TERMS = {
 "tilt":    ("Tilt error", 1.0, "Mean squared tilt in deg^2. The main goal: stay upright."),
 "effort":  ("Control effort", 5.0, "Mean squared motor command (0-1 scale, x100). Penalises wasted battery and hot motors."),
 "speed":   ("Drift speed", 20.0, "Mean squared wheel speed in m^2/s^2 (x100). Penalises rolling across the floor."),
 "chatter": ("Command chatter", 5.0, "Mean step-to-step change of the motor command (0-1 scale, x100). Penalises buzzing that wears gears."),
}

@register_plant
class BalancerPlant(Plant):
    key = "balancer"; title = "Two-wheel self-balancing robot"
    description = ("An unstable inverted pendulum on two driven wheels. Without suitable gains it falls "
                   "within a fraction of a second, so tuning matters and failure is obvious.")
    spec_fields, params, cost_terms = SPEC, PARAMS, COST_TERMS
    SIM_T = 4.0; FALL_BASE = 400.0
    _client = None

    def _urdf(self):
        s = self.spec; r, ww, wm = s["wheel_radius"], s["wheel_width"], s["wheel_mass"]
        m, h, bw, bd, hc = s["body_mass"], s["body_height"], s["body_width"], s["body_depth"], s["com_height"]
        off = (hc - h / 2) ** 2 * m                       # parallel-axis shift from box centre to COM
        Ixx = m / 12 * (bw**2 + h**2) + off; Iyy = m / 12 * (bd**2 + h**2) + off; Izz = m / 12 * (bd**2 + bw**2)
        wax = 0.5 * wm * r**2; wpp = wm * (3 * r**2 + ww**2) / 12
        track = bw + ww
        def wheel(name, y):
            return (f'<link name="{name}"><inertial><mass value="{wm}"/><inertia ixx="{wpp}" iyy="{wax}" izz="{wpp}" ixy="0" ixz="0" iyz="0"/></inertial>'
                    f'<collision><origin rpy="1.5708 0 0"/><geometry><cylinder radius="{r}" length="{ww}"/></geometry></collision>'
                    f'<visual><origin rpy="1.5708 0 0"/><geometry><cylinder radius="{r}" length="{ww}"/></geometry><material name="k{name}"><color rgba="0.12 0.12 0.12 1"/></material></visual></link>'
                    f'<joint name="{name}_j" type="continuous"><parent link="body"/><child link="{name}"/><origin xyz="0 {y} 0"/><axis xyz="0 1 0"/></joint>')
        return (f'<?xml version="1.0"?><robot name="balancer"><link name="body"><inertial><origin xyz="0 0 {hc}"/><mass value="{m}"/>'
                f'<inertia ixx="{Ixx}" iyy="{Iyy}" izz="{Izz}" ixy="0" ixz="0" iyz="0"/></inertial>'
                f'<collision><origin xyz="0 0 {h/2}"/><geometry><box size="{bd} {bw} {h}"/></geometry></collision>'
                f'<visual><origin xyz="0 0 {h/2}"/><geometry><box size="{bd} {bw} {h}"/></geometry><material name="body"><color rgba="0.95 0.85 0.5 1"/></material></visual></link>'
                f'{wheel("wheel_l", track/2)}{wheel("wheel_r", -track/2)}</robot>')

    def _world(self, gui=False):
        """Return (client, body, plane) in a freshly reset world.

        The world is rebuilt for EVERY scenario (resetSimulation + reload): PyBullet otherwise carries
        contact-solver state from the previous scenario, which made the same gains cost slightly
        different amounts depending on what had been simulated before (found by tests/test_platform.py).
        """
        cls = BalancerPlant
        if gui: cid = p.connect(p.GUI)
        else:
            if cls._client is None: cls._client = p.connect(p.DIRECT)
            cid = cls._client
        p.resetSimulation(physicsClientId=cid)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -G, physicsClientId=cid)
        p.setTimeStep(1.0 / self.spec["loop_hz"], physicsClientId=cid)
        plane = p.loadURDF("plane.urdf", physicsClientId=cid)
        p.changeDynamics(plane, -1, lateralFriction=self.spec["friction"], physicsClientId=cid)
        import hashlib
        text = self._urdf(); path = os.path.join(tempfile.gettempdir(), f"tuner_balancer_{hashlib.md5(text.encode()).hexdigest()[:10]}.urdf")
        if not os.path.exists(path): open(path, "w").write(text)
        body = p.loadURDF(path, [0, 0, self.spec["wheel_radius"]], physicsClientId=cid)
        for j in (0, 1):
            p.setJointMotorControl2(body, j, p.VELOCITY_CONTROL, force=0, physicsClientId=cid)
            p.changeDynamics(body, j, lateralFriction=self.spec["friction"], linearDamping=0, angularDamping=0, physicsClientId=cid)
        p.changeDynamics(body, -1, linearDamping=0, angularDamping=0, physicsClientId=cid)
        return (cid, body, plane)

    @staticmethod
    def scenario(seed):
        """Random-but-reproducible test conditions (domain randomisation)."""
        rng = np.random.default_rng(seed)
        return dict(mass_scale=rng.uniform(0.9, 1.15), gyro_bias=rng.uniform(-1, 1), tilt0=rng.uniform(-6, 6),
                    push_n=rng.uniform(0.8, 1.6) * rng.choice([-1, 1]), push_t=rng.uniform(1.0, 2.0),
                    noise_seed=int(rng.integers(1 << 30)))

    def simulate(self, params, scenario_seed, record=False, gui=False, realtime=False, cid_body=None):
        import time as _t
        s = self.spec; sc = self.scenario(scenario_seed)
        cid, body, _ = cid_body or self._world(gui)
        dt = 1.0 / s["loop_hz"]; r = s["wheel_radius"]; rng = np.random.default_rng(sc["noise_seed"])
        p.changeDynamics(body, -1, mass=s["body_mass"] * sc["mass_scale"], physicsClientId=cid)
        th0 = math.radians(sc["tilt0"])
        p.resetBasePositionAndOrientation(body, [0, 0, r], p.getQuaternionFromEuler([0, th0, 0]), physicsClientId=cid)
        p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0], physicsClientId=cid)
        for j in (0, 1): p.resetJointState(body, j, 0.0, 0.0, physicsClientId=cid)
        Kp, Ki, Kd, Kv = params["Kp"], params["Ki"], params["Kd"], params["Kv"]
        alpha, dbc = params["alpha"], params["db_comp"]
        angle = sc["tilt0"] + rng.normal(0, 1.0)
        i_term = v_f = 0.0; prev_cnt = 0; u_pend = 0.0; u_last = 0.0
        cpr = s["encoder_cpr"]; n = int(self.SIM_T / dt)
        omega0 = s["motor_noload_rpm"] * 2 * math.pi / 60.0; tau_s = s["motor_stall_torque"]
        vratio = s["battery_v"] / s["motor_rated_v"]; maxtilt = math.radians(s["max_tilt_deg"])
        push_steps = int(0.06 / dt); push_i = int(sc["push_t"] / dt)
        a_tilt = a_eff = a_v = a_ch = 0.0; fell = False; t_fall = self.SIM_T; steps = 0
        tr = {k: [] for k in ("t", "tilt", "angle_est", "gyro", "u", "v", "x")} if record else None
        for k in range(n):
            pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=cid)
            _, ang = p.getBaseVelocity(body, physicsClientId=cid)
            th = p.getEulerFromQuaternion(orn)[1]
            if abs(th) > maxtilt: fell = True; t_fall = k * dt; break
            j0 = p.getJointState(body, 0, physicsClientId=cid); j1 = p.getJointState(body, 1, physicsClientId=cid)
            # sensors
            gyro = math.degrees(ang[1]) + sc["gyro_bias"] * s["gyro_bias_dps"] + rng.normal(0, s["gyro_noise_dps"])
            acc = math.degrees(th) + rng.normal(0, s["acc_noise_deg"])
            cnt = round((j0[0] + j1[0]) / 2 * cpr / (2 * math.pi))
            v_f = 0.8 * v_f + 0.2 * ((cnt - prev_cnt) * 2 * math.pi / cpr / dt * r); prev_cnt = cnt
            # controller (identical maths to the firmware)
            angle = alpha * (angle + gyro * dt) + (1 - alpha) * acc
            ref = max(-8.0, min(8.0, -Kv * v_f))
            err = angle - ref
            i_term = max(-100.0, min(100.0, i_term + Ki * err * dt))
            u = max(-255.0, min(255.0, Kp * err + i_term + Kd * gyro))
            if abs(u) > 1.0: u = math.copysign(dbc + abs(u) * (255.0 - dbc) / 255.0, u)
            u = max(-255.0, min(255.0, u))
            # motor: one-sample delay, dead-band, DC torque-speed curve
            u_apply, u_pend = u_pend, u
            frac = 0.0 if abs(u_apply) < s["motor_deadband_pwm"] else u_apply / 255.0
            wv = (j0[1] + j1[1]) / 2
            tau = max(-tau_s * vratio, min(tau_s * vratio, tau_s * (frac * vratio - wv / omega0)))
            for j in (0, 1): p.setJointMotorControl2(body, j, p.TORQUE_CONTROL, force=tau, physicsClientId=cid)
            if push_i <= k < push_i + push_steps:
                p.applyExternalForce(body, -1, [sc["push_n"], 0, 0], [0, 0, s["com_height"]], p.WORLD_FRAME, physicsClientId=cid)
            p.stepSimulation(physicsClientId=cid)
            if realtime: _t.sleep(dt)
            a_tilt += math.degrees(th) ** 2; a_eff += (u / 255.0) ** 2; a_v += v_f ** 2
            a_ch += abs(u - u_last) / 255.0; u_last = u; steps += 1
            if record:
                tr["t"].append(k * dt); tr["tilt"].append(math.degrees(th)); tr["angle_est"].append(angle); tr["gyro"].append(gyro)
                tr["u"].append(u); tr["v"].append(v_f); tr["x"].append(pos[0])
        steps = max(steps, 1)
        return dict(fell=fell, t_fall=t_fall, sc=sc, trace=tr,
                    terms=dict(tilt=a_tilt / steps, effort=100 * a_eff / steps, speed=100 * a_v / steps, chatter=100 * a_ch / steps))

    def cost_of(self, sim):
        base = sum(self.weights[k] * sim["terms"][k] for k in self.weights)
        if sim["fell"]:
            return self.FALL_BASE * (2 - sim["t_fall"] / self.SIM_T) + base
        return base
