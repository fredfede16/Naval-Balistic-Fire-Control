import math
import numpy as np

from ballistics_solver import ship_position, solve_firing_angles
from config_models import ATTITUDE_SIGMA, GRAVITY, STAB_LATENCY
from tracking_ekf import _target_params, _target_state, _wrap_angle


def slew_time(angle, rate, accel=0.0):
    angle = abs(angle)
    if rate <= 0.0 or angle == 0.0:
        return 0.0
    if accel <= 0.0:
        return angle / rate
    if angle >= (rate ** 2) / accel:
        return angle / rate + rate / accel
    return 2.0 * math.sqrt(angle / accel)


def launch_phases(timing, alpha, phi, alpha_ready=0.0):
    d_alpha = abs(_wrap_angle(alpha - alpha_ready))
    t_train = slew_time(d_alpha, timing.train_rate, timing.train_accel)
    t_elev = slew_time(phi, timing.elev_rate, timing.elev_accel)
    return {
        "sensor latency": timing.latency,
        "processing time": timing.processing,
        "gun laying": max(t_train, t_elev) + timing.settle,
        "ignition delay": timing.ignition,
    }


def scenario_at(scen, t):
    px, py, vx, vy = _target_state(scen)
    ship = ship_position(t, scen["ship_speed"], scen["ship_angle"])
    dist, azimuth, speed, heading = _target_params(
        np.array([px + vx * t - ship[0], py + vy * t - ship[1], vx, vy])
    )
    return dict(scen, dist=float(dist), azimuth=float(azimuth), tgt_speed=float(speed), tgt_angle=float(heading))


def solve_with_delays(scen0, timing, name, first, max_iter=4, tol=0.02):
    az0 = scen0.get("azimuth", 0.0)
    angles = first
    scen_l = scen0
    miss = None
    phases = None
    t_launch = 0.0
    for _ in range(max_iter):
        phases = launch_phases(timing, angles[0], angles[1], az0)
        t_launch = sum(phases.values())
        scen_l = scenario_at(scen0, t_launch)
        out = solve_firing_angles(**scen_l, only=name)
        if out is None:
            return None
        res = out[0][0 if name == "LOW" else 1]
        if res is None:
            return None
        angles, miss = res
        if abs(sum(launch_phases(timing, angles[0], angles[1], az0).values()) - t_launch) < tol:
            break
    return {"solution": tuple(angles), "miss": miss, "phases": phases, "t_launch": t_launch, "scen_launch": scen_l}


def relative_speed(scen):
    ship_vel = scen["ship_speed"] * np.array([np.cos(scen["ship_angle"]), np.sin(scen["ship_angle"])])
    return float(np.hypot(*(_target_state(scen)[2:] - ship_vel)))


def timing_budget(phases, scen):
    v_rel = relative_speed(scen)
    return {p: v_rel * d for p, d in phases.items()}


def oscillator(omega_e, period, damping):
    r = omega_e * period / (2.0 * math.pi)
    return 1.0 / ((1.0 - r * r) + 2j * damping * r)


class ShipMotion:
    def __init__(self, ship, sea, ship_speed=0.0, n=64):
        mu = math.radians(sea.wave_from)
        wp = 2.0 * math.pi / sea.tp
        w = np.linspace(0.4 * wp, 4.0 * wp, n)
        dw = w[1] - w[0]
        spec = (5.0 / 16.0) * (sea.hs ** 2) * (wp ** 4) * (w ** -5) * np.exp(-1.25 * ((wp / w) ** 4)) * dw
        amp = np.sqrt(2.0 * np.maximum(spec, 0.0))
        rng = np.random.default_rng(sea.seed)
        eps = rng.uniform(0.0, 2.0 * math.pi, n)
        k = (w ** 2) / GRAVITY
        we = np.maximum(w + k * ship_speed * math.cos(mu), 0.05)
        slope = k * amp * np.exp(1j * eps)
        height = amp * np.exp(1j * eps)
        sinc = lambda x: np.sinc(x / math.pi)

        self.omega = we
        self.wave_omega = w
        self.wave_amplitude = amp
        self.roll = slope * abs(math.sin(mu)) * sinc(k * ship["beam"] * math.sin(mu) / 2.0) * oscillator(we, ship["roll_period"], ship["roll_damping"])
        self.pitch = slope * abs(math.cos(mu)) * sinc(k * ship["lpp"] * math.cos(mu) / 2.0) * oscillator(we, ship["pitch_period"], ship["pitch_damping"])
        self.heave = height * sinc(k * ship["lpp"] * math.cos(mu) / 2.0) * oscillator(we, ship["heave_period"], ship["heave_damping"]) * (-1j)
        self.ship = ship

    def value(self, phasors, t, order=0):
        return float(np.imag(((1j * self.omega) ** order * phasors * np.exp(1j * self.omega * t)).sum()))

    def rms(self, phasors, order=0):
        return float(np.sqrt(0.5 * np.sum(np.abs(((1j * self.omega) ** order) * phasors) ** 2)))

    def muzzle_vertical(self):
        return self.heave + self.ship["gun_x"] * self.pitch

    def muzzle_lateral(self):
        return (self.ship["gun_height"] - self.ship["roll_axis_height"]) * self.roll

    def stats(self):
        v, l = self.muzzle_vertical(), self.muzzle_lateral()
        return {
            "roll": self.rms(self.roll),
            "pitch": self.rms(self.pitch),
            "roll_rate": self.rms(self.roll, 1),
            "pitch_rate": self.rms(self.pitch, 1),
            "heave": self.rms(self.heave),
            "v_vertical": self.rms(v, 1),
            "v_lateral": self.rms(l, 1),
            "a_vertical": self.rms(v, 2),
            "a_lateral": self.rms(l, 2),
        }


def pointing_errors(roll, pitch, rel_bearing, elevation):
    d_elev = pitch * math.cos(rel_bearing) + roll * math.sin(rel_bearing)
    cross = roll * math.cos(rel_bearing) - pitch * math.sin(rel_bearing)
    return d_elev, cross * math.tan(elevation)


def stabilisation_residuals(stats, latency=STAB_LATENCY, attitude_sigma=ATTITUDE_SIGMA):
    sensor = math.radians(attitude_sigma)
    return {
        "ship roll error": math.hypot(stats["roll_rate"] * latency, sensor),
        "ship pitch error": math.hypot(stats["pitch_rate"] * latency, sensor),
        "deck vertical velocity": stats["a_vertical"] * latency,
        "deck lateral velocity": stats["a_lateral"] * latency,
    }


def mount_limit_problem(gun, alpha, phi, ship_angle):
    if gun is None:
        return None
    elev = math.degrees(phi)
    if not (gun["elev_min"] <= elev <= gun["elev_max"]):
        return f"needs {elev:.1f} deg elevation, the mount reaches {gun['elev_min']:g}..{gun['elev_max']:g} deg"
    train = abs(math.degrees(_wrap_angle(alpha - ship_angle)))
    if train > gun["train_limit"]:
        return f"needs {train:.0f} deg of training from the bow, the mount reaches +-{gun['train_limit']:g}"
    return None
