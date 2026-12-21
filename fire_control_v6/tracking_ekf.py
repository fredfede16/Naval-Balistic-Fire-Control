import math
import numpy as np

from ballistics_solver import build_environment, impact_point, ship_position, target_position
from config_models import (
    MANEUVER_SIGMA,
    RADAR_BEARING_SIGMA,
    RADAR_RANGE_SIGMA,
    RADAR_RATE,
    RADAR_TIMETAG_SIGMA,
    TRACK_SEED,
)


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _target_state(scen):
    az = scen.get("azimuth", 0.0)
    hdg = scen["tgt_angle"]
    return np.array([
        scen["dist"] * np.cos(az),
        scen["dist"] * np.sin(az),
        scen["tgt_speed"] * np.cos(hdg),
        scen["tgt_speed"] * np.sin(hdg),
    ])


def _target_params(state):
    px, py, vx, vy = state
    return (
        float(np.hypot(px, py)),
        float(np.arctan2(py, px)),
        float(np.hypot(vx, vy)),
        float(np.arctan2(vy, vx)),
    )


def simulate_radar(
    scen,
    duration,
    rng,
    rate=RADAR_RATE,
    sigma_range=RADAR_RANGE_SIGMA,
    sigma_bearing=RADAR_BEARING_SIGMA,
    timetag_sigma=RADAR_TIMETAG_SIGMA,
):
    n = int(round(duration * rate)) + 1
    times = -duration + np.arange(n) / rate
    az = scen.get("azimuth", 0.0)

    def target_xy(ts):
        return np.array([
            target_position(t, scen["dist"], scen["tgt_speed"], scen["tgt_angle"], azimuth=az)[:2]
            for t in ts
        ])

    def ship_xy(ts):
        return np.array([
            ship_position(t, scen["ship_speed"], scen["ship_angle"])[:2]
            for t in ts
        ])

    truth = target_xy(times)
    ship = ship_xy(times)

    range_noise = rng.normal(0.0, sigma_range, n)
    bearing_noise = rng.normal(0.0, sigma_bearing, n)
    tag_error = rng.normal(0.0, timetag_sigma, n) if timetag_sigma > 0 else np.zeros(n)

    d = (target_xy(times + tag_error) - ship_xy(times + tag_error)) if timetag_sigma > 0 else (truth - ship)
    ranges = np.hypot(d[:, 0], d[:, 1]) + range_noise
    bearings = np.arctan2(d[:, 1], d[:, 0]) + bearing_noise

    return {
        "times": times,
        "truth": truth,
        "ship": ship,
        "ranges": ranges,
        "bearings": bearings,
        "sigma_range": sigma_range,
        "sigma_bearing": sigma_bearing,
        "timetag_sigma": timetag_sigma,
        "rate": rate,
    }


def extended_kalman_filter(meas, maneuver_sigma=MANEUVER_SIGMA, v0_sigma=15.0):
    times, ship = meas["times"], meas["ship"]
    R = np.diag([meas["sigma_range"] ** 2, meas["sigma_bearing"] ** 2])
    tag_sigma = meas.get("timetag_sigma", 0.0)

    r0, b0 = meas["ranges"][0], meas["bearings"][0]
    c, s = math.cos(b0), math.sin(b0)
    jac = np.array([[c, -r0 * s], [s, r0 * c]])
    P = np.zeros((4, 4))
    P[:2, :2] = jac @ R @ jac.T
    P[2, 2] = P[3, 3] = v0_sigma ** 2
    x = np.array([ship[0, 0] + r0 * c, ship[0, 1] + r0 * s, 0.0, 0.0])

    xs, Ps = [x.copy()], [P.copy()]
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = maneuver_sigma ** 2
        Q = q * np.array([
            [dt ** 4 / 4.0, 0.0, dt ** 3 / 2.0, 0.0],
            [0.0, dt ** 4 / 4.0, 0.0, dt ** 3 / 2.0],
            [dt ** 3 / 2.0, 0.0, dt ** 2, 0.0],
            [0.0, dt ** 3 / 2.0, 0.0, dt ** 2],
        ])

        x = F @ x
        P = F @ P @ F.T + Q

        d = x[:2] - ship[k]
        rho = math.hypot(d[0], d[1])
        H = np.array([
            [d[0] / rho, d[1] / rho, 0.0, 0.0],
            [-d[1] / (rho ** 2), d[0] / (rho ** 2), 0.0, 0.0],
        ])

        R_k = R
        if tag_sigma > 0:
            v_rel = x[2:] - (ship[k] - ship[k - 1]) / dt
            R_k = R + (tag_sigma ** 2) * (H[:, :2] @ np.outer(v_rel, v_rel) @ H[:, :2].T)

        innovation = np.array([
            meas["ranges"][k] - rho,
            _wrap_angle(meas["bearings"][k] - math.atan2(d[1], d[0])),
        ])
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R_k)

        x = x + K @ innovation
        i_kh = np.eye(4) - K @ H
        P = i_kh @ P @ i_kh.T + K @ R_k @ K.T

        xs.append(x.copy())
        Ps.append(P.copy())

    return np.array(xs), np.array(Ps)


def track_target(scen, duration, seed=TRACK_SEED, maneuver_sigma=MANEUVER_SIGMA, **radar):
    rng = np.random.default_rng(seed)
    meas = simulate_radar(scen, duration, rng, **radar)
    est, P = extended_kalman_filter(meas, maneuver_sigma)
    az = scen.get("azimuth", 0.0)
    velocity = np.array([
        (
            target_position(t + 0.5, scen["dist"], scen["tgt_speed"], scen["tgt_angle"], azimuth=az)[:2]
            - target_position(t - 0.5, scen["dist"], scen["tgt_speed"], scen["tgt_angle"], azimuth=az)[:2]
        )
        for t in meas["times"]
    ])
    meas_xy = meas["ship"] + meas["ranges"][:, None] * np.column_stack([
        np.cos(meas["bearings"]),
        np.sin(meas["bearings"]),
    ])
    return {
        "times": meas["times"],
        "truth": np.hstack([meas["truth"], velocity]),
        "meas_xy": meas_xy,
        "est": est,
        "P": P,
        "meas": meas,
    }


def scenario_from_estimate(scen, track):
    dist, azimuth, speed, heading = _target_params(track["est"][-1])
    return dict(scen, dist=float(dist), azimuth=float(azimuth), tgt_speed=float(speed), tgt_angle=float(heading))


def tracking_errors(track):
    err = track["est"][-1] - track["truth"][-1]
    true_speed, est_speed = np.hypot(*track["truth"][-1][2:]), np.hypot(*track["est"][-1][2:])
    true_hdg = np.arctan2(track["truth"][-1][3], track["truth"][-1][2])
    est_hdg = np.arctan2(track["est"][-1][3], track["est"][-1][2])
    return {
        "position": float(np.hypot(*err[:2])),
        "velocity": float(np.hypot(*err[2:])),
        "speed": float(est_speed - true_speed),
        "heading_deg": float(np.degrees(_wrap_angle(est_hdg - true_hdg))),
        "raw_position": float(np.hypot(*(track["meas_xy"][-1] - track["truth"][-1][:2]))),
    }


def miss_against_truth(solution, scen_est, scen_true):
    alpha, phi, T = solution
    ship_vel = scen_est["ship_speed"] * np.array([np.cos(scen_est["ship_angle"]), np.sin(scen_est["ship_angle"]), 0.0])
    hit = impact_point(alpha, phi, scen_est["v0"], ship_vel, build_environment(scen_est), 3.0 * T + 60.0, scen_est["aim"][1])
    if hit is None:
        return None
    t_imp, p_imp = hit
    target = target_position(t_imp, scen_true["dist"], scen_true["tgt_speed"], scen_true["tgt_angle"], scen_true["aim"], scen_true.get("azimuth", 0.0))
    return float(p_imp[0] - target[0]), float(p_imp[1] - target[1])
