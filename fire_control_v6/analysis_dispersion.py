from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import math
import os
import numpy as np

from atmosphere_drag import drag_coefficient, speed_of_sound
from ballistics_solver import (
    altitude,
    build_environment,
    impact_point,
    ship_position,
    solve_firing_angles,
    target_position,
    trajectory_solution,
)
from config_models import (
    EARTH_RADIUS,
    FIRING_TABLE_RANGES,
    MC_SEED,
    PHASES,
    SIGMA,
    SPOTTING_SIGMA,
    SYSTEMATIC,
)
from timing_motion import pointing_errors
from tracking_ekf import _target_params, _target_state, _wrap_angle


def _shot_context(solution, scen, track, plan, motion):
    return {
        "alpha": solution[0],
        "phi": solution[1],
        "T": solution[2],
        "scen": scen,
        "track": track,
        "plan": plan,
        "motion": motion,
        "env0": build_environment(scen),
        "est_state": _target_state(plan["scen0"] if plan is not None else scen),
        "along": np.array([np.cos(scen["dist"] / EARTH_RADIUS), 0.0, -np.sin(scen["dist"] / EARTH_RADIUS)]),
        "left": np.array([0.0, 1.0, 0.0]),
    }


def _fire_shot(ctx, e, d_phi_corr=0.0, d_alpha_corr=0.0):
    alpha, phi, T, scen = ctx["alpha"], ctx["phi"], ctx["T"], ctx["scen"]
    track, plan, motion = ctx["track"], ctx["plan"], ctx["motion"]
    env0, est_state = ctx["env0"], ctx["est_state"]

    env = replace(env0, k=env0.k * (1.0 + e["drag coefficient"]), wind=env0.wind + np.array([e["wind x"], e["wind y"], 0.0]))
    ship_speed = scen["ship_speed"] + e["ship speed"]
    ship_vel = ship_speed * np.array([np.cos(scen["ship_angle"]), np.sin(scen["ship_angle"]), 0.0])

    d_alpha, d_phi = e["azimuth error"], e["elevation error"]
    if motion is not None:
        de, da = pointing_errors(e["ship roll error"], e["ship pitch error"], _wrap_angle(alpha - scen["ship_angle"]), phi)
        d_phi += de
        d_alpha += da
        h = scen["ship_angle"]
        ship_vel = ship_vel + e["deck lateral velocity"] * np.array([-np.sin(h), np.cos(h), 0.0]) + np.array([0.0, 0.0, e["deck vertical velocity"]])

    hit = impact_point(alpha + d_alpha + d_alpha_corr, phi + d_phi + d_phi_corr, scen["v0"] + e["muzzle velocity"], ship_vel, env, 3.0 * T + 60.0, scen["aim"][1])
    if hit is None:
        return None
    t_imp, p_imp = hit

    if plan is not None:
        if track is None:
            s0 = np.array(_target_params(est_state))
            s0[2] += e["target speed"]
            s0[3] += e["target heading"]
            state0 = np.array([est_state[0], est_state[1], s0[2] * np.cos(s0[3]), s0[2] * np.sin(s0[3])])
        else:
            state0 = est_state + np.array([e["target position x"], e["target position y"], e["target velocity x"], e["target velocity y"]])
        t_dep = max(sum(plan["phases"][p] + e[p] for p in PHASES), 0.0)
        ship = ship_position(t_dep, ship_speed, scen["ship_angle"])
        dist_t, az_t, spd_t, hdg_t = _target_params(np.array([state0[0] + state0[2] * t_dep - ship[0], state0[1] + state0[3] * t_dep - ship[1], state0[2], state0[3]]))
    elif track is None:
        dist_t, az_t = scen["dist"], scen.get("azimuth", 0.0)
        spd_t = scen["tgt_speed"] + e["target speed"]
        hdg_t = scen["tgt_angle"] + e["target heading"]
    else:
        dist_t, az_t, spd_t, hdg_t = _target_params(est_state + np.array([e["target position x"], e["target position y"], e["target velocity x"], e["target velocity y"]]))

    target = target_position(t_imp, dist_t, spd_t, hdg_t, scen["aim"], az_t)
    d = p_imp - target
    return float(d @ ctx["along"]), float(d @ ctx["left"])


def monte_carlo(solution, scen, n=500, seed=MC_SEED, lethal=10.0, sigma=SIGMA, track=None, plan=None, motion=None):
    rng = np.random.default_rng(seed)
    names = [nm for nm in sigma if track is None or nm not in ("target speed", "target heading")]
    draws = rng.standard_normal((n, len(names))) * np.array([sigma[nm] for nm in names])

    if track is not None:
        chol = np.linalg.cholesky(track["P"][-1] + 1e-9 * np.eye(4))
        draws = np.hstack([draws, rng.standard_normal((n, 4)) @ chol.T])
        names += ["target position x", "target position y", "target velocity x", "target velocity y"]

    if plan is not None:
        phase_sigma = np.array([plan["timing"].jitter * plan["phases"][p] for p in PHASES])
        draws = np.hstack([draws, rng.standard_normal((n, len(PHASES))) * phase_sigma])
        names += list(PHASES)

    if motion is not None:
        draws = np.hstack([draws, rng.standard_normal((n, len(motion))) * np.array(list(motion.values()))])
        names += list(motion)

    ctx = _shot_context(solution, scen, track, plan, motion)
    miss, kept = [], []
    for i, row in enumerate(draws):
        r = _fire_shot(ctx, dict(zip(names, row)))
        if r is None:
            continue
        miss.append(r)
        kept.append(i)

    if len(miss) < 2:
        return None

    miss_arr = np.array(miss)
    draws_kept = draws[kept]
    radial = np.hypot(miss_arr[:, 0], miss_arr[:, 1])

    sources = []
    for axis in range(2):
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.nan_to_num([np.corrcoef(draws_kept[:, j], miss_arr[:, axis])[0, 1] ** 2 for j in range(len(names))])
        top = np.argsort(share)[::-1][:2]
        sources.append([(names[j], float(share[j])) for j in top])

    return {
        "n": len(miss),
        "bias": miss_arr.mean(axis=0),
        "std": miss_arr.std(axis=0, ddof=1),
        "cep": float(np.median(radial)),
        "r95": float(np.percentile(radial, 95)),
        "p_hit": float(np.mean(radial <= lethal)),
        "lethal": lethal,
        "sources": sources,
        "miss": miss_arr,
    }


def adjust_fire(solution, scen, trials=150, salvos=5, rounds=3, obs_sigma=SPOTTING_SIGMA, gain=0.8, plan=None, lethal=10.0, sigma=SIGMA, systematic=SYSTEMATIC, track=None, motion=None, seed=MC_SEED + 1):
    rng = np.random.default_rng(seed)
    names = [nm for nm in sigma if track is None or nm not in ("target speed", "target heading")]
    sig = np.array([sigma[nm] for nm in names])
    frac = np.array([systematic.get(nm, 0.0) for nm in names])

    extra, extra_sig = [], []
    if plan is not None:
        extra += list(PHASES)
        extra_sig += [plan["timing"].jitter * plan["phases"][p] for p in PHASES]
    if motion is not None:
        extra += list(motion)
        extra_sig += list(motion.values())

    chol = np.linalg.cholesky(track["P"][-1] + 1e-9 * np.eye(4)) if track is not None else None
    track_names = ["target position x", "target position y", "target velocity x", "target velocity y"]
    ctx = _shot_context(solution, scen, track, plan, motion)

    def errors(common, per_round):
        e = dict(zip(names, sig * (np.sqrt(frac) * common[: len(names)] + np.sqrt(1.0 - frac) * per_round[: len(names)])))
        e.update(zip(extra, np.array(extra_sig) * per_round[len(names) : len(names) + len(extra)]))
        if track is not None:
            e.update(zip(track_names, chol @ common[len(names) : len(names) + 4]))
        return e

    n_cols = len(names) + len(extra)
    zero = errors(np.zeros(n_cols + 4), np.zeros(n_cols))
    step = 2e-4
    base_shot = _fire_shot(ctx, zero)
    phi_shot = _fire_shot(ctx, zero, d_phi_corr=step)
    alpha_shot = _fire_shot(ctx, zero, d_alpha_corr=step)
    if base_shot is None or phi_shot is None or alpha_shot is None:
        return None
base = np.array(base_shot, dtype=float)
d_phi = (np.array(phi_shot, dtype=float) - base) / step
d_alpha = (np.array(alpha_shot, dtype=float) - base) / step
jac = np.column_stack([d_phi, d_alpha])

shots = np.full((trials, salvos, rounds, 2), np.nan)
for tr in range(trials):
        common = rng.standard_normal(n_cols + 4)
        corr = np.zeros(2)
        for sv in range(salvos):
            seen = []
            for rd in range(rounds):
                r = _fire_shot(ctx, errors(common, rng.standard_normal(n_cols)), d_phi_corr=corr[0], d_alpha_corr=corr[1])
                if r is None:
                    continue
                shots[tr, sv, rd] = r
                seen.append(np.array(r) + rng.normal(0.0, obs_sigma, 2))
            if seen:
                corr += np.linalg.solve(jac, -gain * np.mean(seen, axis=0))
                out = {"salvos": salvos, "rounds": rounds, "trials": trials, "lethal": lethal, "obs_sigma": obs_sigma, "gain": gain, "cep": [], "r95": [], "p_hit": [], "p_any": [], "bias": []}
    for sv in range(salvos):
        m = shots[:, sv].reshape(-1, 2)
        ok = ~np.isnan(m[:, 0])
        radial = np.hypot(m[ok, 0], m[ok, 1])
        hits = np.hypot(shots[:, sv, :, 0], shots[:, sv, :, 1]) <= lethal
        out["cep"].append(float(np.median(radial)))
        out["r95"].append(float(np.percentile(radial, 95)))
        out["p_hit"].append(float(np.mean(radial <= lethal)))
        out["p_any"].append(float(np.mean(hits.any(axis=1))))
        out["bias"].append(m[ok].mean(axis=0))
    return out


def ablation_study(solution, scen, motion_stats=None):
    alpha, phi, T = solution
    env_full = build_environment(scen)
    ship_vel = scen["ship_speed"] * np.array([np.cos(scen["ship_angle"]), np.sin(scen["ship_angle"]), 0.0])
    cd_frozen = drag_coefficient(scen["v0"] / speed_of_sound(0.0))

    cases = [
        ("Full model (check)", {}),
        ("Air drag", dict(k=0.0)),
        ("Air-density variation", dict(density_model="constant")),
        ("Mach-dependent drag", dict(cd_const=cd_frozen)),
        ("Wind", dict(wind=np.zeros(3))),
        ("Wind variation with altitude", dict(wind_shear=0.0, wind_veer=0.0)),
        ("Coriolis force", dict(omega=np.zeros(3))),
        ("Earth curvature", dict(curvature=False)),
        ("Gravity decrease with altitude", dict(gravity_decay=False)),
    ]

    jobs = [(label, change, alpha, phi, ship_vel) for label, change in cases]
    if motion_stats is not None:
        de, da = pointing_errors(motion_stats["roll"], motion_stats["pitch"], _wrap_angle(alpha - scen["ship_angle"]), phi)
        h = scen["ship_angle"]
        deck_v = motion_stats["v_lateral"] * np.array([-np.sin(h), np.cos(h), 0.0]) + np.array([0.0, 0.0, motion_stats["v_vertical"]])
        jobs.append(("Ship roll and pitch, no stabilisation (1 sigma)", {}, alpha + da, phi + de, ship_vel))
        jobs.append(("Deck velocity, not compensated (1 sigma)", {}, alpha, phi, ship_vel + deck_v))

    rows = []
    for label, change, a, p, v in jobs:
        hit = impact_point(a, p, scen["v0"], v, replace(env_full, **change), 3.0 * T + 60.0, scen["aim"][1])
        if hit is None:
            rows.append((label, np.nan, np.nan))
            continue
        t_imp, p_imp = hit
        target = target_position(t_imp, scen["dist"], scen["tgt_speed"], scen["tgt_angle"], scen["aim"], scen.get("azimuth", 0.0))
        rows.append((label, float(p_imp[0] - target[0]), float(p_imp[1] - target[1])))
    return rows


def trajectory_summary(solution, scen):
    alpha, phi, T = solution
    ship_vel = scen["ship_speed"] * np.array([np.cos(scen["ship_angle"]), np.sin(scen["ship_angle"]), 0.0])
    sol = trajectory_solution(alpha, phi, T, scen["v0"], ship_vel, build_environment(scen))
    y = sol(np.linspace(0.0, T, 400))
    height = altitude(y[:3])
    p_end = y[:3, -1] + np.array([0.0, 0.0, EARTH_RADIUS])
    up = p_end / np.linalg.norm(p_end)
    v_end = y[3:, -1]
    v_up = float(v_end @ up)
    v_flat = math.sqrt(max(float(v_end @ v_end) - v_up ** 2, 0.0))
    return {
        "elevation": math.degrees(phi),
        "azimuth": math.degrees(alpha),
        "tof": T,
        "apex": float(height.max()),
        "v_impact": float(np.linalg.norm(v_end)),
        "fall_angle": math.degrees(math.atan2(-v_up, v_flat)),
        "mach": float(np.linalg.norm(v_end) / speed_of_sound(float(height[-1]))),
    }


def _table_row(job):
    scen, dist = job
    sc = dict(scen, dist=float(dist))
    out = solve_firing_angles(**sc)
    row = {"range": float(dist), "LOW": None, "HIGH": None}
    if out is not None:
        for name, r in zip(("LOW", "HIGH"), out[0]):
            if r is not None:
                row[name] = trajectory_summary(tuple(r[0]), sc)
    return row


def firing_table(scen, ranges=FIRING_TABLE_RANGES, workers=None):
    jobs = [(scen, d) for d in ranges]
    workers = min(workers or os.cpu_count() or 1, len(jobs))
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(_table_row, jobs))
        except Exception:
            pass
    return [_table_row(job) for job in jobs]


def save_firing_table_csv(rows, filename="firing_table.csv"):
    fields = ["elevation_deg", "azimuth_deg", "tof_s", "apex_m", "impact_speed_ms", "fall_angle_deg", "impact_mach"]
    keys = ["elevation", "azimuth", "tof", "apex", "v_impact", "fall_angle", "mach"]
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["range_m"] + [f"{n.lower()}_{c}" for n in ("LOW", "HIGH") for c in fields])
        for row in rows:
            values = [row["range"]]
            for name in ("LOW", "HIGH"):
                s = row[name]
                values += [f"{s[k]:.4f}" if s else "" for k in keys]
            writer.writerow(values)
