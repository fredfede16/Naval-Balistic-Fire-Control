"""Independent numerical, physical, and estimator validation suite."""
import math
import numpy as np
from scipy.integrate import solve_ivp

from atmosphere_drag import (
    _isa_state,
    density_ratio,
    drag_coefficient,
    drag_coefficient_k,
    gravity_at_altitude,
    gravity_at_latitude,
    speed_of_sound,
)
from ballistics_solver import (
    earth_rotation_vector,
    equations_of_motion,
    final_position,
    solve_firing_angles,
    trajectory_solution,
)
from config_models import Environment, SHIP_FREMM, SeaState
from timing_motion import ShipMotion, pointing_errors
from tracking_ekf import extended_kalman_filter, simulate_radar


def validate_vacuum_parabola(v0=600.0, elev_deg=35.0, g0=9.80665):
    """Compare numerical DOP853 vacuum trajectory against exact closed-form kinematics."""
    phi = math.radians(elev_deg)
    t_flight = 2.0 * v0 * math.sin(phi) / g0
    exact_range = (v0 ** 2) * math.sin(2.0 * phi) / g0
    exact_apex = ((v0 * math.sin(phi)) ** 2) / (2.0 * g0)

    env = Environment(
        k=0.0,
        g0=g0,
        wind=np.zeros(3),
        omega=np.zeros(3),
        curvature=False,
        gravity_decay=False,
    )
    pos_end = final_position(0.0, phi, t_flight, v0, np.zeros(3), env, rtol=1e-11)
    sol = trajectory_solution(0.0, phi, t_flight, v0, np.zeros(3), env)
    zs = sol(np.linspace(0.0, t_flight, 2000))[2]
    num_apex = float(np.max(zs))

    return {
        "exact_range_m": exact_range,
        "num_range_m": float(pos_end[0]),
        "range_err_m": abs(float(pos_end[0]) - exact_range),
        "exact_apex_m": exact_apex,
        "num_apex_m": num_apex,
        "apex_err_m": abs(num_apex - exact_apex),
        "z_end_m": float(pos_end[2]),
    }


def validate_isa_hydrostatic_and_mach():
    """Verify ISA density/sound speed monotonicity and transonic G7 peak."""
    altitudes = [0.0, 5000.0, 11000.0, 15000.0, 25000.0]
    ratios = [density_ratio(h) for h in altitudes]
    sounds = [speed_of_sound(h) for h in altitudes]
    t_11, p_11 = _isa_state(11000.0)
    return {
        "monotone_density_drop": all(ratios[i] > ratios[i + 1] for i in range(len(ratios) - 1)),
        "sea_level_density_ratio": ratios[0],
        "sea_level_sound_ms": sounds[0],
        "tropopause_temp_k": t_11,
        "tropopause_pressure_pa": p_11,
        "g7_transonic_peak_cd": max(drag_coefficient(m) for m in np.linspace(0.7, 1.3, 121)),
    }


def validate_integrator_convergence(alpha=0.0, phi=math.radians(28.0), T=25.0, v0=808.0):
    """Compare DOP853 at several tolerances against a tight-tolerance reference trajectory."""
    env = Environment(
        k=drag_coefficient_k(30.7, 0.127, 0.915),
        g0=gravity_at_latitude(43.5),
        wind=np.array([4.0, -2.0, 0.0]),
        omega=earth_rotation_vector(43.5, 0.0),
    )
    direction = np.array([math.cos(phi) * math.cos(alpha), math.cos(phi) * math.sin(alpha), math.sin(phi)])
    state0 = np.concatenate(([0.0, 0.0, 0.0], v0 * direction))

    ref_sol = solve_ivp(equations_of_motion, (0.0, T), state0, args=(env,), method="DOP853", rtol=1e-13, atol=1e-13)
    ref_pos = ref_sol.y[:3, -1]

    rows = []
    for rtol in (1e-4, 1e-6, 1e-8, 1e-10):
        pos = final_position(alpha, phi, T, v0, np.zeros(3), env, rtol=rtol)
        rows.append({
            "rtol": rtol,
            "pos_err_m": float(np.linalg.norm(pos - ref_pos)),
        })
    return rows


def validate_solver_closure(dist=12000.0, v0=808.0):
    """Check that solved LOW and HIGH firing solutions close the boundary residual."""
    scen = dict(
        v0=v0,
        dist=dist,
        tgt_speed=10.0,
        tgt_angle=math.radians(70.0),
        ship_speed=6.0,
        ship_angle=math.radians(15.0),
        k=drag_coefficient_k(30.7, 0.127, 0.915),
        lat=43.5,
        bearing=math.radians(30.0),
        wind_speed=5.0,
        wind_angle=math.radians(-40.0),
        aim=(0.0, 0.0),
        azimuth=0.0,
    )
    out = solve_firing_angles(**scen)
    assert out is not None, "Expected firing angle solutions"
    results, _ = out
    checks = {}
    for name, item in zip(("LOW", "HIGH"), results):
        assert item is not None, f"Expected {name} solution"
        sol_vec, miss_norm = item
        env = Environment(
            scen["k"],
            gravity_at_latitude(scen["lat"]),
            scen["wind_speed"] * np.array([math.cos(scen["wind_angle"]), math.sin(scen["wind_angle"]), 0.0]),
            earth_rotation_vector(scen["lat"], scen["bearing"]),
        )
        ship_vel = scen["ship_speed"] * np.array([math.cos(scen["ship_angle"]), math.sin(scen["ship_angle"]), 0.0])
        end_pos = final_position(float(sol_vec[0]), float(sol_vec[1]), float(sol_vec[2]), v0, ship_vel, env, rtol=1e-10)
        grav_h_check = gravity_at_altitude(gravity_at_latitude(scen["lat"]), 10000.0)
        checks[name] = {
            "residual_m": float(miss_norm),
            "end_z_m": float(end_pos[2]),
            "tof_s": float(sol_vec[2]),
            "g_10km_ms2": float(grav_h_check),
        }
    return checks


def validate_ekf_consistency_nees(n_trials=30, duration=20.0, seed=42):
    """Validate EKF consistency using Normalized Estimation Error Squared (NEES)."""
    scen = dict(
        v0=808.0,
        dist=11000.0,
        tgt_speed=12.0,
        tgt_angle=math.radians(120.0),
        ship_speed=5.0,
        ship_angle=math.radians(10.0),
        k=drag_coefficient_k(30.7, 0.127, 0.915),
        lat=43.5,
        bearing=math.radians(25.0),
        wind_speed=4.0,
        wind_angle=math.radians(20.0),
        azimuth=math.radians(15.0),
    )
    rng = np.random.default_rng(seed)
    nees_values = []
    final_pos_errors = []

    px0 = scen["dist"] * math.cos(scen["azimuth"])
    py0 = scen["dist"] * math.sin(scen["azimuth"])
    vx0 = scen["tgt_speed"] * math.cos(scen["tgt_angle"])
    vy0 = scen["tgt_speed"] * math.sin(scen["tgt_angle"])

    for _ in range(n_trials):
        meas = simulate_radar(scen, duration, rng, timetag_sigma=0.0)
        xs, Ps = extended_kalman_filter(meas, maneuver_sigma=0.05)
        t_end = meas["times"][-1]
        truth_end = np.array([px0 + vx0 * t_end, py0 + vy0 * t_end, vx0, vy0])
        err = xs[-1] - truth_end
        nees = float(err.T @ np.linalg.solve(Ps[-1] + 1e-9 * np.eye(4), err))
        nees_values.append(nees)
        final_pos_errors.append(float(math.hypot(err[0], err[1])))

    mean_nees = float(np.mean(nees_values))
    return {
        "n_trials": n_trials,
        "mean_nees": mean_nees,
        "expected_dim": 4.0,
        "mean_final_pos_err_m": float(np.mean(final_pos_errors)),
    }


def validate_conservation_and_symmetry(v0=750.0, elev_deg=40.0, g0=9.80665):
    """Validate mechanical energy conservation in vacuum and lateral reflection symmetry."""
    phi = math.radians(elev_deg)
    t_apex = v0 * math.sin(phi) / g0
    env_vac = Environment(
        k=0.0,
        g0=g0,
        wind=np.zeros(3),
        omega=np.zeros(3),
        curvature=False,
        gravity_decay=False,
    )
    sol = trajectory_solution(0.0, phi, t_apex, v0, np.zeros(3), env_vac)
    y0 = sol(0.0)
    y_apex = sol(t_apex)

    e0 = 0.5 * float(np.sum(y0[3:] ** 2)) + g0 * float(y0[2])
    e_apex = 0.5 * float(np.sum(y_apex[3:] ** 2)) + g0 * float(y_apex[2])

    env_sym = Environment(
        k=drag_coefficient_k(30.7, 0.127, 0.915),
        g0=g0,
        wind=np.array([0.0, 0.0, 0.0]),
        omega=np.array([0.0, 0.0, 0.0]),
        curvature=True,
        gravity_decay=True,
    )
    p_left = final_position(math.radians(12.0), phi, 15.0, v0, np.zeros(3), env_sym, rtol=1e-10)
    p_right = final_position(math.radians(-12.0), phi, 15.0, v0, np.zeros(3), env_sym, rtol=1e-10)

    return {
        "energy_rel_err": abs(e_apex - e0) / e0,
        "apex_vz_ms": float(y_apex[5]),
        "x_sym_diff_m": abs(float(p_left[0]) - float(p_right[0])),
        "z_sym_diff_m": abs(float(p_left[2]) - float(p_right[2])),
        "y_antisym_sum_m": abs(float(p_left[1]) + float(p_right[1])),
    }


def validate_ship_motion_and_pointing(hs=2.5, tp=8.0, ship_speed=8.0):
    """Validate calm-sea zero motion, positive RMS statistics in waves, and pointing error sign."""
    calm = ShipMotion(SHIP_FREMM, SeaState(hs=0.0, tp=tp, wave_from=60.0, seed=11), ship_speed=ship_speed).stats()
    active = ShipMotion(SHIP_FREMM, SeaState(hs=hs, tp=tp, wave_from=60.0, seed=11), ship_speed=ship_speed).stats()

    zero_de, zero_da = pointing_errors(0.0, 0.0, math.radians(30.0), math.radians(20.0))
    pitch_de, _ = pointing_errors(0.0, math.radians(1.0), 0.0, math.radians(25.0))

    return {
        "calm_max_stat": max(calm.values()),
        "active_roll_rms_rad": active["roll"],
        "active_pitch_rms_rad": active["pitch"],
        "active_heave_rms_m": active["heave"],
        "zero_pointing_err": max(abs(zero_de), abs(zero_da)),
        "bow_pitch_elev_err_rad": pitch_de,
    }
