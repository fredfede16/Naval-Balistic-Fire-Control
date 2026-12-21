from dataclasses import replace
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

from atmosphere_drag import (
    density_ratio,
    drag_coefficient,
    gravity_at_altitude,
    gravity_at_latitude,
    speed_of_sound,
    wind_at,
)
from config_models import EARTH_OMEGA, EARTH_RADIUS, Environment


def earth_rotation_vector(lat_deg, bearing):
    lat = np.radians(lat_deg)
    return EARTH_OMEGA * np.array([
        np.cos(lat) * np.cos(bearing),
        np.cos(lat) * np.sin(bearing),
        np.sin(lat),
    ])


def equations_of_motion(t, state, env):
    x, y, z, vx, vy, vz = state
    if env.curvature:
        zc = z + EARTH_RADIUS
        r = math.sqrt(x * x + y * y + zc * zc)
        ux, uy, uz = x / r, y / r, zc / r
        h = r - EARTH_RADIUS
    else:
        ux, uy, uz = 0.0, 0.0, 1.0
        h = z

    w0x, w0y, w0z = wind_at(env, h)
    w_up = w0x * ux + w0y * uy + w0z * uz
    rx = vx - (w0x - w_up * ux)
    ry = vy - (w0y - w_up * uy)
    rz = vz - (w0z - w_up * uz)
    speed = math.sqrt(rx * rx + ry * ry + rz * rz)

    rho = density_ratio(h) if env.density_model == "isa" else 1.0
    cd = (
        env.cd_const
        if env.cd_const is not None
        else drag_coefficient(speed / speed_of_sound(h))
    )
    c = -env.k * rho * cd * speed
    g = gravity_at_altitude(env.g0, h) if env.gravity_decay else env.g0

    ox, oy, oz = env.omega
    ax = c * rx - g * ux - 2.0 * (oy * vz - oz * vy)
    ay = c * ry - g * uy - 2.0 * (oz * vx - ox * vz)
    az = c * rz - g * uz - 2.0 * (ox * vy - oy * vx)
    return [vx, vy, vz, ax, ay, az]


def final_position(alpha, phi, T, v0, ship_vel, env, rtol=1e-9):
    direction = np.array([
        np.cos(phi) * np.cos(alpha),
        np.cos(phi) * np.sin(alpha),
        np.sin(phi),
    ])
    state0 = np.concatenate(([0.0, 0.0, env.muzzle_height], ship_vel + v0 * direction))
    sol = solve_ivp(
        equations_of_motion,
        (0.0, T),
        state0,
        args=(env,),
        method="DOP853",
        rtol=rtol,
        atol=rtol,
    )
    return sol.y[:3, -1]


def trajectory_solution(alpha, phi, T, v0, ship_vel, env):
    direction = np.array([
        np.cos(phi) * np.cos(alpha),
        np.cos(phi) * np.sin(alpha),
        np.sin(phi),
    ])
    state0 = np.concatenate(([0.0, 0.0, env.muzzle_height], ship_vel + v0 * direction))
    return solve_ivp(
        equations_of_motion,
        (0.0, T),
        state0,
        args=(env,),
        method="DOP853",
        rtol=1e-8,
        atol=1e-8,
        dense_output=True,
    ).sol


def impact_point(alpha, phi, v0, ship_vel, env, t_max, h_aim=0.0):
    direction = np.array([
        np.cos(phi) * np.cos(alpha),
        np.cos(phi) * np.sin(alpha),
        np.sin(phi),
    ])
    state0 = np.concatenate(([0.0, 0.0, env.muzzle_height], ship_vel + v0 * direction))

    def hits_water(t, state, env):
        if not env.curvature:
            return state[2] - h_aim
        r = np.linalg.norm(state[:3] + np.array([0.0, 0.0, EARTH_RADIUS]))
        return r - EARTH_RADIUS - h_aim

    hits_water.terminal = True
    hits_water.direction = -1

    sol = solve_ivp(
        equations_of_motion,
        (0.0, t_max),
        state0,
        args=(env,),
        method="DOP853",
        rtol=1e-7,
        atol=1e-6,
        events=hits_water,
    )
    if sol.t_events[0].size == 0:
        return None
    return sol.t_events[0][0], sol.y_events[0][0][:3]


def ship_position(t, ship_speed, ship_angle):
    w = ship_speed * t / EARTH_RADIUS
    heading = np.array([np.cos(ship_angle), np.sin(ship_angle), 0.0])
    p = EARTH_RADIUS * (np.array([0.0, 0.0, -1.0]) * np.cos(w) + heading * np.sin(w))
    return p - np.array([0.0, 0.0, EARTH_RADIUS])


def altitude(p):
    return np.linalg.norm(p + np.array([[0.0], [0.0], [EARTH_RADIUS]]), axis=0) - EARTH_RADIUS


def target_position(t, dist, tgt_speed, tgt_angle, aim=(0.0, 0.0), azimuth=0.0):
    theta = dist / EARTH_RADIUS
    u0 = np.array([
        np.sin(theta) * np.cos(azimuth),
        np.sin(theta) * np.sin(azimuth),
        np.cos(theta),
    ])
    along = np.array([1.0, 0.0, 0.0]) - u0[0] * u0
    along /= np.linalg.norm(along)
    left = np.cross(u0, along)
    heading = np.cos(tgt_angle) * along + np.sin(tgt_angle) * left
    w = tgt_speed * t / EARTH_RADIUS
    up = u0 * np.cos(w) + heading * np.sin(w)
    forward = -u0 * np.sin(w) + heading * np.cos(w)
    p = EARTH_RADIUS * up + aim[0] * forward + aim[1] * up
    return p - np.array([0.0, 0.0, EARTH_RADIUS])


def residual(x, v0, dist, tgt_speed, tgt_angle, ship_vel, env, aim=(0.0, 0.0), azimuth=0.0):
    alpha, phi, T = x
    projectile = final_position(alpha, phi, T, v0, ship_vel, env)
    return projectile - target_position(T, dist, tgt_speed, tgt_angle, aim, azimuth)


def vacuum_solutions(v0, target_pos, target_vel, ship_vel, g0):
    w = target_vel - ship_vel

    def f(phi):
        T = 2.0 * v0 * np.sin(phi) / g0
        return float(np.sum((target_pos + w * T) ** 2) - ((v0 * np.cos(phi) * T) ** 2))

    phis = np.radians(np.linspace(0.05, 89.95, 3000))
    vals = np.array([f(p) for p in phis])
    guesses = []
    for i in range(len(phis) - 1):
        if vals[i] * vals[i + 1] < 0.0:
            phi = float(brentq(f, phis[i], phis[i + 1]))
            T = 2.0 * v0 * np.sin(phi) / g0
            D = target_pos + w * T
            guesses.append((float(np.arctan2(D[1], D[0])), phi, T))
    return guesses


def build_environment(scen):
    wind = scen["wind_speed"] * np.array([np.cos(scen["wind_angle"]), np.sin(scen["wind_angle"]), 0.0])
    return Environment(
        scen["k"],
        gravity_at_latitude(scen["lat"]),
        wind,
        earth_rotation_vector(scen["lat"], scen["bearing"]),
        wind_shear=scen.get("wind_shear", 0.0),
        wind_veer=scen.get("wind_veer", 0.0),
        muzzle_height=scen.get("muzzle_height", 0.0),
    )


def solve_firing_angles(
    v0,
    dist,
    tgt_speed,
    tgt_angle,
    ship_speed,
    ship_angle,
    k,
    lat,
    bearing,
    wind_speed,
    wind_angle,
    aim=(0.0, 0.0),
    azimuth=0.0,
    wind_shear=0.0,
    wind_veer=0.0,
    steps=6,
    only=None,
    muzzle_height=0.0,
):
    g0 = gravity_at_latitude(lat)
    ship_vel = ship_speed * np.array([np.cos(ship_angle), np.sin(ship_angle), 0.0])
    wind = wind_speed * np.array([np.cos(wind_angle), np.sin(wind_angle), 0.0])
    env_full = Environment(
        k,
        g0,
        wind,
        earth_rotation_vector(lat, bearing),
        wind_shear=wind_shear,
        wind_veer=wind_veer,
        muzzle_height=muzzle_height,
    )

    flat_pos = (dist + aim[0]) * np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    flat_vel = tgt_speed * np.array([np.cos(tgt_angle), np.sin(tgt_angle), 0.0])
    guesses = vacuum_solutions(v0, flat_pos, flat_vel, ship_vel, g0)
    if len(guesses) < 2:
        return None

    results = []
    for name, guess in (("LOW", guesses[0]), ("HIGH", guesses[-1])):
        if only is not None and name != only:
            results.append(None)
            continue
        x = np.array(guess, dtype=float)
        converged = True
        for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
            env = replace(env_full, k=k * s, wind=wind * s, omega=env_full.omega * s)
            x, info, ier, _ = fsolve(
                residual,
                x,
                args=(v0, dist, tgt_speed, tgt_angle, ship_vel, env, aim, azimuth),
                full_output=True,
                xtol=1e-9,
            )
            if np.linalg.norm(info["fvec"]) > 1.0:
                converged = False
                break
        miss = float(
            np.linalg.norm(
                residual(x, v0, dist, tgt_speed, tgt_angle, ship_vel, env_full, aim, azimuth)
            )
        ) if converged else math.inf
        results.append((x, miss) if converged and miss < 0.5 else None)
    return results, g0
