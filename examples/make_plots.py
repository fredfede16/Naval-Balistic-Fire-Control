import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from atmosphere_drag import drag_coefficient_k
from ballistics_solver import build_environment, solve_firing_angles, trajectory_solution, altitude
from analysis_dispersion import monte_carlo


def main():
    out_dir = Path(__file__).resolve().parent.parent / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    scen = dict(
        v0=808.0,
        dist=12000.0,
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

    sols, _ = solve_firing_angles(**scen)
    if sols is None:
        raise RuntimeError("No firing solutions found for scenario.")

    env = build_environment(scen)
    ship_vel = scen["ship_speed"] * np.array([
        math.cos(scen["ship_angle"]),
        math.sin(scen["ship_angle"]),
        0.0,
    ])

    # 1. Trajectories (LOW vs HIGH)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, item in zip(("LOW", "HIGH"), sols):
        if item is None:
            continue
        (alpha, phi, tof), _ = item
        sol = trajectory_solution(alpha, phi, tof, scen["v0"], ship_vel, env)
        ts = np.linspace(0.0, tof, 300)
        pts = sol(ts)[:3]
        downrange_km = np.hypot(pts[0], pts[1]) / 1000.0
        alt_km = altitude(pts) / 1000.0
        ax.plot(downrange_km, alt_km, label=f"{label} (elev={math.degrees(phi):.1f} deg, tof={tof:.1f} s)")

    ax.set_xlabel("Downrange (km)")
    ax.set_ylabel("Altitude (km)")
    ax.set_title("Simulated Trajectories (LOW vs HIGH)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "trajectories.png", dpi=150)
    plt.close(fig)

    # 2. Monte Carlo impact dispersion (LOW solution)
    low_sol = sols[0]
    if low_sol is not None:
        mc = monte_carlo(tuple(low_sol[0]), scen, n=300, seed=12345)
        if mc is not None:
            miss = mc["miss"]
            fig, ax = plt.subplots(figsize=(5.5, 5.0))
            ax.scatter(miss[:, 1], miss[:, 0], s=14, alpha=0.7, label="Shots")
            cep_circle = plt.Circle((0.0, 0.0), mc["cep"], color="C1", fill=False, linestyle="--", label=f"CEP ({mc['cep']:.1f} m)")
            r95_circle = plt.Circle((0.0, 0.0), mc["r95"], color="C2", fill=False, linestyle=":", label=f"R95 ({mc['r95']:.1f} m)")
            ax.add_patch(cep_circle)
            ax.add_patch(r95_circle)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("Cross-range error (m)")
            ax.set_ylabel("Downrange error (m)")
            ax.set_title(f"Monte Carlo Dispersion (n={mc['n']}, p_hit={mc['p_hit']:.2f})")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / "monte_carlo.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
