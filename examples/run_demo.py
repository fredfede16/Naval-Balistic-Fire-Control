import math
from atmosphere_drag import drag_coefficient_k
from ballistics_solver import solve_firing_angles
from analysis_dispersion import monte_carlo
from validation_suite import (
    validate_vacuum_parabola,
    validate_isa_hydrostatic_and_mach,
    validate_ekf_consistency_nees,
)

def main():
    print("Vacuum parabola check:", validate_vacuum_parabola())
    print("ISA & G7 check:", validate_isa_hydrostatic_and_mach())
    print("EKF NEES check:", validate_ekf_consistency_nees(n_trials=25))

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
    low_sol, low_miss = sols[0]
    print(f"LOW solution -> az={math.degrees(low_sol[0]):.3f} deg, elev={math.degrees(low_sol[1]):.3f} deg, tof={low_sol[2]:.3f} s, miss={low_miss:.4f} m")

    mc = monte_carlo((low_sol[0], low_sol[1], low_sol[2]), scen, n=200, seed=12345)
    if mc is not None:
        print(f"Monte Carlo -> CEP={mc['cep']:.2f} m, R95={mc['r95']:.2f} m, p_hit={mc['p_hit']:.3f}")

if __name__ == "__main__":
    main()
