from validation_suite import (
    validate_conservation_and_symmetry,
    validate_ship_motion_and_pointing,
    validate_ekf_consistency_nees,
    validate_integrator_convergence,
    validate_isa_hydrostatic_and_mach,
    validate_solver_closure,
    validate_vacuum_parabola,
)


def test_vacuum_parabola_accuracy():
    res = validate_vacuum_parabola()
    assert res["range_err_m"] < 1e-4
    assert res["apex_err_m"] < 5e-3
    assert abs(res["z_end_m"]) < 1e-4


def test_isa_and_g7_properties():
    res = validate_isa_hydrostatic_and_mach()
    assert res["monotone_density_drop"] is True
    assert abs(res["sea_level_density_ratio"] - 1.0) < 1e-9
    assert 339.5 < res["sea_level_sound_ms"] < 341.0
    assert abs(res["tropopause_temp_k"] - 216.65) < 1e-6
    assert res["g7_transonic_peak_cd"] > 0.39


def test_integrator_convergence_monotone_for_coarse_to_fine():
    rows = validate_integrator_convergence()
    assert len(rows) == 4
    assert rows[0]["pos_err_m"] > rows[2]["pos_err_m"]
    assert rows[3]["pos_err_m"] < 1.1e-4


def test_solver_closure_low_and_high():
    checks = validate_solver_closure()
    assert checks["LOW"]["residual_m"] < 0.05
    assert checks["HIGH"]["residual_m"] < 0.05
    assert checks["HIGH"]["tof_s"] > checks["LOW"]["tof_s"]


def test_ekf_nees_consistency():
    res = validate_ekf_consistency_nees(n_trials=25, duration=20.0, seed=42)
    assert 1.0 < res["mean_nees"] < 10.0
    assert res["mean_final_pos_err_m"] < 40.0


def test_conservation_and_symmetry():
    res = validate_conservation_and_symmetry()
    assert res["energy_rel_err"] < 1e-11
    assert abs(res["apex_vz_ms"]) < 1e-8
    assert res["x_sym_diff_m"] < 1e-7
    assert res["z_sym_diff_m"] < 1e-7
    assert res["y_antisym_sum_m"] < 1e-7


def test_ship_motion_and_pointing():
    res = validate_ship_motion_and_pointing()
    assert res["calm_max_stat"] == 0.0
    assert res["active_roll_rms_rad"] > 0.0
    assert res["active_pitch_rms_rad"] > 0.0
    assert res["active_heave_rms_m"] > 0.0
    assert res["zero_pointing_err"] == 0.0
    assert abs(res["bow_pitch_elev_err_rad"] - 0.017453292519943295) < 1e-12
