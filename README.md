# Naval Fire Control & Ballistics Simulation Suite (`fire_control_v6`)

Modular Python numerical suite for **naval fire control**, **3D exterior ballistics**, **target tracking via Extended Kalman Filter (EKF)**, **platform dynamics and wave-induced ship motion**, **Monte Carlo dispersion analysis**, **salvo spotting / fire adjustment**, and **formal verification via physical, numerical, and statistical validation checks**.

Designed with an emphasis on **analytical baselines**, **numerical convergence**, **statistical calibration**, and **reproducible experimentation**, this repository demonstrates how classical mechanics, estimation theory, and stochastic simulation combine in a real-time-inspired engineering workflow.

---

## Key Highlights & Engineering Approach

- **Physics-first modeling**: integrates 3D equations of motion with `scipy.integrate.solve_ivp` (`DOP853`), incorporating Earth curvature, altitude- and latitude-dependent gravity, Coriolis acceleration, ISA atmosphere and G7 drag, wind shear/veer, and platform/target motion.
- **Nonlinear root-finding with continuation**: computes vacuum ballistic guesses and solves for **LOW** and **HIGH** elevation branches using homotopy continuation (`fsolve` over a continuation factor `s` scaling aerodynamic, wind, and Coriolis effects).
- **State estimation & ship-motion coupling**: models noisy polar radar observations (range, bearing, optional time-tag error), planar **EKF** tracking (`[px, py, vx, vy]`), wave-induced vessel dynamics (`ShipMotion`), and attitude-induced pointing errors.
- **Stochastic evaluation & salvo correction**: quantifies dispersion (`CEP`, `R95`, `p_hit`, `p_any`, `bias`), variance/correlation attribution across error sources, salvo spotting adjustments (`adjust_fire`), and ablation studies (`ablation_study`).
- **Independent verification**: validates the solver and estimators against analytical limits, energy conservation, lateral symmetry, ODE tolerance convergence, boundary-value closure, and EKF **NEES** consistency.

---

## 1. Architectural Overview

The package separates configuration, atmospheric/ballistic physics, state estimation, timing/naval dynamics, probabilistic analysis, and validation into clear modules:

- **Configuration and models (`config_models.py`)**: defines physical constants (`EARTH_RADIUS`, `EARTH_OMEGA`, `GRAVITY`), ballistic, radar, and timing parameters, reference profiles (`GUN_127_64` for the 127/64 LW naval gun and `SHIP_FREMM` for the FREMM GP platform), and the `Environment`, `Timing`, and `SeaState` data structures.
- **Atmosphere, gravity, and aerodynamic drag (`atmosphere_drag.py`)**: implements the multi-layer **ISA** atmosphere model up to `86 km` (`_isa_state`, `density_ratio`, `speed_of_sound`), latitude- and altitude-dependent gravity (`gravity_at_latitude`, `gravity_at_altitude`), the **G7** standard drag curve interpolated with `PchipInterpolator` (`drag_coefficient`, `ballistic_coefficient`, `drag_coefficient_k`), and a wind profile with shear and veer (`wind_at`).
- **3D ballistics solver (`ballistics_solver.py`)**: integrates the equations of motion with `scipy.integrate.solve_ivp` (`DOP853`), accounting for Earth curvature, gravity decay with altitude, Coriolis acceleration, wind aloft, and ship velocity (`equations_of_motion`, `final_position`, `trajectory_solution`, `impact_point`). Computes vacuum guesses (`vacuum_solutions`) and solves for **LOW** and **HIGH** firing angles via homotopy continuation (`fsolve` over a continuation factor `s` scaling drag, wind, and Coriolis) in `solve_firing_angles`.
- **Radar tracking and EKF (`tracking_ekf.py`)**: simulates noisy polar radar observations in range and bearing with optional time-tag error (`simulate_radar`) and runs an Extended Kalman Filter (`extended_kalman_filter`) on planar state `[px, py, vx, vy]`, including tracking error metrics (`tracking_errors`) and truth miss evaluation (`miss_against_truth`).
- **Timing chain, ship motion, and pointing (`timing_motion.py`)**: computes slew and reaction times (`slew_time`, `launch_phases`) and iterates future intercept timing (`solve_with_delays`). Models wave spectrum and dynamic vessel response (`ShipMotion` for roll, pitch, heave, and muzzle motion), attitude-induced pointing errors (`pointing_errors`), stabilisation residuals (`stabilisation_residuals`), and mount travel limits (`mount_limit_problem`).
- **Dispersion, fire adjustment, and firing tables (`analysis_dispersion.py`)**: runs **Monte Carlo** simulations (`monte_carlo`) reporting bias, standard deviation, CEP, R95, hit probability (`p_hit`), and variance/correlation attribution across error sources; simulates salvo fire adjustment (`adjust_fire`) with systematic/random error decomposition; provides ablation studies (`ablation_study`) and CSV firing table generation (`firing_table`, `save_firing_table_csv`).
- **Validation suite (`validation_suite.py` & `tests/test_validation_suite.py`)**: provides 7 independent validation routines and automated `pytest` checks.
- **Compatibility facade (`fire_control.py`)**: re-exports core package symbols from a single entry point.

---

## 2. Simulation Results & Visual Diagnostics

The plots below illustrate the ballistic behavior and probabilistic dispersion generated by the suite via `examples/make_plots.py`.

### 2.1 Simulated Trajectories

![Simulated Trajectories](assets/trajectories.png)

- **Physical interpretation**: shows the flight paths generated by the 3D exterior ballistics model under the configured environmental and firing conditions.
- **Analytical takeaway**: highlights how aerodynamic drag, gravity decay, and firing angle selection shape range, apex, and impact geometry relative to ideal vacuum baselines.

### 2.2 Monte Carlo Dispersion Analysis

![Monte Carlo Dispersion Analysis](assets/monte_carlo.png)

- **Statistical interpretation**: summarizes spatial shot distribution and impact dispersion across repeated stochastic trials.
- **Engineering takeaway**: provides a quantitative basis for evaluating radial miss metrics (`CEP`, `R95`), hit probability (`p_hit`), residual bias, and salvo spotting effectiveness.

---

## 3. Detailed Guide to the 7 Validations

The suite in `validation_suite.py` checks the model across complementary dimensions: **analytical accuracy**, **atmospheric/aerodynamic physics**, **numerical convergence**, **boundary-value closure**, **estimator statistical consistency**, **conservation/symmetry laws**, and **naval dynamics/pointing**.

### 3.1 `validate_vacuum_parabola` — Analytical Vacuum Kinematics Check
- **What it checks**: compares `DOP853` numerical integration with drag disabled (`k=0.0`), zero wind, zero Earth rotation, no curvature, and constant gravity against closed-form parabolic ballistics:
  - Exact range: `R = (v0^2 * sin(2 * phi)) / g0`
  - Exact apex altitude: `h_max = (v0 * sin(phi))^2 / (2 * g0)`
  - Zero landing altitude (`z(T) ≈ 0`).
- **Value for reviewers**: rules out systematic bias or scaling errors in the equations of motion and dense trajectory interpolation before adding nonlinear effects.

### 3.2 `validate_isa_hydrostatic_and_mach` — ISA Atmosphere & G7 Drag Consistency
- **What it checks**: verifies that `density_ratio(h)` decreases across altitude bands (`0 m`, `5 km`, `11 km`, `15 km`, `25 km`), checks tropopause temperature and pressure (`216.65 K` at `11 km`), sea-level speed of sound, and the presence of the transonic **G7** drag peak (`Cd`) across Mach `0.7..1.3`.
- **Value for reviewers**: ensures environmental submodels have no unphysical density inversions or discontinuities in local Mach evaluation.

### 3.3 `validate_integrator_convergence` — ODE Integrator Tolerance Convergence
- **What it checks**: computes a high-precision reference trajectory with `DOP853` (`rtol=atol=1e-13`) under a full environment (drag, wind, Coriolis), then measures final 3D position error across `rtol` values (`1e-4`, `1e-6`, `1e-8`, `1e-10`).
- **Value for reviewers**: confirms that tightening solver tolerances systematically reduces integration error, informing accuracy-versus-runtime trade-offs in Monte Carlo runs.

### 3.4 `validate_solver_closure` — Boundary-Value Solver Closure for LOW and HIGH Trajectories
- **What it checks**: solves a moving-ship, moving-target scenario with wind and Earth rotation via `solve_firing_angles`, feeds the resulting **LOW** and **HIGH** solutions back into `DOP853`, and checks residual miss (`residual_m`), final altitude, flight time (`HIGH` > `LOW`), and `gravity_at_altitude`.
- **Value for reviewers**: demonstrates that homotopy continuation plus `fsolve` converges to physically consistent roots on both trajectory branches.

### 3.5 `validate_ekf_consistency_nees` — EKF Statistical Consistency via NEES
- **What it checks**: runs multiple Monte Carlo radar trials with `simulate_radar` and `extended_kalman_filter`, computes final estimation error (`e_k = x_hat_k - x_k`), and evaluates **NEES** (*Normalized Estimation Error Squared*):
  `NEES_k = e_k^T * P_k^(-1) * e_k`
  comparing the sample mean against the state dimension (`n_x = 4`).
- **Value for reviewers**: goes beyond average position error in metres to verify whether the EKF covariance `P` accurately reflects actual uncertainty (avoiding overconfident or underconfident filters).

### 3.6 `validate_conservation_and_symmetry` — Mechanical Energy Conservation & Lateral Symmetry
- **What it checks**:
  - **Specific mechanical energy in vacuum**: compares `E = 0.5 * ||v||^2 + g0 * z` at launch and at apex (`t_apex = v0 * sin(phi) / g0`), and checks that vertical velocity at apex is zero (`vz(t_apex) ≈ 0`).
  - **Lateral reflection symmetry**: compares two shots with equal elevation, flight time, initial altitude, curvature, and gravity decay, but opposite azimuths (`+12 deg` and `-12 deg`) with zero wind and zero Coriolis, checking matching `x` and `z` coordinates and lateral antisymmetry `y(+alpha) + y(-alpha) ≈ 0`.
- **Value for reviewers**: verifies fundamental invariance properties of classical mechanics and coordinate geometry.

### 3.7 `validate_ship_motion_and_pointing` — Ship Wave Response & Pointing Error Geometry
- **What it checks**:
  - In calm seas (`hs=0.0`), all RMS motion statistics from `ShipMotion` are identically zero.
  - In waves (`hs > 0`), RMS roll, pitch, and heave are strictly positive.
  - `pointing_errors` returns zero error for level attitude (`roll=0, pitch=0`) and matches expected bow-pitch elevation error (`rel_bearing=0`).
- **Value for reviewers**: confirms that sea state, ship dynamic response, and gun pointing geometry behave properly across physical and geometric limit cases.

---

## 4. Package Layout

| File / Folder | Description |
| :--- | :--- |
| `config_models.py` | Global constants, defaults, `GUN_127_64` and `SHIP_FREMM` profiles, `Environment`, `Timing`, and `SeaState` dataclasses. |
| `atmosphere_drag.py` | ISA atmosphere model, density ratio, speed of sound, gravity models, G7 drag curve, and wind profile. |
| `ballistics_solver.py` | 3D dynamics, `DOP853` integration, impact event detection, ship/target kinematics, and firing angle solver. |
| `tracking_ekf.py` | Polar radar simulator with time-tag error, EKF tracker, estimation errors, and miss against truth. |
| `timing_motion.py` | Slew/launch timing chain, iterative delay compensation, `ShipMotion` wave spectrum model, pointing errors, and mount limits. |
| `analysis_dispersion.py` | Monte Carlo dispersion analysis, salvo fire adjustment, ablation studies, firing tables, and CSV export. |
| `validation_suite.py` | 7 numerical, physical, kinematic, naval, and statistical validation routines. |
| `fire_control.py` | Compatibility facade re-exporting core functions and data structures. |
| `tests/test_validation_suite.py` | Automated `pytest` test suite. |
| `examples/make_plots.py` | Script generating simulation figures (`assets/trajectories.png` and `assets/monte_carlo.png`). |
| `assets/` | Generated plots and visual documentation assets referenced in this README. |

---

## 5. Installation, Testing, and Reproducing Results

### Running Automated Validations

```bash
cd fire_control_v6
pytest -q
