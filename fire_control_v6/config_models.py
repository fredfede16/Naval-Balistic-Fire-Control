import math
from dataclasses import dataclass
import numpy as np

EARTH_RADIUS = 6_371_000.0  # mean Earth radius (m)
EARTH_OMEGA = 7.2921159e-5  # Earth rotation rate (rad/s)
GRAVITY = 9.80665  # m/s^2, for the wave dispersion relation

# Default projectile (generic values, asked at run time). Drag = G7 standard drag
# function scaled by the ballistic coefficient BC = m / (i * d^2).
PROJECTILE_MASS = 40.0  # kg
PROJECTILE_CALIBRE = 0.150  # m
FORM_FACTOR = 1.0  # i: drag relative to the G7 reference shape (0 = no air drag)

# Wind profile (used when the wind is allowed to change with altitude)
WIND_REF_HEIGHT = 10.0  # m: height at which the wind speed is given
WIND_SHEAR_EXPONENT = 0.143  # power-law exponent over open sea (about 1/7)
WIND_VEER_DEG = 20.0  # how much the wind turns between the surface and WIND_TOP
WIND_TOP = 2000.0  # m: above this height the wind no longer changes

# Radar tracking of the target (extended Kalman filter)
RADAR_RANGE_SIGMA = 10.0  # m, 1-sigma range error
RADAR_BEARING_SIGMA = 3e-3  # rad, 1-sigma bearing error (3 mrad = 30 m at 10 km)
RADAR_RATE = 1.0  # measurements per second
RADAR_TIMETAG_SIGMA = 0.020  # s, 1-sigma error between the real and the stamped time of a plot
MANEUVER_SIGMA = 0.05  # m/s^2, unmodelled target accelerations (filter process noise)
TRACK_SEED = 7  # seed of the simulated radar noise

# Timing chain between the last radar plot and the shell leaving the muzzle
# (defaults; all asked at run time). Phases run one after the other:
# sensor/data latency -> processing (tracking, solution) -> gun laying -> fire command + ignition
LATENCY_DEFAULT = 0.5  # s: radar plot -> data available at the fire-control computer
PROCESSING_DEFAULT = 1.0  # s: filtering, ballistic solution, safety checks
IGNITION_DEFAULT = 0.3  # s: fire command -> shell leaves the muzzle (lock time, propellant)
TRAIN_RATE_DEFAULT = 20.0  # deg/s: gun training (azimuth) speed
ELEV_RATE_DEFAULT = 15.0  # deg/s: gun elevation speed
SETTLE_DEFAULT = 0.5  # s: servo settling after the gun reaches the commanded angles
JITTER_DEFAULT = 10.0  # %: random 1-sigma variation of each delay (Monte Carlo)

PHASES = ("sensor latency", "processing time", "gun laying", "ignition delay")

# Firing table
FIRING_TABLE_RANGES = np.arange(2000.0, 20001.0, 2000.0)  # m

# Monte Carlo: 1-sigma uncertainties of the inputs (edit to match your gun / sensors)
MC_SEED = 12345  # fixed seed -> reproducible results; set to None for random

SIGMA = {
    "muzzle velocity": 4.0,  # m/s
    "drag coefficient": 0.05,  # relative; also covers air-density errors
    "wind x": 2.0,  # m/s, error on the assumed wind (along line of sight)
    "wind y": 2.0,  # m/s, error on the assumed wind (across line of sight)
    "elevation error": 1e-3,  # rad (1 mrad = 10 m at 10 km)
    "azimuth error": 1e-3,  # rad
    "target speed": 1.0,  # m/s, error in the measured target speed
    "target heading": np.radians(2.0),  # rad, error in the measured target heading
    "ship speed": 0.5,  # m/s
}
# Nominal OTO Melara / Leonardo 127/64 LW reference parameters; form_factor and mount
# limits/rates reflect model assumptions / specific installation envelope.
GUN_127_64 = dict(
    name="Leonardo (OTO Melara) 127/64 LW",
    calibre=0.127,
    mass=30.7,
    v0=808.0,
    form_factor=0.915, #model shape factor relative to G7
    train_rate=40.0,
    train_accel=60.0,
    elev_rate=30.0,
    elev_accel=40.0,
    elev_min=-12.0,
    elev_max=70.0,
    train_limit=155.0,
    rate_of_fire=32.0,
)

SHIP_FREMM = dict(
    name="FREMM GP, Carlo Bergamini class",
    length=144.6,
    lpp=132.5,
    beam=19.7,
    draft=5.1,
    gun_x=42.0,
    gun_height=8.0,
    roll_axis_height=1.0,
    roll_period=10.0,
    roll_damping=0.10,
    pitch_period=5.5,
    pitch_damping=0.30,
    heave_period=6.0,
    heave_damping=0.50,
)

SYSTEMATIC = {
    "drag coefficient": 1.0,
    "muzzle velocity": 0.6,
    "wind x": 0.8,
    "wind y": 0.8,
    "elevation error": 0.3,
    "azimuth error": 0.3,
    "ship speed": 0.5,
    "target speed": 1.0,
    "target heading": 1.0,
}

SPOTTING_SIGMA = 15.0
STAB_LATENCY = 0.05
ATTITUDE_SIGMA = 0.02


@dataclass(frozen=True)
class Environment:
    k: float
    g0: float
    wind: np.ndarray
    omega: np.ndarray
    cd_const: float | None = None
    density_model: str = "isa"
    curvature: bool = True
    gravity_decay: bool = True
    wind_shear: float = 0.0
    wind_veer: float = 0.0
    wind_top: float = WIND_TOP
    muzzle_height: float = 0.0


@dataclass
class Timing:
    latency: float = LATENCY_DEFAULT
    processing: float = PROCESSING_DEFAULT
    ignition: float = IGNITION_DEFAULT
    train_rate: float = np.radians(TRAIN_RATE_DEFAULT)
    elev_rate: float = np.radians(ELEV_RATE_DEFAULT)
    settle: float = SETTLE_DEFAULT
    jitter: float = JITTER_DEFAULT / 100.0
    train_accel: float = 0.0
    elev_accel: float = 0.0

    def has_delays(self):
        return (
            (self.latency + self.processing + self.ignition + self.settle) > 0
            or self.train_rate > 0
            or self.elev_rate > 0
        )
      
 
@dataclass
class SeaState:
    hs: float = 0.0
    tp: float = 8.0
    wave_from: float = 60.0
    seed: int = 11
