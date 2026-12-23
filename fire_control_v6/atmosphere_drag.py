import math
import numpy as np
from scipy.interpolate import PchipInterpolator

from config_models import (
    EARTH_RADIUS,
    FORM_FACTOR,
    WIND_REF_HEIGHT,
)

_G_STD = 9.80665
_R_AIR = 287.05287
_P0 = 101325.0
_T0 = 288.15
_RHO0 = _P0 / (_R_AIR * _T0)
_GAMMA = 1.4

_ISA_LAYERS = [
    (0.0, 288.15, -0.0065),
    (11000.0, 216.65, 0.0),
    (20000.0, 216.65, 0.0010),
    (32000.0, 228.65, 0.0028),
    (47000.0, 270.65, 0.0),
    (51000.0, 270.65, -0.0028),
    (71000.0, 214.65, -0.0020),
]
_ISA_TOP = 86000.0


def _build_isa_table():
    table, p = [], _P0
    for i, (h_b, t_b, lapse) in enumerate(_ISA_LAYERS):
        if i > 0:
            h_p, t_p, l_p = _ISA_LAYERS[i - 1]
            dh = h_b - h_p
            if l_p == 0.0:
                p *= math.exp(-_G_STD * dh / (_R_AIR * t_p))
            else:
                p *= ((t_p + l_p * dh) / t_p) ** (-_G_STD / (_R_AIR * l_p))
        table.append((h_b, t_b, lapse, p))
    return table


ISA = _build_isa_table()


def _isa_state(h):
    active_idx = 0
    for idx, candidate in enumerate(ISA):
        if h >= candidate[0]:
            active_idx = idx
        else:
            break
    h_b, t_b, lapse, p_b = ISA[active_idx]
    dh = h - h_b
    if lapse == 0.0:
        return t_b, p_b * math.exp(-_G_STD * dh / (_R_AIR * t_b))
    t = t_b + lapse * dh
    return t, p_b * ((t / t_b) ** (-_G_STD / (_R_AIR * lapse)))


def density_ratio(h):
    if h >= _ISA_TOP:
        return 0.0
    t, p = _isa_state(h)
    return (p / (_R_AIR * t)) / _RHO0


def speed_of_sound(h):
    t, _ = _isa_state(min(h, _ISA_TOP))
    return math.sqrt(_GAMMA * _R_AIR * t)


def gravity_at_latitude(lat_deg):
    s = np.sin(np.radians(lat_deg))
    s2 = np.sin(2.0 * np.radians(lat_deg))
    return 9.780327 * (1.0 + 0.0053024 * (s ** 2) - 0.0000058 * (s2 ** 2))


def gravity_at_altitude(g0, h):
    return g0 * ((EARTH_RADIUS / (EARTH_RADIUS + h)) ** 2)


_G7 = np.array([
    (0.00, 0.1198), (0.05, 0.1197), (0.10, 0.1196), (0.15, 0.1194), (0.20, 0.1193),
    (0.25, 0.1194), (0.30, 0.1194), (0.35, 0.1194), (0.40, 0.1193), (0.45, 0.1193),
    (0.50, 0.1194), (0.55, 0.1193), (0.60, 0.1194), (0.65, 0.1197), (0.70, 0.1202),
    (0.725, 0.1207), (0.75, 0.1215), (0.775, 0.1226), (0.80, 0.1242), (0.825, 0.1266),
    (0.85, 0.1306), (0.875, 0.1368), (0.90, 0.1464), (0.925, 0.1660), (0.95, 0.2054),
    (0.975, 0.2993), (1.00, 0.3803), (1.025, 0.4034), (1.05, 0.4043), (1.075, 0.4015),
    (1.10, 0.4014), (1.125, 0.3987), (1.15, 0.3955), (1.20, 0.3884), (1.25, 0.3810),
    (1.30, 0.3732), (1.35, 0.3657), (1.40, 0.3580), (1.50, 0.3440), (1.55, 0.3376),
    (1.60, 0.3315), (1.65, 0.3260), (1.70, 0.3209), (1.75, 0.3160), (1.80, 0.3117),
    (1.85, 0.3078), (1.90, 0.3042), (1.95, 0.3010), (2.00, 0.2980), (2.05, 0.2951),
    (2.10, 0.2922), (2.15, 0.2892), (2.20, 0.2864), (2.25, 0.2835), (2.30, 0.2807),
    (2.35, 0.2779), (2.40, 0.2752), (2.45, 0.2725), (2.50, 0.2697), (2.55, 0.2670),
    (2.60, 0.2643), (2.65, 0.2615), (2.70, 0.2588), (2.75, 0.2561), (2.80, 0.2533),
    (2.85, 0.2506), (2.90, 0.2479), (2.95, 0.2451), (3.00, 0.2424), (3.10, 0.2368),
    (3.20, 0.2313), (3.30, 0.2258), (3.40, 0.2205), (3.50, 0.2154), (3.60, 0.2106),
    (3.70, 0.2060), (3.80, 0.2017), (3.90, 0.1975), (4.00, 0.1935), (4.20, 0.1861),
    (4.40, 0.1793), (4.60, 0.1730), (4.80, 0.1672), (5.00, 0.1618),
])

_CD_MACH = np.linspace(0.0, 5.0, 5001)
_CD_VALUES = PchipInterpolator(_G7[:, 0], _G7[:, 1])(_CD_MACH)


def drag_coefficient(mach):
    return float(np.interp(mach, _CD_MACH, _CD_VALUES))


def ballistic_coefficient(mass, calibre, form_factor=FORM_FACTOR):
    return math.inf if form_factor <= 0 else mass / (form_factor * (calibre ** 2))


def drag_coefficient_k(mass, calibre, form_factor=FORM_FACTOR):
    if form_factor <= 0:
        return 0.0
    return (math.pi / 8.0) * _RHO0 / ballistic_coefficient(mass, calibre, form_factor)


def wind_at(env, h):
    w0x, w0y, w0z = env.wind
    if env.wind_shear == 0.0 and env.wind_veer == 0.0:
        return w0x, w0y, w0z
    hh = min(max(h, 0.0), env.wind_top)
    f = (max(hh, WIND_REF_HEIGHT) / WIND_REF_HEIGHT) ** env.wind_shear
    c = math.cos(env.wind_veer * hh / env.wind_top)
    s = math.sin(env.wind_veer * hh / env.wind_top)
    return f * (c * w0x - s * w0y), f * (s * w0x + c * w0y), w0z
