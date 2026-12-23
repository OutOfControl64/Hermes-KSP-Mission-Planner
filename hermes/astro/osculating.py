"""Osculating two-body orbit from a state (r, v) relative to a centre with parameter mu.

Pure numpy functions shared by the n-body shooting, the multiple-shooting nodes, the resume from the game, the
geopotential plan, the KSP state and the reports. The expressions keep the order of operations of the copies they
replaced, so the results are the same to the last bit (the n-body shooting integrates from some of them, e.g. the
time of a TCM a quarter of an orbit after a flyby). The semi-major axis has one form, vis-viva 1 / (2/r − v²/μ)
(the ephemeris table step comes from it); the copies that took −μ / 2E differ from it only in the last bits.

Scalar copies on plain tuples or speeds (``conic.model.coast_angle``, ``conic.fast``)
stay separate on purpose.
"""

import math
from dataclasses import dataclass

import numpy as np


def ecc_vector(r, v, mu, h=None):
    """Eccentricity vector (v × h)/μ − r/|r|, h = r × v (pass it when already computed)."""
    if h is None:
        h = np.cross(r, v)
    return np.cross(v, h) / mu - r / np.linalg.norm(r)


def specific_energy(r, v, mu):
    """Specific orbital energy v²/2 − μ/|r| [m²/s²]."""
    return 0.5 * (v @ v) - mu / np.linalg.norm(r)


def inverse_axis(r, v, mu):
    """Inverse semi-major axis 2/|r| − v²/μ [1/m] (negative for an open orbit)."""
    return 2.0 / np.linalg.norm(r) - (v @ v) / mu


def semi_major_axis(r, v, mu):
    """Semi-major axis from vis-viva, 1 / (2/|r| − v²/μ) [m] (negative for an open orbit)."""
    return 1.0 / inverse_axis(r, v, mu)


def period(a, mu):
    """Orbital period 2π √(a³/μ) [s] of a closed orbit with semi-major axis a."""
    return 2 * math.pi * math.sqrt(a**3 / mu)


def excess_speed(energy):
    """Hyperbolic excess speed √(2E) [m/s], at least 1 mm/s (a bound or parabolic orbit)."""
    return math.sqrt(max(2.0 * energy, 1e-6))


def periapsis_radius(r, v, mu):
    """Periapsis radius of the osculating orbit (r, v relative to a body with parameter mu) [m]; at most |r|."""
    r, v = np.asarray(r, dtype=float), np.asarray(v, dtype=float)
    rn = float(np.linalg.norm(r))
    e = float(np.linalg.norm(ecc_vector(r, v, mu)))
    h2 = float(np.linalg.norm(np.cross(r, v))) ** 2
    return min(rn, h2 / mu / (1.0 + e))


def asymptote(p, h, e, outgoing=False):
    """Arrival (outgoing=False) or departure v∞ direction of a hyperbola with unit periapsis direction p, unit
    normal h and eccentricity e: (∓p + √(e² − 1) (h × p)) / e (nearly parabolic below e² − 1 = 1e-12)."""
    q = np.cross(h, p)
    s = math.sqrt(max(e * e - 1.0, 1e-12))
    return ((-p if outgoing else p) + s * q) / e


@dataclass
class Hyperbola:
    S: np.ndarray              # arrival v∞ direction
    h: np.ndarray              # unit normal (angular momentum)
    B: np.ndarray              # B vector [m]
    vinf: float
    rp: float
    e: float
    t_from_pe: float           # time from periapsis [s] (negative before periapsis)
    p: np.ndarray              # unit periapsis direction


def hyperbola(r, v, mu):
    """Osculating hyperbola relative to a body from the relative state (r, v); a bound orbit is taken as a
    hyperbola with v∞ = 1 mm/s and e = 1 + 1e-9."""
    rn = np.linalg.norm(r)
    hv = np.cross(r, v)
    hn = np.linalg.norm(hv)
    energy = specific_energy(r, v, mu)
    vinf = excess_speed(energy)
    e_vec = ecc_vector(r, v, mu, hv)
    e = max(np.linalg.norm(e_vec), 1.0 + 1e-9)
    p_hat = e_vec / np.linalg.norm(e_vec)
    h_hat = hv / hn
    S = asymptote(p_hat, h_hat, e)
    b = hn / vinf
    B = b * np.cross(S, h_hat)
    rp = mu * (e - 1.0) / vinf**2
    # Time from periapsis from the hyperbolic anomaly F. On a hyperbola e·sinh F = r·v / √(μa) gives F to full
    # precision also at the periapsis; the true anomaly from an arccosine resolved the time there only to about
    # 1 ms (±7 m of the periapsis-time miss at v∞ = 6 km/s, which polishing aims below). A bound orbit (the
    # nominal hyperbola above) keeps the anomaly from the geometry.
    a = mu / vinf**2
    if energy > 0.0 and np.linalg.norm(e_vec) > 1.0:
        F = math.asinh(float(r @ v) / (e * math.sqrt(mu * a)))
    else:
        p = hn * hn / mu
        nu = math.acos(np.clip((p / rn - 1.0) / e, -1.0, 1.0)) * (1.0 if r @ v >= 0 else -1.0)
        x = np.clip(math.sqrt((e - 1.0) / (e + 1.0)) * math.tan(nu / 2.0), -1 + 1e-15, 1 - 1e-15)
        F = 2.0 * math.atanh(x)
    t_from_pe = (e * math.sinh(F) - F) / math.sqrt(mu / a**3)
    return Hyperbola(S=S, h=h_hat, B=B, vinf=vinf, rp=rp, e=e, t_from_pe=t_from_pe, p=p_hat)
