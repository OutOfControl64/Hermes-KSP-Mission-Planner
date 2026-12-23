"""Small astrodynamics formulas shared by the conic and n-body models, the report and the views.

Pure functions without pykep or heyoka. The expressions keep the order of operations of the copies they replaced,
so the results are the same to the last bit (the n-body shooting integrates from some of them).
The numba copies in conic.fast stay separate on purpose.
"""

import math

import numpy as np

G0 = 9.80665   # standard gravity [m/s²] (Isp in seconds → exhaust velocity)


def unit(v):
    """Unit vector."""
    return v / np.linalg.norm(v)


def angle_deg(a, b):
    """Angle between two vectors [°]."""
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1.0, 1.0))))


def soi_radius(distance, mu, mu_central):
    """Sphere of influence (Laplace): r = d·(μ/μ_central)^(2/5) [m]."""
    return distance * (mu / mu_central) ** 0.4


def hyperbola_time(a, e, mu, r):
    """Time of flight along a hyperbola (semi-major axis a = μ/v∞² > 0, eccentricity e) from periapsis to radius r [s]."""
    f = math.acosh(max(1.0, (r / a + 1) / e))
    return math.sqrt(a**3 / mu) * (e * math.sinh(f) - f)


def flyby_bend(rp, vi, vo, mu):
    """Turn of the v∞ direction in a flyby with an impulse at periapsis rp: asin(1/eᵢ) + asin(1/eₒ),
    e = 1 + rp·v∞²/μ, for arrival v∞ vi and departure v∞ vo [rad]."""
    return math.asin(1.0 / (1.0 + rp * vi * vi / mu)) + math.asin(1.0 / (1.0 + rp * vo * vo / mu))


def inclination_out_of_reach(target, reached, tol=0.01):
    """The target inclination [°] (None: none set) was not reached (by more than ``tol``): the arrival asymptote
    does not allow it."""
    return target is not None and reached is not None and abs(reached - target) > tol


def inclined_normals(s, pole, i_deg):
    """Normals of the planes that contain the direction ``s`` (e.g. the arrival v∞) and have inclination ``i_deg`` to
    the equator of ``pole``: (list of unit normals, inclination reached [°]).

    A plane containing s has an inclination of at least |declination of s| and at most 180° minus it. Inside that
    range there are two such planes, mirror images about the plane through s and the pole (branch +1:
    n·(s × u) ≥ 0, where u is the pole without its component along s; branch −1 the other one); outside it one
    plane, with the nearest reachable inclination. With i = |declination| this is the plane of the smallest
    inclination."""
    s, p = unit(np.asarray(s, dtype=float)), unit(np.asarray(pole, dtype=float))
    u = p - (p @ s) * s
    b = float(np.linalg.norm(u))
    if b < 1e-12:                      # s along the pole: every plane through it is polar
        n = np.cross(s, [1.0, 0.0, 0.0] if abs(s[0]) < 0.9 else [0.0, 1.0, 0.0])
        return [unit(n)], 90.0
    u = u / b
    c = math.cos(math.radians(i_deg)) / b
    if abs(c) >= 1.0:
        n = math.copysign(1.0, c) * u
        return [n], math.degrees(math.acos(np.clip(n @ p, -1.0, 1.0)))
    w = np.cross(s, u)
    sn = math.sqrt(1.0 - c * c)
    return [c * u + sn * w, c * u - sn * w], float(i_deg)


DRAW_TURN_DEG = 2.0   # largest turn between consecutive segments of a drawn trajectory or orbit line [°]


def refine_curve(f, times, max_turn_deg=DRAW_TURN_DEG, rounds=10):
    """Sample times and points of a smooth curve for drawing: (times, f(times)) starting from ``times`` (ascending),
    with the two segments next to every point where the polyline turns by more than ``max_turn_deg`` halved in
    time, for at most ``rounds`` rounds. f maps an array of times to an (N, 3) array of points. A grid uniform in
    time is coarsest where the motion is fastest (the periapsis of an eccentric orbit): the halving adds points
    only there and leaves gently curved parts as they were."""
    t = np.asarray(times, dtype=float)
    p = np.asarray(f(t), dtype=float).reshape(len(t), -1)
    cos_max = math.cos(math.radians(max_turn_deg))
    for _ in range(rounds):
        if len(t) < 3:
            break
        d = np.diff(p, axis=0)
        n = np.linalg.norm(d, axis=1)
        u = d / np.where(n > 0, n, 1.0)[:, None]
        bad = (np.sum(u[:-1] * u[1:], axis=1) < cos_max) & (n[:-1] > 0) & (n[1:] > 0)
        if not bad.any():
            break
        split = np.zeros(len(d), dtype=bool)
        split[:-1] |= bad
        split[1:] |= bad
        k = np.nonzero(split)[0]
        t_new = 0.5 * (t[k] + t[k + 1])
        t = np.insert(t, k + 1, t_new)
        p = np.insert(p, k + 1, np.asarray(f(t_new), dtype=float).reshape(len(t_new), -1), axis=0)
    return t, p
