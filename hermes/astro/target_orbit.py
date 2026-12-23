"""Target orbit at the arrival periapsis (orbit insertion): the speed on it, its energy, and the derivative of the
speed with respect to the position. Used by the n-body capture burn (``nbody.shooting.arrival``), the
multiple-shooting objective (``nbody.multishoot.problem``) and the arrival v∞ of an n-body encounter; the conic
model's ``hyperbolic_burn`` stays a point mass by definition.

The probe flies in the target's J2 field (as in Principia), whose potential at a low periapsis differs from μ/r by
per cent: the target orbit is the one with the target's energy in that potential, so its period and apoapsis (far
from the planet, where J2 is negligible) are those of the Keplerian target orbit. ``Oblateness`` is the body's J2 with
its reference radius and pole; ``None`` (or J2 = 0) gives the point mass.
"""

import math
from typing import NamedTuple

import numpy as np


class Oblateness(NamedTuple):
    """J2 of a body: the coefficient, the reference radius [m] and the rotation axis (unit, ICRF)."""
    j2: float
    radius: float
    pole: np.ndarray


def _j2_terms(r, mu, oblate):
    """(T, ∇T): the J2 part of the potential, T = μ·J2·R²/r³·(3/2·s² − 1/2) with s = r̂·pole, and its gradient."""
    if oblate is None or not oblate.j2:
        return 0.0, np.zeros(3)
    rn = float(np.linalg.norm(r))
    k = mu * oblate.j2 * oblate.radius ** 2
    s = float(r @ oblate.pole) / rn
    t = k / rn ** 3 * (1.5 * s * s - 0.5)
    grad = 3.0 * k / rn ** 4 * (s * oblate.pole - (2.5 * s * s - 0.5) * r / rn)
    return t, grad


def energy(mu, rp, e):
    """Specific orbital energy of the target orbit with periapsis radius rp [m] and eccentricity e [J/kg]."""
    return -mu * (1.0 - e) / (2.0 * rp)


def orbit_energy(r, v, mu, oblate=None):
    """Specific orbital energy of the state (r, v) relative to the body, in the point-mass + J2 potential [J/kg]."""
    return 0.5 * (v @ v) - mu / np.linalg.norm(r) + _j2_terms(r, mu, oblate)[0]


def vinf(r, v, mu, oblate=None):
    """Hyperbolic excess speed of the state (r, v) from its energy (``orbit_energy``) [m/s]."""
    return math.sqrt(max(2.0 * orbit_energy(r, v, mu, oblate), 1e-6))


def periapsis_speed(r, mu, e, oblate=None):
    """Speed at r (relative to the body) on the target orbit with eccentricity e whose periapsis is at r: the speed
    with the energy of the Keplerian orbit (periapsis |r|, eccentricity e) in the point-mass + J2 potential [m/s]."""
    t = _j2_terms(r, mu, oblate)[0]
    return math.sqrt(mu * (1.0 + e) / float(np.linalg.norm(r)) - 2.0 * t)


def periapsis_speed_gradient(r, speed, mu=None, e=None, oblate=None):
    """Derivative of ``periapsis_speed`` (its value ``speed``) with respect to r (3,); mu and e are needed only with
    the J2 term."""
    rn = np.linalg.norm(r)
    if oblate is None or not oblate.j2:
        return -(0.5 * speed / rn * r / rn)
    grad_t = _j2_terms(r, mu, oblate)[1]
    return (-mu * (1.0 + e) * r / rn ** 3 - 2.0 * grad_t) / (2.0 * speed)
