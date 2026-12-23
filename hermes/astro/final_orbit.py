"""The orbit after the last flyby of an "orbit around the Sun" target (``MissionConfig.target_type`` "sun_orbit").

The mission ends with a flyby, and what counts is the orbit the probe is left on: its perihelion should be at most
the target one and, optionally, its inclination to the Sun's equator at least the target one. What is missing is
charged as one burn at the next apoapsis (``apoapsis_burn``), the cheapest point to lower the periapsis: the burn
slows the probe to the speed of the orbit with the target periapsis and the same apoapsis, and turns the velocity
about the line of apsides by the smallest angle that gives the target inclination (the apoapsis stays where it is).
It costs nothing when the orbit already meets both targets. ``conic.fast.apoapsis_burn`` is the same formula
compiled with numba.

Pure functions without pykep or heyoka: the conic model, the n-body recalculation (the burn after the last flyby and
the multiple-shooting objective) and the reports share them.
"""

import math
from dataclasses import dataclass

import numpy as np

from hermes.astro.osculating import ecc_vector, inverse_axis, period

R_SUN = 695_700e3      # nominal solar radius R☉ (IAU 2015 Resolution B3) [m]: the unit of the target perihelion
UNBOUND = 10_000.0     # [m/s] cost of an unbound orbit (no apoapsis to burn at), as the resonance penalty


@dataclass(frozen=True)
class ApoapsisBurn:
    """The burn at the next apoapsis that gives the target periapsis and inclination (``apoapsis_burn``)."""
    dv: float                  # [m/s]; UNBOUND for an unbound orbit
    pe: float                  # periapsis radius before the burn [m]
    ap: float                  # apoapsis radius [m] (inf: unbound orbit)
    period: float | None       # [s] (None: unbound orbit)
    inclination: float         # to the equator of the pole [°]
    pe_after: float            # periapsis radius after the burn [m]
    inclination_after: float   # [°]
    turn: float                # rotation of the velocity about the line of apsides [°]
    dv_vec: np.ndarray         # impulse at the apoapsis [m/s], in the frame of (r, v)
    r_ap: np.ndarray | None    # position at the apoapsis [m] (None: unbound orbit)
    v_ap: np.ndarray | None    # velocity at the apoapsis before the burn [m/s]
    t_ap: float | None         # time from (r, v) to the next apoapsis [s]

    @property
    def bound(self):
        return math.isfinite(self.ap)


def apoapsis_burn(r, v, mu, pe_max, pole, i_min=None, unbound=UNBOUND):
    """Burn at the next apoapsis of the orbit (r, v) around a centre with parameter mu that lowers the periapsis to
    ``pe_max`` [m] (when it is higher) and turns the plane about the line of apsides to an inclination of at least
    ``i_min`` [°] to the equator of ``pole`` (None: no inclination target; 0..90°).

    At the apoapsis the velocity t̂ is perpendicular to the apse line û, and a rotation of the velocity by θ about û
    keeps the apoapsis and gives the normal n cos θ − t̂ sin θ, whose cosine with the pole is A cos(θ + φ),
    A = |(n·p, t̂·p)|, φ = atan2(t̂·p, n·p): θ is the smallest angle for which it is cos i_min. Then
    Δv = |v_a' (t̂ cos θ + n sin θ) − v_a t̂| = √(v_a² + v_a'² − 2 v_a v_a' cos θ), v_a' the apoapsis speed of the
    orbit with the target periapsis."""
    r, v, p = (np.asarray(x, dtype=float) for x in (r, v, pole))
    p = p / np.linalg.norm(p)
    rn = float(np.linalg.norm(r))
    h = np.cross(r, v)
    hn = float(np.linalg.norm(h))
    n = h / hn
    e_vec = ecc_vector(r, v, mu, h)
    e = float(np.linalg.norm(e_vec))
    inclination = math.degrees(math.acos(float(np.clip(n @ p, -1.0, 1.0))))
    inv_a = float(inverse_axis(r, v, mu))
    if not (inv_a > 0.0 and e < 1.0):
        pe = hn * hn / (mu * (1.0 + e))
        return ApoapsisBurn(unbound, pe, math.inf, None, inclination, pe, inclination, 0.0, np.zeros(3), None, None,
                            None)
    a = 1.0 / inv_a
    pe, ap = a * (1.0 - e), a * (1.0 + e)
    u = -e_vec / e if e > 1e-12 else r / rn          # toward the apoapsis
    t_hat = np.cross(n, u)
    va = hn / ap
    va_t = va if pe <= pe_max else math.sqrt(2.0 * mu * pe_max / (ap * (ap + pe_max)))
    c = float(n @ p)
    theta = 0.0
    if i_min is not None and c > math.cos(math.radians(i_min)):
        s = float(t_hat @ p)
        big_a = math.sqrt(c * c + s * s)
        phi = math.atan2(s, c)
        base = math.acos(min(1.0, math.cos(math.radians(i_min)) / big_a))
        t1 = (base - phi + math.pi) % (2.0 * math.pi) - math.pi
        t2 = (-base - phi + math.pi) % (2.0 * math.pi) - math.pi
        theta = t1 if abs(t1) <= abs(t2) else t2
    n_after = n * math.cos(theta) - t_hat * math.sin(theta)
    dv = math.sqrt(max(0.0, va * va + va_t * va_t - 2.0 * va * va_t * math.cos(theta)))
    return ApoapsisBurn(
        dv=dv, pe=pe, ap=ap, period=period(a, mu), inclination=inclination,
        pe_after=min(pe, pe_max),
        inclination_after=math.degrees(math.acos(float(np.clip(n_after @ p, -1.0, 1.0)))),
        turn=math.degrees(abs(theta)),
        dv_vec=va_t * (t_hat * math.cos(theta) + n * math.sin(theta)) - va * t_hat,
        r_ap=ap * u, v_ap=va * t_hat, t_ap=time_to_apsis(r, v, mu, apo=True))


def time_to_apsis(r, v, mu, apo):
    """Time [s] from the state (r, v) to the next apoapsis (apo=True) or periapsis of its Kepler orbit; None when
    there is none (unbound orbit: no apoapsis, and no periapsis once it is passed)."""
    r, v = np.asarray(r, dtype=float), np.asarray(v, dtype=float)
    rn = float(np.linalg.norm(r))
    rv = float(r @ v)
    e = float(np.linalg.norm(ecc_vector(r, v, mu)))
    inv_a = float(inverse_axis(r, v, mu))
    if inv_a > 0.0 and e < 1.0:
        a = 1.0 / inv_a
        if e < 1e-12:
            return (0.0 if apo else math.pi) * math.sqrt(a**3 / mu)
        big_e = math.atan2(rv / (e * math.sqrt(mu * a)), (1.0 - rn / a) / e)
        mean = big_e - e * math.sin(big_e)
        target = math.pi if apo else 2.0 * math.pi
        return ((target - mean) % (2.0 * math.pi)) * math.sqrt(a**3 / mu)
    if apo or rv >= 0.0:
        return None
    a = -1.0 / inv_a if inv_a < 0.0 else math.inf
    if not math.isfinite(a):
        return None
    f = math.asinh(rv / (e * math.sqrt(mu * a)))
    return -(e * math.sinh(f) - f) * math.sqrt(a**3 / mu)
