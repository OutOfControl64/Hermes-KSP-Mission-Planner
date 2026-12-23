"""Mid-leg encounters of the conic model.

A leg's Kepler arcs (free coast to the DSM, Lambert arc to the target) join the leg's end points without looking at
the leg's own bodies in between: a k:n leg with gcd(k, n) > 1, or any leg whose flight time is a multiple of both
the probe's and a body's period, can pass through the origin body back at the leg's start point, or through the
target body at the arrival point, in the middle of the leg. The n-body model then meets the planet there.

Candidates of a leg, in the leg's frame and with its μ:

* origin family, on arc 1 (start of the leg to the DSM): the origin body is back at the leg's start point after
  j = 1, 2, ... of its osculating periods;
* target family, on arc 2 (DSM to the arrival): the target body is at the arrival point m = 1, 2, ... of its
  periods before the arrival.

Without a DSM the single Lambert arc is both arcs. When origin and target are the same body, a candidate closer than
``ENCOUNTER_MARGIN`` body periods to the leg's other end is that end's planned flyby, not an encounter.

A cheap filter (no ephemeris, no propagation) drops the candidates the probe misses by far: the probe is back at the
point every one of its own periods, so the timing mismatch ``delta`` gives the miss estimate
``|delta| |v_probe x v_body| / |v_probe - v_body|``. The rest are evaluated exactly: the probe's Kepler state and the
body's ephemeris state at the candidate instant, the closest approach in linear relative motion. The cost is the
velocity change of the hyperbolic deflection the body would give, cut off continuously at ``ENCOUNTER_SOI`` spheres
of influence; the leg's cost is the largest of its candidates.

This is the pure-Python version used by ``Mga1dsm.trajectory``; ``conic.fast`` has the same computation in numba
(``_first_candidate``, ``_encounter_family``) for the objective function.
"""

import math
from typing import NamedTuple

import pykep as pk

from hermes.astro.formulas import soi_radius

ENCOUNTER_MARGIN = 0.25   # [body periods] same-body leg: a candidate this close to the leg's other end is its flyby
ENCOUNTER_FILTER = 4.0    # a candidate whose estimated miss exceeds this many cut-off distances is not evaluated
ENCOUNTER_SOI = 3.0       # cut-off distance of the cost [spheres of influence of the body]


class Encounter(NamedTuple):
    """The worst mid-leg encounter of a leg (with a positive cost)."""
    body: str           # body key
    t: float            # closest approach [MJD2000]
    miss: float         # miss distance from the body's centre [m]
    speed: float        # speed relative to the body [m/s]


def deflection(b, v, mu):
    """Velocity change [m/s] of the hyperbolic deflection by a body of μ ``mu`` at impact parameter ``b`` [m] and
    relative speed ``v`` [m/s]: 2 v / sqrt(1 + (b v² / μ)²)."""
    return 2.0 * v / math.sqrt(1.0 + (b * v * v / mu) ** 2)


def encounter_cost(b, v, mu, b_cut):
    """Cost [m/s] of a pass at ``b`` [m] and ``v`` [m/s]: the deflection less its value at the cut-off ``b_cut``,
    zero beyond it."""
    return max(0.0, deflection(b, v, mu) - deflection(b_cut, v, mu))


def closed_period(r, v, mu):
    """Osculating period [s] of the state (r, v) around μ ``mu``; NaN if the orbit is not closed."""
    a = 1.0 / (2.0 / math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2) - (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) / mu)
    if not (a > 0.0 and math.isfinite(a)):
        return math.nan
    return 2.0 * math.pi * math.sqrt(a ** 3 / mu)


def first_candidate(r_ref, v_ref, mu, sign, t_ref, t0, t1, other, same):
    """The period [s] of a family's body (state r_ref, v_ref at t_ref) if the family has a candidate at all: the
    body's first return lies on the arc [t0, t1] and, on a same-body leg, not within the margin of the leg's other end
    ``other``; else 0. Most families of ordinary legs end here."""
    period = closed_period(r_ref, v_ref, mu)
    if not period > 0.0:
        return 0.0
    tc = t_ref + sign * period / pk.DAY2SEC
    if tc > t1 or tc < t0 or (same and abs(other - tc) < ENCOUNTER_MARGIN * period / pk.DAY2SEC):
        return 0.0
    return period


def family(body, mu, sign, t_ref, r_ref, v_ref, v_point, arc, t_start, t_end, same):
    """The worst candidate of one family: (cost, t [MJD2000], miss [m], speed [m/s]); cost 0 if none.

    ``body`` - the family's body (``eph_mjd``, ``mu_self``) with its state (r_ref, v_ref) at ``t_ref``, the leg's
    start (sign +1, origin family) or arrival (sign -1, target family); ``v_point`` - the probe's velocity there;
    ``arc`` - (r0, v0, t0, t1): the probe's state at the start t0 of its Kepler arc, which ends at t1."""
    day = pk.DAY2SEC
    r0, v0, t0, t1 = arc
    none = (0.0, math.nan, math.nan, math.nan)
    other = t_end if sign > 0 else t_start
    period = first_candidate(r_ref, v_ref, mu, sign, t_ref, t0, t1, other, same)
    if not period > 0.0:
        return none
    margin = ENCOUNTER_MARGIN * period / day
    probe_period = closed_period(r0, v0, mu)
    if not probe_period > 0.0:
        return none
    mu_b = body.mu_self
    rel = [v_point[k] - v_ref[k] for k in range(3)]
    rel_n = math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)
    c = (v_point[1] * v_ref[2] - v_point[2] * v_ref[1], v_point[2] * v_ref[0] - v_point[0] * v_ref[2],
         v_point[0] * v_ref[1] - v_point[1] * v_ref[0])
    spread = math.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2) / rel_n if rel_n > 0.0 else 0.0
    r_ref_n = math.sqrt(r_ref[0] ** 2 + r_ref[1] ** 2 + r_ref[2] ** 2)
    limit = ENCOUNTER_FILTER * ENCOUNTER_SOI * soi_radius(r_ref_n, mu_b, mu)
    best = none
    j = 1
    while True:
        span = j * period
        tc = t_ref + sign * span / day
        if tc > t1 or tc < t0 or (same and abs(other - tc) < margin):
            break
        j += 1
        delta = span - math.floor(span / probe_period + 0.5) * probe_period
        if abs(delta) * spread > limit:
            continue
        try:
            r, v = pk.propagate_lagrangian([list(r0), list(v0)], (tc - t0) * day, mu)
        except (RuntimeError, ValueError, ArithmeticError):
            continue
        rb, vb = body.eph_mjd(tc)
        d = [r[k] - rb[k] for k in range(3)]
        w = [v[k] - vb[k] for k in range(3)]
        ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
        tca = -(d[0] * w[0] + d[1] * w[1] + d[2] * w[2]) / ww if ww > 0.0 else 0.0
        t_ca = tc + tca / day
        if not t_start < t_ca < t_end or (same and abs(other - t_ca) < margin):
            continue
        miss = math.sqrt(sum((d[k] + w[k] * tca) ** 2 for k in range(3)))
        speed = math.sqrt(ww)
        rb_n = math.sqrt(rb[0] ** 2 + rb[1] ** 2 + rb[2] ** 2)
        cost = encounter_cost(miss, speed, mu_b, ENCOUNTER_SOI * soi_radius(rb_n, mu_b, mu))
        if cost > best[0]:
            best = (cost, t_ca, miss, speed)
    return best


def leg_encounter(mu, keys, bodies, t_start, t_end, start, arrival, arc1, arc2):
    """Mid-leg encounter cost of a leg [m/s] and its worst encounter (``Encounter``, None without a positive cost).

    In the leg's frame: ``mu`` - μ of the leg's centre; ``keys``, ``bodies`` - (origin, target) keys and bodies;
    ``start`` - (r, v of the origin body, probe velocity) at ``t_start``; ``arrival`` - (r, v of the target body,
    probe velocity) at ``t_end``; ``arc1``, ``arc2`` - (r0, v0, t0, t1) of the coast to the DSM and of the Lambert arc
    (the same arc on a leg without a DSM)."""
    same = keys[0] == keys[1]
    found = []
    for k, (sign, t_ref, point, arc) in enumerate(((1, t_start, start, arc1), (-1, t_end, arrival, arc2))):
        cost, t, miss, speed = family(bodies[k], mu, sign, t_ref, point[0], point[1], point[2], arc,
                                      t_start, t_end, same)
        found.append((cost, Encounter(keys[k], t, miss, speed)))
    cost, worst = max(found, key=lambda f: f[0])
    return cost, (worst if cost > 0.0 else None)
