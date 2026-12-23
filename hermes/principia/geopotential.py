"""Body geopotential with harmonics damped with distance - as in Principia.

Principia computes the attraction of every oblate body on every other massive body with the full
geopotential from gravity_model.cfg (zonal and tesseral harmonics, with the reaction on the
oblate body), but it fades out the degree-n harmonic with distance (``physics/geopotential_body.hpp``,
``physics/harmonic_damping_body.hpp``, MIT):

  * harmonic (n, m) threshold: r_nm = R · (max|P̄nm| · (n+1) · √(C̄nm² + S̄nm²) / ε)^(1/n), where
    ε = geopotential_tolerance (RSS: 2⁻²⁴) - the distance beyond which the harmonic gives less than
    ε of the central attraction,
  * degree thresholds are monotonic: degree n gets the largest threshold among harmonics of
    degrees ≥ n; there is a separate sectoral threshold for (2, 2) (at least the degree-3 one),
  * the degree-n potential is multiplied by σ(r): 1 up to the threshold rᵢ, then
    σ = r³/(4rᵢ³) − 3r²/(2rᵢ²) + 9r/(4rᵢ), zero from 3rᵢ; the acceleration is ∇(σ·Uₙ),
  * the (2, 1) harmonic is skipped (always, in Principia).

Example: the Sun's J2 fades out at about 10 R☉ from the Sun, so it does not act on the planets;
the J4 and J6 of Jupiter and Saturn act on their moons.

Harmonics are computed with the Montenbruck and Gill recursion (V_nm, W_nm) like
``nbody.geopotential_acceleration``, as heyoka expressions (damping via ``hy.select``), in any
units of length and time.
"""

import math
from dataclasses import dataclass, field
from functools import lru_cache

import heyoka as hy
import numpy as np

from hermes.i18n import tr
from hermes.i18n.fmt import fmt_num
from hermes.astro.osculating import ecc_vector, inverse_axis, semi_major_axis
from hermes.nbody.constants import DAY

DEFAULT_TOLERANCE = 2.0 ** -24   # Principia's geopotential_tolerance for RSS
LO_MARGIN, HI_MARGIN = 0.8, 1.25  # margin of the pair's distance range relative to the osculating orbit


class GeopotentialRangeError(RuntimeError):
    """A body pair left the distance range for which the harmonics in the equations were fixed."""


# --- Legendre functions ------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _max_abs_table(nmax):
    """max|P̄nm(x)| on [−1, 1] for n ≤ nmax: {(n, m): value}. An angle grid and a parabola through
    the largest point (relative error ≪ 1e-9 - the threshold depends on this value to the power 1/n)."""
    th = np.linspace(0.0, math.pi / 2, 40001)       # |P̄nm| is symmetric about the equator
    t, u = np.cos(th), np.sin(th)
    out = {}
    pmm = np.ones_like(th)
    for m in range(nmax + 1):
        if m == 1:
            pmm = math.sqrt(3.0) * u
        elif m > 1:
            pmm = math.sqrt((2 * m + 1) / (2 * m)) * u * pmm
        prev2, prev = None, pmm
        for n in range(m, nmax + 1):
            if n == m + 1:
                p = math.sqrt(2 * m + 3) * t * pmm
            elif n > m + 1:
                a = math.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))
                b = math.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) / ((n - m) * (n + m) * (2 * n - 3)))
                p = a * t * prev - b * prev2
            else:
                p = pmm
            if n > m:
                prev2, prev = prev, p
            f = np.abs(p)
            k = int(np.argmax(f))
            best = f[k]
            if 0 < k < len(f) - 1:                   # vertex of a parabola through three points
                y0, y1, y2 = f[k - 1], f[k], f[k + 1]
                den = y0 - 2 * y1 + y2
                if den < 0:
                    best = y1 - (y2 - y0) ** 2 / (8 * den)
            out[(n, m)] = float(best)
    return out


def max_abs_normalized_legendre(n, m):
    """Global maximum of |P̄nm| on [−1, 1] (normalized like the geopotential coefficients)."""
    return _max_abs_table(max(n, 30))[(n, m)]


def unnormalized(n, m):
    """Normalized -> unnormalized coefficient factor: √((2−δ₀ₘ)(2n+1)(n−m)!/(n+m)!)."""
    return math.sqrt((1 if m == 0 else 2) * (2 * n + 1) * math.factorial(n - m) / math.factorial(n + m))


# --- damping thresholds ---------------------------------------------------------------------------

def sigma(r, inner):
    """Damping σ(r) and dσ/dr with inner threshold ``inner`` (numbers)."""
    if r <= inner:
        return 1.0, 0.0
    if r >= 3 * inner:
        return 0.0, 0.0
    x = r / inner
    return x**3 / 4 - 1.5 * x**2 + 2.25 * x, (0.75 * x**2 - 3 * x + 2.25) / inner


@dataclass
class Group:
    """Harmonics damped together: degree n (for n = 2 just J2) or the sectoral (2, 2)."""
    label: str
    terms: list                # [(n, m, C̄, S̄)]
    inner: float               # inner threshold [m]; math.inf = no damping

    @property
    def outer(self):
        return 3 * self.inner

    @property
    def degree(self):
        return max(n for n, *_ in self.terms)

    @property
    def tesseral(self):
        return any(m > 0 for _, m, *_ in self.terms)


@dataclass
class BodyGeopotential:
    body: object               # PrincipiaBody
    radius: float              # reference radius [m]
    harmonics: dict            # {(n, m): (C̄, S̄)}
    degree_inner: list         # inner threshold of degree n [m] (0 and 1: inf)
    sectoral_inner: float      # (2, 2) threshold [m]
    groups: list = field(default_factory=list)   # [Group], from the largest threshold

    @property
    def outer(self):
        """Distance beyond which no harmonic acts [m]."""
        return max((g.outer for g in self.groups), default=0.0)


def harmonics(body):
    """Normalized coefficients {(n, m): (C̄, S̄)}: the full geopotential from the file or just J2
    (the "j2 = …" block, C̄20 = −J2/√5)."""
    if not body.reference_radius:
        return {}
    if body.geopotential:
        return {(n, m): (c, s) for n, m, c, s in body.geopotential if c or s}
    if body.j2:
        return {(2, 0): (-body.j2 / math.sqrt(5.0), 0.0)}
    return {}


def body_geopotential(body, tolerance=DEFAULT_TOLERANCE, damping=True):
    """Damping thresholds and harmonic groups of a body as in Principia's ``Geopotential``
    constructor, or None for a spherical body. damping=False: no damping (all thresholds infinite)."""
    coef = harmonics(body)
    if not coef:
        return None
    R = body.reference_radius
    nmax = max(n for n, _ in coef)
    thresholds = []            # (r, n, m)
    for n in range(2, nmax + 1):
        for m in range(n + 1):
            c, s = coef.get((n, m), (0.0, 0.0))
            r = 0.0
            if c or s:
                r = R * (max_abs_normalized_legendre(n, m) * (n + 1) * math.hypot(c, s) / tolerance) ** (1.0 / n)
            thresholds.append((r, n, m))
    # Principia's priority queue: from the largest threshold; on ties - smaller order, then degree.
    thresholds.sort(key=lambda x: (-x[0], x[2], x[1]))
    degree_inner = [math.inf, math.inf]
    sectoral = None
    for r, n, m in thresholds:
        if (n, m) == (2, 2):
            sectoral = degree_inner[3] if len(degree_inner) > 3 else r
        while n >= len(degree_inner):
            degree_inner.append(r)
    if sectoral is None:
        sectoral = 0.0
    if not damping:
        degree_inner = [math.inf] * len(degree_inner)
        sectoral = math.inf
    g = BodyGeopotential(body, R, coef, degree_inner, sectoral)
    groups = []
    j2 = coef.get((2, 0))
    if j2:
        groups.append(Group("J2", [(2, 0, *j2)], degree_inner[2]))
    if (2, 2) in coef:
        groups.append(Group("C22", [(2, 2, *coef[(2, 2)])], sectoral))
    for n in range(3, nmax + 1):
        terms = [(n, m, *coef[(n, m)]) for m in range(n + 1) if (n, m) in coef]
        if terms and degree_inner[n] > 0:
            groups.append(Group(f"n={n}", terms, degree_inner[n]))
    g.groups = sorted(groups, key=lambda x: -x.inner)
    return g


# --- acceleration as a heyoka expression ------------------------------------------------------

def _select_sigma(r, inner):
    """σ(r) and dσ/dr as expressions (``inner`` in units of r)."""
    x = r / inner
    poly = x * x * x / 4.0 - 1.5 * x * x + 2.25 * x
    dpoly = (0.75 * x * x - 3.0 * x + 2.25) / inner
    inside = hy.gt(r, inner)
    before = hy.lt(r, 3.0 * inner)
    return (hy.select(inside, hy.select(before, poly, 0.0), 1.0),
            hy.select(inside, hy.select(before, dpoly, 0.0), 0.0))


def harmonics_vw(x0, y0, z0, rho, v00, nmax, mmax):
    """The quantities V_nm, W_nm of the Montenbruck and Gill recursion (Satellite Orbits, 3.2) up to degree nmax + 1
    and order mmax + 1: {(n, m): expression} each. x0, y0, z0 - the coordinates in the body frame times R/r²,
    rho = R²/r², v00 = V_00 = R/r (R - the reference radius)."""
    V = {(0, 0): v00}
    W = {(0, 0): hy.expression(0.0)}
    for m in range(mmax + 2):
        if m > 0:
            V[(m, m)] = (2 * m - 1) * (x0 * V[(m - 1, m - 1)] - y0 * W[(m - 1, m - 1)])
            W[(m, m)] = (2 * m - 1) * (x0 * W[(m - 1, m - 1)] + y0 * V[(m - 1, m - 1)])
        if m + 1 <= nmax + 1:
            V[(m + 1, m)] = (2 * m + 1) * z0 * V[(m, m)]
            W[(m + 1, m)] = (2 * m + 1) * z0 * W[(m, m)]
        for n in range(m + 2, nmax + 2):
            V[(n, m)] = ((2 * n - 1) * z0 * V[(n - 1, m)] - (n + m - 1) * rho * V[(n - 2, m)]) / (n - m)
            W[(n, m)] = ((2 * n - 1) * z0 * W[(n - 1, m)] - (n + m - 1) * rho * W[(n - 2, m)]) / (n - m)
    return V, W


def term_acceleration(n, m, c, s_, V, W):
    """Acceleration (x, y, z in the body frame, per unit μ/R²) of the term with the unnormalized coefficients c, s_
    of degree n and order m, from ``harmonics_vw``."""
    if m == 0:
        ax, ay = -c * V[(n + 1, 1)], -c * W[(n + 1, 1)]
    else:
        f = math.factorial(n - m + 2) / math.factorial(n - m)
        ax = 0.5 * ((-c * V[(n + 1, m + 1)] - s_ * W[(n + 1, m + 1)])
                    + f * (c * V[(n + 1, m - 1)] + s_ * W[(n + 1, m - 1)]))
        ay = 0.5 * ((-c * W[(n + 1, m + 1)] + s_ * V[(n + 1, m + 1)])
                    + f * (-c * W[(n + 1, m - 1)] + s_ * V[(n + 1, m - 1)]))
    return ax, ay, (n - m + 1) * (-c * V[(n + 1, m)] - s_ * W[(n + 1, m)])


def _harmonic_terms(d, g, L, angle, active):
    """Shared by acceleration and potential: body axes, coordinates in them, r, and V_nm, W_nm."""
    body = g.body
    q, y_ax, p = body.equator_axes()
    if any(G.tesseral for G in active):
        if isinstance(angle, (int, float)):
            angle = hy.expression(float(angle))
        cw, sw = hy.cos(angle), hy.sin(angle)
        e1 = [cw * q[k] + sw * y_ax[k] for k in range(3)]
        e2 = [-sw * q[k] + cw * y_ax[k] for k in range(3)]
    else:
        e1, e2 = [float(c) for c in q], [float(c) for c in y_ax]
    e3 = [float(c) for c in p]
    x = hy.sum([d[k] * e1[k] for k in range(3)])
    y = hy.sum([d[k] * e2[k] for k in range(3)])
    z = hy.sum([d[k] * e3[k] for k in range(3)])
    R = g.radius / L
    nmax = max(G.degree for G in active)
    mmax = max(m for G in active for _, m, *_ in G.terms)
    r2 = x * x + y * y + z * z
    r = hy.sqrt(r2)
    rho = R * R / r2
    x0, y0, z0 = R * x / r2, R * y / r2, R * z / r2
    V, W = harmonics_vw(x0, y0, z0, rho, R / r, nmax, mmax)
    return (e1, e2, e3), (x, y, z), r, R, V, W


def _group_potential(G, R, V, W):
    """Group potential per unit μ: U = (1/R)·Σ(C·V_nm + S·W_nm) (unnormalized coefficients)."""
    pot = []
    for n, m, cn, sn in G.terms:
        c, s_ = cn * unnormalized(n, m), sn * unnormalized(n, m)
        pot.append(c * V[(n, m)] + (s_ * W[(n, m)] if m else 0.0))
    return hy.sum(pot) / R


def acceleration(d, g, L=1.0, angle=0.0, lo=0.0, hi=math.inf, groups=None):
    """Acceleration due to the harmonics of body ``g`` per unit of its μ (μ = 1) at point d (three
    expressions: the point minus the body centre, ICRF, length unit L [m]); the result is in
    L/(time unit)² when the body's μ is expressed in L³/(time unit)² (the caller multiplies).
    angle - prime meridian angle (needed only for tesseral harmonics).

    lo, hi [m] - the distance range the pair can be in: groups already faded out from lo are
    skipped, and groups with inner threshold ≥ hi get no damping computed. Returns None if nothing
    acts. Damping as in Principia: ∇(σ·U) = σ·∇U + U·σ′·r̂."""
    active = [G for G in (groups if groups is not None else g.groups) if G.outer > lo]
    if not active:
        return None
    (e1, e2, e3), (x, y, z), r, R, V, W = _harmonic_terms(d, g, L, angle, active)
    k = 1.0 / (R * R)
    out = [[], [], []]
    for G in active:
        ax, ay, az = zip(*(term_acceleration(n, m, cn * unnormalized(n, m), sn * unnormalized(n, m), V, W)
                           for n, m, cn, sn in G.terms))
        a = [k * hy.sum(list(ax)), k * hy.sum(list(ay)), k * hy.sum(list(az))]
        if G.inner < hi:
            sig, dsig = _select_sigma(r, G.inner / L)
            u = _group_potential(G, R, V, W) * dsig / r
            a = [sig * a[0] + u * x, sig * a[1] + u * y, sig * a[2] + u * z]
        for i in range(3):
            out[i].append(a[i])
    a_body = [hy.sum(c) for c in out]
    return [a_body[0] * e1[i] + a_body[1] * e2[i] + a_body[2] * e3[i] for i in range(3)]


def potential(d, g, L=1.0, angle=0.0, groups=None):
    """Harmonic potential with damping Σ σₙ(r)·Uₙ per unit μ (to check that ``acceleration``
    is its gradient)."""
    active = groups if groups is not None else g.groups
    _, _, r, R, V, W = _harmonic_terms(d, g, L, angle, active)
    return hy.sum([_select_sigma(r, G.inner / L)[0] * _group_potential(G, R, V, W) if math.isfinite(G.inner)
                   else _group_potential(G, R, V, W) for G in active])


# --- body pair plan -----------------------------------------------------------------------------

@dataclass
class PairTerm:
    i: int                     # oblate body
    j: int                     # attracted body
    lo: float                  # distance range of the pair [m]
    hi: float
    groups: list               # [Group] acting in this range


@dataclass
class EphemerisPlan:
    geopotentials: dict        # {body index: BodyGeopotential}
    terms: list                # [PairTerm]
    guard_i: np.ndarray        # pairs checked during integration: distance in (lo, hi)
    guard_j: np.ndarray
    guard_lo: np.ndarray       # [m]
    guard_hi: np.ndarray

    def check(self, q, names=None):
        """q - body positions (N, 3) [m]. Raises when a pair has left the assumed range."""
        if not len(self.guard_i):
            return
        d = np.linalg.norm(q[self.guard_i] - q[self.guard_j], axis=1)
        bad = (d <= self.guard_lo) | (d >= self.guard_hi)
        if bad.any():
            k = int(np.argmax(bad))
            i, j = int(self.guard_i[k]), int(self.guard_j[k])
            ni, nj = (names[i], names[j]) if names else (i, j)
            raise GeopotentialRangeError(tr(
                "principia.pair_b_distance_d_km", a=ni, b=nj, d=fmt_num(d[k] / 1e3),
                lo=fmt_num(self.guard_lo[k] / 1e3), hi=fmt_num(self.guard_hi[k] / 1e3)))


def _distance_range(system, i, j):
    """(periapsis, apoapsis) of the pair's relative osculating orbit at the initial instant [m], or
    None for an open orbit."""
    a_, b_ = system.bodies[i], system.bodies[j]
    r = b_.r0 - a_.r0
    v = b_.v0 - a_.v0
    mu = a_.mu + b_.mu
    if inverse_axis(r, v, mu) <= 0:
        return None
    a = semi_major_axis(r, v, mu)
    e = float(np.linalg.norm(ecc_vector(r, v, mu)))
    return a * (1 - e), a * (1 + e)


def _sibling_range(system, parents, i, j):
    """(smallest, largest) distance [m] of two moons of the same planet: from the gap between the annuli their
    osculating orbits sweep around the planet (0 when the annuli overlap) to the sum of the apoapsides; None for an
    open orbit."""
    p = parents.get(i, 0)
    a, b = _distance_range(system, p, i), _distance_range(system, p, j)
    if a is None or b is None:
        return None
    return max(0.0, max(a[0], b[0]) - min(a[1], b[1])), a[1] + b[1]


def plan(system, parents, tolerance=DEFAULT_TOLERANCE, damping=True):
    """Which harmonics of which body act on which body, with distance ranges.

    Harmonics act on the moons of the oblate body and (the Moon) on its planet - within the range
    of the osculating orbit with a margin - and on the other moons of the same planet that come within their
    reach (Sol: Io's J2 on Ganymede, Europa, Amalthea and Thebe; ``_sibling_range`` with the margin decides) - at any
    distance, with the damping computed; the remaining pairs must be farther apart than the reach
    of the harmonics (3 × the largest threshold). Both conditions are checked during integration
    (``EphemerisPlan.check``)."""
    N = len(system.bodies)
    geo = {}
    for i, b in enumerate(system.bodies):
        g = body_geopotential(b, tolerance, damping)
        if g is not None:
            geo[i] = g
    terms, guards = [], []
    for i, g in geo.items():
        for j in range(N):
            if j == i:
                continue
            rng = None
            if parents.get(j) == i or parents.get(i) == j:
                rng = _distance_range(system, i, j)
            if rng is not None:
                lo, hi = LO_MARGIN * rng[0], HI_MARGIN * rng[1]
                active = [G for G in g.groups if G.outer > lo]
                if active:
                    terms.append(PairTerm(i, j, lo, hi, active))
                guards.append((i, j, lo, hi))
                continue
            reach = g.outer
            if parents.get(i, 0) and parents.get(i, 0) == parents.get(j, 0):
                # Another moon of the same planet: every harmonic group, damped at any distance (no range to keep -
                # osculating orbits of moons of a binary like Pluto-Charon wander too much to bound it).
                rng = _sibling_range(system, parents, i, j)
                if rng is None or LO_MARGIN * rng[0] < reach:
                    terms.append(PairTerm(i, j, 0.0, math.inf, list(g.groups)))
                    continue
            if not math.isfinite(reach):
                raise ValueError(tr("principia.without_damping_harmonics_body_act", body=system.bodies[i].name))
            d0 = float(np.linalg.norm(system.bodies[j].r0 - system.bodies[i].r0))
            if d0 <= reach:
                raise ValueError(tr("principia.body_within_reach_harmonics_parent", body=system.bodies[j].name,
                                    parent=system.bodies[i].name))
            guards.append((i, j, reach, math.inf))
    gi, gj, glo, ghi = (np.array(x) for x in zip(*guards)) if guards else (np.empty(0, int),) * 2 + (np.empty(0),) * 2
    return EphemerisPlan(geo, terms, gi.astype(int), gj.astype(int), glo.astype(float), ghi.astype(float))


def rotation_angle(body, t_expr, T, t0_mjd=0.0):
    """Prime meridian angle of the body as an expression of integrator time t_expr [units of T] counted from
    time t0_mjd [MJD2000 TT]."""
    c0 = body.reference_angle + body.angular_frequency * (t0_mjd - body.reference_instant) * DAY
    return c0 + (body.angular_frequency * T) * t_expr


def accelerations(system, X, plan_, L=1.0, T=1.0, time=None, t0=None, point_masses=True):
    """Accelerations of all bodies (lists of three expressions) in units of L [m], T [s].

    X - body positions (expressions, units of L); time - time expression (units of T) measured from
    the instant t0 [MJD2000 TT] (body rotation angles for tesseral harmonics). Point masses (every
    body on every other) and the harmonics from the plan ``plan_``, with the reaction on the oblate
    body - like Principia's ``Ephemeris``."""
    bodies = system.bodies
    N = len(bodies)
    mu = [b.mu * T * T / L**3 for b in bodies]
    acc = [[[], [], []] for _ in range(N)]
    if point_masses:
        for i in range(N):
            for j in range(i + 1, N):
                d = [X[j][k] - X[i][k] for k in range(3)]
                r2 = hy.sum([c * c for c in d])
                inv3 = r2 ** -1.5
                for k in range(3):
                    f = d[k] * inv3
                    acc[i][k].append(mu[j] * f)
                    acc[j][k].append(-mu[i] * f)
    for term in plan_.terms:
        i, j = term.i, term.j
        g = plan_.geopotentials[i]
        angle = 0.0
        if any(G.tesseral for G in term.groups):
            angle = rotation_angle(bodies[i], time, T, t0)
        d = [X[j][k] - X[i][k] for k in range(3)]
        eff = acceleration(d, g, L, angle, term.lo, term.hi, term.groups)
        if eff is None:
            continue
        for k in range(3):
            acc[j][k].append(mu[i] * eff[k])
            acc[i][k].append(-mu[j] * eff[k])
    return [[hy.sum(c) if c else hy.expression(0.0) for c in a] for a in acc]
