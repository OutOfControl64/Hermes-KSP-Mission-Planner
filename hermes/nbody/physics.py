"""Forces of the n-body model: the geopotential, the equations of motion and the probe flight physics
(``FlightPhysics``, choice of the harmonics from the expected probe distances)."""

import dataclasses
import math
from dataclasses import dataclass

import heyoka as hy
import numpy as np

from hermes.i18n import tr
from hermes.principia import geopotential as pg
from hermes.astro.formulas import soi_radius
from hermes.nbody.constants import AU, principia_name
from hermes.principia.config import parents
from hermes.principia.geopotential import harmonics_vw, rotation_angle, term_acceleration, unnormalized


def _j2_acceleration(p, a, pole, c):
    """Acceleration from the J2 oblateness of body a acting on point p.

    c = 3/2·μ·J2·R², pole - the body's rotation axis (unit).
    a = c/r⁵ · [(5 z²/r² − 1)·d − 2 z·k],  d = p − a,  z = d·k.
    """
    d = [p[k] - a[k] for k in range(3)]
    r2 = hy.sum([dk * dk for dk in d])
    z = hy.sum([d[k] * pole[k] for k in range(3)])
    f = c * r2 ** -2.5
    s = 5.0 * z * z / r2 - 1.0
    return [f * (s * d[k] - 2.0 * pole[k] * z) for k in range(3)]


def probe_oblateness(system, i):
    """J2 of body i acting on the probe (``astro.target_orbit.Oblateness``), or None for a body without one. The
    flight model applies it as the degree-2 zonal harmonic of the body's geopotential."""
    from hermes.astro.target_orbit import Oblateness
    b = system.bodies[i]
    if not b.j2 or not b.reference_radius:
        return None
    return Oblateness(float(b.j2), float(b.reference_radius), np.asarray(b.pole, dtype=float))


def geopotential_acceleration(d, body, mu, radius, angle, skip=((2, 0),)):
    """Acceleration from the body's geopotential harmonics (excluding the central term and ``skip``) at point d
    relative to the body's center. The Montenbruck and Gill recursion (Satellite Orbits, 3.2) on the quantities
    V_nm, W_nm in the frame attached to the rotating body - no singularities at the poles.

    d - three expressions (or numbers) in ICRF; mu, radius in the same units; angle - the prime
    meridian angle W (expression or number). Returns three expressions in ICRF.

    The field without damping, which no flight model uses any more (the old model's near field of the departure
    planet, removed in 0.43.0): kept as an independent implementation the tests check the Principia port
    (``principia.geopotential.acceleration`` without damping) against."""
    q, y_ax, p = body.equator_axes()
    cw, sw = hy.cos(angle), hy.sin(angle)
    e1 = [cw * q[k] + sw * y_ax[k] for k in range(3)]              # prime meridian
    e2 = [-sw * q[k] + cw * y_ax[k] for k in range(3)]
    e3 = [float(p[k]) for k in range(3)]
    x = hy.sum([d[k] * e1[k] for k in range(3)])
    y = hy.sum([d[k] * e2[k] for k in range(3)])
    z = hy.sum([d[k] * e3[k] for k in range(3)])
    coef = {(n, m): (c * unnormalized(n, m), s_ * unnormalized(n, m))
            for n, m, c, s_ in body.geopotential if (n, m) not in skip}
    if not coef:
        return [0.0, 0.0, 0.0]
    nmax = max(n for n, _ in coef)
    r2 = x * x + y * y + z * z
    rho = radius * radius / r2
    x0, y0, z0 = radius * x / r2, radius * y / r2, radius * z / r2
    V, W = harmonics_vw(x0, y0, z0, rho, radius / hy.sqrt(r2), nmax, nmax)
    ax, ay, az = zip(*(term_acceleration(n, m, c, s_, V, W) for (n, m), (c, s_) in coef.items()))
    k = mu / (radius * radius)
    a_body = [k * hy.sum(list(ax)), k * hy.sum(list(ay)), k * hy.sum(list(az))]
    return [a_body[0] * e1[i] + a_body[1] * e2[i] + a_body[2] * e3[i] for i in range(3)]


@dataclass(frozen=True)
class FlightPhysics:
    """Probe flight physics as in Principia, the flight model of every n-body computation (``principia_flight``).

    Bodies: point masses and the geopotential of oblate bodies with damping - the same forces as in the
    motion from 1950 (``principia.geopotential.plan``). Probe: the geopotential of every oblate body
    with damping, but only the harmonic groups (``principia.geopotential.Group``) that are not yet
    damped out at the smallest expected probe-to-body distance (``probe_lo``). Further harmonics are
    zero in Principia anyway, and omitting them keeps the integrator expressions smaller.

    probe_lo - ((Principia body name, smallest distance [m]), ...); bodies not on the list:
    ``default_lo``. After the flight ``probe_lo_violations`` checks whether the probe came closer."""
    probe_lo: tuple = ()
    tolerance: float = 2.0 ** -24

    def lo(self, system, i):
        name = system.bodies[i].name
        for n, lo in self.probe_lo:
            if n == name:
                return lo
        return default_lo(system, i)

    def with_lo(self, updates):
        """Copy with new distances {body name: lo [m]} (the rest unchanged)."""
        d = dict(self.probe_lo)
        d.update(updates)
        return dataclasses.replace(self, probe_lo=tuple(sorted(d.items())))


SUN_PROBE_LO = 0.1 * AU        # the probe does not get closer to the Sun (the Sun's J2 fades out at about 0.05 AU)
DEFAULT_LO_SOI = 0.5           # bodies outside the sequence: at closest half the sphere-of-influence radius (Laplace)
LO_FLYBY = 0.5                 # flybys and target: at closest half of the planned periapsis radius
# Bodies orbiting the Sun lighter than this [m³/s²] (asteroids: Vesta, and in the Sol planet pack Pallas, Psyche, Ida,
# Eros, Ryugu...): outside the sequence the probe is assumed to stay beyond the reach of all their harmonics. Their
# sphere of influence is tiny, so half of it would keep their full irregular fields (up to 24 terms each) on every
# particle for the whole flight, although an interplanetary trajectory passes that close to an asteroid by chance only
# - and ``probe_lo_violations`` catches that case.
SMALL_BODY_MU = 1e12


def default_lo(system, i):
    """Smallest expected probe distance [m] from a body outside the mission sequence: half of the
    sphere-of-influence radius relative to the body it orbits (Sun: 0.1 AU); for a small body orbiting the Sun
    (``SMALL_BODY_MU``) the reach of its harmonics, so none of them acts."""
    if i == 0:
        return SUN_PROBE_LO
    p = parents(system).get(i, 0)
    a, b = system.bodies[p], system.bodies[i]
    d = float(np.linalg.norm(b.r0 - a.r0))
    lo = soi_radius(DEFAULT_LO_SOI * d, b.mu, a.mu)
    if p == 0 and b.mu < SMALL_BODY_MU:
        g = pg.body_geopotential(b, system.flight.tolerance)
        if g is not None:
            lo = max(lo, g.outer)
    return lo


def probe_groups(system):
    """Harmonics acting on the probe in the ``system.flight`` model: [(body index, BodyGeopotential,
    [Group], lo [m])] - only bodies on which something acts."""
    fp = system.flight
    out = []
    for i, b in enumerate(system.bodies):
        g = pg.body_geopotential(b, fp.tolerance)
        if g is None:
            continue
        lo = fp.lo(system, i)
        groups = [G for G in g.groups if G.outer > lo]
        if groups:
            out.append((i, g, groups, lo))
    return out


# ``far_flight`` keeps a J2 that reaches farther than this [m] from a body of the mission: Jupiter 184, Saturn 164,
# Uranus 32 and Neptune 31 million km, where a flight to them spends hundreds of days. The J2 of the others ends
# within 7 million km (Earth 4.5, Mars 3.2).
FAR_J2_REACH = 1e10


def far_flight(system):
    """The flight model of ``system`` for the stretches far from the bodies (``stages.StageModel``): (system,
    {body index: radius [m]}), or (None, {}) when it would not differ (a system without ``FlightPhysics``, or no
    harmonics to leave out).

    The far system leaves out the harmonics acting on the probe (``probe_groups``) - most of the cost of a probe
    particle: with Venus, Earth and Mercury up to degree 10, 12 times the rest of a 7-particle flight - except the
    J2 of the mission's bodies (those with a distance in ``FlightPhysics.probe_lo``) where it reaches beyond
    FAR_J2_REACH. The radius of a body is the farthest reach of its harmonics left out: Principia's damping has
    brought them to exactly zero from there on, so beyond the radii of all the bodies both systems give the probe the
    same acceleration."""
    fp = system.flight
    if fp is None:
        return None, {}
    named = {name for name, _ in fp.probe_lo}
    radii, lo = {}, {}
    for i, _g, groups, _lo in probe_groups(system):
        name = system.bodies[i].name
        out = [G.outer for G in groups if not (G.label == "J2" and G.outer > FAR_J2_REACH and name in named)]
        if out:
            radii[i] = lo[name] = max(out)
    if not radii:
        return None, {}
    return dataclasses.replace(system, flight=fp.with_lo(lo)), radii


def _near_flights(system):
    """``near_flights`` with the planet of each: [(planet index, system, radii)]."""
    from hermes.nbody.model import _top_parent, equations_key
    far, far_radii = far_flight(system)
    if far is None:
        return []
    fp = system.flight
    parent_of = parents(system)
    names = {b.name: i for i, b in enumerate(system.bodies)}
    # A body of the route that the system does not have (a moon merged into its planet's barycentre) adds nothing.
    planets = sorted({_top_parent(parent_of, names[n]) for n, _ in fp.probe_lo if n in names} - {0})
    far_lo = {system.bodies[i].name: r for i, r in far_radii.items()}
    seen = {equations_key(far), equations_key(system)}
    out = []
    for p in planets:
        members = {i for i in range(1, len(system.bodies)) if _top_parent(parent_of, i) == p}
        near = dataclasses.replace(system, flight=fp.with_lo(
            {n: r for n, r in far_lo.items() if names[n] not in members}))
        key = equations_key(near)
        if key not in seen:
            seen.add(key)
            out.append((p, near, {i: r for i, r in far_radii.items() if i not in members}))
    return out


def near_flights(system):
    """The flight models of ``system`` near the planets of the mission (``stages.StageModel``): [(system, {body
    index: radius [m]})], one per planet of the bodies in ``FlightPhysics.probe_lo`` (a moon counts for its planet,
    the Sun for none); [] when ``far_flight`` gives no far system.

    A near system keeps the full flight field of its planet and of the planet's moons and treats every other body
    as the far system does; its radii are the far radii without that planet's system. Where the probe is inside a
    planet's radii, the full system therefore carries the fields of every other body for nothing: in the short
    mission (Earth -> Venus -> Mercury) the steps inside Earth's J2 reach of 4.47 million km paid for Venus' and
    Mercury's fields to degree 10 as well, 1531 against 598 us per step with 7 particles in the near-Earth system
    (development notes). A near system with the equations of the far one, of ``system`` or of an
    earlier near system is left out: a planet with no harmonics beyond the far ones (Pluto in RSS, Jupiter merged
    with its moons in the cruise systems)."""
    return [(s, r) for _, s, r in _near_flights(system)]


def near_planets(system):
    """Principia names of the planets that have a near system (``near_flights``), for the log."""
    return [system.bodies[p].name for p, _, _ in _near_flights(system)]


def probe_info(system):
    """Harmonics acting on the probe as data to store in the result: {"bodies": [{"body": key,
    "terms": ["J2", "C22", ...], "degrees": [from, to] | None}], "sun_j2": bool}."""
    bodies = []
    active = probe_groups(system)
    for i, _g, groups, _lo in active:
        deg = sorted(G.degree for G in groups if G.label.startswith("n="))
        bodies.append({"body": system.bodies[i].name.lower(),
                       "terms": [G.label for G in groups if not G.label.startswith("n=")],
                       "degrees": [deg[0], deg[-1]] if deg else None})
    return {"bodies": bodies, "sun_j2": any(i == 0 for i, *_ in active)}


def probe_note(info):
    """Description of the harmonics acting on the probe (log, report), e.g. "Earth: J2, C22, degrees 3–10"; the
    body's field in body axes (pole and meridian from the Principia file). info - ``probe_info``."""
    from hermes.astro.bodies import body_name
    parts = []
    for b in info["bodies"]:
        text = ", ".join(b["terms"])
        deg = b["degrees"]
        if deg:
            text += (", " if text else "") + (tr("nbody.degree_n", n=deg[0]) if deg[0] == deg[1]
                                              else tr("nbody.degrees_b", a=deg[0], b=deg[1]))
        parts.append(f"{body_name(b['body'])}: {text}")
    note = tr("nbody.probe_body_geopotentials_damping",
              parts="; ".join(parts) or tr("nbody.no_harmonics"))
    if info["sun_j2"]:
        return note
    return tr("nbody.note_sun_s_j2_does", note=note)


def flight_physics(system, udp, steps, departure_lo=None, extra=None):
    """``FlightPhysics`` of the mission: the smallest probe-to-body distances for bodies in the sequence.

    departure_lo [m] - departure planet (a flight that does not start on its parking orbit);
    flybys and target - LO_FLYBY × periapsis from the step's target (not less than the body's reference radius);
    extra - {Principia body name: lo} (e.g. the reference body of the measured state)."""
    lo = {}

    def put(name, value):
        i = system.index(name)
        floor = system.bodies[i].reference_radius or 0.0
        lo[system.bodies[i].name] = min(lo.get(system.bodies[i].name, math.inf), max(value, floor))

    if departure_lo is not None:
        put(principia_name(udp.names[0]), departure_lo)
    # By body key, not index: steps are sometimes built on the full body system (before merging).
    for s in steps:
        if s.aim is not None and s.aim.kind in ("flyby", "arrival") and s.aim.rp > 0:
            put(principia_name(s.aim.key), LO_FLYBY * s.aim.rp)
    cfg = udp.config
    if cfg.target_type == "sun_orbit":
        # The flight goes on after the last flyby to the first perihelion, at most the target one.
        put(system.bodies[0].name, min(SUN_PROBE_LO, LO_FLYBY * cfg.target_perihelion))
    for name, value in (extra or {}).items():
        put(name, value)
    return FlightPhysics(tuple(sorted(lo.items())), system.numerics.geopotential_tolerance)


# Margin [m] added to the ``coarse`` positions' error bound in ``probe_lo_violations``.
COARSE_MARGIN = 1e6


def probe_lo_violations(system, states, track, encounters=(), coarse=None):
    """Bodies the probe came so close to that a skipped harmonic group would act on it
    (damped out only closer than the assumed ``lo``): {Principia body name: smallest distance [m]}.

    states(times) - body states (len(times), 6N) in model units at ascending times [MJD2000 TT]
    (``model.body_states``); track - [(t [MJD2000 TT], x, y, z relative to the Sun [AU])] (``Flight.track``
    or ``thin_track``); encounters - flybys and arrival (periapses more accurate than the track points).
    coarse - (positions(times) -> (len(times), N, 3) [AU], their error bound per body (N,) [AU]), e.g.
    ``model.Ephemeris.positions`` and ``position_error``: ``states`` is then asked only for the track points that
    may be closer to a body than its skipped harmonics reach (near the planets), not for the whole track."""
    fp = system.flight
    skipped = {}               # body index -> farthest reach of a skipped group [m]
    for i, b in enumerate(system.bodies):
        g = pg.body_geopotential(b, fp.tolerance)
        if g is None:
            continue
        reach = max((G.outer for G in g.groups if G.outer <= fp.lo(system, i)), default=0.0)
        if reach > 0:
            skipped[i] = reach
    d_min = {}
    for e in encounters:
        try:
            i = system.index(principia_name(e.body))
        except KeyError:
            continue
        d_min[i] = min(d_min.get(i, math.inf), float(e.rp))
    if skipped and len(track):
        rows = [(row[0], *(row[1:4] if len(row) >= 4 else row[1])) for row in track]
        arr = np.array(rows, dtype=float)
        idx = list(skipped)
        if coarse is not None:
            positions, error = coarse
            approx = np.asarray(positions(arr[:, 0]))
            d = np.linalg.norm(approx[:, idx] - approx[:, :1] - arr[:, None, 1:4], axis=2) * AU
            bound = np.array([skipped[i] for i in idx]) + (error[idx] + error[0]) * AU + COARSE_MARGIN
            arr = arr[(d < bound).any(axis=1)]
    if skipped and len(track) and len(arr):
        times, inverse = np.unique(arr[:, 0], return_inverse=True)
        st = np.asarray(states(times)).reshape(len(times), -1, 6)[inverse]
        d = np.linalg.norm(st[:, idx, :3] - st[:, :1, :3] - arr[:, None, 1:4], axis=2) * AU
        for i, dmin in zip(idx, d.min(axis=0)):
            d_min[i] = min(d_min.get(i, math.inf), float(dmin))
    return {system.bodies[i].name: d_min[i] for i in skipped if d_min.get(i, math.inf) < skipped[i]}


def lowered_lo(violations):
    """New ``lo`` for bodies from ``probe_lo_violations``: half of the smallest measured distance."""
    return {name: LO_FLYBY * d for name, d in violations.items()}


def violation_text(violations):
    """"Moon 12 345 km, ..." for messages."""
    from hermes.astro.bodies import body_name
    return ", ".join(f"{body_name(n.lower())} {d / 1e3:,.0f} km".replace(",", " ") for n, d in violations.items())


NEAR_LO = 0.9                  # departure orbit: at closest 0.9 of its periapsis (margin for a finite burn)


def with_min_lo(system, updates):
    """``system`` with a ``FlightPhysics`` in which the distances {name: lo} are no greater than given."""
    fp = system.flight
    cur = {system.bodies[i].name: fp.lo(system, i) for i in range(len(system.bodies))}
    return dataclasses.replace(system, flight=fp.with_lo({n: min(cur[n], v) for n, v in updates.items()}))


def principia_flight(udp, system, steps, say, extra=None, overrides=None):
    """The probe flight model: ``system`` with the ``FlightPhysics`` of the mission. The departure planet's harmonics
    are those that act beyond NEAR_RADIUS; a flight that starts on its parking orbit gives the orbit in ``extra`` -
    {body name: lo}, also the reference body of a state measured in the game.
    overrides - {body name: lo} after detecting too close an approach (``probe_lo_violations``)."""
    from hermes.nbody.shooting import NEAR_RADIUS
    fp = flight_physics(system, udp, steps, departure_lo=NEAR_RADIUS, extra=extra)
    system = dataclasses.replace(system, flight=fp)
    if overrides:
        system = with_min_lo(system, overrides)
    say(tr("nbody.probe_flight_principia_note", note=probe_note(probe_info(system))))
    return system


def equations(system, K, time=None):
    """Equations of motion of the bodies and K probe particles in internal units (AU, T).

    Principia model (``system.flight``, ``FlightPhysics``): time - the expression of the integrator's absolute time
    (units of T from MJD2000 = 0), from which the body rotation angles are computed. Without ``system.flight`` (the
    bodies alone, e.g. ``model.Ephemeris`` of a ``BodyCache`` system): point masses and J2, on the moons from their
    parent with its reaction, and on probe particles (only test models fly them there) from every body with J2.
    Returns (variable order, right-hand sides {name: expression}, positions X[i], velocities V[i]);
    variables x_i, y_i, z_i, vx_i, vy_i, vz_i, bodies 0..N-1, particles N..N+K-1.
    """
    if system.flight is not None:
        return _equations_principia(system, K, time)
    bodies = system.bodies
    N = len(bodies)
    mu_unit = bodies[0].mu
    eqs = hy.model.nbody(N + K, masses=[b.mu / mu_unit for b in bodies] + [0.0] * K, Gconst=1.0)
    order = [str(v) for v, _ in eqs]
    rhs = {str(v): e for v, e in eqs}
    X = [[hy.expression(f"{c}_{i}") for c in ("x", "y", "z")] for i in range(N + K)]
    Vv = [[hy.expression(f"{c}_{i}") for c in ("vx", "vy", "vz")] for i in range(N + K)]

    # Oblateness: on probes from all bodies with J2, on bodies - from their parent (with reaction).
    parent_of = parents(system)
    for i, a in enumerate(bodies):
        if not a.j2 or not a.reference_radius:
            continue
        c = 1.5 * (a.mu / mu_unit) * a.j2 * (a.reference_radius / AU) ** 2
        pole = [float(x) for x in a.pole]
        targets = [j for j, p in parent_of.items() if p == i] + list(range(N, N + K))
        for j in targets:
            acc = _j2_acceleration(X[j], X[i], pole, c)
            for k, name in enumerate(("vx", "vy", "vz")):
                rhs[f"{name}_{j}"] = rhs[f"{name}_{j}"] + acc[k]
                if j < N:   # reaction: the central body feels −m_j/m_i of this acceleration
                    rhs[f"{name}_{i}"] = rhs[f"{name}_{i}"] - (bodies[j].mu / a.mu) * acc[k]
    return order, rhs, X, Vv


def _equations_principia(system, K, time):
    """The ``equations`` equations in the Principia model (``system.flight``): point masses, on bodies
    the damped geopotential as in the motion from 1950, on probes - harmonics from ``probe_groups``."""
    bodies = system.bodies
    N = len(bodies)
    mu_unit = bodies[0].mu
    T = math.sqrt(AU**3 / mu_unit)
    eqs = hy.model.nbody(N + K, masses=[b.mu / mu_unit for b in bodies] + [0.0] * K, Gconst=1.0)
    order = [str(v) for v, _ in eqs]
    rhs = {str(v): e for v, e in eqs}
    X = [[hy.expression(f"{c}_{i}") for c in ("x", "y", "z")] for i in range(N + K)]
    Vv = [[hy.expression(f"{c}_{i}") for c in ("vx", "vy", "vz")] for i in range(N + K)]
    names = ("vx", "vy", "vz")

    plan_ = pg.plan(system, parents(system), system.flight.tolerance)
    acc = pg.accelerations(system, X[:N], plan_, L=AU, T=T, time=time, t0=0.0, point_masses=False)
    for j in range(N):
        for k in range(3):
            if acc[j][k] != hy.expression(0.0):
                rhs[f"{names[k]}_{j}"] = rhs[f"{names[k]}_{j}"] + acc[j][k]
    for i, g, groups, lo in probe_groups(system):
        angle = rotation_angle(bodies[i], time, T) if any(G.tesseral for G in groups) else 0.0
        mu = bodies[i].mu / mu_unit
        for j in range(N, N + K):
            d = [X[j][k] - X[i][k] for k in range(3)]
            eff = pg.acceleration(d, g, AU, angle, lo, math.inf, groups)
            if eff is None:
                continue
            for k in range(3):
                rhs[f"{names[k]}_{j}"] = rhs[f"{names[k]}_{j}"] + mu * eff[k]
    return order, rhs, X, Vv
