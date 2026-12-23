"""Shooting core: the types of the plan and of the flight, the aiming (hyperbola, B-plane residuals) and Newton's
method on the n-body model, the escape controls and the helpers that turn a solved burn into a result record."""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from hermes.i18n import tr
from hermes.astro import frames, target_orbit
from hermes.astro.formulas import inclined_normals, soi_radius, unit
from hermes.astro.osculating import hyperbola, period, specific_energy
from hermes.i18n.fmt import fmt_num
from hermes.nbody.constants import AU, DAY, N_PARTICLES, principia_name
from hermes.nbody.model import IntegrationError
from hermes.nbody.physics import probe_oblateness
from hermes.nbody.result import Encounter, Maneuver


DELTA = 0.01          # velocity perturbation for central differences [m/s]
TOLERANCE = 1000.0    # miss treated as a hit [m]
# Miss polishing aims below [m] (a hit is still TOLERANCE): polishing flies the optimized flight again, where the error
# a hit leaves at a flyby is magnified after it and a TCM below ``min_tcm_dv_ms`` turns it into Δv. Hermes one with
# 1 km: the escape hit Venus 0.19 km off at once (no Newton step), the TCM after Venus was 0.13 m/s, moved towards
# Mercury it became 4.4 m/s and the DSMs after Mercury +60 m/s. Aimed at 1 m, heyoka 7.10, 7.13 and the arcs at 1e-13
# polish to within 5 m/s of the optimization (10 m was not enough at 1e-13), development notes.
POLISH_TOLERANCE = 1.0
MAX_ITER = 15


@dataclass
class Snapshot:
    """State at time t [MJD2000 TT]: bodies (Model units) and probe (SI, barycentric ICRF)."""
    t: float
    bodies: np.ndarray
    r: np.ndarray
    v: np.ndarray
    m: float = 0.0             # probe mass [kg] (finite burns)


@dataclass
class BurnSettings:
    """Finite burns: thrust model, engines, masses and thrust direction mode."""
    model: object              # nbody.burns.BurnModel
    engine: object             # probe engine (nbody.burns.Engine)
    escape_engine: object      # escape stage engine
    stage_mass: float          # mass at escape by stage: stage with propellant + probe [kg]
    escape_by_stage: bool      # escape is performed by the rocket stage (jettisoned after the burn)
    frenet: bool = True        # direction in the Frenet basis (False: inertially fixed)
    # Small RCS burns: kinds from rcs_kinds that fit within the per-maneuver limits
    # (Δv, duration) and the remaining total Δv budget. A limit of 0 = no limit.
    rcs: object = None         # RCS engine (nbody.burns.Engine) or None
    rcs_max_dv: float = 0.0    # [m/s]
    rcs_max_burn: float = 0.0  # [s]
    rcs_budget: float = 0.0    # total RCS Δv budget [m/s]
    rcs_kinds: frozenset = frozenset()
    rcs_used: float = 0.0      # RCS Δv used in the current flight (reset in fly())


@dataclass
class BurnContext:
    """Finite burn during shooting: the control is the Frenet components of Δv."""
    burn: object               # nbody.burns.FiniteBurn
    basis: tuple               # Frenet basis (t, n, b) at the start of the burn
    last: tuple = (0.0, 0.0)   # (mass after the burn, duration [s]) for the nominal components
    engine_kind: str = "main"  # "main", "rcs" or "stage" (escape stage)
    parking: object = None     # escape: parking orbit rotation (3x3 matrix, ParkingControl)


@dataclass
class Aim:
    kind: str                  # "position", "approach", "flyby", "arrival"
    t: float                   # target time [MJD2000 TT]
    body: int | None = None    # body index in the model
    key: str | None = None     # body key in Hermes
    mu: float = 0.0
    rp: float = 0.0            # target periapsis radius [m]
    normal: np.ndarray | None = None    # target plane normal (ICRF); None = smallest inclination
    pole: np.ndarray | None = None      # body rotation axis (ICRF, from the Principia file)
    position: np.ndarray | None = None  # position target relative to the Sun (ICRF) [m]
    number: int = 0            # flyby number (0 = arrival)
    # Arrival without a fixed plane (normal None): target orbit inclination to the equator of ``pole`` [°] (None: the
    # smallest one) and which of the two planes with it (astro.inclined_normals branch +1 / -1; 0: not chosen yet,
    # ``fly`` takes the cheaper one).
    inclination: float | None = None
    branch: int = 0


@dataclass
class Chain:
    """Flyby ``flyby`` (the same object as the target of the maneuver before it), followed by a leg
    without a DSM to the target ``target`` (the same object as the target of the TCM after the flyby);
    the impulse at Pe is the ``pe_burn`` step or None (unpowered flyby)."""
    flyby: Aim
    target: Aim
    pe_burn: object = None     # Step "pe_burn" or None


@dataclass
class Step:
    kind: str                  # "escape", "dsm", "tcm", "pe_burn"
    name: dict                 # maneuver name (labels.maneuver_name)
    t: float                   # [MJD2000 TT]
    ref: str                   # maneuver reference body ("sun" or a planet key)
    guess: object              # Δv vector (ICRF) or, for "pe_burn", the signed tangential Δv [m/s]
    dv_pc: float | None        # Δv from the patched-conic model (for comparison)
    aim: Aim | None
    leg: int
    measured: bool = False     # escape from an orbit measured in the game (OrbitEscapeControl instead of ParkingControl)
    chain: Chain | None = None  # the flyby target is before a leg without a DSM (link_chains)
    retime: bool = False       # TCM after a flyby before a leg without a DSM: time is chosen (tcm_time)
    # With ``chain``: replan the flyby for the leg without a DSM (``refine_chain``). False: the flyby target comes from
    # an n-body flight - the multiple-shooting optimization (``polish_steps``) or the previous recomputation or the
    # correction being flown (``warm_steps``) - where that leg is already continuous in the n-body model. The TCM of a
    # correction from the measured state takes it from the step whose target it aims at (``resume.remaining_steps``).
    replan: bool = True


@dataclass
class Flight:
    maneuvers: list = field(default_factory=list)
    encounters: list = field(default_factory=list)
    track: list = field(default_factory=list)   # [(t, probe r relative to the Sun [AU])]
    converged: bool = True
    # Parking orbit rotation relative to the flight's initial state (3x3 matrix, ICRF): the escape
    # is purely prograde, and the orbit plane and the impulse point are fitted.
    parking: np.ndarray | None = None
    # Target "sun_orbit": the orbit around the Sun after the last flyby (``final.fly_final``) or None.
    final_orbit: dict | None = None
    # ``fly(head=n)``: the same flight cut where ``limit=n`` would have ended it (a Flight), else None.
    head: object = None


# [m] Smallest probe distance from the departure planet assumed in the flight model's choice of harmonics
# (``physics.principia_flight``); a flight that starts on its parking orbit lowers it to that orbit.
NEAR_RADIUS = 1.0e8


# --- hyperbola relative to a body ---------------------------------------------------------

def target_normal(aim, S):
    """Target flyby plane normal, perpendicular to S: the planned plane, the target orbit inclination (arrival)
    or, without either, the smallest inclination."""
    if aim.normal is None and aim.inclination is not None:
        normals = inclined_normals(S, aim.pole, aim.inclination)[0]
        return normals[1] if aim.branch < 0 and len(normals) > 1 else normals[0]
    n = aim.normal if aim.normal is not None else aim.pole   # no plan: smallest inclination
    n = n - (n @ S) * S
    return unit(n)


def approach_point(model, aim):
    """Approach target point relative to the planet [m]: the B point of the planned flyby (where the
    arrival asymptote passes the planet), with the v∞ direction of particle 0. Not the planet center:
    the approach usually hits within a few thousand km, so aiming at the center left the path through
    the planet's interior, where the full geopotential spoils the derivatives and Newton in the B-plane
    could not find a step. Without a periapsis radius in the target or for a bound orbit - the planet
    center."""
    r, v = model.relative(aim.body, 0)
    if not aim.rp or aim.pole is None or specific_energy(r, v, aim.mu) <= 0:
        return np.zeros(3)
    hyp = hyperbola(r, v, aim.mu)
    b = aim.rp * math.sqrt(1.0 + 2.0 * aim.mu / (aim.rp * hyp.vinf**2))
    return b * np.cross(hyp.S, target_normal(aim, hyp.S))


# --- miss ----------------------------------------------------------------------------------

def residuals(model, aim):
    """Miss of each particle [m], array (K, 3). Flyby and arrival: each particle's B-plane miss from its osculating
    hyperbola, in its own B-plane frame and against the target B point for its own v∞ (as if flown alone), and its
    periapsis time error x v∞."""
    K = model.K
    out = np.empty((K, 3))
    if aim.kind == "position":
        rs = model.body(0)[0]
        for k in range(K):
            out[k] = model.particle(k)[0] - rs - aim.position
        return out
    if aim.kind == "approach":
        point = approach_point(model, aim)
        for k in range(K):
            out[k] = model.relative(aim.body, k)[0] - point
        return out
    for k in range(K):
        out[k] = _flyby_miss(model, aim, k)
    return out


def _flyby_miss(model, aim, k):
    """Flyby or arrival miss of particle k [m] (``residuals``)."""
    h = hyperbola(*model.relative(aim.body, k), aim.mu)
    S = h.S
    T = unit(np.cross(S, aim.pole))
    R = np.cross(S, T)
    b = aim.rp * math.sqrt(1.0 + 2.0 * aim.mu / (aim.rp * h.vinf**2))
    dB = h.B - b * np.cross(S, target_normal(aim, S))
    return dB @ T, dB @ R, (model.time * DAY - h.t_from_pe - aim.t * DAY) * h.vinf


def _at_own_periapsis(model, aim, res, stop=None):
    """``res`` (``residuals`` with the model standing at particle 0's periapsis) with the ±δ particles' rows read at
    their own periapses, as particle 0's is: the miss each of them would have flown alone, which Newton's
    derivatives need.

    The particles pass their periapses up to minutes apart, and near an oblate planet the osculating hyperbola turns
    within that time - Cassini at Saturn (periapsis 77 000 km): the +δ particle missed by 1331 km in B·T at particle
    0's periapsis and by 676 km at its own, the Jacobian was 60 % off and each iteration cut the miss only to 0.3-0.45
    of it. Each particle flies on in a copy of the model (``side_model``) to where its r·v = 0: a step from the
    two-body rate of r·v, then a secant step. The model's state does not change."""
    side = model.side_model()
    t0, K = model.time, model.K
    bodies, parts = model.bodies_state(), [model.particle(k) for k in range(K)]
    out = res.copy()
    for k in range(1, K):
        r, v = model.relative(aim.body, k)
        rv0 = float(r @ v)
        rate = float(v @ v) - aim.mu / float(np.linalg.norm(r))      # d(r·v)/dt on the osculating hyperbola
        tau = -rv0 / rate if rate > 0.0 else math.nan                  # [s] to the periapsis
        if not abs(tau) < DAY:         # not near its periapsis (or not finite): the row stays as it is
            continue
        side.set_state(t0, bodies, parts)
        side.propagate(t0 + tau / DAY, stop=stop)
        r, v = side.relative(aim.body, k)
        rv1 = float(r @ v)
        if rv1 != rv0:
            side.propagate(t0 + (tau - rv1 * tau / (rv1 - rv0)) / DAY, stop=stop)
        out[k] = _flyby_miss(side, aim, k)
    return out


def _window(base_t, aim):
    """Half-width of the window [days] in which we look for periapsis around the planned time."""
    return float(np.clip(0.3 * (aim.t - base_t), 1.0, 20.0))


def rotation(w):
    """Rotation matrix for rotation vector w (axis · angle [rad]), Rodrigues' formula."""
    angle = float(np.linalg.norm(w))
    if angle < 1e-15:
        return np.eye(3)
    k = np.asarray(w, dtype=float) / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


class ParkingControl:
    """Escape from a parking orbit fitted to the n-body model, purely prograde impulse.

    In Principia the escape impulse is simplest to perform as pure prograde (tangent) in the
    "<planet>-centred inertial" frame, with the parking orbit plane set at the start. So instead of
    adding normal / binormal components we rotate the parking orbit (as a rigid body, about the
    planet's center). Control u = (prograde Δv, a_r, a_h) [m/s]: rotation by angle a_r / v_c about the
    direction to the impulse point (changes the plane: inclination and LAN) and a_h / v_c about the
    orbit normal (shifts the impulse point along the orbit); axes from the initial orbit, v_c - orbital
    speed. Angles in m/s so that the ±δ perturbation for derivatives and the Newton step limit work as for Δv.
    """

    def __init__(self, base, rb, vb, basis=None):
        self.base, self.rb, self.vb = base, rb, vb
        self.r_rel, self.v_rel = base.r - rb, base.v - vb
        self.vc = float(np.linalg.norm(self.v_rel))
        self.axes = (unit(self.r_rel), unit(np.cross(self.r_rel, self.v_rel)))
        self.basis_fn = basis          # (r, v) -> Frenet basis (finite burns)

    def matrix(self, u):
        return rotation((u[1] * self.axes[0] + u[2] * self.axes[1]) / self.vc)

    def state(self, u):
        """(r, v) of the probe before the impulse on the rotated parking orbit [SI, barycentric ICRF]."""
        R = self.matrix(u)
        return self.rb + R @ self.r_rel, self.vb + R @ self.v_rel

    def impulse(self, u):
        """State before the impulse and the prograde impulse vector (relative to the planet)."""
        r, v = self.state(u)
        return r, v, u[0] * unit(v - self.vb)

    def snapshot(self, u):
        r, v = self.state(u)
        return Snapshot(self.base.t, self.base.bodies, r, v, self.base.m)

    def burn(self, u):
        """Finite burn: (r, v, Frenet components, basis) - thrust only along the tangent."""
        r, v = self.state(u)
        return r, v, np.array([u[0], 0.0, 0.0]), self.basis_fn(r, v)


class OrbitEscapeControl:
    """Escape from an orbit measured in the game: the orbit can no longer be rotated, the impulse time changes.

    Control u = (prograde Δv, normal Δv, s) [m/s]: impulse at time t_b = base.t + Δt, where
    Δt = s·r/v_c² (shifting the impulse point along the orbit by angle s/v_c - same scale as in ParkingControl),
    components along the velocity and the orbit normal (r × v) relative to the planet at the impulse time. Each
    ±δ variant flies from ``base`` along the orbit to its own impulse time, then all to a common
    time. The shift is limited to ±½ period (``window``).
    Finite burn (``burn``): t_b is the burn start, Frenet components (tangent, 0, binormal) -
    on a nearly circular orbit the Principia binormal is the orbit normal.
    """

    timed = True

    def __init__(self, model, base, ref, basis=None, stop=None):
        self.model, self.base, self.ref, self.stop = model, base, ref, stop
        rb, vb = model.body_rv(base.bodies, ref)
        r, v = base.r - rb, base.v - vb
        self.rn, self.vc = float(np.linalg.norm(r)), float(np.linalg.norm(v))
        mu = model.system.bodies[ref].mu
        a = 1.0 / (2.0 / self.rn - self.vc**2 / mu)
        self.window = 0.5 * (period(a, mu) if a > 0 else 2 * math.pi * self.rn / self.vc)
        self.basis_fn = basis
        self._cache = {}

    def dt(self, u):
        """Shift of the impulse time [s]."""
        return float(np.clip(u[2] * self.rn / self.vc**2, -self.window, self.window))

    def at(self, u):
        """Probe state before the impulse (Snapshot) at time t_b(u)."""
        key = round(self.dt(u), 9)
        if key not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = move(self.model, self.base, self.base.t + key / DAY, stop=self.stop)
        return self._cache[key]

    def axes(self, snap):
        rb, vb = self.model.body_rv(snap.bodies, self.ref)
        r, v = snap.r - rb, snap.v - vb
        return unit(v), unit(np.cross(r, v))

    def impulse(self, u):
        snap = self.at(u)
        t, n = self.axes(snap)
        return snap.r, snap.v, u[0] * t + u[1] * n

    def snapshot(self, u):
        return self.at(u)

    def matrix(self, u):
        return None            # the orbit is not rotated

    def burn(self, u):
        """Finite burn: (r, v, Frenet components, basis) at the start of the burn."""
        snap = self.at(u)
        return snap.r, snap.v, np.array([u[0], 0.0, u[1]]), self.basis_fn(snap.r, snap.v)

    def synchronized(self, variants, burn=None):
        """Variants after the impulse / burn at a common time: (time, bodies, [(r, v)])."""
        if burn is None:
            after = [(self.at(u), self.impulse(u)[2]) for u in variants]
            t0 = max(s.t for s, _ in after)
            parts, bodies = [], None
            for s, dv in after:
                moved = move(self.model, Snapshot(s.t, s.bodies, s.r, s.v + dv, s.m), t0, stop=self.stop)
                parts.append((moved.r, moved.v))
                bodies = moved.bodies
            return t0, bodies, parts
        eng = burn.burn.engine
        starts = [self.at(u) for u in variants]
        t0 = max(s.t + eng.duration(float(np.linalg.norm(self.burn(u)[2])), s.m) / DAY
                 for s, u in zip(starts, variants))
        parts, bodies = [], None
        for k, (s, u) in enumerate(zip(starts, variants)):
            r0, v0, comps, basis = self.burn(u)
            (r, v, m, bodies_k), dur = burn.burn.run(s.t, s.bodies, r0, v0, s.m, comps, t0, basis, self.stop)
            parts.append((r, v))
            if k == 0:
                bodies, burn.last = bodies_k, (m, dur)
        return t0, bodies, parts


class Evaluation(NamedTuple):
    """Result of ``evaluate``: the residuals of every particle (the probe first, then its ±δ versions), whether the
    periapsis was reached and the recorded track."""
    res: np.ndarray
    hit: bool
    track: list


class Solution(NamedTuple):
    """Result of ``solve``: the control (impulse, Frenet components or escape control), the largest miss [m], whether
    the periapsis was reached, the recorded track, convergence and the Jacobian of the miss at that control
    (``jacobian`` of its evaluation; None when it has none)."""
    dv: np.ndarray
    miss: float
    hit: bool
    track: list
    ok: bool
    jac: np.ndarray | None = None


def jacobian(res):
    """Derivatives of the probe's miss over the control [m per m/s], 3 x 3: central differences of the ±δ particles'
    rows of an evaluation's misses (``Evaluation.res``). None without those rows (the probe flown alone) or when one
    of them is not finite (a ±δ particle passed through a body)."""
    if len(res) < N_PARTICLES:
        return None
    J = np.column_stack([(res[1 + 2 * j] - res[2 + 2 * j]) / (2 * DELTA) for j in range(3)])
    return J if np.all(np.isfinite(J)) else None


def evaluate(model, base, dv, aim, stop=None, burn=None, control=None, delta=DELTA):
    """Integrates from ``base`` with the maneuver (plus the ±δ versions) to the target. Returns an Evaluation (misses,
    hit, track).

    Without ``burn``: dv is the impulse (ICRF) at time base.t. With ``burn`` (BurnContext): dv is the Frenet
    components of a finite burn starting at base.t; each version is integrated separately (they have
    different durations) to a common time after the longest, then they fly together.
    With ``control`` (ParkingControl): dv is the escape control (prograde Δv and parking orbit rotation).
    With ``control`` OrbitEscapeControl (orbit measured in the game): dv = (prograde Δv, normal Δv, impulse
    time shift); the variants start at different times and are equalized by control.synchronized.
    delta - the ±δ of the versions [m/s]; 0: every particle flies as the probe (its own trajectory alone).
    A one-particle ``model`` (``Model.coast_model``) flies the probe alone, without the ±δ versions: one row of
    misses.
    """
    variants = [np.asarray(dv, dtype=float)]
    for j in range(3):
        for s in (1.0, -1.0):
            d = np.zeros(3)
            d[j] = s * delta
            variants.append(variants[0] + d)
    variants = variants[:model.K]
    if getattr(control, "timed", False):
        t0, bodies, parts = control.synchronized(variants, burn)
    elif burn is None:
        t0, bodies = base.t, base.bodies
        if control is None:
            parts = [(base.r, base.v + u) for u in variants]
        else:
            parts = [(r, v + dv_k) for r, v, dv_k in map(control.impulse, variants)]
    else:
        eng = burn.burn.engine
        size = (lambda u: abs(u[0])) if control is not None else (lambda u: float(np.linalg.norm(u)))
        t0 = base.t + max(eng.duration(size(u), base.m) for u in variants) / DAY
        parts = []
        for k, u in enumerate(variants):
            r0, v0, comps, basis = control.burn(u) if control is not None else (base.r, base.v, u, burn.basis)
            (r, v, m, bodies_k), dur = burn.burn.run(base.t, base.bodies, r0, v0, base.m, comps, t0, basis, stop)
            parts.append((r, v))
            if k == 0:
                bodies, burn.last = bodies_k, (m, dur)
    track = []
    model.set_state(t0, bodies, parts)
    if aim.kind in ("position", "approach"):
        model.propagate(aim.t, record=track, stop=stop)
        hit = False
    else:
        w = _window(base.t, aim)
        if aim.t - w > t0:
            model.propagate(aim.t - w, record=track, stop=stop)
        hit = model.propagate(aim.t + w, periapsis_of=aim.body, record=track, stop=stop)
        if hit and model.K > 1:
            return Evaluation(_at_own_periapsis(model, aim, residuals(model, aim), stop), hit, track)
    return Evaluation(residuals(model, aim), hit, track)


def link_chains(steps):
    """Sets ``Step.chain`` on maneuvers whose target (a flyby) is before a leg without a DSM: such a
    leg is recognized by the TCM after the flyby (a "tcm" step on the same leg as the flyby
    and its impulse at Pe). The other steps get chain = None."""
    last, pe = None, None
    for step in steps:
        step.chain, step.retime = None, False
    for step in steps:
        if step.kind == "pe_burn":
            pe = step
            continue
        if step.kind == "tcm" and last is not None and step.aim is not None \
                and step.aim.kind in ("flyby", "arrival") and last.aim.kind == "flyby":
            last.chain = Chain(last.aim, step.aim, pe if pe is not None and pe.leg == step.leg else None)
            step.retime = True
        pe = None
        last = step if step.aim is not None and step.aim.kind == "flyby" else None
    return steps


def approach_distance(model, aim):
    """Distance from the planet below which we already aim at the B-plane [m]: half the sphere of influence."""
    rb = model.body(aim.body)[0] - model.body(0)[0]
    return soi_radius(0.5 * float(np.linalg.norm(rb)), aim.mu, model.system.bodies[0].mu)


def solve(model, base, dv0, aim, correct=True, stop=None, on_message=None, label="", burn=None, control=None,
          tol=TOLERANCE):
    """Newton for a single leg. Returns a Solution (dv, miss [m], hit, track, converged).

    dv - ICRF impulse or, with ``burn``, the Frenet components of a finite burn; with ``control``
    the escape control (ParkingControl).
    tol - the miss Newton iterates below [m]; below TOLERANCE (POLISH_TOLERANCE) it is an aim only: a miss that does
    not get there still converges below TOLERANCE.
    On return the model stands at the target point for the returned dv.
    """
    dv = np.array(dv0, dtype=float)
    first = None               # evaluation of dv for ``aim``, the model standing at its end (handed to _newton)
    if correct and aim.kind in ("flyby", "arrival"):
        first = _safe_evaluate(model, base, dv, aim, stop, burn, control)
        if not _finite(first):
            # The guess flies through a body's center (point mass: the integration breaks down). A guess off by a
            # little more than usual can do that, e.g. after a flyby at another speed than planned; a slightly
            # scaled Δv passes the body at some distance, and the aiming below corrects it from there.
            dv, first = _scaled_guess(model, base, dv, aim, stop, burn, control, on_message, label, first)
        # A trajectory still through a body's center (e.g. a TCM's zero guess, which no scale changes): the coarse
        # aiming integrates only up to the target time, before the probe gets there; when it cannot either,
        # _newton reports FlightFailed.
        near = approach_distance(model, aim)
        if not _finite(first) or np.max(np.abs(first[0][0])) > near:
            dv, first = _approach(model, base, dv, aim, near, stop, on_message, label, burn, control)
    return _newton(model, base, dv, aim, tol if correct else None, stop, on_message, label, burn, control,
                   first, accept=TOLERANCE)


def finish_in_full(model, base, dv, aim, jac, stop=None, on_message=None, label="", burn=None, control=None,
                   tol=TOLERANCE):
    """A maneuver solved in the cheap model (``model.CruiseModel`` of ``model``) finished in the full ``model``: what
    ``solve(model, ...)`` does from that solution, flown by the probe alone. Returns a Solution (without a Jacobian);
    the model stands at the target point for the returned dv.

    dv, jac - the cheap model's solution for ``aim`` and its Jacobian there (``Solution.jac``, or None).
    ``solve`` flies the probe with its six ±δ particles and uses their derivatives for one Newton step at most, since
    the cheap model's solution misses by kilometers in the full one (Cassini 1997 in Sol: 414 s of 964 s). Here the
    probe flies in the one-particle model (``Model.coast_model``): when it misses by TOLERANCE or more, one Newton
    step with ``jac`` (the derivatives of the two models agree to 3e-7 on Voyager 2, development notes)
    and a second flight. The result is the full model's own flight and counts only when that flight hits below
    TOLERANCE, whatever the cheap model and its Jacobian were; otherwise ``solve`` finishes the maneuver from dv as
    before (``_probe_alone``). Measurements: development notes.
    tol - as in ``solve``: with POLISH_TOLERANCE the probe alone counts only below it."""
    one = model.coast_model()
    if one is not model:
        alone = _probe_alone(one, base, dv, aim, jac, stop, on_message, label, burn, control, tol)
        if alone is not None:
            model.take_state(one)
            return alone
        if on_message:
            on_message(tr("nbody.label_probe_alone_missed", label=label))
    return solve(model, base, dv, aim, True, stop, on_message, label, burn, control, tol=tol)


def _probe_alone(one, base, dv, aim, jac, stop, on_message, label, burn, control, tol=TOLERANCE):
    """``finish_in_full`` in the one-particle model ``one``: the Solution of the flight that hits ``aim`` below
    ``tol``, with ``one`` standing at its end, or None - no hit after the one step, no Jacobian for it, a step
    above the limit of ``_newton`` (the cheap model's solution is then far from the full one's), or an integration
    that breaks down."""
    dv = np.array(dv, dtype=float)
    flown = _evaluate_alone(one, base, dv, aim, stop, burn, control)
    if flown is None:
        return None
    err = flown.res[0]
    if not np.max(np.abs(err)) < tol:
        if jac is None or not np.all(np.isfinite(jac)):
            return None
        step = lstsq(jac, -err)
        if not np.linalg.norm(step) <= _step_cap(aim, dv):
            return None
        size_prev = dv_size(dv, control)
        dv = dv + step
        flown = _evaluate_alone(one, base, dv, aim, stop, burn, control)
        if flown is None:
            return None
        err = flown.res[0]
        if on_message:
            size = dv_size(dv, control)
            on_message(f"{label}:")
            on_message(tr("nbody.iteration_n_miss_km_km", n=1, km=_miss_km(err, tol), dv=size,
                          change=size - size_prev))
        if not np.max(np.abs(err)) < tol:
            return None
    return Solution(dv, float(np.max(np.abs(err))), flown.hit, flown.track, True)


def _miss_km(err, tol):
    """The largest miss component [km] as shown in the iteration log: to 0.1 km, and to 0.1 m when the iterations aim
    below TOLERANCE (polishing), where every line would otherwise read 0.0 km."""
    return fmt_num(np.max(np.abs(err)) / 1e3, 1 if tol >= TOLERANCE else 4)


def _evaluate_alone(one, base, dv, aim, stop, burn, control):
    """evaluate() of the probe alone (``_probe_alone``), or None when its integration breaks down or its miss is not
    finite."""
    try:
        flown = evaluate(one, base, dv, aim, stop, burn, control)
    except IntegrationError:
        return None
    return flown if np.all(np.isfinite(flown.res[0])) else None


def _step_cap(aim, dv):
    """Largest Newton step of a control dv [m/s] (``_newton``)."""
    return max(200.0 if aim.kind == "approach" else 50.0, 0.5 * np.linalg.norm(dv))


# Scales of the guess Δv tried when its trajectory passes through a body's center (solve).
GUESS_SCALES = (1.002, 0.998, 1.005, 0.995, 1.01, 0.99, 1.02, 0.98, 1.05, 0.95)
# The coarse aiming goes on when the trajectory it leaves still passes through a body (``_approach``): up to
# APPROACH_RETRIES times, each down to APPROACH_SHRINK x the miss it reached.
APPROACH_RETRIES = 3
APPROACH_SHRINK = 0.1


def _finite(evaluation):
    """Whether the probe's trajectory of an evaluation (``_safe_evaluate``) reached its end."""
    return bool(np.all(np.isfinite(evaluation[0][0])))


def _scaled_guess(model, base, dv, aim, stop, burn, control, on_message, label, first):
    """The first Δv scaled by GUESS_SCALES whose trajectory does not break down, with its evaluation for ``aim``
    (the model standing at its end); when none does, (dv, first) as given."""
    for scale in GUESS_SCALES:
        trial = _safe_evaluate(model, base, dv * scale, aim, stop, burn, control)
        if _finite(trial):
            if on_message:
                on_message(tr("nbody.label_guess_through_body_scaled", label=label, pct=f"{(scale - 1) * 100:+.1f}"))
            return dv * scale, trial
    return dv, first


def _approach(model, base, dv, aim, near, stop, on_message, label, burn, control):
    """Coarse aiming at the planned B point of ``aim`` (an "approach" target) to within ``near`` [m], then the
    evaluation of its Δv for ``aim``. Returns (dv, that evaluation); the model stands at its end.

    The trajectory left by the coarse aiming can still pass deep inside the planet: Merkury 1969 in the Principia
    model, DSM 3 stopped 6523 km from the B point and its trajectory then passed 1105 km from Mercury's center
    (radius 2440 km), where the harmonics up to degree 10 grow as (R/r)ⁿ⁺² and a ±δ particle broke down, so the whole
    evaluation was infinite. The coarse aiming then goes on from where it stopped, each time down to APPROACH_SHRINK x
    the miss it reached (at most APPROACH_RETRIES times), and only then the scaled Δv (GUESS_SCALES) is tried. A
    flight whose evaluation after the first coarse aiming is finite is not changed."""
    approach = Aim("approach", aim.t, aim.body, aim.key, aim.mu, aim.rp, aim.normal, aim.pole)
    text = tr("nbody.label_approach_aiming_planet_position", label=label)
    dv, miss = _newton(model, base, dv, approach, near, stop, on_message, text, burn, control)[:2]
    first = _safe_evaluate(model, base, dv, aim, stop, burn, control)
    for _ in range(APPROACH_RETRIES):
        if _finite(first):
            break
        tol = APPROACH_SHRINK * miss
        if on_message:
            on_message(tr("nbody.label_approach_through_body_closer", label=label, km=fmt_num(tol / 1e3, 1)))
        closer, closer_miss = _newton(model, base, dv, approach, tol, stop, on_message, text, burn, control)[:2]
        if not closer_miss < miss:
            break              # the coarse aiming gets no closer
        dv, miss = closer, closer_miss
        first = _safe_evaluate(model, base, dv, aim, stop, burn, control)
    if not _finite(first):
        dv, first = _scaled_guess(model, base, dv, aim, stop, burn, control, on_message, label, first)
    return dv, first


class FlightFailed(RuntimeError):
    """The flight cannot be computed (e.g. the initial trajectory passes through the planet's center)."""


def _safe_evaluate(model, base, dv, aim, stop, burn, control=None):
    """evaluate(), but a trajectory passing through a body's center (infinite values in the integration)
    is returned as an infinite miss - Newton rejects such a step instead of aborting the computation."""
    try:
        return evaluate(model, base, dv, aim, stop, burn, control)
    except IntegrationError as e:
        if not e.non_finite:
            raise
        return Evaluation(np.full((model.K, 3), np.inf), False, [])


def _through_body_text(model, base, dv, aim, stop, burn, control, label):
    """Message of a maneuver whose initial trajectory breaks down (``_newton``): whether the probe's own trajectory
    passes through a body's center or only one of the ±δ particles of the derivatives does. All particles fly in one
    integrator, so one of them breaking down stops all; the probe is flown alone again (every particle starting as
    it, ``evaluate`` with delta 0) to tell the two apart."""
    try:
        evaluate(model, base, dv, aim, stop, burn, control, delta=0.0)
    except IntegrationError as e:
        if not e.non_finite:
            raise
        return tr("nbody.label_initial_trajectory_passes_through", label=label)
    return tr("nbody.label_derivative_particle_through_body", label=label)


def dv_size(dv, control):
    """Control Δv for the log: for escape from a parking orbit only the prograde component (the others
    are an orbit rotation or an impulse time shift, in m/s only nominally)."""
    return abs(float(dv[0])) if control is not None else float(np.linalg.norm(dv))


def _newton(model, base, dv, aim, tol, stop, on_message, label, burn=None, control=None, first=None, accept=None):
    """Newton iterations until miss < tol (tol=None: a single integration only); converged below tol, or below
    ``accept`` when that is larger (``solve`` aiming below TOLERANCE).

    first - (misses, hit, track) of dv already evaluated for ``aim``, with the model standing at its end (``solve``
    evaluates the guess to choose the approach): it is not integrated again."""
    res, hit, track = first if first is not None else _safe_evaluate(model, base, dv, aim, stop, burn, control)
    if not np.all(np.isfinite(res[0])):
        raise FlightFailed(_through_body_text(model, base, dv, aim, stop, burn, control, label))
    err = res[0]
    current = True
    size_prev = dv_size(dv, control)
    for it in range(MAX_ITER if tol is not None else 0):
        if np.max(np.abs(err)) < tol:
            break
        J = jacobian(res)
        if J is None:
            break      # one of the perturbed particles passed through the body - no derivatives
        step = lstsq(J, -err)
        cap = _step_cap(aim, dv)
        if np.linalg.norm(step) > cap:
            step *= cap / np.linalg.norm(step)
        lam, accepted = 1.0, False
        for _ in range(6):
            trial = dv + lam * step
            r2, h2, t2 = _safe_evaluate(model, base, trial, aim, stop, burn, control)
            if np.linalg.norm(r2[0]) < np.linalg.norm(err):
                dv, res, hit, track, err, accepted, current = trial, r2, h2, t2, r2[0], True, True
                break
            current = False
            lam /= 2.0
        if on_message:
            if it == 0:
                on_message(f"{label}:")
            size = dv_size(dv, control)
            on_message(tr("nbody.iteration_n_miss_km_km", n=it + 1, km=_miss_km(err, tol), dv=size,
                          change=size - size_prev))
            size_prev = size
        if not accepted:
            break
    if not current:
        res, hit, track = evaluate(model, base, dv, aim, stop, burn, control)
        err = res[0]
    miss = float(np.max(np.abs(err)))
    return Solution(dv, miss, hit, track, miss < max(tol or TOLERANCE, accept or 0.0), jacobian(res))


# --- flight ---------------------------------------------------------------------------------

def snapshot(model):
    r, v = model.particle(0)
    return Snapshot(model.time, model.bodies_state(), r, v)


def ref_index(model, ref):
    return 0 if ref == "sun" else model.system.index(principia_name(ref))


def lstsq(a, b):
    """Least-squares solution of a·x = b with the minimum norm (also for a rank-deficient or wide ``a``).

    LAPACK gelsy (rank-revealing QR) instead of numpy's lstsq (gelsd): on the multiple-shooting Jacobians
    (about 180 x 211, condition number up to ~1e5, full row rank) it gives the same solution as the SVD drivers
    (gelsd, gelss) to ~1e-13, below the attainable accuracy, and is 2-4x faster. The access violations once
    blamed on gelsd came from OpenBLAS 0.3.34 (its DGEMM overflows the stack on Windows with AMD Zen 4/5,
    OpenBLAS issue #6013) and hit every driver, gelsy too; environment.yml pins OpenBLAS 0.3.33."""
    from scipy.linalg import lstsq as scipy_lstsq
    return scipy_lstsq(a, b, lapack_driver="gelsy")[0]


def gravity(model, bodies, r):
    """Probe acceleration at point r (point masses + J2, as in the integrator) and
    body accelerations (point masses) [SI].

    J2 is needed: on a parking orbit and at flyby periapsis the trajectory sensitivity derivatives
    are huge, so even a 0.015 m/s² difference (Earth's J2 in low orbit) matters.
    A point r coinciding with a body (e.g. the acceleration of the planet itself) gets no contribution from it.
    """
    N = model.N
    pos = bodies.reshape(N, 6)[:, :3] * AU
    mu = np.array([b.mu for b in model.system.bodies])
    d = pos[:, None, :] - pos[None, :, :]                 # d[i, j] = r_i − r_j
    dist3 = np.linalg.norm(d, axis=2) ** 3
    np.fill_diagonal(dist3, np.inf)
    a_bodies = -np.einsum("j,ijk->ik", mu, d / dist3[:, :, None])
    ds = r - pos
    dn = np.linalg.norm(ds, axis=1)
    dn[dn == 0] = np.inf
    a_sc = -np.sum(mu[:, None] * ds / dn[:, None] ** 3, axis=0)
    for i, b in enumerate(model.system.bodies):
        if b.j2 and b.reference_radius and np.isfinite(dn[i]):
            k = b.pole
            z = ds[i] @ k
            r2 = dn[i] ** 2
            c = 1.5 * b.mu * b.j2 * b.reference_radius**2
            a_sc += c / dn[i] ** 5 * ((5 * z * z / r2 - 1) * ds[i] - 2 * z * k)
    return a_sc, a_bodies, pos, bodies.reshape(N, 6)[:, 3:] * model.V


def maneuver_components(model, bodies, r, v, dv, frame_keys):
    """Frenet components of impulse dv in the given frames (like the Principia flight planner).

    Frenet basis in a given frame: tangent along the velocity, normal toward the trajectory's curvature
    (the acceleration component perpendicular to the velocity), binormal = tangent × normal. Velocity
    and acceleration are computed relative to the frame's center, with the full n-body field (no J2).
    """
    a_sc, a_b, pos, vel = gravity(model, bodies, r)
    out = []
    for fk in frame_keys:
        kind, _, key = fk.partition(":")
        i = 0 if kind == "helio" else model.system.index(principia_name(key))
        r_rel, v_rel, a_rel = r - pos[i], v - vel[i], a_sc - a_b[i]
        if kind == "sunorbit":
            rb, vb = pos[i] - pos[0], vel[i] - vel[0]
            omega = np.cross(rb, vb) / (rb @ rb)
            v_rel = v_rel - np.cross(omega, r_rel)
            a_rel = a_rel - 2 * np.cross(omega, v_rel) - np.cross(omega, np.cross(omega, r_rel))
        t, n, b = frames.frenet_components(v_rel, a_rel, dv)
        comp = {"frame": fk, "tangent": t, "normal": n, "binormal": b}
        if kind == "helio":
            comp["ksp"] = [float(c) for c in frames.ksp_components(r_rel, v_rel, dv)]
        else:
            comp["distance_m"] = float(np.linalg.norm(r_rel))
        comp["speed_m_s"] = float(np.linalg.norm(v_rel))
        out.append(comp)
    return out


def _frame_keys(step, udp):
    """Maneuver frames: the planet for maneuvers at a planet, the Sun and the leg's planets for DSM/TCM."""
    if step.ref != "sun":
        return [f"inertial:{step.ref}"]
    keys = ["helio"]
    for k in dict.fromkeys((udp.names[step.leg], udp.names[step.leg + 1])):
        keys += [f"inertial:{k}", f"sunorbit:{k}"]
    return keys


def parking_control(model, step, snap, basis=None, stop=None):
    """Escape control: ParkingControl, and OrbitEscapeControl for an orbit measured in the game
    (None for other maneuvers)."""
    if step.kind != "escape":
        return None
    if step.measured:
        return OrbitEscapeControl(model, snap, ref_index(model, step.ref), basis, stop)
    rb, vb = model.body_rv(snap.bodies, ref_index(model, step.ref))
    return ParkingControl(snap, rb, vb, basis)


def make_maneuver(model, step, snap, dv, miss, converged, udp):
    i = ref_index(model, step.ref)
    rb, vb = model.body_rv(snap.bodies, i)
    comps = maneuver_components(model, snap.bodies, snap.r, snap.v, dv, _frame_keys(step, udp))
    return Maneuver(kind=step.kind, name=step.name, t=snap.t, ref=step.ref, dv=np.asarray(dv, dtype=float),
                    r_rel=snap.r - rb, v_rel=snap.v - vb, mu_ref=model.system.bodies[i].mu,
                    dv_pc=step.dv_pc, leg=step.leg, miss=miss, converged=converged, components=comps)


def make_encounter(model, aim, hit, miss, converged):
    r, v = model.relative(aim.body, 0)
    hyp = hyperbola(r, v, aim.mu)
    t_pe = model.time if hit else model.time - hyp.t_from_pe / DAY
    rp = float(np.linalg.norm(r)) if hit else hyp.rp
    # v∞ from the energy in the point-mass + J2 field the probe flies in (the osculating hyperbola's is per cent off
    # at a low periapsis).
    vinf = target_orbit.vinf(r, v, aim.mu, probe_oblateness(model.system, aim.body))
    return Encounter(number=aim.number, body=aim.key, t_pe=t_pe, t_pe_plan=aim.t, rp=rp, rp_plan=aim.rp,
                     vinf=vinf, inclination=math.degrees(math.acos(np.clip(hyp.h @ aim.pole, -1, 1))),
                     r_rel=r, v_rel=v, hit=hit, miss=miss, converged=converged,
                     b_plane=float(np.linalg.norm(hyp.B)))


def move(model, snap, t, track=None, stop=None):
    """Free flight of the probe from ``snap`` to time t (also backward), with one probe particle
    (``Model.coast_model``)."""
    if t == snap.t:
        return snap
    coast = getattr(model, "coast_model", None)
    model = coast() if coast is not None else model
    model.set_state(snap.t, snap.bodies, [(snap.r, snap.v)])
    model.propagate(t, record=track if t > snap.t else None, stop=stop)
    r, v = model.particle(0)
    return Snapshot(model.time, model.bodies_state(), r, v, snap.m)
