"""MGA-1DSM trajectory model with multi-revolution Lambert arcs (UDP for pygmo).

Each leg:

    body A --(free coast, eta*T)--> DSM --(Lambert arc, (1-eta)*T)--> body B

Unlike ``pk.trajopt.mga_1dsm``, the Lambert arcs may make many revolutions around the Sun
(resonant flybys), and the whole trajectory is computed in one place (``trajectory``), used by
the objective function, the report and the plots.
"""

import math
from dataclasses import dataclass

import numpy as np

import pykep as pk

from hermes.astro import frames
from hermes.astro.final_orbit import apoapsis_burn
from hermes.astro.formulas import flyby_bend
from hermes.astro.bodies import Barycentre, BarycentricBody, Body, center_mu, leg_centers
from hermes.conic.encounter import Encounter, leg_encounter
from hermes.mission.config import MissionConfig

# numba is required: the objective function is computed in compiled code (conic_fast). Without it (or when
# numba cannot store the compiled code - RuntimeError, not only ImportError) Hermes still works through
# trajectory(), but the optimization is many times slower and --self-test reports an error.
try:
    from hermes.conic import fast as conic_fast
    CONIC_FAST_ERROR = None
except Exception as e:
    conic_fast = None
    CONIC_FAST_ERROR = f"{type(e).__name__}: {e}"


@dataclass
class Leg:
    """One leg. Heliocentric vectors in the J2000 ecliptic, SI (m, m/s) - also for arcs around the
    barycenter (legs to or from an outer planet, bodies.leg_centers). Times in MJD2000 (days since
    2000-01-01 00:00)."""

    origin: str
    target: str
    t_start: float             # epoch of departure/flyby at the start of the leg
    tof: float                 # leg time of flight [days]
    r_start: np.ndarray        # position of the leg's start body
    v_planet_start: np.ndarray # velocity of the leg's start body
    v_in: np.ndarray           # probe velocity before the flyby (None on the first leg)
    v_out: np.ndarray          # probe velocity after departure/flyby
    flyby_rp: float            # flyby periapsis radius [m] (NaN on the first leg)
    t_dsm: float               # DSM epoch
    r_dsm: np.ndarray          # DSM position
    v_dsm_before: np.ndarray   # probe velocity just before the DSM
    v_dsm_after: np.ndarray    # probe velocity just after the DSM (start of the Lambert arc)
    v_arrival: np.ndarray      # probe velocity at the leg's target body
    revs: int                  # number of full revolutions of the Lambert arc
    dsm: bool = True           # False: leg without a DSM (a single Lambert arc from body to body)
    flyby_dv: float = 0.0      # powered flyby impulse at the start of the leg [m/s]
    flyby_turn_dv: float = 0.0 # part of flyby_dv for an extra turn of the v∞ direction outside the SOI [m/s]
    flyby_powered: bool = False  # powered flyby at the start of the leg (always without a DSM, optional with a DSM)
    flyby_free: bool = False   # free flyby on a leg without a DSM: flyby_dv is the v∞ mismatch (penalty)
    resonance: tuple | None = None  # (k probe revolutions, n planet revolutions) required on this leg
    resonance_ok: bool = True  # the Lambert arc has the required k revolutions (False: penalty in the objective)
    encounter_dv: float = 0.0  # mid-leg encounter cost in the objective [m/s] (conic.encounter)
    encounter: Encounter | None = None  # the worst mid-leg encounter with a positive cost

    @property
    def dsm_dv(self):
        return float(np.linalg.norm(self.v_dsm_after - self.v_dsm_before))

    @property
    def t_end(self):
        return self.t_start + self.tof


@dataclass
class Trajectory:
    legs: list
    vinf_launch: float         # [m/s]
    departure_dv: float        # escape burn from the parking orbit [m/s]
    vinf_arrival: float        # [m/s]
    arrival_dv: float          # arrival cost depending on the target type [m/s]
    total_dv: float            # objective function value [m/s]
    t_arrival: float           # [MJD2000]
    r_arrival_planet: np.ndarray
    v_arrival_planet: np.ndarray
    launch_excess_dv: float = 0.0  # part of the escape burn beyond the rocket's capability [m/s]
    # Target "sun_orbit": the last flyby (periapsis radius [m]) and the probe velocity after it (heliocentric).
    final_rp: float = math.nan
    v_final: np.ndarray | None = None

    @property
    def dsm_total(self):
        return sum(leg.dsm_dv for leg in self.legs)


RESONANCE_PENALTY = 10_000.0   # [m/s] added to the objective when no Lambert arc has the required k revolutions


def _swept(r1, r2, h):
    """Angle from r1 to r2 in the direction of motion (about the normal h) [rad], in [0, 2π)."""
    c0 = r1[1] * r2[2] - r1[2] * r2[1]
    c1 = r1[2] * r2[0] - r1[0] * r2[2]
    c2 = r1[0] * r2[1] - r1[1] * r2[0]
    hn = math.sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
    if not hn > 0.0:          # radial motion (e.g. a degenerate flyby at the range edge) - no angle
        return math.nan
    s = (c0 * h[0] + c1 * h[1] + c2 * h[2]) / hn
    return math.atan2(s, r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2]) % (2.0 * math.pi)


def coast_angle(r0, v0, r1, t, mu=pk.MU_SUN):
    """Angle swept by the probe in free coast from (r0, v0) to r1 in time t [s], including full revolutions."""
    h = (r0[1] * v0[2] - r0[2] * v0[1], r0[2] * v0[0] - r0[0] * v0[2], r0[0] * v0[1] - r0[1] * v0[0])
    rn = math.sqrt(r0[0] ** 2 + r0[1] ** 2 + r0[2] ** 2)
    energy = 0.5 * (v0[0] ** 2 + v0[1] ** 2 + v0[2] ** 2) - mu / rn
    full = 0
    if energy < 0:
        a = -mu / (2.0 * energy)
        full = int(t // (2.0 * math.pi * math.sqrt(a ** 3 / mu)))
    return 2.0 * math.pi * full + _swept(r0, r1, h)


def lambert_revolutions(lp, sol, r1, r2, before=0.0):
    """Probe revolutions around the Sun on a leg: free-coast angle ``before`` [rad] plus the Lambert arc
    of solution ``sol`` (full revolutions of the arc and the angle from r1 to r2 in the direction of motion)."""
    v0 = lp.v0[sol]
    h = (r1[1] * v0[2] - r1[2] * v0[1], r1[2] * v0[0] - r1[0] * v0[2], r1[0] * v0[1] - r1[1] * v0[0])
    return (before + 2.0 * math.pi * ((sol + 1) // 2) + _swept(r1, r2, h)) / (2.0 * math.pi)


def resonant_solutions(lp, r1, r2, k, before=0.0):
    """Indices of the Lambert solutions with which the probe makes k revolutions on the leg (rounded).

    A degenerate state (NaN angle, e.g. zero angular momentum) does not satisfy the resonance - the
    optimizer hits such points at the edges of the variable ranges."""
    out = []
    for s in range(len(lp.v0)):
        revs = lambert_revolutions(lp, s, r1, r2, before)
        if math.isfinite(revs) and round(revs) == k:
            out.append(s)
    return out


def hyperbolic_burn(vinf, mu, rp, e=0.0):
    """Burn at periapsis between a hyperbola with v∞ and an orbit with (rp, e) [m/s]."""
    v_hyperbola = math.sqrt(vinf**2 + 2.0 * mu / rp)
    v_orbit = math.sqrt(mu / rp * (1.0 + e))
    return v_hyperbola - v_orbit


def powered_flyby(v_rel_in, v_rel_out, mu, rp_min, detail=False):
    """Powered flyby: a burn at the periapsis of the hyperbola. Returns (Δv, rp), and with
    detail=True (Δv, rp, part of Δv for the extra turn of the v∞ direction).

    The planet's gravity bends the direction of motion; we look for the periapsis rp at which the
    arrival hyperbola (v∞ in) and the departure hyperbola (v∞ out) together give the required
    turn angle, and the burn at periapsis equalizes the speeds (Oberth effect). If even at the
    lowest allowed periapsis the turn is too small, the missing turn of the v∞ direction is
    performed by an extra burn far from the planet.
    """
    vi = math.sqrt(v_rel_in[0] ** 2 + v_rel_in[1] ** 2 + v_rel_in[2] ** 2)
    vo = math.sqrt(v_rel_out[0] ** 2 + v_rel_out[1] ** 2 + v_rel_out[2] ** 2)
    cos_d = (v_rel_in[0] * v_rel_out[0] + v_rel_in[1] * v_rel_out[1] + v_rel_in[2] * v_rel_out[2]) / (vi * vo)
    delta = math.acos(max(-1.0, min(1.0, cos_d)))

    def bend(rp):
        return flyby_bend(rp, vi, vo, mu)

    extra = 0.0
    max_bend = bend(rp_min)
    if delta < 1e-9:  # no turn: the burn is cheapest far from the planet
        return (abs(vo - vi), math.inf, 0.0) if detail else (abs(vo - vi), math.inf)
    if max_bend >= delta:
        lo, hi = rp_min, 2.0 * rp_min
        while bend(hi) > delta and hi < 1e15:
            lo, hi = hi, 2.0 * hi
        while hi - lo > 1e-7 * lo:  # the turn decreases with rp, so bisection
            mid = 0.5 * (lo + hi)
            if bend(mid) > delta:
                lo = mid
            else:
                hi = mid
        rp = 0.5 * (lo + hi)
    else:
        rp = rp_min
        extra = 2.0 * vo * math.sin(0.5 * (delta - max_bend))
    dv = abs(math.sqrt(vo * vo + 2.0 * mu / rp) - math.sqrt(vi * vi + 2.0 * mu / rp)) + extra
    return (dv, rp, extra) if detail else (dv, rp)


def powered_fb_vout(v_in, v_pla, rp, beta, mu, ratio):
    """Flyby with a burn at periapsis: (velocity after the flyby, burn) [m/s].

    Like pk.fb_vout, but |departure v∞| = ratio * |arrival v∞|. The arrival and departure
    hyperbolas share the periapsis rp, so the turn is asin(1/e_in) + asin(1/e_out), and the burn
    is the speed difference at Pe. Basis as in pykep: b1 = arrival v∞, b2 = b1 × v_pla,
    b3 = b1 × b2; beta rotates the flyby plane.
    ratio = 1 gives exactly pk.fb_vout and a zero burn.
    """
    sqrt = math.sqrt
    rel = [v_in[0] - v_pla[0], v_in[1] - v_pla[1], v_in[2] - v_pla[2]]
    vi = sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)
    vo = ratio * vi
    delta = flyby_bend(rp, vi, vo, mu)
    b1 = [c / vi for c in rel]
    b2 = [b1[1] * v_pla[2] - b1[2] * v_pla[1], b1[2] * v_pla[0] - b1[0] * v_pla[2],
          b1[0] * v_pla[1] - b1[1] * v_pla[0]]
    n2 = sqrt(b2[0] ** 2 + b2[1] ** 2 + b2[2] ** 2)
    b2 = [c / n2 for c in b2]
    b3 = [b1[1] * b2[2] - b1[2] * b2[1], b1[2] * b2[0] - b1[0] * b2[2], b1[0] * b2[1] - b1[1] * b2[0]]
    c1, c2, c3 = vo * math.cos(delta), vo * math.sin(delta) * math.cos(beta), vo * math.sin(delta) * math.sin(beta)
    v_out = [v_pla[k] + c1 * b1[k] + c2 * b2[k] + c3 * b3[k] for k in range(3)]
    dv = abs(sqrt(vo * vo + 2.0 * mu / rp) - sqrt(vi * vi + 2.0 * mu / rp))
    return v_out, dv


class Mga1dsm:
    """pygmo problem (UDP).

    Decision vector (direct encoding):
        [t0] + [u, v, v∞, eta_1, T_1] + [beta, rp/R, eta_i, T_i] * (n_legs - 1)

        t0      - launch epoch [MJD2000]
        u, v    - direction of the launch v∞ (uniform on the sphere)
        v∞      - launch excess speed [m/s]
        eta_i   - fraction of the leg after which the DSM is performed
        T_i     - leg time of flight [days]
        beta    - flyby plane angle [rad]
        rp/R    - flyby periapsis radius in planet radii

    A leg with the DSM disabled is a single Lambert arc from body to body; its eta (and, for a
    flyby at its start, beta and rp/R, and for the launch u, v, v∞) are not used - the vector
    layout stays the same so that saved results can be loaded.

    A powered flyby at a leg with a DSM (Leg.pe_burn) appends one variable
    k = departure v∞ / arrival v∞ at the end of the vector, in leg order.

    Target "sun_orbit" (orbit around the Sun after the last flyby): the target body is flown by, unpowered, so
    [beta, rp/R] of that flyby follow at the very end. The cost at the target is the burn at the next apoapsis of the
    orbit after it (``final_orbit.apoapsis_burn``) that gives the target perihelion and inclination.

    Free flyby on a leg without a DSM (Leg.pe_burn off): no burn at Pe. The Lambert arc
    usually requires a different v∞ than the flyby gives, so this mismatch (the burn that would
    be needed) goes into the objective with weight FREE_WEIGHT - the optimizer looks for a geometry
    where it vanishes. The remainder stays in the report as a mismatch to be corrected.
    """

    FREE_WEIGHT = 10.0

    def __init__(self, config: MissionConfig, principia_dir=None):
        """principia_dir - Principia files for ephemeris="principia" (None = search)."""
        errors = config.validate(principia_dir)
        if errors:
            raise ValueError("\n".join(errors))
        self.config = config
        self.principia_dir = principia_dir
        self.names = list(config.sequence)
        self.n_legs = len(self.names) - 1
        self.t0_bounds = [pk.epoch(t).mjd2000 for t in config.launch_window]
        self.tof_bounds = config.leg_tof_bounds()
        # Resonant legs: index -> (k probe revolutions, n planet revolutions).
        self.resonance = {i: config.resonance(i)[:2] for i in range(self.n_legs) if config.resonance(i)}
        self.vinf_bounds = [v * 1000.0 for v in config.vinf_launch_kms]
        self.departure_alt = config.departure_alt_km * 1000.0
        self.include_departure_burn = config.include_departure_burn
        self.target_type = config.target_type
        self.target_e = config.target_e
        self.flyby_vinf_max = config.flyby_vinf_max_kms * 1000.0
        self.max_revs = config.max_revs
        self.dsm = [bool(leg.dsm) for leg in config.legs]
        # Legs with a DSM and a powered flyby at the start -> index of the variable k in x.
        self.base_dim = 6 + 4 * (self.n_legs - 1)
        self.ratio_index = {}
        for i in range(1, self.n_legs):
            if self.dsm[i] and config.legs[i].pe_burn:
                self.ratio_index[i] = self.base_dim + len(self.ratio_index)
        self.free = {i for i in range(1, self.n_legs) if not self.dsm[i] and not config.legs[i].pe_burn}
        # Orbit around the Sun after the last flyby: index of its [beta, rp/R], target perihelion [m] and inclination
        # [°] (None: none), and the Sun's pole in the ecliptic frame of the model.
        self.sun_orbit = config.target_type == "sun_orbit"
        self.final_index = self.base_dim + len(self.ratio_index) if self.sun_orbit else None
        self.target_perihelion = config.target_perihelion
        self.target_sun_inclination = config.target_sun_inclination
        self.sun_pole = frames.icrf_to_ecliptic(frames.pole_icrf("sun"))
        # Arc center of each leg: "barycenter" to or from an outer planet, "sun" otherwise.
        self.leg_centers = leg_centers(self.names)
        self._bodies = None
        self._frames = {}          # center -> sequence bodies in its frame
        self._ssb = None
        self._leg_mu = None
        self._fast = None          # arguments of conic_fast.total_dv (built in each process)

    # --- sending to island processes ------------------------------------------
    # The bodies are sent together with their ephemeris tables (without SPICE objects, see
    # Body.__getstate__), so island processes do not rebuild them.

    def __getstate__(self):
        for frame in set(self.leg_centers):
            self.frame_bodies(frame)  # build the tables once, in the main process
        state = self.__dict__.copy()
        state["_fast"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def time_span(self):
        """Time interval [MJD2000] in which the model may query ephemerides."""
        return (self.t0_bounds[0] - 1.0,
                self.t0_bounds[1] + sum(hi for _, hi in self.tof_bounds) + 1.0)

    def _table_extras(self):
        """The ``extra`` arguments of the Principia tables the bodies use (``Body.tabulate``): () for the planets,
        one per asteroid target."""
        from hermes.nbody import ephemeris as principia_ephemeris
        return sorted({principia_ephemeris.extra_keys([key]) for key in self.names})

    def prepare_ephemerides(self, on_message=None, stop=None, on_progress=None):
        """Principia ephemerides: builds their tables now, with messages - at the first use for a time span this
        samples Principia's library (Hermes' port without it) in a child process, which takes a while. The bodies
        then take the tables from memory. Other ephemeris sources need nothing here. ``on_progress(fraction)``: the
        part done, 0-1."""
        if self.config.ephemeris == "principia":
            from hermes.nbody import ephemeris as principia_ephemeris
            extra = [k for e in self._table_extras() for k in e]       # all in one pass of the library
            principia_ephemeris.prepare(*self.time_span(), self.principia_dir, on_message=on_message, stop=stop,
                                        extra=extra, on_progress=on_progress)

    def ephemerides_ready(self):
        """Whether the bodies get their ephemerides without a long computation: always, except Principia tables
        that are neither in memory nor on disk (``prepare_ephemerides`` computes them)."""
        if self.config.ephemeris != "principia":
            return True
        from hermes.nbody import ephemeris as principia_ephemeris
        return all(principia_ephemeris.cached(*self.time_span(), self.principia_dir, extra=extra) is not None
                   for extra in self._table_extras())

    @property
    def planets(self):
        if self._bodies is None:
            # Repeated bodies (e.g. 4× Mercury) share one object and table.
            unique = {}
            for key in self.names:
                if key not in unique:
                    unique[key] = Body(key, self.config.ephemeris, self.principia_dir)
                    unique[key].tabulate(*self.time_span())
            self._bodies = [unique[key] for key in self.names]
        return self._bodies

    @property
    def leg_mu(self):
        """μ of the Kepler arc center of each leg [m³/s²]."""
        if self._leg_mu is None:
            mus = {c: center_mu(c, self.config.ephemeris, self.principia_dir) for c in set(self.leg_centers)}
            self._leg_mu = [mus[c] for c in self.leg_centers]
        return self._leg_mu

    @property
    def mu(self):
        """μ of the Kepler arc center of the first leg [m³/s²]."""
        return self.leg_mu[0]

    def frame_bodies(self, frame):
        """Sequence bodies in the frame of center ``frame``: for "sun" just ``planets``, for "barycenter"
        their states relative to the barycenter (BarycentricBody, shared Barycentre)."""
        if frame not in self._frames:
            if frame == "sun":
                self._frames[frame] = self.planets
            else:
                span = self.time_span()
                self._ssb = Barycentre(self.config.ephemeris, self.principia_dir)
                self._ssb.tabulate(*span)
                unique = {}
                for body in self.planets:
                    if body.key not in unique:
                        unique[body.key] = BarycentricBody(body, self._ssb)
                        unique[body.key].tabulate(*span)
                self._frames[frame] = [unique[key] for key in self.names]
        return self._frames[frame]

    def center_state(self, t, frame):
        """(r, v) of center ``frame`` relative to the Sun at time t [MJD2000]: zero or the barycenter."""
        if frame == "sun":
            return np.zeros(3), np.zeros(3)
        self.frame_bodies(frame)
        return tuple(np.array(a) for a in self._ssb.eph_mjd(t))

    def kepler_arc(self, r0, v0, t0, times, leg=0):
        """Heliocentric positions [m] on a Kepler arc through the heliocentric state (r0, v0) at time
        t0 [MJD2000], after times ``times`` [s] - around the center of leg ``leg`` (Sun or barycenter)."""
        frame, mu = self.leg_centers[leg], self.leg_mu[leg]
        c0 = self.center_state(t0, frame)
        out = []
        for t in times:
            r = np.array(pk.propagate_lagrangian([np.asarray(r0) - c0[0], np.asarray(v0) - c0[1]], t, mu)[0])
            out.append(r + self.center_state(t0 + t / pk.DAY2SEC, frame)[0])
        return np.array(out)

    @property
    def target_rp(self):
        return self.planets[-1].radius + self.config.target_periapsis_alt_km * 1000.0

    # --- pygmo interface -----------------------------------------------------

    def get_bounds(self):
        eta, rp = self.config.eta_bounds, self.config.flyby_rp_bounds
        lb = [self.t0_bounds[0], 0.0, 0.0, self.vinf_bounds[0], eta[0], self.tof_bounds[0][0]]
        ub = [self.t0_bounds[1], 1.0, 1.0, self.vinf_bounds[1], eta[1], self.tof_bounds[0][1]]
        for tof_lb, tof_ub in self.tof_bounds[1:]:
            lb += [-2 * np.pi, rp[0], eta[0], tof_lb]
            ub += [2 * np.pi, rp[1], eta[1], tof_ub]
        k_lo, k_hi = self.config.flyby_vinf_ratio_bounds
        lb += [k_lo] * len(self.ratio_index)
        ub += [k_hi] * len(self.ratio_index)
        if self.sun_orbit:
            lb += [-2 * np.pi, rp[0]]
            ub += [2 * np.pi, rp[1]]
        return lb, ub

    def fitness(self, x):
        return [self.total_dv(x)]

    def get_name(self):
        return "MGA-1DSM multi-rev: " + " -> ".join(self.names)

    # --- the model proper ------------------------------------------------------

    @staticmethod
    def _launch_vinf_vector(u, v, vinf):
        """Direction (u, v) from [0,1]^2 -> a vector distributed uniformly on the sphere."""
        theta = 2.0 * np.pi * u
        phi = np.arccos(2.0 * v - 1.0) - np.pi / 2.0
        return vinf * np.array([np.cos(phi) * np.cos(theta),
                                np.cos(phi) * np.sin(theta),
                                np.sin(phi)])

    def final_burn(self, r, v, leg=-1):
        """Burn at the next apoapsis after the last flyby (``final_orbit.ApoapsisBurn``) for the state (r, v) in the
        frame of the arc centre of leg ``leg`` (the orbit is around that centre, as the legs)."""
        return apoapsis_burn(r, v, self.leg_mu[leg], self.target_perihelion, self.sun_pole,
                             self.target_sun_inclination, RESONANCE_PENALTY)

    def final_orbit(self, traj):
        """``final_burn`` of a trajectory with the "sun_orbit" target: its heliocentric state after the last flyby
        taken to the frame of the last leg's centre."""
        c = self.center_state(traj.t_arrival, self.leg_centers[-1])
        return self.final_burn(np.asarray(traj.r_arrival_planet) - c[0], np.asarray(traj.v_final) - c[1])

    def arrival_cost(self, vinf_arrival):
        """Arrival cost [m/s] depending on the target type (not "sun_orbit": ``final_burn``)."""
        if self.target_type == "orbit":
            # A single braking burn at the periapsis of the hyperbola.
            return hyperbolic_burn(vinf_arrival, self.planets[-1].mu_self, self.target_rp, self.target_e)
        if self.target_type == "rendezvous":
            # Matching the body's velocity (without entering orbit).
            return vinf_arrival
        # Flyby: we pay only for exceeding the v∞ limit (if one is set).
        if self.flyby_vinf_max > 0:
            return max(0.0, vinf_arrival - self.flyby_vinf_max)
        return 0.0

    def launch_costs(self, vinf_launch):
        """(escape burn, part paid by the probe) [m/s].

        With a DSM on the first leg the launch v∞ is a variable within the rocket's capability.
        Without a DSM it follows from the Lambert arc and may exceed it - then the probe
        pays the difference of the escape burn (computed at periapsis)."""
        origin = self.planets[0]
        rp = origin.radius + self.departure_alt
        burn = hyperbolic_burn(vinf_launch, origin.mu_self, rp)
        if self.include_departure_burn:
            return burn, burn
        if self.dsm[0]:
            return burn, 0.0
        return burn, max(0.0, burn - hyperbolic_burn(self.vinf_bounds[1], origin.mu_self, rp))

    def _flyby_rp_min(self, body):
        return self.config.flyby_rp_bounds[0] * body.radius

    def _allowed(self, i, lp, r1, r2, r0=None, v0=None, t_coast=0.0, mu=pk.MU_SUN):
        """(Lambert solutions to choose from, whether they satisfy the resonance). On a resonant leg those
        with k probe revolutions (free coast from (r0, v0) for t_coast [s] to the DSM plus the arc); if
        there are none - all of them, and the objective gets the RESONANCE_PENALTY."""
        res = self.resonance.get(i)
        if res is None:
            return range(len(lp.v0)), True
        before = coast_angle(r0, v0, r1, t_coast, mu) if r0 is not None else 0.0
        fitting = resonant_solutions(lp, r1, r2, res[0], before)
        return (fitting, True) if fitting else (range(len(lp.v0)), False)

    def total_dv(self, x):
        """Objective function: the same as trajectory(x).total_dv.

        With numba it is computed entirely in compiled code (conic_fast); without it, or when
        conic_fast fails (NaN: pykep exception, an instant outside the ephemeris table) or cannot compute some
        body - trajectory(x).total_dv.
        """
        if conic_fast is not None:
            if self._fast is None:
                self._fast = conic_fast.arguments(self) or ()
            if self._fast:
                value = conic_fast.total_dv(np.asarray(x, dtype=float), *self._fast)
                if value == value:
                    return value
        return self.trajectory(x).total_dv

    def trajectory(self, x):
        """Computes the whole trajectory for the decision vector x."""
        centers = self.leg_centers
        planets = self.frame_bodies(centers[0])
        legs = []

        epoch = x[0]
        r_planet, v_planet = (np.array(a) for a in planets[0].eph_mjd(epoch))
        vinf_launch = x[3]
        v_out = v_planet + self._launch_vinf_vector(x[1], x[2], vinf_launch)
        v_in = None  # arrival velocity at the body from the previous Lambert arc

        for i in range(self.n_legs):
            frame, mu = centers[i], self.leg_mu[i]
            if i > 0 and frame != centers[i - 1]:
                # Frame junction (a Sun leg meets a barycentre leg): v∞ relative to the planet is the same, its velocity
                # changes.
                planets = self.frame_bodies(frame)
                r_planet, v_new = (np.array(a) for a in planets[i].eph_mjd(epoch))
                v_in = v_in + (v_new - v_planet)
                v_planet = v_new
            planet = planets[i]
            if i == 0:
                eta, tof = x[4], x[5]
                flyby_rp = float("nan")
            else:
                beta, rp_ratio, eta, tof = x[6 + 4 * (i - 1): 10 + 4 * (i - 1)]
                flyby_rp = rp_ratio * planet.radius
            t_next = epoch + tof
            r_next, v_next = (np.array(a) for a in planets[i + 1].eph_mjd(t_next))
            flyby_dv = flyby_turn_dv = 0.0
            flyby_powered = (i > 0 and not self.dsm[i] and i not in self.free) or i in self.ratio_index

            if self.dsm[i]:
                if i in self.ratio_index:
                    # Powered flyby: the burn at Pe also changes the v∞ magnitude.
                    v_out, flyby_dv = powered_fb_vout(v_in, v_planet, flyby_rp, beta, planet.mu_self,
                                                      x[self.ratio_index[i]])
                    v_out = np.array(v_out)
                elif i > 0:
                    # Unpowered flyby: only the direction of v∞ relative to the body changes.
                    v_out = np.array(pk.fb_vout(v_in, v_planet, flyby_rp, beta, planet.mu_self))
                # Free coast to the point where the DSM is performed.
                r_dsm, v_before_dsm = pk.propagate_lagrangian(
                    [r_planet, v_out], eta * tof * pk.DAY2SEC, mu)
                r_dsm, v_before_dsm = np.array(r_dsm), np.array(v_before_dsm)
                # Lambert arc from the DSM to the next body (also multi-revolution).
                lp = pk.lambert_problem(r_dsm, r_next, (1.0 - eta) * tof * pk.DAY2SEC,
                                        mu, False, self.max_revs)
                # Solution with the smallest DSM. Solution order: 0 revolutions,
                # then two for each number of revolutions.
                allowed, res_ok = self._allowed(i, lp, r_dsm, r_next, r_planet, v_out, eta * tof * pk.DAY2SEC, mu)
                sol = min(allowed, key=lambda k: np.linalg.norm(np.array(lp.v0[k]) - v_before_dsm))
                t_dsm, v_after_dsm = epoch + eta * tof, np.array(lp.v0[sol])
            else:
                # No DSM: Lambert arc straight from body to body, maneuver at the body.
                lp = pk.lambert_problem(r_planet, r_next, tof * pk.DAY2SEC, mu, False, self.max_revs)
                allowed, res_ok = self._allowed(i, lp, r_planet, r_next, mu=mu)
                if i == 0:
                    sol = min(allowed, key=lambda k: np.linalg.norm(np.array(lp.v0[k]) - v_planet))
                    vinf_launch = float(np.linalg.norm(np.array(lp.v0[sol]) - v_planet))
                else:
                    rel_in = v_in - v_planet
                    rp_min = self._flyby_rp_min(planet)
                    sol = min(allowed, key=lambda k: pk.fb_dv(rel_in, np.array(lp.v0[k]) - v_planet,
                                                              planet.mu_self, rp_min))
                    flyby_dv, flyby_rp, flyby_turn_dv = powered_flyby(
                        rel_in, np.array(lp.v0[sol]) - v_planet, planet.mu_self, rp_min, detail=True)
                v_out = np.array(lp.v0[sol])
                r_dsm, v_before_dsm, t_dsm, v_after_dsm = r_planet, v_out, epoch, v_out

            # Mid-leg encounters with the leg's own bodies (in the leg's frame): coast to the DSM, then the Lambert
            # arc; without a DSM the Lambert arc is both.
            arc2 = (r_dsm, v_after_dsm, t_dsm, t_next)
            encounter_dv, encounter = leg_encounter(
                mu, (self.names[i], self.names[i + 1]), (planet, planets[i + 1]), epoch, t_next,
                (r_planet, v_planet, v_out), (r_next, v_next, np.array(lp.v1[sol])),
                (r_planet, v_out, epoch, t_dsm) if self.dsm[i] else arc2, arc2)

            # Leg vectors in the heliocentric frame (for the barycenter, shifted by its state).
            c_start, c_dsm, c_end = (self.center_state(t, frame) for t in (epoch, t_dsm, t_next))
            legs.append(Leg(
                origin=self.names[i], target=self.names[i + 1],
                t_start=epoch, tof=tof, r_start=r_planet + c_start[0], v_planet_start=v_planet + c_start[1],
                v_in=None if v_in is None else v_in + c_start[1], v_out=v_out + c_start[1], flyby_rp=flyby_rp,
                t_dsm=t_dsm, r_dsm=r_dsm + c_dsm[0], v_dsm_before=v_before_dsm + c_dsm[1],
                v_dsm_after=v_after_dsm + c_dsm[1],
                v_arrival=np.array(lp.v1[sol]) + c_end[1], revs=(sol + 1) // 2,
                dsm=self.dsm[i], flyby_dv=flyby_dv, flyby_turn_dv=flyby_turn_dv,
                flyby_powered=flyby_powered, flyby_free=i in self.free,
                resonance=self.resonance.get(i), resonance_ok=res_ok,
                encounter_dv=encounter_dv,
                encounter=encounter,
            ))

            v_in = np.array(lp.v1[sol])
            epoch, r_planet, v_planet = t_next, r_next, v_next

        # Escape from a circular parking orbit: a single burn at periapsis.
        departure_dv, launch_paid = self.launch_costs(vinf_launch)
        launch_excess = 0.0 if self.include_departure_burn else launch_paid

        vinf_arrival = float(np.linalg.norm(v_in - v_planet))
        c_end = self.center_state(epoch, centers[-1])
        final_rp, v_final = math.nan, None
        if self.sun_orbit:
            # Unpowered flyby of the target, then the burn at the apoapsis of the orbit around the leg's centre.
            planet = planets[-1]
            beta, rp_ratio = x[self.final_index], x[self.final_index + 1]
            final_rp = rp_ratio * planet.radius
            v_out = np.array(pk.fb_vout(v_in, v_planet, final_rp, beta, planet.mu_self))
            arrival_dv = self.final_burn(r_planet, v_out).dv
            v_final = v_out + c_end[1]
        else:
            arrival_dv = self.arrival_cost(vinf_arrival)
        r_planet, v_planet = r_planet + c_end[0], v_planet + c_end[1]

        total_dv = (sum(leg.dsm_dv + leg.flyby_dv * (self.FREE_WEIGHT if leg.flyby_free else 1.0)
                        + (0.0 if leg.resonance_ok else RESONANCE_PENALTY) + leg.encounter_dv for leg in legs)
                    + arrival_dv + launch_paid)

        return Trajectory(legs, vinf_launch, departure_dv, vinf_arrival, arrival_dv,
                          total_dv, epoch, r_planet, v_planet, launch_excess, final_rp, v_final)
