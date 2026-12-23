"""Nodes of multiple shooting: the node variables and their probe state (impulsive or finite burn, escape from a
parking or measured orbit), the arcs between nodes, and the nodes built from the sequential flight (also for a
correction from the game state) or from the conic plan (the plan start) with free-flight nodes near flybys. Body
states over the mission time come from ``model.Ephemeris`` (shared with leg-by-leg shooting)."""

import math
import threading
from dataclasses import dataclass

import numpy as np

from hermes.astro import frames
from hermes.astro.formulas import unit
from hermes.astro.bodies import radius as body_radius
from hermes.nbody.constants import DAY, principia_name
from hermes.nbody.model import model_for
from hermes.nbody.stages import CRUISE_DAYS, flight_model
from hermes.nbody.burns import Engine, frenet_basis
from hermes.nbody.shooting import gravity, hyperbola, rotation


POS, VEL, TIME = 1e6, 1.0, 864.0     # scales: 1000 km, 1 m/s, 0.01 d
ANG = 1e-4                           # parking orbit rotation scale [rad]
PLANE_TURN_TOL = 1.0     # [°] how far from the conic model's plane the optimization may turn the parking orbit about
                         # the asymptote
DR, DV = 100.0, 1e-3                 # perturbations for the Φ matrix [m, m/s]
TAU = 0.1                            # time shift for the node-time derivative [s]
EPS = 1e-3                           # smoothing of |Δv| at zero [m/s]
T_MARGIN = 30.0                      # how far a node may shift in time [d]


def dynamics(model, bodies, X, t):
    """f(X, t) = (v, a) of the probe [SI], with the acceleration from the integrator's own equations
    (``Model.probe_acceleration``). The node-time derivatives of the arcs subtract f from the node's motion, so a
    different force model (e.g. J2 only, without the higher harmonics of the Principia flight model) leaves
    an error in them proportional to the time shift; near Neptune or Saturn it was large enough to hold the
    trust region of the optimization at a small step."""
    return np.concatenate([X[3:], model.probe_acceleration(bodies, X[:3], t)])


def body_motion(model, bodies, i):
    """(v, a) of body i [SI] (point masses, as in ``shooting.gravity``)."""
    _, a_b, _, vel = gravity(model, bodies, model.body_rv(bodies, i)[0])
    return np.concatenate([vel[i], a_b[i]])


# --- nodes ----------------------------------------------------------------------------------

@dataclass
class Node:
    kind: str                  # "start", "escape", "dsm", "flyby", "arrival", "coast", "final"
    t: float                   # start time [MJD2000 TT]
    body: int | None = None    # body index (escape, flyby, arrival)
    key: str | None = None
    mu: float = 0.0
    state: np.ndarray | None = None   # initial state: DSM, coast - barycentric before the impulse,
                                      # flyby/arrival - relative to the planet at periapsis,
                                      # final - relative to the Sun (body 0) past the last flyby
    dv: np.ndarray | None = None      # DSM impulse [m/s]
    dvt: float = 0.0           # tangential impulse: escape, Pe of a powered flyby [m/s]
    powered: bool = False
    rel0: np.ndarray | None = None    # escape: state relative to the planet on the initial parking orbit
    w: np.ndarray | None = None       # escape: parking orbit rotation relative to rel0 (rotation vector,
                                      # ICRF) [rad]
    rp_bounds: tuple = (0.0, math.inf)
    rp_target: float = 0.0     # arrival
    last_flyby: bool = False   # arrival as the last flyby of a "sun_orbit" target: radius within rp_bounds, no target
    # Arrival with a target orbit inclination: the inclination to the equator of ``pole`` kept by the optimization
    # [°] (the one the sequential flight reached: the setting, or the nearest the asymptote allows); None: free.
    inclination: float | None = None
    leg: int = 0
    number: int = 0            # flyby number
    name: dict | None = None   # node maneuver name (labels.maneuver_name)
    pole: np.ndarray | None = None
    dv_pc: float | None = None
    offset: int = 0            # position of the node variables in the vector x
    size: int = 0
    # Escape from an orbit measured in the game (recomputation from the game state): variables as in a DSM (time,
    # barycentric state before the impulse), but the impulse is only prograde (dvt) and normal (dvn) relative to
    # the planet - the orbit is not rotated, it is given by the game.
    measured: bool = False
    dvn: float = 0.0
    maneuver: str = ""         # kind of polishing step for a "dsm" node (e.g. "tcm"), "dsm" by default
    ref: str = "sun"           # reference body of this step
    # Escape from a parking orbit (rotated by w), limits of its plane (``parking_plane_constraints``): turn_axis -
    # asymptote × the conic model's orbit normal (unit), the rotated normal's component along it is the sine of the
    # plane's turn about the escape asymptote from the conic model's plane; turn_limits - its lowest and highest
    # value; incl_min - lowest inclination to the equator of ``pole`` [°] or None.
    turn_axis: np.ndarray | None = None
    turn_limits: tuple = (0.0, 0.0)
    incl_min: float | None = None
    anchor: int = 0            # coast node: +1 placed after the previous node, -1 before the next one
    burn: object = None        # NodeBurn: the maneuver is a finite burn centered on the node time

    def layout(self):
        if self.kind == "escape" and self.measured:
            self.size = 9
        else:
            self.size = {"start": 1, "escape": 5, "dsm": 10, "flyby": 8 if self.powered else 7, "arrival": 7,
                         "coast": 7, "final": 7}[self.kind]
        return self.size

    def scales(self):
        if self.kind == "start":
            return np.array([TIME])
        if self.kind == "escape" and not self.measured:
            return np.array([TIME, VEL] + [ANG] * 3)
        s = [TIME] + [POS] * 3 + [VEL] * 3
        if self.kind == "dsm":
            s += [VEL] * 3
        elif self.kind == "escape":
            s += [VEL] * 2
        elif self.powered:
            s += [VEL]
        return np.array(s)

    def reference(self):
        if self.kind == "start":
            return np.array([self.t * DAY])
        if self.kind == "escape" and not self.measured:
            return np.concatenate([[self.t * DAY, self.dvt], self.w if self.w is not None else np.zeros(3)])
        ref = [self.t * DAY, *self.state]
        if self.kind == "dsm":
            ref += list(self.dv)
        elif self.kind == "escape":
            ref += [self.dvt, self.dvn]
        elif self.powered:
            ref += [self.dvt]
        return np.array(ref)


@dataclass
class NodeBurn:
    """Finite burn of a node, as in sequential shooting (``shooting.finite.finite_setup``)."""
    engine: object             # burns.Engine
    mass: float                # mass at the start of the burn [kg] (from the sequential flight)
    ref: int                   # index of the burn's reference body (Frenet basis)


HC = 1e-2                      # burn control perturbation for the derivatives [m/s]


class NodeBurner:
    """Finite burns of the nodes with the burn model of sequential shooting.

    The node time is the middle of the burn (the impulse time, as in sequential shooting), the state before
    the maneuver is the pre-burn coast state at that time. The state "after" is the coast state at the same
    time on the trajectory that continues after the burn: from the state before back to the burn start,
    the burn, and back to the middle without thrust. The arcs and junctions thus stay as with impulses, and
    the optimized trajectory is the one polishing flies. Every thread integrates in its own copy of the burn
    model (``model`` is only the template), so the Problem threads do not wait for each other."""

    def __init__(self, burns):
        self.model = burns.model
        self.frenet = burns.frenet
        self._local = threading.local()

    def _model(self):
        """This thread's copy of the burn model (the copies of one compiled integrator are cheap, see
        ``BurnModel.copy``)."""
        loc = self._local
        if not hasattr(loc, "model"):
            loc.model = self.model.copy()
        return loc.model

    def coast(self, t0, bodies, X, mass, t1, ref):
        """Free flight of state X from t0 to t1 in the burn model (barycentric SI)."""
        mdl = self._model()
        mdl.set_state(t0, bodies, X[:3], X[3:], mass)
        mdl.coast(t1, ref)
        r, v, _, _ = mdl.state()
        return np.concatenate([r, v])

    @staticmethod
    def basis(eph_model, bodies, X, ref):
        """Frenet basis (t, n, b) of state X relative to body ``ref`` (as ``FiniteBurn.basis``)."""
        a_sc, a_b, pos, vel = gravity(eph_model, bodies, X[:3])
        return frenet_basis(X[:3], X[3:], a_sc, pos[ref], vel[ref], a_b[ref])

    def after(self, burn, t, bodies, Xm, comps, eph_model):
        """Coast state at the middle time t continuing the trajectory after a burn with Frenet components
        ``comps`` [m/s] centered on t; Xm - the state before (without thrust) at t."""
        dv = float(np.linalg.norm(comps))
        if dv == 0.0:
            return np.array(Xm, dtype=float)
        dur = burn.engine.duration(dv, burn.mass)
        direction = np.asarray(comps) / dv
        mdl = self._model()
        mdl.set_state(t, bodies, Xm[:3], Xm[3:], burn.mass)
        mdl.coast(t - 0.5 * dur / DAY, burn.ref)
        fixed = None
        if not self.frenet:
            r0, v0, _, b0 = mdl.state()
            tb, nb, bb = self.basis(eph_model, b0, np.concatenate([r0, v0]), burn.ref)
            fixed = direction[0] * tb + direction[1] * nb + direction[2] * bb
        mdl.burn(dur, burn.engine, direction, burn.ref, self.frenet, fixed)
        mdl.coast(t, burn.ref)
        r, v, _, _ = mdl.state()
        return np.concatenate([r, v])


def _burn_controls(node, eph_model, burner):
    """Node burn controls: (indices of the node variables, function (controls, Xm, bodies) -> Frenet
    components). DSM: the Δv vector (ICRF) projected on the Frenet basis at the node time, as
    ``shooting.finite.finite_setup`` does with an impulse; escape: prograde (and for a measured orbit the binormal -
    the orbit normal, as ``OrbitEscapeControl``); powered flyby: prograde at Pe."""
    if node.kind == "dsm":
        def comps(c, X, bodies):
            t, n, b = burner.basis(eph_model, bodies, X, node.burn.ref)
            return np.array([c @ t, c @ n, c @ b])
        return [7, 8, 9], comps
    if node.kind == "escape" and node.measured:
        return [7, 8], lambda c, X, bodies: np.array([c[0], 0.0, c[1]])
    return ([1] if node.kind == "escape" else [7]), lambda c, X, bodies: np.array([c[0], 0.0, 0.0])


def _finite_node(node, v, t, bodies, Xm, Jm, eph, eph_model, burner):
    """(Xp, Jp) of a node with a finite burn; derivatives by central differences (with respect to the state
    before, the controls and the explicit time dependence - the bodies' motion), combined by the chain rule."""
    idx, comps_of = _burn_controls(node, eph_model, burner)
    ctrl = np.asarray(v[idx], dtype=float)

    def F(tt, bb, X, c):
        return burner.after(node.burn, tt, bb, X, comps_of(c, X, bb), eph_model)

    Xp = F(t, bodies, Xm, ctrl)
    Gx = np.zeros((6, 6))
    for k in range(6):
        e = np.zeros(6)
        e[k] = DR if k < 3 else DV
        Gx[:, k] = (F(t, bodies, Xm + e, ctrl) - F(t, bodies, Xm - e, ctrl)) / (2 * e[k])
    Jp = Gx @ Jm
    for j, i in enumerate(idx):
        d = np.zeros(len(idx))
        d[j] = HC
        Jp[:, i] += (F(t, bodies, Xm, ctrl + d) - F(t, bodies, Xm, ctrl - d)) / (2 * HC)
    tp, tm = t + TAU / DAY, t - TAU / DAY
    Jp[:, 0] += (F(tp, eph.state(tp, eph_model), Xm, ctrl) - F(tm, eph.state(tm, eph_model), Xm, ctrl)) / (2 * TAU)
    return Xp, Jp


@dataclass
class NodeState:
    """Node state for the current variables, with derivatives with respect to the node variables (SI)."""
    t: float                   # [MJD2000]
    bodies: np.ndarray
    Xm: np.ndarray             # barycentric state before the impulse
    Xp: np.ndarray             # after the impulse
    Jm: np.ndarray             # ∂Xm/∂(node variables), column 0 = explicit time dependence [s]
    Jp: np.ndarray
    fm: np.ndarray             # f(Xm, t)
    fp: np.ndarray
    cost: float = 0.0          # node |Δv| [m/s]
    dcost: np.ndarray | None = None
    rel: np.ndarray | None = None     # state relative to the planet (flyby/arrival)


def node_state(node, v, eph, model, burner=None):
    """v - node variables in SI (time in seconds). burner (NodeBurner) - finite burns of nodes with ``burn``."""
    t = v[0] / DAY
    bodies = eph.state(t, model)
    n = node.size
    Jm = np.zeros((6, n))
    if node.kind == "start":
        # Measured state in the game: constant (the node time has zero bounds in _bounds).
        Xm = np.asarray(node.state, dtype=float).copy()
        fm = dynamics(model, bodies, Xm, t)
        return NodeState(t, bodies, Xm, Xm, Jm, Jm, fm, fm)
    if node.kind == "escape" and node.measured:
        Xm, Xp, Jm, Jp, cost, dcost = _measured_escape(node, v, bodies, model)
        rel = None
    elif node.kind == "escape":
        # Purely prograde impulse; the parking orbit rotated as a rigid body by the vector w (plane
        # and impulse point). Rotation derivatives from central differences (no integration, exact).
        rp, vp = model.body_rv(bodies, node.body)
        r0, v0 = node.rel0[:3], node.rel0[3:]
        dvt, w = v[1], v[2:5]
        R = rotation(w)
        vh0 = unit(v0)
        Xm = np.concatenate([rp + R @ r0, vp + R @ v0])
        Jm[:, 0] = body_motion(model, bodies, node.body)
        vh = R @ vh0
        Xp = Xm + np.concatenate([np.zeros(3), dvt * vh])
        Jp = Jm.copy()
        Jp[3:, 1] = vh
        h = 1e-7
        for k in range(3):
            d = np.zeros(3)
            d[k] = h
            dR = (rotation(w + d) - rotation(w - d)) / (2 * h)
            Jm[:, 2 + k] = np.concatenate([dR @ r0, dR @ v0])
            Jp[:, 2 + k] = Jm[:, 2 + k]
            Jp[3:, 2 + k] += dvt * (dR @ vh0)
        cost = math.sqrt(dvt * dvt + EPS**2)
        dcost = np.zeros(n)
        dcost[1] = dvt / cost
        rel = None
    elif node.kind == "coast":
        Xm = v[1:7].copy()
        Jm[:, 1:7] = np.eye(6)
        Xp, Jp = Xm, Jm
        cost, dcost, rel = 0.0, np.zeros(n), None
    elif node.kind == "dsm":
        Xm = v[1:7].copy()
        Jm[:, 1:7] = np.eye(6)
        dv = v[7:10]
        Xp = Xm + np.concatenate([np.zeros(3), dv])
        Jp = Jm.copy()
        Jp[3:, 7:10] = np.eye(3)
        dvn = math.sqrt(dv @ dv + EPS**2)
        dcost = np.zeros(n)
        dcost[7:10] = dv / dvn
        cost = dvn
        rel = None
    else:
        rp, vp = model.body_rv(bodies, node.body)
        rel = v[1:7].copy()
        Xm = np.concatenate([rp, vp]) + rel
        Jm[:, 0] = body_motion(model, bodies, node.body)
        Jm[:, 1:7] = np.eye(6)
        Xp, Jp = Xm.copy(), Jm.copy()
        cost, dcost = 0.0, np.zeros(n)
        if node.powered:
            dvt = v[7]
            vr = rel[3:]
            vn = np.linalg.norm(vr)
            vh = vr / vn
            Xp = Xm + np.concatenate([np.zeros(3), dvt * vh])
            Jp[3:, 4:7] += dvt * (np.eye(3) - np.outer(vh, vh)) / vn
            Jp[3:, 7] = vh
            cost = math.sqrt(dvt * dvt + EPS**2)
            dcost[7] = dvt / cost
    if node.burn is not None and burner is not None:
        Xp, Jp = _finite_node(node, v, t, bodies, Xm, Jm, eph, model, burner)
    fm = dynamics(model, bodies, Xm, t)
    fp = dynamics(model, bodies, Xp, t) if node.kind in ("escape", "dsm", "flyby") else fm
    return NodeState(t, bodies, Xm, Xp, Jm, Jp, fm, fp, cost, dcost, rel)


def _measured_escape(node, v, bodies, model):
    """Escape from a measured orbit: the state before the impulse is the node variables, the impulse is dvt·prograde +
    dvn·normal relative to the planet. Derivatives of the directions with respect to the probe state and the planet's
    motion (node time) from central differences - without integration."""
    rp, vp = model.body_rv(bodies, node.body)
    P = np.concatenate([rp, vp])
    Pdot = body_motion(model, bodies, node.body)
    Xm = v[1:7].copy()
    dvt, dvn = v[7], v[8]

    def axes(X, pl):
        rel = X - pl
        return unit(rel[3:]), unit(np.cross(rel[:3], rel[3:]))

    def impulse(X, pl):
        th, nh = axes(X, pl)
        return dvt * th + dvn * nh

    n = node.size
    Jm = np.zeros((6, n))
    Jm[:, 1:7] = np.eye(6)
    th, nh = axes(Xm, P)
    Xp = Xm + np.concatenate([np.zeros(3), dvt * th + dvn * nh])
    Jp = Jm.copy()
    for k in range(6):
        h = 1.0 if k < 3 else 1e-3
        e = np.zeros(6)
        e[k] = h
        Jp[3:, 1 + k] += (impulse(Xm + e, P) - impulse(Xm - e, P)) / (2 * h)
    Jp[3:, 0] = (impulse(Xm, P + Pdot) - impulse(Xm, P - Pdot)) / 2.0      # 1 s step
    Jp[3:, 7], Jp[3:, 8] = th, nh
    cost = math.sqrt(dvt * dvt + dvn * dvn + EPS**2)
    dcost = np.zeros(n)
    dcost[7], dcost[8] = dvt / cost, dvn / cost
    return Xm, Xp, Jm, Jp, cost, dcost


# --- arcs -----------------------------------------------------------------------------------

N_ARC = 15                           # probe, ±δ on 6 state components, ±w (time derivative)


def arc(model, t0, bodies0, X0, t1, w, stop=None):
    """Integrates from (t0, X0) to t1 with the ±δ and ±w·τ particles.

    Returns (x1, Φ, Φ·w, bodies at t1)."""
    tau = TAU
    parts = [(X0[:3], X0[3:])]
    for j in range(6):
        d = np.zeros(6)
        d[j] = DR if j < 3 else DV
        for s in (1.0, -1.0):
            x = X0 + s * d
            parts.append((x[:3], x[3:]))
    for s in (1.0, -1.0):
        x = X0 + s * tau * w
        parts.append((x[:3], x[3:]))
    model.set_state(t0, bodies0, parts)
    model.propagate(t1, stop=stop)
    xs = [np.concatenate(model.particle(k)) for k in range(N_ARC)]
    phi = np.column_stack([(xs[1 + 2 * j] - xs[2 + 2 * j]) / (2 * (DR if j < 3 else DV)) for j in range(6)])
    return xs[0], phi, (xs[13] - xs[14]) / (2.0 * tau), model.bodies_state()


# --- building nodes from the sequential flight ----------------------------------------------

def _node_burn(m, ref, burner):
    """NodeBurn of a finite maneuver from the sequential flight (None: an impulse, or no ``burner``)."""
    if not m.finite or burner is None:
        return None
    return NodeBurn(Engine(m.thrust, m.isp), m.mass_before, ref)


def _maneuver_node(m, ref, eph, eph_model, burner):
    """Time, barycentric state before the maneuver and its Δv vector (ICRF) for a node. Finite burn (with
    ``burner``): the middle of the burn (the impulse time of sequential shooting) and the pre-burn state carried
    there without thrust; Δv - the burn's Frenet components on the basis at that time, as
    ``shooting.finite.finite_setup`` reads an impulse back."""
    t = m.t_start if m.finite else m.t
    bodies = eph.state(t, eph_model)
    rb, vb = eph_model.body_rv(bodies, ref)
    X = np.concatenate([rb + m.r_rel, vb + m.v_rel])
    dv = np.array(m.dv, dtype=float)
    if m.finite and burner is not None:
        X = burner.coast(t, bodies, X, m.mass_before, m.t, ref)
        t = m.t
        c = m.components[0]
        tb, nb, bb = burner.basis(eph_model, eph.state(t, eph_model), X, ref)
        dv = c["tangent"] * tb + c["normal"] * nb + c["binormal"] * bb
    return t, X, dv


def build_nodes(udp, traj, system, flight, eph_model, eph, rel0, plan_normal, burner=None):
    """Nodes and their initial values from the sequential shooting result (also a non-converged one).
    plan_normal - normal of the conic model's parking orbit plane (ICRF), the reference of the plane's turn
    (``parking_plane_limits``); burner (NodeBurner) - finite burns: the maneuver nodes perform them (``Node.burn``)."""
    cfg = udp.config
    names = udp.names
    legs = traj.legs
    man = {"escape": [], "dsm": [], "pe_burn": []}
    for m in flight.maneuvers:
        man.setdefault(m.kind, []).append(m)
    flybys = [e for e in flight.encounters if e.number > 0]
    arrival = next(e for e in flight.encounters if e.number == 0)

    def idx(key):
        return system.index(principia_name(key))

    def pe_node(e, kind, leg):
        return _pe_node(system, cfg, e, kind, leg)

    from scipy.spatial.transform import Rotation

    esc = man["escape"][0]
    # Parking orbit: the initial one (rel0) rotated as sequential shooting fitted it.
    w = (Rotation.from_matrix(flight.parking).as_rotvec() if flight.parking is not None else np.zeros(3))
    departure = system.bodies[idx(names[0])]
    # The escape v∞ direction of the conic model (ICRF) is near enough the flown one to be the axis of the plane turn.
    asymptote = frames.ecliptic_to_icrf(np.asarray(legs[0].v_out, dtype=float)
                                        - np.asarray(legs[0].v_planet_start, dtype=float))
    turn_axis, turn_limits, incl_min = parking_plane_limits(departure.pole, rel0, w, asymptote, plan_normal,
                                                            cfg.departure_min_inclination_deg)
    nodes = [Node("escape", esc.t, idx(names[0]), names[0], departure.mu,
                  dvt=esc.dv_norm, rel0=rel0, w=w, name=esc.name, dv_pc=esc.dv_pc, pole=departure.pole,
                  turn_axis=turn_axis, turn_limits=turn_limits, incl_min=incl_min,
                  burn=_node_burn(esc, idx(names[0]), burner))]
    dsms = iter(man["dsm"])
    pe_burns = {m.leg: m for m in man["pe_burn"]}
    fb_iter = iter(flybys)
    for i, leg in enumerate(legs):
        if i > 0:
            node = pe_node(next(fb_iter), "flyby", i)
            if i in pe_burns:
                m = pe_burns[i]
                node.powered = True
                node.dvt = float(np.sign(m.dv @ m.v_rel) * np.linalg.norm(m.dv))
                node.dv_pc = m.dv_pc
                node.name = m.name
                node.burn = _node_burn(m, node.body, burner)
            nodes.append(node)
        if leg.dsm:
            m = next(dsms)
            t, X, dv = _maneuver_node(m, 0, eph, eph_model, burner)
            nodes.append(Node("dsm", t, state=X, dv=dv, leg=i, name=m.name, dv_pc=m.dv_pc,
                              burn=_node_burn(m, 0, burner)))
    a = pe_node(arrival, "arrival", len(legs) - 1)
    a.rp_target, a.last_flyby = cfg.target_rp, cfg.target_type == "sun_orbit"
    nodes.append(a)
    final = final_node(system, flight)
    if final is not None:
        nodes.append(final)
    return nodes


# --- the plan start: nodes from the conic plan ----------------------------------------------

def plan_flight(udp, traj, system):
    """The conic plan as the Flight ``build_nodes`` takes, for the plan start of multiple shooting (``plan_nodes``):
    no n-body flight, every maneuver and periapsis where the plan puts it. Escape: the plan's burn time and Δv on its
    parking orbit (``shooting.build_steps``), not rotated; DSM: the plan's time, heliocentric state before the impulse
    and impulse vector; powered flyby: the plan's burn at periapsis (sign as in ``build_steps``); flybys and the
    arrival: the plan's periapsis time and state relative to the body (radius, plane, periapsis direction and v∞ of
    ``conic.flyby``, speed from the Principia file's μ). TCMs are left out (``build_nodes`` takes none; polishing adds
    them). Target "sun_orbit": ``final_orbit`` holds only the time the orbit around the Sun is read
    (``shooting.final.final_delay`` on the plan's last flyby), ``plan_nodes`` flies the state there. The flight counts
    as not converged: it is a plan, not a flight.

    Returns (flight, rel0 - the plan's state on the parking orbit relative to the planet at escape [m, m/s], ICRF), or
    None for a target without a periapsis in the plan (rendezvous)."""
    from hermes.conic.flyby import arrival, flybys
    from hermes.nbody.result import Encounter, Maneuver
    from hermes.nbody.shooting.core import Flight
    from hermes.nbody.shooting.final import final_delay
    from hermes.nbody.shooting.targets import build_steps
    from hermes.nbody.timescales import utc_to_tt

    cfg = udp.config
    last = arrival(udp, traj)
    if last is None:
        return None
    steps, _, r_rel, v_rel = build_steps(udp, traj, system, cfg.tcm_delay_days)
    rel0 = np.concatenate([r_rel, v_rel])

    # Periapsis radii of the steps' targets (the arrival's: the setting, as sequential shooting aims at it).
    rps = {s.aim.number: s.aim.rp for s in steps if s.aim is not None and s.aim.kind in ("flyby", "arrival")}

    def encounter(fb):
        b = system.bodies[system.index(principia_name(fb.body))]
        basis = frames.body_equatorial_basis(fb.body)
        p, n = unit(basis.T @ fb.periapsis), unit(basis.T @ fb.normal)
        t, rp = utc_to_tt(fb.t_pe), rps[fb.number]
        v_pe = math.sqrt(fb.vinf_in**2 + 2.0 * b.mu / rp)
        return Encounter(number=fb.number, body=fb.body, t_pe=t, t_pe_plan=t, rp=rp, rp_plan=rp,
                         vinf=fb.vinf_in, inclination=math.degrees(math.acos(np.clip(n @ b.pole, -1.0, 1.0))),
                         r_rel=rp * p, v_rel=v_pe * unit(np.cross(n, p)), hit=True, miss=0.0, converged=True)

    def icrf(v):
        return frames.ecliptic_to_icrf(np.asarray(v, dtype=float))

    encounters = [encounter(fb) for fb in flybys(udp, traj)] + [encounter(last)]
    flyby_of_leg = {e.number: e for e in encounters if e.number}       # flyby n starts leg n
    maneuvers = []
    for s in steps:
        if s.kind == "escape":
            r, v, dv = r_rel, v_rel, np.asarray(s.guess, dtype=float)
        elif s.kind == "dsm":
            leg = traj.legs[s.leg]
            r, v, dv = icrf(leg.r_dsm), icrf(leg.v_dsm_before), np.asarray(s.guess, dtype=float)
        elif s.kind == "pe_burn":
            e = flyby_of_leg[s.leg]
            r, v, dv = e.r_rel, e.v_rel, s.guess * unit(e.v_rel)
        else:
            continue
        i = 0 if s.ref == "sun" else system.index(principia_name(s.ref))
        maneuvers.append(Maneuver(kind=s.kind, name=s.name, t=s.t, ref=s.ref, dv=dv, r_rel=r, v_rel=v,
                                  mu_ref=system.bodies[i].mu, dv_pc=s.dv_pc, leg=s.leg, miss=0.0, converged=True))
    final = None
    if cfg.target_type == "sun_orbit":
        mu = system.bodies[system.index(principia_name(last.body))].mu
        a = encounters[-1]
        final = {"t_read": a.t_pe + final_delay(mu, last.vinf_in, a.rp,
                                                 float(np.linalg.norm(traj.r_arrival_planet)), system.bodies[0].mu)}
    return Flight(maneuvers=maneuvers, encounters=encounters, converged=False, final_orbit=final), rel0


def plan_nodes(udp, traj, system, plan, eph_model, eph, rel0, plan_normal, burns=None, mass=0.0, stop=None):
    """Nodes of the plan start of multiple shooting: ``build_nodes`` of the plan's flight (``plan_flight``, with its
    parking state rel0), the "final" node of a "sun_orbit" target at its plan time with the state the n-body model
    flies there from the plan's last periapsis (the junction starts continuous, as for ``add_coast_nodes``), and with
    finite burns (``burns``: ``shooting.BurnSettings``) each maneuver node's NodeBurn: the engine sequential shooting
    would choose on the plan's Δv and the mass carried through the plan's burns from ``mass`` [kg]
    (``shooting.finite.planned_burns``)."""
    from dataclasses import replace

    from hermes.nbody.shooting.core import Flight
    from hermes.nbody.shooting.finite import planned_burns

    nodes = build_nodes(udp, traj, system, replace(plan, final_orbit=None), eph_model, eph, rel0, plan_normal)
    if plan.final_orbit is not None:
        a, t_read = nodes[-1], plan.final_orbit["t_read"]
        bodies = eph.state(a.t, eph_model)
        planet = np.concatenate(eph_model.body_rv(bodies, a.body))
        model = flight_model(system, 1)
        model.set_state(a.t, bodies, [(planet[:3] + a.state[:3], planet[3:] + a.state[3:])])
        model.propagate(t_read, stop=stop)
        X = np.concatenate(model.particle(0)) - np.concatenate(eph_model.body_rv(eph.state(t_read, eph_model), 0))
        nodes.append(final_node(system, Flight(final_orbit={"t_read": t_read, "r_read": X[:3], "v_read": X[3:]})))
    if burns is not None:
        burning = [n for n in nodes if n.kind in ("escape", "dsm") or n.powered]
        planned = planned_burns(burns, [(m.kind, m.dv_norm) for m in plan.maneuvers], mass)
        for node, (engine, m0) in zip(burning, planned, strict=True):
            node.burn = NodeBurn(engine, m0, 0 if node.kind == "dsm" else node.body)
    return nodes


def last_node_time(flight):
    """Time of the last node of a flight [MJD2000 TT]: its last periapsis, or the "final" node (``final_node``)."""
    final = getattr(flight, "final_orbit", None)
    return max([e.t_pe for e in flight.encounters] + ([final["t_read"]] if final and "t_read" in final else []))


def final_node(system, flight):
    """Target "sun_orbit": the node where the orbit around the Sun after the last flyby is read (past the planet's
    sphere of influence, ``shooting.final.fly_final``), from the sequential flight; None for another target or when
    the flight did not reach it. Its state is relative to the Sun, and the objective charges the burn at the next
    aphelion of its osculating orbit (``Problem._final_cost``)."""
    final = getattr(flight, "final_orbit", None)
    if not final or "t_read" not in final:
        return None
    sun = system.bodies[0]
    return Node("final", final["t_read"], 0, "sun", sun.mu, np.concatenate([final["r_read"], final["v_read"]]),
                leg=-1, pole=sun.pole)


INCL_UNIT = 1e-3       # [rad] unit of the arrival inclination constraint (0.06°)


def parking_plane_limits(pole, rel0, w, asymptote, plan_normal, i_min=0.0):
    """Limits of the parking orbit plane in the optimization (``parking_plane_constraints``), the orbit ``rel0``
    rotated by ``w`` being the one sequential shooting fitted: (turn_axis, turn_limits, incl_min).

    The escape asymptote fixes the plane only up to a turn about it, and the objective is nearly flat in that turn:
    left free, the optimization drifted to planes tens of degrees from the plan (Cassini 1997: 101° instead of 28.6°).
    turn_axis = asymptote × ``plan_normal`` (unit; the normal of the conic model's parking orbit): the rotated normal's
    component along it is the sine of the turn about the asymptote from the conic model's plane; rotations about the
    other two axes, which move the asymptote, leave it as it is (the plane follows the asymptote, as the conic model's
    plane rule does). turn_limits - the lowest and highest sine: ±PLANE_TURN_TOL, widened to hold the sequential orbit.
    The turn is counted from the conic model's plane and not from the sequential one, which in a recomputation started
    from a previous one is that result's plane: counted from there, every such recomputation turned the plane by
    another PLANE_TURN_TOL (Hermes One: 3.2° after five). incl_min [°] - the inclination setting ``i_min`` (the launch
    site latitude) when the sequential orbit is not below it, otherwise None. asymptote - the escape v∞ direction
    (ICRF)."""
    h = rotation(w) @ unit(np.cross(rel0[:3], rel0[3:]))
    i = math.degrees(math.acos(np.clip(pole @ h, -1.0, 1.0)))
    axis = unit(np.cross(asymptote, plan_normal))
    turn, tol = float(axis @ h), math.sin(math.radians(PLANE_TURN_TOL))
    return axis, (min(-tol, turn), max(tol, turn)), (i_min if i_min and i >= i_min else None)


def parking_plane_constraints(node, w, n):
    """Inequalities (≥ 0) on the parking orbit rotated by w (normal R(w)ĥ₀, ĥ₀ - the normal of the initial orbit) and
    their rows of the Jacobian (n variables; the derivatives with respect to w from central differences, as in
    ``node_state``): the plane's turn about the escape asymptote within ``node.turn_limits`` (±PLANE_TURN_TOL of the
    conic model's plane, ``parking_plane_limits``), and
    with ``node.incl_min`` the inclination to the equator of ``node.pole`` at least that. Values in units of INCL_UNIT
    (≈ the angle error)."""
    h0 = unit(np.cross(node.rel0[:3], node.rel0[3:]))

    def plane(w):
        h = rotation(w) @ h0
        return np.array([node.turn_axis @ h, node.pole @ h])      # sin(turn), cos(inclination)

    f = plane(w)
    df = np.zeros((2, 3))
    step = 1e-7
    for k in range(3):
        d = np.zeros(3)
        d[k] = step
        df[:, k] = (plane(w + d) - plane(w - d)) / (2 * step)
    o = node.offset
    values, rows = [], []
    for sign, limit in ((1.0, node.turn_limits[1]), (-1.0, node.turn_limits[0])):      # lowest ≤ sin(turn) ≤ highest
        values.append(sign * (limit - f[0]) / INCL_UNIT)
        row = np.zeros(n)
        row[o + 2:o + 5] = -sign * df[0] / INCL_UNIT
        rows.append(row)
    if node.incl_min is not None:               # cos i ≤ cos i_min
        scale = 1.0 / (max(math.sin(math.radians(node.incl_min)), 1e-2) * INCL_UNIT)
        values.append((math.cos(math.radians(node.incl_min)) - f[1]) * scale)
        row = np.zeros(n)
        row[o + 2:o + 5] = -df[1] * scale
        rows.append(row)
    return values, rows


def inclination_constraint(node, r, vv, n):
    """Arrival inclination equality: (cos i(r, v) − cos i_target) / sin i_target in units of INCL_UNIT (≈ the
    inclination error), and its row of the Jacobian; i from the angular momentum h = r × v and the pole."""
    pole = node.pole
    h = np.cross(r, vv)
    hn = float(np.linalg.norm(h))
    f = float(h @ pole) / hn
    gh = pole / hn - (h @ pole) * h / hn**3      # ∂f/∂h
    scale = 1.0 / (max(math.sin(math.radians(node.inclination)), 1e-2) * INCL_UNIT)
    row = np.zeros(n)
    o = node.offset
    row[o + 1:o + 4] = np.cross(vv, gh)          # ∂f/∂r: gh·(δr × v) = δr·(v × gh)
    row[o + 4:o + 7] = np.cross(gh, r)           # ∂f/∂v: gh·(r × δv) = δv·(gh × r)
    return (f - math.cos(math.radians(node.inclination))) * scale, row * scale


def _pe_node(system, cfg, e, kind, leg):
    """State at periapsis: from the flyby, and when the probe did not reach Pe - from the osculating hyperbola."""
    i = system.index(principia_name(e.body))
    b = system.bodies[i]
    if e.hit:
        rel = np.concatenate([e.r_rel, e.v_rel])
    else:
        h = hyperbola(e.r_rel, e.v_rel, b.mu)
        v_pe = math.sqrt(h.vinf**2 + 2 * b.mu / h.rp)
        rel = np.concatenate([h.rp * h.p, v_pe * unit(np.cross(h.h, h.p))])
    radius = body_radius(e.body)
    lo, hi = cfg.flyby_rp_bounds
    # Target inclination: the one the sequential flight reached (the setting or the nearest reachable one).
    inclination = e.inclination if kind == "arrival" and cfg.target_inclination is not None else None
    return Node(kind, e.t_pe, i, e.body, b.mu, rel, leg=leg, number=e.number, pole=b.pole,
                rp_bounds=(lo * radius, hi * radius), inclination=inclination)


def build_resume_nodes(udp, system, flight, eph_model, eph, start, burner=None):
    """Nodes of a recomputation from the state measured in the game (``start``: Snapshot) from its sequential flight.

    The first node is the constant measured state. Then, in time order: escape from the measured orbit
    (without rotating the orbit), the first flight correction (a TCM from the current state, like a DSM: an arbitrary
    impulse vector), DSMs, flybys (with an impulse at Pe, if any) and the arrival. The remaining TCMs
    after flybys are omitted - as in ``build_nodes``, polishing will insert them. burner - as in ``build_nodes``."""
    cfg = udp.config
    nodes = [Node("start", start.t, state=np.concatenate([start.r, start.v]))]
    first = flight.maneuvers[0] if flight.maneuvers else None
    events = [(m.t, 1, m) for m in flight.maneuvers
              if m.kind in ("escape", "dsm") or (m is first and m.kind == "tcm")]
    events += [(e.t_pe, 0, e) for e in flight.encounters]
    events.sort(key=lambda ev: (ev[0], ev[1]))
    for t, is_maneuver, item in events:
        is_enc = not is_maneuver
        if is_enc:
            e = item
            if e.number:
                nodes.append(_pe_node(system, cfg, e, "flyby", e.number))
            else:
                a = _pe_node(system, cfg, e, "arrival", len(udp.names) - 2)
                a.rp_target, a.last_flyby = cfg.target_rp, cfg.target_type == "sun_orbit"
                nodes.append(a)
            continue
        m = item
        i = 0 if m.ref == "sun" else system.index(principia_name(m.ref))
        escape = m.kind == "escape"
        t, X, dv = _maneuver_node(m, i, eph, eph_model, burner)
        burn = _node_burn(m, i, burner)
        if escape:
            if burn is not None:
                # Prograde and orbit normal = the burn's tangent and binormal (OrbitEscapeControl).
                dvt, dvn = m.components[0]["tangent"], m.components[0]["binormal"]
            else:
                th, nh = unit(m.v_rel), unit(np.cross(m.r_rel, m.v_rel))
                dvt, dvn = float(m.dv @ th), float(m.dv @ nh)
            nodes.append(Node("escape", t, i, m.ref, system.bodies[i].mu, state=X, dvt=float(dvt),
                              dvn=float(dvn), measured=True, name=m.name, dv_pc=m.dv_pc, ref=m.ref, burn=burn))
        else:
            nodes.append(Node("dsm", t, state=X, dv=dv, leg=m.leg, name=m.name,
                              dv_pc=m.dv_pc, maneuver=m.kind, ref=m.ref, burn=burn))
    # Impulse at Pe: to the flyby with the nearest periapsis (the middle of a finite burn is the Pe time, so
    # ordering by time could put it before its flyby).
    flybys = [n for n in nodes if n.kind == "flyby"]
    for m in flight.maneuvers:
        if m.kind == "pe_burn" and flybys:
            node = min(flybys, key=lambda n: abs(n.t - m.t))
            node.powered = True
            node.dvt = float(np.sign(m.dv @ m.v_rel) * np.linalg.norm(m.dv))
            node.dv_pc, node.name = m.dv_pc, m.name
            node.burn = _node_burn(m, node.body, burner)
    final = final_node(system, flight)
    if final is not None:
        nodes.append(final)
    return nodes


def node_count(n_bodies, n_dsm):
    """Number of nodes for a sequence of n_bodies bodies with n_dsm legs with a DSM: escape and arrival,
    flybys, DSMs and free-flight nodes (after escape, before and after flybys, before arrival)."""
    return 4 + 3 * max(n_bodies - 2, 0) + n_dsm


COAST_DAYS = 3.0       # free-flight nodes this many days after and before a flyby (at most 1/4 of the gap)


def add_coast_nodes(nodes, eph, system, stop=None, burner=None):
    """Inserts free-flight nodes after escape and flybys and before flybys and arrival.

    The initial state is from integrating from the neighboring node, so the junctions stay continuous
    (with ``burner`` - after the node's finite burn).
    """
    model = flight_model(system, 1)
    eph_model = model_for(system, n_particles=0)
    for n in nodes:
        n.layout()
    out = []
    for k, node in enumerate(nodes):
        prev_t = nodes[k - 1].t if k else None
        next_t = nodes[k + 1].t if k + 1 < len(nodes) else None
        s = node_state(node, node.reference(), eph, eph_model, burner)
        if node.kind in ("flyby", "arrival") and prev_t is not None:
            dt = min(COAST_DAYS, 0.25 * (node.t - prev_t))
            model.set_state(s.t, s.bodies, [(s.Xm[:3], s.Xm[3:])])
            model.propagate(s.t - dt, stop=stop)
            X = np.concatenate(model.particle(0))
            out.append(Node("coast", s.t - dt, state=X, leg=node.leg, anchor=-1))
        out.append(node)
        if node.kind in ("escape", "flyby") and next_t is not None:
            dt = min(COAST_DAYS, 0.25 * (next_t - node.t))
            model.set_state(s.t, s.bodies, [(s.Xp[:3], s.Xp[3:])])
            model.propagate(s.t + dt, stop=stop)
            X = np.concatenate(model.particle(0))
            out.append(Node("coast", s.t + dt, state=X, leg=node.leg, anchor=1))
    return out


# Cruise stretches (``stages.CRUISE_DAYS``): there the arcs fly with every moon system merged into its barycentre
# (``MissionConfig.nbody_merged_cruise``, ``stages.CruiseModel``).
CRUISE_FROM = ("start", "escape", "flyby")     # planet nodes a cruise stretch may follow (start: maybe near one)
CRUISE_TO = ("flyby", "arrival")


def planet_node(nodes, k, skip=("coast", "dsm")):
    """Index of the node a coast node is placed by: the nearest one before it (anchor +1) or after it (anchor −1)
    whose kind is not in ``skip`` - by default the planet node (escape, flyby, arrival or measured state)."""
    step = 1 if nodes[k].anchor < 0 else -1
    j = k + step
    while 0 <= j < len(nodes) and nodes[j].kind in skip:
        j += step
    return j if 0 <= j < len(nodes) else None


def cruise_stretches(nodes, times=None, days=CRUISE_DAYS):
    """The cruise stretches [(start, end)] [MJD2000 TT] of a flight through ``nodes`` at the node times ``times``
    (their initial ones by default): from ``days`` after a planet node to ``days`` before the next planet node,
    when that one is a flyby or the arrival and the two are more than 2 x ``days`` apart.

    The stretches follow the node times of the point the optimization evaluates, so no constraint has to keep a
    planet node away from them, and their length goes to zero continuously. An arc changes the model inside
    (``stages.CruiseModel``), at the same time for all its particles, so its derivatives with respect to its own
    nodes are those of the flight it made. Its dependence on the time of the change, through the time of a planet
    node, is left out of the Jacobian: it is the difference between the accelerations of the two models there
    (New Horizons: at most 4e-11 m/s² at 20 days from Jupiter), below 1e-7 of the terms of a node-time column
    (development notes)."""
    times = [n.t for n in nodes] if times is None else times
    planets = [k for k, n in enumerate(nodes) if n.kind in CRUISE_FROM + CRUISE_TO]
    return [(times[p] + days, times[q] - days) for p, q in zip(planets, planets[1:])
            if nodes[p].kind in CRUISE_FROM and nodes[q].kind in CRUISE_TO and times[q] - times[p] > 2 * days]
