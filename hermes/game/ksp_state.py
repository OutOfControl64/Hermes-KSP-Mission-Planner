"""Probe state from the game (kRPC) or entered manually, in the n-body model frame.

Principia does not export the state vector, so we read it through the kRPC mod (a server in KSP,
the ``krpc`` Python package). At a single instant (game paused) we read the game time UT, the
position, velocity and mass of the active vessel relative to the body it orbits
(``non_rotating_reference_frame``), and the positions and velocities of the other bodies in the
same frame.

The kRPC frame axes are not ICRF axes: they are left-handed, and Principia rotates the game world
so that the rotation axis of the current body is the KSP "up" axis. So we determine the game -> ICRF
rotation by calibration: we compare the directions to bodies from the game with the Hermes n-body
model at the same instant (Procrustes problem, SVD, reflection allowed). The residual calibration
angle also checks the conversion of game time to TT (``game_epoch`` from the Principia file). After
calibration, the position and velocity differences of the bodies Hermes − game measure the error of
propagating the Solar System from 1950 relative to Principia.

Time: game UT [s] -> MJD2000 TT via ``nbody.ut_to_tt``. State vectors: relative to the reference
body, ICRF axes (equatorial J2000), SI.
"""

import contextlib
import math
import socket
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from hermes.astro import frames
from hermes.astro.osculating import ecc_vector, period, semi_major_axis
from hermes.nbody.constants import AU, DAY, principia_name
from hermes.nbody.timescales import tt_to_ut, ut_to_tt
from hermes.i18n import tr

KRPC_PORTS = (50000, 50001)
KRPC_TIMEOUT = 10.0          # [s] connection to the kRPC server
# Bodies shown in the ephemeris comparison (the rest are used only for axis calibration).
CHECK_BODIES = ["Sun", "Moon", "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
# Bodies for axis calibration: Sun and planets. Without the Moon (close, hardest to reproduce:
# the same error in km is a large direction error) and without small distant bodies (Pluto, moons).
CALIB_BODIES = ["Sun", "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
# Bodies whose rotation (prime meridian, axis) we compare with Hermes; the reference body always.
ROTATION_BODIES = ["Earth", "Moon", "Mars", "Venus", "Mercury", "Jupiter", "Saturn", "Uranus", "Neptune"]
# Correction of the velocity read by kRPC, derived from a series of readings of one flight (190 km
# and 2600 km orbits around Earth, an orbit around the Sun). With the correction, Hermes hits the
# subsequent readings from the game to within 0.2-1.2 m after 2-4 days (3.7-5.9 km without it):
#  * the velocity is from an instant half a KSP physics step (0.02 s) later than the position:
#    v_read = v + a·Δt, Δt = 0.01 s, a - point-mass attraction of the reference body (with J2 it fits
#    worse: on an inclined orbit a transverse component appears that is not in the readings),
#  * around Earth the velocity relative to Earth is additionally inflated by a constant fraction
#    9.315·10⁻⁷ (the same on both orbits; not present around the Sun, unverified for other bodies).
#    Source unknown.
VELOCITY_HALF_STEP = 0.01          # [s]
VELOCITY_SCALE = {"earth": 9.315e-7}
CALIB_REJECT_ARCSEC = 1.0    # a calibration body with a larger residual angle (and 3× above the median) is rejected
CALIB_WARN_DEG = 1e-4        # residual calibration angle (0.36″) above which we warn
WARN_KM = {"Moon": 1.0}      # ephemeris divergence warning [km]; planets and Sun: WARN_KM_OTHER
# (game 1969, body motion as in Principia - QT12, geopotential with damping: Moon and inner planets
# below 0.05 km, outer planets up to 0.4 km - the axis calibration limit, Phobos 0.6 km)
WARN_KM_OTHER = 2.0


class StateError(RuntimeError):
    """Failed to read or convert the probe state (user-facing message)."""


@dataclass
class BodyCheck:
    """Body comparison: Hermes − game, relative to the reference body, ICRF."""
    name: str                  # body name in the Principia files
    distance: float            # distance from the reference body (game) [m]
    dr: float                  # |Δ position| [m]
    dv: float                  # |Δ velocity| [m/s]
    angle: float = 0.0         # angle between the directions to the body (Hermes, game after calibration) [″]
    calib: bool = False        # used for axis calibration

    @property
    def warn(self):
        """Divergence of the Sun, Moon or a planet above the threshold (planet moons do not affect flybys
        of planets, so we do not flag them)."""
        return self.name in CHECK_BODIES and self.dr > WARN_KM.get(self.name, WARN_KM_OTHER) * 1e3


@dataclass
class RotationCheck:
    """Body rotation in the game relative to Hermes (body axes from kRPC, after game → ICRF calibration)."""
    name: str                  # body name in the Principia files
    angle: float               # [°] prime meridian game − Hermes, about the rotation axis from the Principia file
                               # (positive = in the game the body is rotated further in its spin direction)
    seconds: float             # the same difference as body rotation time [s]
    pole: float                # [″] angle between the rotation axis (north) in the game and in Hermes


@dataclass
class MeasuredState:
    t: float                   # instant [MJD2000 TT]
    ut: float                  # game time [s]
    ref: str                   # reference body (Hermes key: "earth", "sun", "moon" ...)
    r: np.ndarray              # position relative to the reference body [m], ICRF
    v: np.ndarray              # velocity [m/s], ICRF
    mass: float | None = None  # vessel mass [kg] (None = from the mission configuration)
    launch_ut: float | None = None   # game time of launch [s] (for MET; None = unknown)
    vessel: str = ""
    source: str = "manual"        # "krpc", "principia" (Talaria mod) or "manual" (text: labels.source_text)
    ref_radius: float | None = None  # radius of the reference body in the game [m] (for altitude)
    calib_deg: float | None = None   # residual angle of the game → ICRF axis calibration [°]
    checks: list = field(default_factory=list)   # [BodyCheck]
    # Velocity from kRPC before the correction (None: manual entry) and the correction added to it
    # (v = v_raw + v_fix when the correction is on; then velocity_fixed=True).
    v_raw: np.ndarray | None = None
    v_fix: np.ndarray | None = None
    velocity_fixed: bool = False
    # Body rotation (prime meridian, axis) game − Hermes: [RotationCheck]; empty for manual entry.
    rotations: list = field(default_factory=list)
    # Body states from the game at the time of measurement: {name in the Principia files: [r (3), v (3)]}
    # relative to the reference body, ICRF (after axis calibration). Empty for manual entry.
    bodies: dict = field(default_factory=dict)
    # Propulsion of the vessel as Principia's burn editor computes it (``combined_thrust``): thrust of the ignited
    # engines and of the enabled RCS along the vessel axis [N] and their vacuum Isp [s]; None = not read.
    thrust: float | None = None
    isp: float | None = None
    rcs_thrust: float | None = None
    rcs_isp: float | None = None

    def with_velocity_fix(self, on):
        """Copy with the velocity corrected (on=True) or raw from kRPC; unchanged when there is no correction."""
        import dataclasses
        if self.v_raw is None or self.v_fix is None:
            return self
        return dataclasses.replace(self, v=self.v_raw + (self.v_fix if on else 0.0), velocity_fixed=bool(on))

    @property
    def met(self):
        """Time since launch [s] or None."""
        return None if self.launch_ut is None else self.ut - self.launch_ut

    def to_dict(self):
        return {"t": self.t, "ut": self.ut, "ref": self.ref, "r": list(map(float, self.r)),
                "v": list(map(float, self.v)), "mass": self.mass, "launch_ut": self.launch_ut,
                "vessel": self.vessel, "source": self.source, "ref_radius": self.ref_radius,
                "calib_deg": self.calib_deg, "checks": [c.__dict__ for c in self.checks],
                "rotations": [c.__dict__ for c in self.rotations],
                "v_raw": None if self.v_raw is None else list(map(float, self.v_raw)),
                "v_fix": None if self.v_fix is None else list(map(float, self.v_fix)),
                "velocity_fixed": self.velocity_fixed,
                "bodies": {k: [list(map(float, r)), list(map(float, v))] for k, (r, v) in self.bodies.items()},
                "thrust": self.thrust, "isp": self.isp, "rcs_thrust": self.rcs_thrust, "rcs_isp": self.rcs_isp}

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["r"], d["v"] = np.asarray(d["r"], dtype=float), np.asarray(d["v"], dtype=float)
        d["checks"] = [BodyCheck(**c) for c in d.get("checks", [])]
        d["rotations"] = [RotationCheck(**c) for c in d.get("rotations", [])]
        for k in ("v_raw", "v_fix"):
            if d.get(k) is not None:
                d[k] = np.asarray(d[k], dtype=float)
        d["bodies"] = {k: (np.asarray(r, dtype=float), np.asarray(v, dtype=float))
                       for k, (r, v) in d.get("bodies", {}).items()}
        return cls(**d)

    def vessel_config(self):
        """Mission configuration fields (MissionConfig) known from the reading: probe mass, engine and RCS."""
        values = {"spacecraft_mass_kg": self.mass, "engine_thrust_n": self.thrust, "engine_isp_s": self.isp,
                  "rcs_thrust_n": self.rcs_thrust, "rcs_isp_s": self.rcs_isp}
        return {name: float(value) for name, value in values.items() if value}


def combined_thrust(thrusters):
    """(thrust [N], Isp [s]) of [(thrust along the vessel axis, vacuum Isp)] combined as Principia's burn editor does
    (Isp = Σ F / Σ (F / Isp)), or (None, None) without thrust."""
    thrusters = [(f, isp) for f, isp in thrusters if f > 0 and isp > 0]
    total = sum(f for f, _ in thrusters)
    if total <= 0:
        return None, None
    return total, total / sum(f / isp for f, isp in thrusters)


# --- orbital elements ------------------------------------------------------------------------

@dataclass
class Elements:
    """Osculating elements relative to the body equator (rotation axis from the Principia file)."""
    a: float                   # [m] (negative for a hyperbola)
    e: float
    i: float                   # [°]
    lan: float                 # [°] from the ascending node of the body equator on the ICRF equator (Earth: from the vernal equinox)
    argp: float                # [°]
    nu: float                  # true anomaly [°]
    pe: float                  # periapsis distance [m]
    ap: float | None           # apoapsis distance [m] (None for an open orbit)
    period: float | None       # [s]


def osculating(r, v, mu, basis):
    """Osculating elements from the state (r, v) in ICRF; basis - rows: body equator axes in ICRF."""
    r, v = basis @ np.asarray(r, dtype=float), basis @ np.asarray(v, dtype=float)
    rn = float(np.linalg.norm(r))
    h = np.cross(r, v)
    hn = float(np.linalg.norm(h))
    e_vec = ecc_vector(r, v, mu, h)
    e = float(np.linalg.norm(e_vec))
    a = semi_major_axis(r, v, mu)
    i = math.degrees(math.acos(np.clip(h[2] / hn, -1, 1)))
    node = np.cross([0.0, 0.0, 1.0], h)
    nn = float(np.linalg.norm(node))
    if nn < 1e-12 * hn:                       # equatorial orbit: node on the x axis
        node, nn = np.array([1.0, 0.0, 0.0]), 1.0
    lan = math.degrees(math.atan2(node[1], node[0])) % 360.0
    p_dir = e_vec / e if e > 1e-12 else node / nn

    def angle(a_, b_):
        """Angle from a_ to b_ in the orbit plane, in the direction of motion [°]."""
        return math.degrees(math.atan2(np.cross(a_, b_) @ h / hn, a_ @ b_)) % 360.0

    argp = angle(node / nn, p_dir) if e > 1e-12 else 0.0
    nu = angle(p_dir, r / rn)
    pe = a * (1 - e)
    closed = e < 1
    return Elements(a=a, e=e, i=i, lan=lan, argp=argp, nu=nu, pe=pe, ap=a * (1 + e) if closed else None,
                    period=period(a, mu) if closed else None)


def state_from_elements(a, e, i, lan, argp, nu, mu, basis):
    """(r, v) in ICRF from elements relative to the body equator (angles in degrees, a in m)."""
    i, lan, argp, nu = (math.radians(x) for x in (i, lan, argp, nu))
    p = a * (1 - e * e)
    if p <= 0:
        raise StateError(tr("ksp.invalid_orbital_elements_1_e"))
    rn = p / (1 + e * math.cos(nu))
    r_pf = rn * np.array([math.cos(nu), math.sin(nu), 0.0])
    v_pf = math.sqrt(mu / p) * np.array([-math.sin(nu), e + math.cos(nu), 0.0])
    cO, sO, ci, si, cw, sw = (math.cos(lan), math.sin(lan), math.cos(i), math.sin(i), math.cos(argp),
                              math.sin(argp))
    Q = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
                  [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
                  [sw * si, cw * si, ci]])
    return basis.T @ (Q @ r_pf), basis.T @ (Q @ v_pf)


def body_basis(system, ref):
    """Body equator axes (from the rotation axis in the Principia file) as matrix rows, in ICRF."""
    return frames.equatorial_basis(system.body(principia_name(ref)).pole)


# --- axis calibration -------------------------------------------------------------------------

def rotation_from_vectors(game, model, weights=None):
    """Orthogonal matrix R (may include a reflection) that best satisfies R @ game ≈ model.

    game, model - (n, 3) arrays; only directions count, with weights ``weights`` (equal by default).
    Returns (R, weighted mean residual angle [°], RMS)."""
    g = np.array([x / np.linalg.norm(x) for x in game])
    m = np.array([x / np.linalg.norm(x) for x in model])
    if len(g) < 3:
        raise StateError(tr("ksp.too_few_bodies_axis_calibration"))
    w = np.ones(len(g)) if weights is None else np.asarray(weights, dtype=float)
    U, _, Vt = np.linalg.svd((m * w[:, None]).T @ g)
    R = U @ Vt
    angles = _angles(g @ R.T, m)
    return R, math.degrees(math.sqrt(np.sum(w * angles**2) / np.sum(w)))


def _angles(a, b):
    """Angles between rows of a and b [rad]; atan2 instead of arccos - accurate down to ~1e-9."""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1))


def robust_rotation(game, model, names):
    """Game → ICRF rotation from the directions to the Sun and planets (equal weights), rejecting bodies
    that do not fit the others (a different position in the game than in Hermes). Weights ∝ distance²
    would be optimal for equal errors in km, but then one distant body (Uranus, Neptune) skews the
    axes for all the others.

    Each body is checked with a rotation fitted without it (two heavy bodies, e.g. Uranus and
    Neptune, must not "share" the error of one of them). We reject the worst one when its angle
    exceeds CALIB_REJECT_ARCSEC and three times the median of the rest - an error common to all
    bodies (e.g. a wrong game epoch) stays in the calibration residual instead of being "rejected".
    Returns (R, residual angle of the used bodies [°], indices of the used bodies, angles of all
    bodies [rad])."""
    use = [k for k, n in enumerate(names) if n in CALIB_BODIES]
    if len(use) < 3:
        use = list(range(len(names)))
    g = np.array([x / np.linalg.norm(x) for x in game])
    m = np.array([x / np.linalg.norm(x) for x in model])

    def fit(idx):
        return rotation_from_vectors([game[k] for k in idx], [model[k] for k in idx])

    def angle(R, k):
        return float(_angles((R @ g[k])[None], m[k][None])[0])

    while len(use) > 4:
        loo = {k: angle(fit([x for x in use if x != k])[0], k) for k in use}
        worst = max(loo, key=loo.get)
        others = np.median([a for k, a in loo.items() if k != worst])
        if loo[worst] <= max(math.radians(CALIB_REJECT_ARCSEC / 3600), 3 * others):
            break
        use.remove(worst)
    R, resid = fit(use)
    angles = _angles(g @ R.T, m)
    return R, resid, use, angles


def _model_states(system, t, cache_dir, on_message=None, stop=None):
    """(r, v) of all model bodies at time t [SI, barycentric ICRF]."""
    from hermes.nbody.cache import body_cache
    from hermes.nbody.model import model_for
    model = model_for(system, n_particles=0)
    bodies = body_cache(system, cache_dir).state(t, model, on_message, stop)
    st = bodies.reshape(-1, 6)
    return st[:, :3] * AU, st[:, 3:] * model.V


def velocity_fix(system, iref, r, v):
    """kRPC velocity correction (added to the reading): half a physics step (point-mass attraction of
    the reference body) and the scale near Earth. r, v - relative to the reference body, ICRF, SI."""
    r = np.asarray(r, dtype=float)
    a = -system.bodies[iref].mu * r / np.linalg.norm(r) ** 3
    return -a * VELOCITY_HALF_STEP - VELOCITY_SCALE.get(system.bodies[iref].name.lower(), 0.0) * np.asarray(v, dtype=float)


def calibrate(raw, system, cache_dir=None, on_message=None, stop=None, dump_dir=None, fix_velocity=True,
              states=None):
    """Raw reading from the game (``read_krpc_raw``) -> MeasuredState in ICRF.

    raw: {"ut", "ref" (body name in the game), "r", "v" (vessel in the game frame), "bodies":
    {name: (r, v)} (bodies in the same frame), "mass", "met", "vessel", "ref_radius"} and optionally the propulsion
    ("thrust", "isp", "rcs_thrust", "rcs_isp", see ``MeasuredState``).
    dump_dir: zapisz tam surowy odczyt, stany z modelu i wynik kalibracji (plik JSON do diagnostyki).
    fix_velocity: kRPC velocity correction (``velocity_fix``); the raw velocity and the correction
    are always stored in the state, so the correction can later be turned on or off
    (``with_velocity_fix``).
    states: (positions, velocities) of all model bodies at the reading time [SI, barycentric ICRF]
    instead of computing them with ``BodyCache`` (comparison of model variants,
    a development script)."""
    t = ut_to_tt(raw["ut"], system)
    names = {b.name.lower(): i for i, b in enumerate(system.bodies)}
    ref_name = raw["ref"]
    if ref_name.lower() not in names:
        raise StateError(tr("ksp.body_name_from_game_not", name=ref_name))
    if states is not None:
        pos, vel = states
    else:
        if on_message:
            on_message(tr("ksp.body_states_hermes_model_reading"))
        pos, vel = _model_states(system, t, cache_dir, on_message, stop)
    iref = names[ref_name.lower()]
    pairs = [(n, names[n.lower()], rv) for n, rv in raw["bodies"].items()
             if n.lower() in names and n.lower() != ref_name.lower()]
    game = [np.asarray(rv[0], dtype=float) for _, _, rv in pairs]
    model = [pos[i] - pos[iref] for _, i, _ in pairs]
    R, resid, used, angles = robust_rotation(game, model, [system.bodies[i].name for _, i, _ in pairs])
    checks = []
    for k, ((_name, i, (rg, vg)), rm) in enumerate(zip(pairs, model)):
        dr = rm - R @ np.asarray(rg, dtype=float)
        dv = (vel[i] - vel[iref]) - R @ np.asarray(vg, dtype=float)
        checks.append(BodyCheck(system.bodies[i].name, float(np.linalg.norm(rg)), float(np.linalg.norm(dr)),
                                float(np.linalg.norm(dv)), math.degrees(angles[k]) * 3600, k in used))
    rotations = rotation_checks(raw.get("axes") or {}, R, system, t)
    r_icrf = R @ np.asarray(raw["r"], dtype=float)
    v_raw = R @ np.asarray(raw["v"], dtype=float)
    v_fix = velocity_fix(system, iref, r_icrf, v_raw)
    met = raw.get("met")
    ms = MeasuredState(
        t=t, ut=float(raw["ut"]), ref=system.bodies[iref].name.lower(), r=r_icrf,
        v=v_raw + v_fix if fix_velocity else v_raw, v_raw=v_raw, v_fix=v_fix, velocity_fixed=bool(fix_velocity),
        mass=raw.get("mass"),
        launch_ut=None if met is None else float(raw["ut"]) - float(met), vessel=raw.get("vessel", ""),
        source="krpc", ref_radius=raw.get("ref_radius"), calib_deg=resid, checks=checks, rotations=rotations,
        thrust=raw.get("thrust"), isp=raw.get("isp"), rcs_thrust=raw.get("rcs_thrust"), rcs_isp=raw.get("rcs_isp"),
        bodies={system.bodies[i].name: (R @ np.asarray(rv[0], dtype=float), R @ np.asarray(rv[1], dtype=float))
                for _, i, rv in pairs})
    if dump_dir is not None:
        path = _dump(dump_dir, raw, system, pairs, model, [vel[i] - vel[iref] for _, i, _ in pairs], R, ms)
        if on_message and path:
            on_message(tr("ksp.reading_saved_diagnostics_path", path=path))
    return ms


def body_meridian(body, t):
    """Direction of the prime meridian (on the equator) of a body from the Principia files at t [MJD2000 TT], ICRF."""
    q, y, _ = body.equator_axes()
    w = body.reference_angle + body.angular_frequency * (t - body.reference_instant) * DAY
    return math.cos(w) * q + math.sin(w) * y


def rotation_checks(axes, R, system, t):
    """Body rotation game − Hermes from the axes read in the game. axes: {name in the game: (x, y)} -
    direction of the prime meridian and the north pole in the game frame; R - game → ICRF rotation."""
    out = []
    for name, (x_game, y_game) in axes.items():
        try:
            body = system.body(name)
        except KeyError:
            continue
        if not body.angular_frequency:
            continue
        pole = body.pole
        x = R @ np.asarray(x_game, dtype=float)
        y = R @ np.asarray(y_game, dtype=float)
        m = body_meridian(body, t)
        x_eq = x - (x @ pole) * pole          # projection onto the equator from Hermes
        angle = math.atan2(np.cross(m, x_eq) @ pole, m @ x_eq)
        # Positive = further in the body's spin direction (for retrograde rotation opposite to about the axis).
        ahead = angle if body.angular_frequency > 0 else -angle
        pole_angle = math.acos(np.clip((y / np.linalg.norm(y)) @ pole, -1.0, 1.0))
        out.append(RotationCheck(body.name, math.degrees(ahead), ahead / abs(body.angular_frequency),
                                 math.degrees(pole_angle) * 3600))
    return out


def velocity_fix_summary(ms):
    """Description of the kRPC velocity correction or None (manual entry)."""
    if ms.v_fix is None:
        return None
    fix = np.linalg.norm(ms.v_fix) * 1e3
    if not ms.velocity_fixed:
        return tr("ksp.velocity_from_krpc_without_correction", mm=fix)
    if ms.ref in VELOCITY_SCALE:
        return tr("ksp.krpc_velocity_correction_mm_mm_s_half_a", mm=fix)
    return tr("ksp.krpc_velocity_correction_mm_mm", mm=fix)


def rotation_summary(ms, name=None):
    """Short description of the body rotation (reference body by default) game − Hermes, or None."""
    from hermes.astro.bodies import body_name
    name = name or principia_name(ms.ref)
    c = next((c for c in ms.rotations if c.name.lower() == name.lower()), None)
    if c is None:
        return None
    return tr("ksp.rotation_body_game_hermes_angle",
              body=body_name(c.name.lower()), angle=c.angle, s=c.seconds, pole=c.pole)


def _dump(directory, raw, system, pairs, model_r, model_v, R, ms):
    """Raw reading from the game, body states from the Hermes model and the calibration result in a JSON file."""
    import json
    from hermes.i18n.fmt import fmt_game_date

    def vec(x):
        return [float(c) for c in x]

    data = {"format": 2, "created": datetime.now().isoformat(timespec="seconds"), "principia": str(system.source),
            "fingerprint": system.fingerprint, "game_epoch": system.game_epoch,
            "raw": {**{k: v for k, v in raw.items() if k != "bodies"}, "r": vec(raw["r"]), "v": vec(raw["v"])},
            "bodies": {name: {"game_r": vec(rv[0]), "game_v": vec(rv[1]), "model_r": vec(mr), "model_v": vec(mv)}
                       for (name, _, rv), mr, mv in zip(pairs, model_r, model_v)},
            "rotation": [vec(row) for row in R], "state": ms.to_dict()}
    try:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        stamp = fmt_game_date(ms.t).split(" (")[0].replace(" ", "_").replace(":", "-")
        path = d / f"reading_{stamp}.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return path
    except OSError:
        return None


# --- kRPC -----------------------------------------------------------------------------------

def connect(host="127.0.0.1", rpc_port=KRPC_PORTS[0], stream_port=KRPC_PORTS[1], timeout=KRPC_TIMEOUT):
    """Connection to the kRPC server in the game."""
    try:
        import krpc
    except ImportError:
        raise StateError(tr("ksp.python_package_krpc_missing_pip")) from None
    old = socket.getdefaulttimeout()
    socket.setdefaulttimeout(timeout)
    try:
        return krpc.connect(name="Hermes", address=host, rpc_port=int(rpc_port), stream_port=int(stream_port))
    except (OSError, ConnectionError) as e:
        raise StateError(tr("ksp.cannot_connect_krpc_server_host", host=host,
                            port=rpc_port, error=e)) from None
    finally:
        socket.setdefaulttimeout(old)


def read_krpc_raw(conn, body_names):
    """Reading from the game at a single instant: the game is paused during the reading (then the
    previous pause state is restored).

    body_names - names of bodies for calibration and comparison (as in the Principia files = RSS)."""
    kr = conn.krpc
    try:
        was_paused = kr.paused
        kr.paused = True
    except Exception:          # older server without pause - we check UT before and after the reading
        was_paused = None
    try:
        sc = conn.space_center
        vessel = sc.active_vessel
        if vessel is None:
            raise StateError(tr("ksp.there_no_active_vessel_game"))
        ut0 = sc.ut
        body = vessel.orbit.body
        frame = body.non_rotating_reference_frame
        raw = {"ut": ut0, "ref": body.name, "r": vessel.position(frame), "v": vessel.velocity(frame),
               "mass": vessel.mass, "met": vessel.met, "vessel": vessel.name,
               "ref_radius": body.equatorial_radius, "bodies": {}}
        game_bodies = sc.bodies
        for name in body_names:
            b = game_bodies.get(name)
            if b is not None and name != body.name:
                raw["bodies"][name] = (b.position(frame), b.velocity(frame))
        # Body axes (prime meridian x and north pole y of the frame rotating with the body) - for
        # comparing the rotation with Hermes. Old kRPC server without transform_direction: skipped.
        raw["axes"] = {}
        for name in [body.name] + [n for n in ROTATION_BODIES if n != body.name]:
            b = body if name == body.name else game_bodies.get(name)
            if b is None:
                continue
            try:
                bf = b.reference_frame
                raw["axes"][name] = (sc.transform_direction((1.0, 0.0, 0.0), bf, frame),
                                     sc.transform_direction((0.0, 1.0, 0.0), bf, frame))
            except Exception:
                break
        raw.update(read_krpc_propulsion(vessel))
        if abs(sc.ut - ut0) > 1e-3:
            raise StateError(tr("ksp.game_time_advanced_during_reading"))
        return raw
    finally:
        if was_paused is not None:
            with contextlib.suppress(Exception):
                kr.paused = was_paused


def read_krpc_propulsion(vessel):
    """Engines and RCS of the vessel as Principia's burn editor computes them (BurnEditor.ComputeEngineCharacteristics
    and ComputeRCSCharacteristics): ignited engines with the thrust limiter, averaged over their nozzles; enabled RCS
    without the limiter, summed over the active nozzles; only the thrust along the vessel axis (y of
    vessel.reference_frame, Principia's ReferenceTransform.up) counts. {"thrust", "isp", "rcs_thrust", "rcs_isp"};
    {} for a server without these calls. kRPC takes an RCS nozzle with useZaxis along its z axis, Principia along y
    (stock RCS parts use y)."""
    try:
        frame = vessel.reference_frame

        def along(thrusters):
            return [max(0.0, float(t.thrust_direction(frame)[1])) for t in thrusters]

        engines, rcs = [], []
        for engine in vessel.parts.engines:
            nozzles = along(engine.thrusters) if engine.active else []
            if nozzles:
                engines.append((engine.max_vacuum_thrust * engine.thrust_limit * sum(nozzles) / len(nozzles),
                                engine.vacuum_specific_impulse))
        for block in vessel.parts.rcs:
            if block.enabled:
                rcs.append((block.max_vacuum_thrust * sum(along(block.thrusters)), block.vacuum_specific_impulse))
    except Exception:          # old server or a mock without parts
        return {}
    (thrust, isp), (rcs_thrust, rcs_isp) = combined_thrust(engines), combined_thrust(rcs)
    return {"thrust": thrust, "isp": isp, "rcs_thrust": rcs_thrust, "rcs_isp": rcs_isp}


def read_krpc(system, host="127.0.0.1", rpc_port=KRPC_PORTS[0], stream_port=KRPC_PORTS[1], cache_dir=None,
              on_message=None, stop=None, conn=None, dump_dir=None, fix_velocity=True):
    """State of the active vessel from the game via kRPC, calibrated to ICRF (MeasuredState).

    The raw reading goes to Documents/Hermes/ksp_readings/reading_<game date>.json (dump_dir=False: not saved)."""
    say = on_message or (lambda text: None)
    own = conn is None
    if own:
        say(tr("ksp.connecting_krpc_server_host_port", host=host, port=rpc_port))
        conn = connect(host, rpc_port, stream_port)
    try:
        raw = read_krpc_raw(conn, [b.name for b in system.bodies])
    finally:
        if own:
            with contextlib.suppress(Exception):
                conn.close()
    say(tr("ksp.read_vessel_around_body_ut", vessel=raw['vessel'], body=raw['ref'], ut=raw['ut']))
    from hermes.nbody.cache import default_cache_dir
    dump = Path(default_cache_dir()).parent / "ksp_readings" if dump_dir is None else dump_dir
    return calibrate(raw, system, cache_dir, say, stop, dump_dir=dump or None, fix_velocity=fix_velocity)


# --- manual entry ----------------------------------------------------------------------------

def parse_game_date(text, system):
    """"1969-02-24 01:02:03" (game date) -> game UT [s]."""
    text = text.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            when = datetime.strptime(text, fmt)
            break
        except ValueError:
            continue
    else:
        raise StateError(tr("ksp.unreadable_date_text_format_yyyy", text=repr(text)))
    t = (when - datetime(2000, 1, 1)).total_seconds() / DAY
    return tt_to_ut(t, system)


def manual_state(system, ut, ref, r=None, v=None, elements=None, mass=None, launch_ut=None, ref_radius=None):
    """State entered manually: a state vector (r, v in ICRF relative to the body) or elements
    (a [m], e, i, LAN, ω, ν [°]) relative to the body equator."""
    ref = ref.lower()
    try:
        body = system.body(principia_name(ref))
    except KeyError:
        raise StateError(tr("common.unknown_body_key", key=ref)) from None
    if elements is not None:
        r, v = state_from_elements(*elements, body.mu, body_basis(system, ref))
    if r is None or v is None:
        raise StateError(tr("ksp.enter_state_vector_or_orbital"))
    return MeasuredState(t=ut_to_tt(ut, system), ut=float(ut), ref=ref, r=np.asarray(r, dtype=float),
                         v=np.asarray(v, dtype=float), mass=mass, launch_ut=launch_ut, source="manual",
                         ref_radius=ref_radius)


def calibration_summary(ms):
    """Short description of the axis calibration: bodies used, residual, rejected bodies (None if manual)."""
    from hermes.astro.bodies import body_name
    if ms.calib_deg is None:
        return None
    used = [c for c in ms.checks if c.calib]
    if ms.source == "principia":
        # State in ICRS from Principia (Talaria mod): the body directions only checked the axes.
        return tr("ksp.icrs_axes_check_n_bodies", n=len(used), rest=ms.calib_deg * 3600)
    rejected = [c for c in ms.checks if c.name in CALIB_BODIES and not c.calib]
    text = tr("ksp.axis_calibration_n_bodies_residual", n=len(used), rest=ms.calib_deg * 3600)
    if ms.calib_deg > CALIB_WARN_DEG:
        text += tr("ksp.large")
    if rejected:
        text += tr("ksp.excluded_bodies", bodies=", ".join(f"{body_name(c.name.lower())} ({c.angle:.1f}″)"
                                                              for c in rejected))
    return text
