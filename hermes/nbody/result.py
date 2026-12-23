"""Result of an n-body recomputation (``NbodyResult``, maneuvers, encounters) and its storage format.

Without heyoka: the history list and the report read results without loading the integrator."""

from dataclasses import dataclass, field

import numpy as np

from hermes.i18n import tr


# --- result ---------------------------------------------------------------------------------

def _arr(v):
    return None if v is None else np.asarray(v, dtype=float)


@dataclass
class Maneuver:
    kind: str                  # "escape", "dsm", "tcm", "pe_burn", "arrival"
    name: dict                 # maneuver name as data (labels.maneuver_name)
    t: float                   # time [MJD2000 TT]
    ref: str                   # reference body ("sun" or a planet key)
    dv: np.ndarray             # impulse [m/s], ICRF
    r_rel: np.ndarray          # position relative to the reference body just before the impulse [m], ICRF
    v_rel: np.ndarray          # velocity relative to the reference body just before the impulse [m/s], ICRF
    mu_ref: float              # μ of the reference body (for the Frenet axes)
    dv_pc: float | None        # the same maneuver in the conic model [m/s]
    leg: int
    miss: float                # target miss after correction [m]
    converged: bool
    # Frenet components in the frames in which a maneuver can be planned in Principia:
    # [{"frame": "helio" | "inertial:<key>" | "sunorbit:<key>", "tangent", "normal", "binormal",
    #   "ksp": [prograde, normal, radial] (helio) | "distance_m" (planet), "speed_m_s"}], first = recommended.
    # Finite burn: one frame, components only.
    components: list = field(default_factory=list)
    # Finite burn (as in the Principia planner); t is then the middle of the burn.
    finite: bool = False
    t_start: float | None = None       # burn start [MJD2000 TT]
    duration: float = 0.0              # duration [s]
    mass_before: float = 0.0           # [kg]
    mass_after: float = 0.0
    dv_impulse: float | None = None    # Δv of the same maneuver as an impulse [m/s] (for gravity losses)
    engine: str = "main"               # finite-burn engine: "main", "rcs" or "stage"
    thrust: float = 0.0                # engine thrust of the finite burn [N]
    isp: float = 0.0                   # [s]
    stage: bool = False                # escape stage engine
    frenet: bool = True                # thrust in constant Frenet components (False: inertially fixed)

    @property
    def dv_norm(self):
        return float(np.linalg.norm(self.dv))


@dataclass
class Encounter:
    number: int                # flyby number (0 = arrival at the target)
    body: str
    t_pe: float                # periapsis in the n-body model [MJD2000 TT]
    t_pe_plan: float           # periapsis from the conic model [MJD2000 TT]
    rp: float                  # [m]
    rp_plan: float             # [m]
    vinf: float                # [m/s]
    inclination: float         # relative to the body equator (axis from the Principia file) [°]
    r_rel: np.ndarray          # state relative to the body at the stopping time [m, m/s], ICRF
    v_rel: np.ndarray
    hit: bool                  # stopped at periapsis (False = outside the window, osculating values)
    miss: float                # target miss [m]
    converged: bool
    b_plane: float = 0.0       # |B| [m]


RESULT_FORMAT = 2   # NbodyResult storage version (nbody.json, correction_*.json)
ZERO_TCM = 0.05   # [m/s] a TCM correction smaller than this (0.0 m/s in the report) is not shown


@dataclass
class NbodyResult:
    maneuvers: list            # [Maneuver] after correction
    encounters: list           # [Encounter] after correction
    uncorrected: list          # [Encounter] without correction (first target only)
    track: np.ndarray          # (n, 4): t [MJD2000 TT], probe r relative to the Sun [AU], ICRF
    converged: bool
    source: str                # Principia files directory
    fingerprint: str
    n_bodies: int
    total_dv_pc: float         # conic-model objective function [m/s]
    departure_dv_pc: float     # escape impulse in the conic model [m/s]
    include_departure_burn: bool
    elapsed: float = 0.0       # computation time [s]
    method: str = "sequential" # "sequential", "multiple_shooting" or "resume" (from the state measured in the game)
    dv_sequential: float | None = None   # Δv after sequential shooting (before optimization) [m/s]
    optimization: dict | None = None     # multiple-shooting progress (iterations, defects, message)
    burns: str = "impulse"               # "impulse" or "finite" (finite burns)
    burn_direction: str = "frenet"       # thrust direction of finite burns: "frenet" / "inertial"
    # Small maneuvers with RCS engines (finite burns): {"thrust", "isp", "max_dv", "max_burn",
    # "budget", "kinds"} (limits 0 = no limit) or None when RCS is disabled.
    rcs: dict | None = None
    # Recomputation from the state measured in the game (method="resume"): {"state": MeasuredState.to_dict(),
    # "phase": "parking" | "cruise", "tcm_delay_h", "warm", "uncorrected": {"target", "miss"} | None}.
    resumed_from: dict | None = None
    # Probe flight physics: "principia" - the damped geopotential of all bodies (FlightPhysics), the only one since
    # 0.43.0; "j2", "departure" (full geopotential of the departure planet during escape) - the old model, only in
    # results saved before (a file without the key is "j2"). Only shown (reports, history), never flown.
    geopotential: str = "j2"
    # Moon systems merged into barycenters during the probe flight (Principia planet names); None = full model.
    merged: list | None = None
    ephemeris: dict | None = None        # body motion model (ephemeris_info)
    flight_note: dict | None = None      # "principia": harmonics acting on the probe (probe_info)
    game_epoch: float | None = None      # UT = 0 in the game [MJD2000 TT] (UT time in the report); None = saved before this field
    # Only the next maneuver recomputed (resumed_from["scope"] == "next"): the rest of the plan it was made from
    # (resumed_from["plan_base"], ``plan_rest``), not recomputed - for the report and the Talaria mod.
    rest_maneuvers: list = field(default_factory=list)      # [Maneuver]
    rest_encounters: list = field(default_factory=list)     # [Encounter]
    # Target "sun_orbit": the probe at the first perihelion after the last flyby (after the burn at aphelion, if any),
    # {"t" [MJD2000 TT], "r", "v" relative to the Sun (ICRF) [m, m/s], "perihelion": False - an unbound orbit, the
    # state past the planet's sphere of influence}; None for other targets or when the last flyby was missed.
    final_orbit: dict | None = None

    @property
    def shown_maneuvers(self):
        """Maneuvers for the report and charts: without TCM corrections of zero impulse (< ZERO_TCM m/s)."""
        return [m for m in self.maneuvers if not (m.kind == "tcm" and m.dv_norm < ZERO_TCM)]

    @property
    def total_dv(self):
        """Sum of the probe impulses (without escape if it is not included in the objective function)."""
        return sum(m.dv_norm for m in self.maneuvers if self.include_departure_burn or m.kind != "escape")

    def to_dict(self):
        def conv(obj):
            d = dict(obj.__dict__)
            for k, v in d.items():
                if isinstance(v, np.ndarray):
                    d[k] = v.tolist()
            return d
        return {
            "format": RESULT_FORMAT,
            "maneuvers": [conv(m) for m in self.maneuvers],
            "encounters": [conv(e) for e in self.encounters],
            "uncorrected": [conv(e) for e in self.uncorrected],
            "track": self.track.tolist(),
            **{k: getattr(self, k) for k in _SCALARS},
            # Only after a correction of only the next maneuver.
            **({"rest_maneuvers": [conv(m) for m in self.rest_maneuvers],
                "rest_encounters": [conv(e) for e in self.rest_encounters]} if self.rest_maneuvers or
               self.rest_encounters else {}),
            # Only with a "sun_orbit" target (results of other targets keep their former content).
            **({"final_orbit": self.final_orbit} if self.final_orbit is not None else {}),
        }

    @classmethod
    def from_dict(cls, data):
        """Result from ``to_dict`` data; ValueError for files of older versions (without "format": 2)."""
        if data.get("format") != RESULT_FORMAT:
            raise ValueError("unsupported nbody result format")

        def maneuver(d):
            return Maneuver(**{**d, "dv": _arr(d["dv"]), "r_rel": _arr(d["r_rel"]), "v_rel": _arr(d["v_rel"])})

        def encounter(d):
            return Encounter(**{**d, "r_rel": _arr(d["r_rel"]), "v_rel": _arr(d["v_rel"])})
        return cls(maneuvers=[maneuver(m) for m in data["maneuvers"]],
                   encounters=[encounter(e) for e in data["encounters"]],
                   uncorrected=[encounter(e) for e in data["uncorrected"]],
                   rest_maneuvers=[maneuver(m) for m in data.get("rest_maneuvers", [])],
                   rest_encounters=[encounter(e) for e in data.get("rest_encounters", [])],
                   final_orbit=data.get("final_orbit"),
                   track=np.asarray(data["track"], dtype=float).reshape(-1, 4),
                   **{k: data[k] for k in _SCALARS if k in data})


_SCALARS = ("converged", "source", "fingerprint", "n_bodies", "total_dv_pc", "departure_dv_pc",
            "include_departure_burn", "elapsed", "method", "dv_sequential", "optimization", "burns",
            "burn_direction", "rcs", "resumed_from", "geopotential", "merged", "ephemeris", "flight_note",
            "game_epoch")


def _identity(name):
    """A maneuver name without its labels (RCS, the target of a correction): the same planned maneuver in two
    results (escape, DSM n of leg i, burn at the PE of flyby n...)."""
    return {k: v for k, v in name.items() if k not in ("rcs", "target")}


def _begin(m):
    return m.t_start if m.finite and m.t_start is not None else m.t


def under_way(result, t):
    """Whether plan ``result`` is under way at time t [MJD2000 TT]: one of its maneuvers has begun or one of its
    periapses has passed (until then the probe flies as it did before the plan was made)."""
    times = [_begin(m) for m in result.maneuvers] + [e.t_pe for e in result.encounters]
    return bool(times) and min(times) <= t


def plan_with_correction(plan, correction):
    """The plan being flown after ``correction`` (NbodyResult) of the whole plan ``plan`` (the n-body recomputation):
    the maneuvers and encounters of ``plan`` the correction does not replace (those before its measurement: the
    escape...) with the correction's, and the correction's track after the plan's up to it. A copy."""
    import dataclasses
    replaced = [_identity(m.name) for m in correction.maneuvers]
    maneuvers = [m for m in plan.maneuvers if _identity(m.name) not in replaced] + list(correction.maneuvers)
    numbers = {(e.number, e.body) for e in correction.encounters}
    encounters = [e for e in plan.encounters if (e.number, e.body) not in numbers] + list(correction.encounters)
    track = correction.track
    if len(track):
        track = np.concatenate([plan.track[plan.track[:, 0] < track[0, 0]], track])
    return dataclasses.replace(plan, maneuvers=sorted(maneuvers, key=lambda m: m.t),
                               encounters=sorted(encounters, key=lambda e: e.t_pe), track=track)


def plan_rest(result, base):
    """The part of plan ``base`` (NbodyResult) after a correction of only the next maneuver: (maneuvers,
    encounters), not recomputed. Maneuvers of the base starting after the last recomputed one, without those
    the correction replaced (the same planned maneuver, e.g. the escape or DSM 1; a correction from the current
    state replaces none); encounters after the last target of the correction. Empty for other results."""
    if (result.resumed_from or {}).get("scope") != "next" or not result.maneuvers:
        return [], []
    last = max(_begin(m) for m in result.maneuvers)
    done = [_identity(m.name) for m in result.maneuvers]
    maneuvers = [m for m in base.maneuvers if _begin(m) > last and _identity(m.name) not in done]
    t_last = max((e.t_pe for e in result.encounters), default=last)
    numbers = {(e.number, e.body) for e in result.encounters}
    encounters = [e for e in base.encounters if e.t_pe > t_last and (e.number, e.body) not in numbers]
    return sorted(maneuvers, key=lambda m: m.t), sorted(encounters, key=lambda e: e.t_pe)


def rcs_limits(rcs):
    """Description of the RCS engines and limits (for the log and report)."""
    from hermes.mission.config import RCS_MANEUVERS

    per = [f"≤ {rcs['max_dv']:g} m/s" if rcs["max_dv"] > 0 else "",
           f"≤ {rcs['max_burn']:g} s" if rcs["max_burn"] > 0 else ""]
    per = ", ".join(p for p in per if p) or tr("common.no_limit")
    kinds = ", ".join(tr(RCS_MANEUVERS.get(k, k)) for k in rcs["kinds"]) or tr("nbody.none")
    budget = f"{rcs['budget']:g} m/s" if rcs["budget"] > 0 else tr("common.no_limit")
    return tr("nbody.thrust_thrust_n_isp_isp",
              thrust=rcs['thrust'], isp=rcs['isp'], kinds=kinds, per=per, budget=budget)


def flight_dv(flight, include_escape):
    """Sum of the flight's impulses [m/s] (escape only when it is counted)."""
    return sum(m.dv_norm for m in flight.maneuvers if include_escape or m.kind != "escape")


def thin_track(track, n=4000):
    """Track for charts: at most n points."""
    if not track:
        return np.empty((0, 4))
    arr = np.array([(t, *r) for t, r in track])
    if len(arr) > n:
        arr = arr[np.unique(np.linspace(0, len(arr) - 1, n).astype(int))]
    return arr
