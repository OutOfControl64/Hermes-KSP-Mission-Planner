"""Mission configuration: everything that defines the optimization problem.

Saved as JSON (mission files, presets, a copy in every results folder).
Distances in km, speeds in km/s, times in days, ISO dates (UTC) - the way
a human enters them. The model converts them to SI.
"""

import json
import math
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from hermes.astro import bodies
from hermes.astro.final_orbit import R_SUN
from hermes.i18n import N_, tr

# The descriptions in the dicts are translation keys (used in the window and report via tr).
TOF_MAX_DAYS = 50_000    # longest leg flight time [d]: the flight time fields and resonant legs

TARGET_TYPES = {
    "orbit": N_("common.orbit_insertion"),
    "rendezvous": N_("mission.rendezvous_velocity_matching"),
    "flyby": N_("mission.flyby"),
    "sun_orbit": N_("mission.sun_orbit_after_last_flyby"),
}


NBODY_BURNS = {
    "impulse": N_("mission.impulsive_instantaneous"),
    "finite": N_("mission.finite_like_principia_planner"),
}
# Who performs the escape burn (finite maneuvers). Independent of "Include escape burn in Δv",
# which only says whether the optimizer counts this burn in the objective function.
ESCAPE_ENGINES = {
    "stage": N_("mission.rocket_stage_jettisoned_after_burn"),
    "spacecraft": N_("mission.probe_its_engine_mass"),
}
# Probe flight physics of a saved n-body result (``NbodyResult.geopotential``): labels for showing it. New results are
# always "principia"; "departure" and "j2" are the old flight model, which only results saved before 0.43.0 carry.
GEOPOTENTIALS = {
    "departure": N_("mission.full_departure_parking_orbit_escape"),
    "j2": N_("mission.j2_only"),
    "principia": N_("mission.principia_all_bodies_damping"),
}
BURN_DIRECTIONS = {
    "frenet": N_("common.constant_components_frenet_basis"),
    "inertial": N_("common.inertially_fixed"),
}
# Kinds of maneuvers the RCS thrusters may perform (keys like Maneuver.kind).
RCS_MANEUVERS = {
    "tcm": N_("mission.tcm_corrections"),
    "dsm": N_("mission.dsm"),
    "pe_burn": N_("mission.burn_flyby_pe"),
    "arrival": N_("common.orbit_insertion"),
}
NBODY_METHODS = {
    "sequential": N_("mission.leg_leg_shooting"),
    "multiple_shooting": N_("mission.dv_optimization_multiple_shooting"),
}

# Default simulation settings: the values, for a new and for a ready-made mission and for Reset in the window, of the
# fields that choose the physics and numerics of both models (in the form's conic-model, vehicle and model sections).
# Not the dataclass defaults: those are what a saved file without the field means.
SIMULATION_DEFAULTS = {"ephemeris": "principia", "nbody_merge_moons": True,
                       "nbody_burns": "finite", "nbody_burn_direction": "frenet"}
# Choice values saved before -> current values (MissionConfig.from_dict): the approximate JPL ephemerides "jpl_lp",
# removed in 0.51.0.
OLD_CHOICES = {"ephemeris": {"jpl_lp": "de440"}}


def with_default_simulation(cfg):
    """Copy of a configuration with the default simulation settings (SIMULATION_DEFAULTS)."""
    return replace(cfg, **SIMULATION_DEFAULTS)


# Configuration fields with a fixed set of values: field -> (options {value: label key},
# error key for an unknown value, with the {name} field).
CHOICES = {
    "target_type": (TARGET_TYPES, N_("mission.unknown_target_type_name")),
    "ephemeris": (bodies.EPHEMERIDES, N_("mission.unknown_ephemerides_name")),
    "nbody_method": (NBODY_METHODS, N_("mission.unknown_n_body_method_name")),
    "nbody_burns": (NBODY_BURNS, N_("mission.unknown_n_body_burn_type")),
    "escape_engine": (ESCAPE_ENGINES, N_("mission.unknown_escape_executor_name")),
    "nbody_burn_direction": (BURN_DIRECTIONS, N_("mission.unknown_thrust_direction_mode_name")),
}


@dataclass
class OptimizerSettings:
    islands: int = 0          # worker processes, 0 = number of CPU cores
    pop: int = 60             # sade population of one search start
    gen: int = 1500           # sade generations of one search start
    sade_ftol: float = 1e-6   # sade stops when the objective spread of the population is below this
    sade_xtol: float = 1e-6   # ... or the decision vector spread is below this
    rounds: int = 4           # search rounds: islands x STARTS_PER_ROUND starts and HOPS_PER_ROUND hops of each
                              # candidate per round (hermes.conic.optimize)
    seed: int = 1969          # seed of the whole run: start k uses a seed derived from (seed, k)
    growth: bool = True       # growth stage (leg-by-leg build) for missions with a leg from a body back to itself
                              # (hermes.conic.growth)

    def resolved_islands(self):
        return self.islands if self.islands > 0 else (os.cpu_count() or 4)


@dataclass
class Leg:
    """Leg of the flight from body to the next body of the sequence (the next leg's body; after the last
    leg - MissionConfig.target)."""
    body: str                                # departure planet (first leg) or the flyby planet
    tof_days: list = field(default_factory=lambda: [100.0, 400.0])   # time-of-flight range [days]
    # Deep-space maneuver on the leg. False - one Lambert arc: departure with the v∞ that results from it,
    # the flyby at body with a burn at periapsis (or free, see pe_burn).
    dsm: bool = True
    # Flyby at body (not for the first leg): burn at periapsis. On a leg with a DSM it is a powered flyby
    # (the ratio of v∞ after / before the flyby is optimized); on a leg without a DSM the burn matches v∞, and
    # False means a free flyby: no burn, the v∞ mismatch only as a penalty in the objective function.
    pe_burn: bool = False
    # A leg from a planet to the same planet as a resonance: [k probe revolutions, n planet revolutions,
    # ± days]. The time of flight is then n × planet period ± days (instead of tof_days), and the Lambert arc
    # has exactly k probe revolutions.
    resonance: list | None = None

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def _legs_from_lists(data):
    """(legs, target) from a configuration of files before version 0.4.0: sequence, tof_bounds, dsm_legs,
    powered_flybys, free_flybys, resonances (empty or missing lists - defaults: DSM on every leg, flybys
    without a burn at Pe, a burn at Pe on a leg without DSM, no resonances)."""
    sequence = list(data["sequence"])
    n = max(0, len(sequence) - 1)

    def item(name, i, default):
        values = data.get(name) or []
        return values[i] if i < len(values) else default

    legs = []
    for i in range(n):
        dsm = bool(item("dsm_legs", i, True))
        pe_burn = False
        if i > 0:
            # On a leg without DSM the burn at Pe was "not a free flyby" (powered_flybys was ignored there).
            pe_burn = bool(item("powered_flybys", i - 1, False)) if dsm else not item("free_flybys", i - 1, False)
        res = item("resonances", i, None)
        legs.append(Leg(sequence[i], list(item("tof_bounds", i, [100.0, 400.0])), dsm, pe_burn,
                        list(res) if res else None))
    return legs, sequence[-1] if sequence else ""


NBODY = {"nbody": True}     # metadata of the n-body recomputation settings (NBODY_FIELDS)


@dataclass
class MissionConfig:
    name: str = field(default_factory=lambda: tr("common.new_mission"))
    probe_name: str = ""                     # label of the probe in the 3D view (empty: "probe")

    # Legs: from the departure planet through the flyby planets (Leg.body) to the target.
    legs: list = field(default_factory=lambda: [Leg("earth")])
    target: str = "mars"

    # Departure
    launch_window: list = field(default_factory=lambda: ["2030-01-01T00:00:00", "2030-12-31T23:59:59"])
    vinf_launch_kms: list = field(default_factory=lambda: [2.0, 4.5])
    departure_alt_km: float = 200.0
    # Smallest parking orbit inclination to the departure body's equator [°] (e.g. the launch site latitude);
    # 0 = none: the plane of the smallest inclination containing the departure asymptote.
    departure_min_inclination_deg: float = field(default=0.0, metadata=NBODY)
    include_departure_burn: bool = False

    # Target
    target_type: str = "orbit"
    target_periapsis_alt_km: float = 200.0   # target orbit: periapsis altitude
    target_e: float = 0.0                    # target orbit: eccentricity
    # Target orbit: inclination to the target's equator (IAU pole as in Principia) [°]; negative = the smallest
    # inclination the arrival asymptote allows (the plane is not fixed by the conic model).
    target_inclination_deg: float = field(default=-1.0, metadata=NBODY)
    flyby_vinf_max_kms: float = 0.0          # flyby: arrival v∞ limit (0 = no limit)
    # Orbit around the Sun after the last flyby (target_type "sun_orbit", astro.final_orbit): perihelion at most this
    # many solar radii (R☉ = 695 700 km) and an inclination to the Sun's equator (IAU pole) of at least this [°]
    # (negative = no inclination target).
    target_perihelion_rsun: float = 10.0
    target_sun_inclination_deg: float = -1.0

    # Model
    ephemeris: str = "principia"
    max_revs: int = 5
    eta_bounds: list = field(default_factory=lambda: [0.05, 0.95])
    flyby_rp_bounds: list = field(default_factory=lambda: [1.05, 10.0])  # in planet radii
    # Powered flyby on a leg with DSM: range of v∞ after the flyby / v∞ before the flyby.
    flyby_vinf_ratio_bounds: list = field(default_factory=lambda: [0.7, 1.4])

    # N-body recomputation (Principia model): the day of the TCM correction after a flyby on a leg without DSM.
    tcm_delay_days: float = field(default=5.0, metadata=NBODY)
    # Smallest TCM correction [m/s] (a smaller burn cannot be flown precisely in the game): a smaller one before a
    # flyby or the arrival is moved closer to the periapsis, to where it reaches this, but no closer than NEAR_LEAD
    # (20 d); it stays at its time when it would reach it only closer, or is skipped by the estimate before a flyby
    # with a later TCM or DSM. A practically zero one (below result.ZERO_TCM) stays at its time, one not needed at
    # all (zero Δv) is not made; before a DSM point it is skipped (shooting.replan.small_tcm_decision); 0 = off.
    min_tcm_dv_ms: float = field(default=3.0, metadata=NBODY)
    # A TCM below min_tcm_dv_ms aimed at a DSM point is skipped only when the next maneuver's Δv grows by at most this
    # much [m/s] (impulsive estimate); 0 = no limit.
    max_tcm_skip_increase_ms: float = field(default=40.0, metadata=NBODY)
    # "multiple_shooting" - shooting leg by leg, then the Δv of all maneuvers optimized together (slower, usually
    # smaller Δv); "sequential" - leg by leg only, multiple shooting just when that misses a target.
    nbody_method: str = field(default="multiple_shooting", metadata=NBODY)
    nbody_threads: int = field(default=0, metadata=NBODY)  # multiple-shooting threads (0 = as many as segments / cores)
    # Stopping conditions of the multiple-shooting optimization: iteration limit and stall - stop
    # when over the last nbody_stall_iters accepted steps Δv dropped by less than nbody_stall_dv [m/s] (rejected
    # steps do not count; the field keeps its name so saved missions load).
    nbody_max_iter: int = field(default=80, metadata=NBODY)
    nbody_stall_iters: int = field(default=5, metadata=NBODY)
    nbody_stall_dv: float = field(default=2.0, metadata=NBODY)
    # Stop after this many rejected steps in a row (0 = no limit: the shrinking box ends such a run).
    nbody_max_rejected: int = field(default=8, metadata=NBODY)
    # SLSQP iterations per multiple-shooting subproblem: too few truncate the steps and stall the optimization early.
    nbody_subproblem_iter: int = field(default=500, metadata=NBODY)
    # Finite maneuvers (like the Principia planner): probe mass, its engine and the rocket upper
    # stage performing the escape (when the escape burn is not included in the probe's Δv).
    nbody_burns: str = field(default="impulse", metadata=NBODY)
    # Faster probe flight: moon systems of planets outside the mission sequence merged into barycenters
    # (otherwise e.g. Phobos and Io set the integration step; probe position difference - millimeters).
    nbody_merge_moons: bool = field(default=True, metadata=NBODY)
    # Faster Δv optimization (multiple shooting): the arcs from 20 days after a planet to 20 days before the next one
    # with every moon system merged into its barycenter. Polishing (the flight for the game) stays in the full model.
    nbody_merged_cruise: bool = field(default=True, metadata=NBODY)
    nbody_burn_direction: str = field(default="frenet", metadata=NBODY)
    spacecraft_mass_kg: float = field(default=1000.0, metadata=NBODY)
    engine_thrust_n: float = field(default=400.0, metadata=NBODY)
    engine_isp_s: float = field(default=320.0, metadata=NBODY)
    escape_mass_kg: float = field(default=21000.0, metadata=NBODY)  # mass at escape: stage with propellant + probe [kg]
    escape_thrust_n: float = field(default=99000.0, metadata=NBODY)
    escape_isp_s: float = field(default=450.0, metadata=NBODY)
    # Who performs the escape: "stage" or "spacecraft" (the probe).
    escape_engine: str = field(default="stage", metadata=NBODY)
    # Small maneuvers with RCS thrusters (finite maneuvers only): a maneuver that fits within the per-maneuver
    # limits and the remaining total RCS Δv budget is performed by RCS. 0 = no limit.
    rcs_enabled: bool = field(default=False, metadata=NBODY)
    rcs_thrust_n: float = field(default=4.0, metadata=NBODY)  # total RCS thrust along the maneuver direction [N]
    rcs_isp_s: float = field(default=240.0, metadata=NBODY)  # [s] (monopropellant, like RCS in KSP)
    rcs_max_dv_ms: float = field(default=10.0, metadata=NBODY)  # max Δv of a single RCS maneuver [m/s]
    rcs_max_burn_s: float = field(default=0.0, metadata=NBODY)  # max duration of a single RCS maneuver [s]
    rcs_total_dv_ms: float = field(default=0.0, metadata=NBODY)  # total RCS Δv budget [m/s]
    rcs_maneuvers: list = field(default_factory=lambda: ["tcm", "dsm"], metadata=NBODY)


    optimizer: OptimizerSettings = field(default_factory=OptimizerSettings)

    def __post_init__(self):
        self.legs = [leg if isinstance(leg, Leg) else Leg.from_dict(leg) for leg in self.legs]

    @property
    def sequence(self):
        """Bodies in flight order: departure, flybys, target."""
        return [leg.body for leg in self.legs] + [self.target]

    # --- serialization --------------------------------------------------------

    def with_nbody_settings(self, other):
        """Copy with the n-body recomputation settings (NBODY_FIELDS) taken from other - the trajectory
        (sequence, windows, conic model) stays unchanged."""
        return replace(self, **{name: getattr(other, name) for name in NBODY_FIELDS})

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        # Unknown keys are dropped, among them settings removed since: e.g. "nbody_geopotential" (the probe flight
        # physics, before 0.43.0; now always the Principia model), "conic_center" (the arc centre, before 0.52.0;
        # now always bodies.leg_centers) and "nbody_after_optimize" (a recalculation after every optimization; now only
        # on demand).
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        for name, old in OLD_CHOICES.items():
            if values.get(name) in old:
                values[name] = old[values[name]]
        if "legs" not in data and "sequence" in data:
            # Files before version 0.4.0: parallel lists per body, leg and flyby.
            values["legs"], values["target"] = _legs_from_lists(data)
        if "escape_stage_mass_kg" in data and "escape_mass_kg" not in data:
            # Older files: stage mass only - now the mass at escape includes the probe.
            values["escape_mass_kg"] = data["escape_stage_mass_kg"] + data.get("spacecraft_mass_kg", 1000.0)
        if "rcs_maneuvers" in values:
            # Older files: RCS could also perform the escape; that option was dropped.
            values["rcs_maneuvers"] = [k for k in values["rcs_maneuvers"] if k != "escape"]
        if isinstance(values.get("optimizer"), dict):
            # Unknown keys are dropped here too: "perturb_pct" and "mbh_stop" (basin hopping, before 0.49.0).
            known_opt = {f.name for f in fields(OptimizerSettings)}
            values["optimizer"] = OptimizerSettings(**{k: v for k, v in values["optimizer"].items()
                                                       if k in known_opt})
        return cls(**values)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # --- resonant legs -----------------------------------------------

    def resonance(self, i):
        """(k probe revolutions, n planet revolutions, ± days) of leg i, or None - only for a leg
        from a planet to the same planet."""
        if i >= len(self.legs) or not self.legs[i].resonance:
            return None
        sequence = self.sequence
        if sequence[i] != sequence[i + 1]:
            return None
        try:
            k, n, tol = self.legs[i].resonance
            return int(k), int(n), float(tol)
        except (TypeError, ValueError):
            return None           # invalid entry - reported by validate()

    def leg_tof_bounds(self):
        """Leg time-of-flight ranges [days]: resonant legs are n × planet period ± days."""
        out = []
        for i, b in enumerate(leg.tof_days for leg in self.legs):
            res = self.resonance(i)
            if res is None:
                out.append(list(b))
            else:
                k, n, tol = res
                t = n * bodies.SIDEREAL_DAYS[self.sequence[i]]
                out.append([t - tol, t + tol])
        return out

    # --- validation -----------------------------------------------------------

    @property
    def target_rp(self):
        """Target periapsis radius (catalog radius + target_periapsis_alt_km) [m]."""
        return bodies.radius(self.sequence[-1]) + self.target_periapsis_alt_km * 1000.0

    @property
    def target_inclination(self):
        """Target orbit inclination to the target's equator [°]; None for the smallest one (a negative setting) and
        for a target other than an orbit."""
        i = self.target_inclination_deg
        return None if self.target_type != "orbit" or i is None or i < 0 else float(i)

    @property
    def target_perihelion(self):
        """Largest perihelion of the orbit around the Sun after the last flyby [m] (target "sun_orbit")."""
        return self.target_perihelion_rsun * R_SUN

    @property
    def target_sun_inclination(self):
        """Smallest inclination of that orbit to the Sun's equator [°]; None without one (a negative setting) and for
        another target."""
        i = self.target_sun_inclination_deg
        return None if self.target_type != "sun_orbit" or i is None or i < 0 else float(i)

    def validate(self, principia_dir=None):
        """List of errors (empty when the configuration is valid). principia_dir - Principia files for
        ephemeris="principia" (None = search)."""
        errors = self._sequence_errors()
        errors += self._launch_errors(principia_dir)
        errors += [tr(error, name=getattr(self, name)) for name, (options, error) in CHOICES.items()
                   if getattr(self, name) not in options]
        errors += [tr(error) for wrong, error in RANGE_ERRORS if wrong(self)]
        errors += self._burn_errors()
        r_lo, r_hi = self.flyby_rp_bounds
        if not 1 <= r_lo < r_hi:
            errors.append(tr("mission.flyby_radius_must_1_min"))
        return errors

    def _sequence_errors(self):
        """The bodies, the powered flyby bounds, the leg resonances and the flight times."""
        errors = []
        if not self.legs:
            errors.append(tr("mission.sequence_must_have_least_two"))
        r_lo, r_hi = self.flyby_vinf_ratio_bounds
        if not 0 < r_lo <= 1 <= r_hi:
            errors.append(tr("mission.vinf_change_powered_flyby_must"))
        for key in self.sequence:
            if key not in bodies.CATALOG:
                errors.append(tr("mission.unknown_body_key", key=key))
            elif not bodies.in_game(key):
                errors.append(tr("mission.body_not_in_game", body=bodies.body_name(key)))
            elif key not in bodies.available(self.ephemeris):
                errors.append(tr("mission.body_principia_ephemerides_only", body=bodies.body_name(key)))
        sequence = self.sequence
        for i, res in enumerate(leg.resonance for leg in self.legs):
            if not res:
                continue
            if sequence[i] != sequence[i + 1]:
                errors.append(tr("mission.leg_i_k_n_resonance", i=i + 1))
            elif len(res) != 3 or int(res[0]) < 1 or int(res[1]) < 1 or not float(res[2]) > 0:
                errors.append(tr("mission.leg_i_resonance_requires_k", i=i + 1))
            elif sequence[i] not in bodies.SIDEREAL_DAYS:
                errors.append(tr("mission.leg_i_no_orbital_period", i=i + 1, body=bodies.body_name(sequence[i])))
            elif math.gcd(int(res[0]), int(res[1])) > 1:
                # k:n = g × (k/g):(n/g): after n/g planet revolutions the probe is back at the planet, inside the leg
                # (a mid-leg encounter the conic model does not include).
                g = math.gcd(int(res[0]), int(res[1]))
                errors.append(tr("mission.leg_i_resonance_not_reduced", i=i + 1, k=int(res[0]), n=int(res[1]),
                                 kr=int(res[0]) // g, nr=int(res[1]) // g, g=g, body=bodies.body_name(sequence[i])))
            elif int(res[0]) > self.max_revs:
                # The Lambert arcs have at most max_revs revolutions: k probe revolutions are out of reach.
                errors.append(tr("mission.leg_i_resonance_max_revs", i=i + 1, k=int(res[0]), n=int(res[1]),
                                 max_revs=self.max_revs))
            elif int(res[1]) * bodies.SIDEREAL_DAYS[sequence[i]] + float(res[2]) > TOF_MAX_DAYS:
                # n planet revolutions of an outer planet: centuries of flight and of body motion to compute.
                days = int(res[1]) * bodies.SIDEREAL_DAYS[sequence[i]]
                errors.append(tr("mission.leg_i_resonance_too_long", i=i + 1, k=int(res[0]), n=int(res[1]),
                                 body=bodies.body_name(sequence[i]), days=days, years=days / 365.25,
                                 limit=TOF_MAX_DAYS))
        # The resonant flight times only when the sequence and the resonances are valid.
        for i, (lo, hi) in enumerate(self.leg_tof_bounds() if not errors else [leg.tof_days for leg in self.legs], 1):
            if not 0 < lo < hi:
                errors.append(tr("mission.leg_i_flight_time_must", i=i) if self.resonance(i - 1)
                              else tr("mission.leg_i_the_flight_time_must_satisfy_0", i=i))
        return errors

    def _launch_errors(self, principia_dir):
        """The launch window (also within the range of the chosen ephemerides) and the launch v∞."""
        import pykep as pk

        errors = []
        try:
            t0, t1 = (pk.epoch(t).mjd2000 for t in self.launch_window)
            if t0 >= t1:
                errors.append(tr("mission.launch_window_start_date_must"))
            if self.ephemeris == "principia":
                from hermes.nbody import ephemeris as principia_ephemeris
                if t0 < principia_ephemeris.epoch_utc(principia_dir):
                    errors.append(tr("mission.principia_ephemerides_start_1950_01"))
            if self.ephemeris == "de440":
                t_end = t1 + sum(hi for _, hi in self.leg_tof_bounds())
                lo, hi = bodies.DE440_RANGE
                if t0 < lo or t_end > hi:
                    errors.append(tr("mission.de440_covers_1850_2149_mission"))
        except Exception:
            errors.append(tr("mission.launch_window_invalid_date_format"))
        v_lo, v_hi = self.vinf_launch_kms
        if not 0 <= v_lo < v_hi:
            errors.append(tr("mission.launch_vinf_must_0_min"))
        return errors

    def _burn_errors(self):
        """The engine data of finite burns and the RCS settings."""
        errors = []
        if min(self.spacecraft_mass_kg, self.engine_thrust_n, self.engine_isp_s, self.escape_thrust_n,
               self.escape_isp_s) <= 0:
            errors.append(tr("mission.finite_burns_mass_thrust_isp"))
        if self.nbody_burns == "finite" and not self.include_departure_burn \
                and self.escape_mass_kg <= self.spacecraft_mass_kg:
            errors.append(tr("mission.mass_escape_stage_probe_must"))
        if self.rcs_enabled:
            if min(self.rcs_thrust_n, self.rcs_isp_s) <= 0:
                errors.append(tr("mission.rcs_thrust_isp_must_positive"))
            if min(self.rcs_max_dv_ms, self.rcs_max_burn_s, self.rcs_total_dv_ms) < 0:
                errors.append(tr("mission.rcs_dv_burn_time_limits"))
            unknown = [k for k in self.rcs_maneuvers if k not in RCS_MANEUVERS]
            if unknown:
                errors.append(tr("mission.rcs_unknown_manoeuvre_types_names", names=', '.join(map(str, unknown))))
        return errors


def _bounds_wrong(bounds, lo, hi):
    a, b = bounds
    return not lo < a < b < hi


# Settings checked one by one, in the order of their errors: (the setting is wrong, error key).
RANGE_ERRORS = (
    (lambda c: c.target_type == "orbit" and not 0 <= c.target_e < 1,
     N_("mission.target_orbit_eccentricity_must_within")),
    (lambda c: c.target_type == "sun_orbit" and not c.target_perihelion_rsun >= 1,
     N_("mission.target_perihelion_range")),
    (lambda c: c.target_type == "sun_orbit" and c.target_sun_inclination_deg > 90,
     N_("mission.target_sun_inclination_range")),
    (lambda c: not 0 <= c.departure_min_inclination_deg <= 90, N_("mission.parking_min_inclination_range")),
    (lambda c: c.target_inclination_deg > 180, N_("mission.target_inclination_range")),
    (lambda c: _bounds_wrong(c.eta_bounds, 0, 1), N_("mission.dsm_position_eta_must_0")),
    (lambda c: min(c.optimizer.sade_ftol, c.optimizer.sade_xtol) <= 0, N_("mission.sade_tolerances_positive")),
    (lambda c: c.nbody_threads < 0, N_("mission.number_n_body_threads_cannot")),
    (lambda c: c.nbody_max_iter < 1 or c.nbody_stall_iters < 1, N_("mission.n_body_iteration_limit_stall")),
    (lambda c: c.nbody_stall_dv < 0, N_("mission.n_body_stall_threshold_cannot")),
    (lambda c: c.nbody_subproblem_iter < 1, N_("mission.n_body_subproblem_iter")),
    (lambda c: c.nbody_max_rejected < 0, N_("mission.n_body_max_rejected_negative")),
    (lambda c: c.min_tcm_dv_ms < 0, N_("mission.min_tcm_negative")),
    (lambda c: c.max_tcm_skip_increase_ms < 0, N_("mission.max_tcm_skip_negative")),
)


def presets_dir():
    """Directory with ready-made missions (also works in the packaged app)."""
    return Path(__file__).resolve().parent.parent / "presets"


def list_presets():
    """Ready-made missions as a list of (name, path), in file name order."""
    out = []
    for path in sorted(presets_dir().glob("*.json")):
        try:
            out.append((MissionConfig.load(path).name, path))
        except (OSError, ValueError, TypeError):
            continue
    return out


# N-body recomputation settings (the fields marked with NBODY): they do not change the conic-model trajectory, so
# re-running a saved result takes them from the form.
NBODY_FIELDS = tuple(f.name for f in fields(MissionConfig) if f.metadata.get("nbody"))
