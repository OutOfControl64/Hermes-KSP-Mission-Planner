"""Recomputation of the conic-model solution in the n-body model (``run_nbody``) and the parts of a flight
computation shared with the correction from the game state (``resume.resume_nbody``)."""

from dataclasses import dataclass
from functools import partial

import numpy as np

from hermes.i18n import N_, tr
from hermes.astro.formulas import G0, unit
from hermes.i18n.fmt import fmt_num
from hermes.nbody.cache import body_cache, cache_info, ephemeris_info, ephemeris_note
from hermes.nbody.constants import principia_name
from hermes.cancel import AnyEvent, Cancelled
from hermes.nbody.model import (Ephemeris, IntegrationError, ReducedCache, body_states, model_for, merged_note,
                                 minor_reduction, mission_system)
from hermes.nbody.physics import (NEAR_LO, lowered_lo, near_planets, principia_flight, probe_info, probe_lo_violations,
                                  violation_text)
from hermes.nbody.stages import CRUISE_DAYS, CruiseModel, StageModel, cruise_reduction, flight_model
from hermes.nbody.result import NbodyResult, flight_dv, rcs_limits, thin_track


def reduce_for_flight(system, cache, names, cfg, say, extra=()):
    """Body model for the probe flight (cfg.nbody_merge_moons): (system, cache, merged systems or None).
    extra - additional body keys whose systems stay full (e.g. the measurement reference body)."""
    red = mission_system(system, list(names) + list(extra), cfg.nbody_merge_moons)
    if red is None:
        return system, cache, None
    say(tr("nbody.faster_flight_model_n_bodies", n=len(red.system.bodies), bodies=merged_note(red.merged)))
    return red.system, ReducedCache(cache, red), red.merged


def burn_settings(udp, system, say):
    """Finite burns from the mission config: (BurnSettings or None, RCS description for the result or None)."""
    from hermes.nbody import shooting as sh

    cfg = udp.config
    burns = rcs = None
    if cfg.nbody_burns == "finite":
        from hermes.nbody.burns import BurnModel, Engine
        burns = sh.BurnSettings(BurnModel(system), Engine(cfg.engine_thrust_n, cfg.engine_isp_s),
                                Engine(cfg.escape_thrust_n, cfg.escape_isp_s), cfg.escape_mass_kg,
                                escape_by_stage=cfg.escape_engine == "stage",
                                frenet=cfg.nbody_burn_direction == "frenet")
        say(tr("nbody.finite_burns_thrust_isp_from"))
        if cfg.rcs_enabled:
            rcs = {"thrust": cfg.rcs_thrust_n, "isp": cfg.rcs_isp_s, "max_dv": cfg.rcs_max_dv_ms,
                   "max_burn": cfg.rcs_max_burn_s, "budget": cfg.rcs_total_dv_ms, "kinds": list(cfg.rcs_maneuvers)}
            burns.rcs = Engine(cfg.rcs_thrust_n, cfg.rcs_isp_s)
            burns.rcs_max_dv, burns.rcs_max_burn = cfg.rcs_max_dv_ms, cfg.rcs_max_burn_s
            burns.rcs_budget, burns.rcs_kinds = cfg.rcs_total_dv_ms, frozenset(cfg.rcs_maneuvers)
            say("RCS: " + rcs_limits(rcs))
        for key, thrust, mass in ((N_("nbody.note_probe_thrust_thrust_n"),
                                   cfg.engine_thrust_n, cfg.spacecraft_mass_kg),
                                  (N_("nbody.note_escape_stage_thrust_thrust"),
                                   cfg.escape_thrust_n, cfg.escape_mass_kg)):
            g = thrust / mass / G0
            if g > 50:
                say(tr(key, thrust=fmt_num(thrust), g=fmt_num(g)))
    return burns, rcs


def cruise_setup(udp, cache, model, steps, t_start, say, stop, initial=None):
    """Leg-by-leg shooting with the moon systems merged on the cruise stretches and the minor moons of the giant planets
    merged near them (``nbody_merged_cruise``, ``model.minor_reduction``): the
    ``CruiseModel`` of ``model`` and its ``Ephemeris`` from t_start [MJD2000 TT] to past the last target of
    ``steps``, with the margin of multiple shooting, which then reuses it. initial - the body state at t_start
    (e.g. from the game), otherwise the ephemeris starts that margin (and a day) earlier from ``cache`` (its nodes
    from the library table when ``cache`` has them, see ``Ephemeris``). Returns
    (ephemeris, cheap model), or (None, None) when the option is off or neither does anything (no planet with fast
    moons keeps them in the flight model and it has no minor moons)."""
    from hermes.nbody.multishoot import T_MARGIN

    on = udp.config.nbody_merged_cruise
    reduction = cruise_reduction(model.system) if on else None
    near = minor_reduction(model.system) if on else None
    targets = [s.aim.t for s in steps if s.aim is not None]
    if (reduction is None and near is None) or not targets:
        return None, None
    margin = T_MARGIN + 2.0
    t_end = max(targets) + margin + CRUISE_DAYS
    eph = Ephemeris(cache, t_start if initial is not None else t_start - margin - 1.0, t_end, stop=stop,
                    on_message=say, initial=initial)
    if reduction is not None:
        say(tr("nbody.shooting_merged_cruise", days=CRUISE_DAYS, bodies=merged_note(reduction.merged)))
    if near is not None:
        say(tr("nbody.iterations_minor_moons_merged", bodies=merged_note(near.minor)))
    return eph, CruiseModel(model, eph, reduction, near)


@dataclass
class FlightSetup:
    """What a computation of the probe flight (``run_nbody``, ``resume.resume_nbody``) builds once and its leg-by-leg
    shooting, multiple shooting and polishing share: the mission (udp), the flight model (``system`` after
    ``principia_flight``, its ``cache`` and the merged moon systems), the burns (``burn_settings``), the log and the
    Stop events (``stop`` immediately, ``any_stop`` also on ``finish``). The cruise ephemeris and its cheap model
    (``cruise_setup``) are set when the steps are known."""
    udp: object
    system: object
    cache: object
    merged: object
    model: object
    burns: object
    rcs: object
    say: object
    stop: object
    any_stop: object
    cruise_eph: object = None
    cheap: object = None


def flight_setup(udp, system, cache, merged, say, stop, any_stop):
    """FlightSetup of a flight in ``system``: its model (``stages.flight_model``) and the burns."""
    model = flight_model(system)
    if isinstance(model, StageModel):
        radii = sorted(((system.bodies[i].name, r) for i, r in model.radii[0].items()), key=lambda x: x[1])
        say(tr("nbody.far_model_note", bodies=violation_text(dict(radii[:1] + radii[1:][-1:]))))
        planets = near_planets(system)
        if planets:
            say(tr("nbody.near_models_note", planets=merged_note(planets)))
    burns, rcs = burn_settings(udp, system, say)
    return FlightSetup(udp, system, cache, merged, model, burns, rcs, say, stop, any_stop)


def uncorrected_flight(setup, start, steps):
    """The flight from ``start`` with the impulses of ``steps`` without corrections, up to its first target (for the
    report: what the plan does without them); an empty Flight when it cannot be computed."""
    from hermes.nbody import shooting as sh
    try:
        return sh.fly(setup.model, start, steps, setup.udp, correct=False, stop=setup.any_stop)
    except sh.FlightFailed as e:
        setup.say(tr("nbody.flight_without_correction_error", error=e))
        return sh.Flight()


def multiple_shooting(setup, flight, optimize):
    """Multiple shooting after leg-by-leg shooting (``flight``): optimize() - the Δv optimization and polishing of the
    computation, returning (flight, optimization, used). A Stop during it keeps ``flight`` when it hit all targets,
    returned as (flight, None, False); otherwise Cancelled passes on. A trajectory of multiple shooting passing
    through a body's center (a non-finite ``IntegrationError``) keeps ``flight`` as well, hit or not, returned the
    same way."""
    try:
        if not flight.converged:
            setup.say(tr("nbody.sequential_shooting_did_not_hit"))
        return optimize()
    except Cancelled:
        if not flight.converged:
            raise
        setup.say(tr("nbody.multiple_shooting_interrupted_keeping"))
        return flight, None, False
    except IntegrationError as e:
        if not e.non_finite:
            raise
        setup.say(tr("nbody.multiple_shooting_through_body", reason=_through_body_text(e)))
        return flight, None, False


def _through_body_text(e):
    """What a non-finite ``IntegrationError`` of multiple shooting means, with the junction of its arc when known."""
    return (tr("nbody.arc_through_body", where=e.where) if e.where is not None
            else tr("nbody.trajectory_through_body"))


def _plan_start(setup, from_plan, from_flight):
    """Multiple shooting from the conic plan (``from_plan()``); when a trajectory of it passes through a body's center
    (a non-finite ``IntegrationError``), multiple shooting from the sequential flight (``from_flight()``) instead."""
    try:
        return from_plan()
    except IntegrationError as e:
        if not e.non_finite:
            raise
        setup.say(tr("nbody.plan_start_through_body", reason=_through_body_text(e)))
        return from_flight()


# A previous recomputation whose parking orbit plane is further than this from the conic model's [°] is no starting
# point. Shooting and the optimization turn the plane by a few degrees (Cassini 1997: 28.6° to 30.4°); versions before
# 0.39.15 let the optimization turn it about the escape asymptote by tens of degrees (101°), and a warm start would
# keep that (``multishoot.nodes.parking_plane_limits`` does not turn a plane back).
PREVIOUS_PLANE_TOL = 5.0


# Plan start (``multishoot.plan_flight``): multiple shooting takes its nodes from the conic plan instead of the
# sequential flight when that one ended this far above the conic model's Δv:
# dv_seq - conic > max(PLAN_START_FACTOR * conic, PLAN_START_MARGIN). On some trajectories sequential shooting amplifies
# the errors from leg to leg (a velocity error after a flyby costs several times as much at the leg's DSM, and a DSM
# k x 180° from its target cannot steer it), and multiple shooting started from such a flight does not get back to the
# plan's family of flights: Hermes One v12 (2026-12-10, conic 2317.4 m/s, finite burns) - sequential 35 856 m/s,
# multiple shooting stopped at its 50-iteration limit at 9512 m/s (70 s); from the conic plan it converged in 23
# iterations to 2306.9 m/s (25 s).
PLAN_START_FACTOR = 0.5
PLAN_START_MARGIN = 500.0      # [m/s]


def plan_start_wanted(dv_seq, dv_conic):
    """Whether multiple shooting starts from the conic plan: the sequential Δv far above the conic one (see
    PLAN_START_FACTOR)."""
    return dv_seq - dv_conic > max(PLAN_START_FACTOR * dv_conic, PLAN_START_MARGIN)


def _plane_angle(h1, h2):
    """Angle between two orbit planes given by their normals [°]."""
    return float(np.degrees(np.arccos(np.clip(unit(h1) @ unit(h2), -1.0, 1.0))))


def _parking_state(model, origin, r_rel, v_rel, t, bodies, rel=None):
    """State on the parking orbit (by default the initial one from the conic model, r_rel, v_rel) at time t."""
    from hermes.nbody import shooting as sh
    r, v = (r_rel, v_rel) if rel is None else (rel[:3], rel[3:])
    rb, vb = model.body_rv(bodies, origin)
    return sh.Snapshot(t, bodies, rb + r, vb + v)


def _with_mass(mass, snap):
    snap.m = mass
    return snap


def _multiple_shooting(setup, traj, flight, dv_seq, rel0, plan_normal, r_park, start_at, start_m, on_progress,
                       plan=None):
    """Multiple shooting of a recomputation from the parking orbit (``run_nbody``): nodes from the sequential flight,
    or with ``plan`` (``multishoot.plan_flight``: the plan start) from the conic plan, optimization and polishing from
    the optimized parking orbit. plan_normal - normal of the conic model's parking orbit plane. ``flight`` stays the
    sequential flight the optimization result is compared with (and kept on a Stop when it hit every target), also
    with the plan start. Returns (flight, optimization, used)."""
    from hermes.nbody import multishoot as ms
    from hermes.conic.model import hyperbolic_burn

    udp, system, say, any_stop = setup.udp, setup.system, setup.say, setup.any_stop
    say(tr("nbody.multiple_shooting_with_dv_optimization"))
    source = flight if plan is None else plan
    t_lo = source.maneuvers[0].t - ms.T_MARGIN - 2.0
    t_hi = ms.last_node_time(source) + ms.T_MARGIN + 2.0
    eph = (setup.cruise_eph if setup.cruise_eph is not None and setup.cruise_eph.covers(t_lo, t_hi)
           else ms.Ephemeris(setup.cache, t_lo, t_hi, stop=any_stop, on_message=say))
    eph_model = model_for(system, n_particles=0)
    burner = ms.NodeBurner(setup.burns) if setup.burns is not None else None
    if plan is None:
        nodes = ms.build_nodes(udp, traj, system, flight, eph_model, eph, rel0, plan_normal, burner)
    else:
        nodes = ms.plan_nodes(udp, traj, system, plan, eph_model, eph, rel0, plan_normal, setup.burns,
                              udp.config.spacecraft_mass_kg, any_stop)
    nodes = ms.add_coast_nodes(nodes, eph, system, any_stop, burner)
    mu0 = system.bodies[system.index(principia_name(udp.names[0]))].mu
    # Without counting escape: the impulse is at most what the rocket gives at the maximum launch v∞
    # (as in the conic model), but not smaller than after sequential shooting.
    escape_max = max(hyperbolic_burn(udp.vinf_bounds[1], mu0, r_park), nodes[0].dvt)

    def polish_start(polish, polish_rel):
        t_esc = polish[0].t
        return start_m(start_at(t_esc, eph.state(t_esc, eph_model), polish_rel))
    return ms.optimize_and_polish(setup, flight, dv_seq, eph, nodes, escape_max, polish_start,
                                  N_("nbody.polishing_one_continuous_flight_burns"), on_progress=on_progress)


def run_nbody(udp, traj, config_dir=None, cache_dir=None, on_message=None, stop=None, method=None,
              finish=None, previous=None, probe_lo=None, on_progress=None, plan_start=None):
    """Recomputes the conic-model solution in Principia's n-body model and corrects the impulses.

    previous (NbodyResult): start shooting from the previous recomputation of the same trajectory -
    its parking orbit, maneuver times and impulses, and flyby targets (usually a few iterations
    instead of a dozen or so; after multiple shooting also its result as the optimization
    starting point). When it does not fit the steps, or its parking orbit plane is more than PREVIOUS_PLANE_TOL from
    the conic model's, start from the conic model.

    method: "sequential" - leg-by-leg shooting; "multiple_shooting" - additionally
    Δv optimization of all maneuvers together. When sequential shooting does not converge,
    multiple shooting starts on its own. Default from the mission configuration.

    Small maneuvers with RCS engines (cfg.rcs_enabled, finite burns only) are allocated by
    shooting (nbody.shooting.fly). The multiple-shooting optimization is impulsive
    and knows no RCS limits - the total RCS Δv budget applies only in polishing.

    Interruption (threading.Event): ``stop`` interrupts immediately, ``finish`` ends multiple
    shooting at the best point so far, polishes it and returns the result. Before sequential shooting
    ends both interrupt (Cancelled), since there is nothing to save yet; afterwards Stop
    leaves the sequential shooting result if it hit all targets.

    probe_lo - {body name: smallest distance [m]} for the Principia model; set on
    recomputation when the probe came closer to a body than the harmonic selection assumed.

    on_progress(iteration, Δv [m/s]) - multiple-shooting optimization progress (for the chart).

    plan_start: multiple shooting takes its nodes from the conic plan (``multishoot.plan_flight``) instead of the
    sequential flight - None: when sequential shooting ended far above the conic Δv (``plan_start_wanted``); True /
    False: always / never (tests). Not for a rendezvous (the plan has no arrival periapsis). The sequential Δv in the
    log and the result stays the sequential flight's.
    """
    import time

    from hermes.nbody import shooting as sh
    from hermes.principia import config as principia_cfg

    say = on_message or (lambda text: None)
    method = method or udp.config.nbody_method
    any_stop = AnyEvent(stop, finish)
    cfg = udp.config
    while True:            # once more with the lowered distances when the probe came closer (check_probe_lo)
        started = time.time()
        system = principia_cfg.load_system(config_dir)
        say(tr("nbody.principia_model_n_bodies_files", n=len(system.bodies), source=system.source))
        cache = body_cache(system, cache_dir)
        say(tr("nbody.model_note", note=ephemeris_note(cache_info(cache))))
        system, cache, merged = reduce_for_flight(system, cache, udp.names, cfg, say)
        steps, t0, r_rel, v_rel = sh.build_steps(udp, traj, system, cfg.tcm_delay_days)
        r_park = float(np.linalg.norm(r_rel))
        system = principia_flight(udp, system, steps, say, overrides=probe_lo,
                                  extra={system.body(principia_name(udp.names[0])).name: NEAR_LO * r_park})
        bodies0 = cache.state(t0, on_message=say, stop=any_stop)
        setup = flight_setup(udp, system, cache, merged, say, stop, any_stop)
        model = setup.model
        origin = system.index(principia_name(udp.names[0]))

        start_at = partial(_parking_state, model, origin, r_rel, v_rel)
        start_m = partial(_with_mass, cfg.spacecraft_mass_kg)
        say(tr("nbody.flight_burns_from_conic_model"))
        raw = uncorrected_flight(setup, start_at(t0, bodies0), steps)
        fly_steps, start, rel0 = steps, start_at(t0, bodies0), np.concatenate([r_rel, v_rel])
        if previous is not None:
            try:
                fly_steps = sh.warm_steps(steps, previous, cfg.tcm_delay_days)
                esc = next(m for m in previous.maneuvers if m.kind == "escape")
                plane = _plane_angle(np.cross(r_rel, v_rel), np.cross(esc.r_rel, esc.v_rel))
                if plane > PREVIOUS_PLANE_TOL:
                    raise ValueError(tr("nbody.previous_parking_plane_far", angle=plane))
                sh.raise_low_flybys(fly_steps, cfg.flyby_rp_bounds[0], say)
                # Parking orbit from the previous flight; finite burn: the pre-thrust state carried
                # along the orbit to the middle of the burn (like the initial state from the conic model).
                t_w = esc.t_start if esc.finite else esc.t
                start = start_at(t_w, cache.state(t_w, on_message=say, stop=any_stop),
                                 np.concatenate([esc.r_rel, esc.v_rel]))
                if esc.finite:
                    start = sh.move(model, start, esc.t, stop=any_stop)
                rb, vb = model.body_rv(start.bodies, origin)
                rel0 = np.concatenate([start.r - rb, start.v - vb])
                say(tr("nbody.starting_from_previous_n_body"))
            except ValueError as e:
                fly_steps, start = steps, start_at(t0, bodies0)
                say(tr("nbody.previous_n_body_recalculation_does",
                       error=e))
        setup.cruise_eph, setup.cheap = cruise_setup(udp, cache, model, fly_steps, min(t0, start.t), say, any_stop)
        say(tr("nbody.correcting_burns_leg_leg_shooting") if setup.burns
            else tr("nbody.correcting_impulses_leg_leg_shooting"))
        flight = sh.fly(model, start_m(start), fly_steps, udp, correct=True, stop=any_stop, on_message=say,
                        burns=setup.burns, cheap=setup.cheap)
        if fly_steps is not steps:
            # For comparison in the report: periapses from the conic model, not from the previous recomputation.
            plan = {s.aim.number: s.aim for s in steps if s.aim is not None and s.aim.kind in ("flyby", "arrival")}
            for e in flight.encounters:
                if e.number in plan:
                    e.t_pe_plan, e.rp_plan = plan[e.number].t, plan[e.number].rp
        dv_seq = flight_dv(flight, udp.include_departure_burn)
        used, optimization = "sequential", None
        if method == "multiple_shooting" or not flight.converged:
            optimize = shoot = partial(_multiple_shooting, setup, traj, flight, dv_seq, rel0=rel0,
                                       plan_normal=np.cross(r_rel, v_rel), r_park=r_park, start_at=start_at,
                                       start_m=start_m, on_progress=on_progress)
            if plan_start_wanted(dv_seq, traj.total_dv) if plan_start is None else plan_start:
                from hermes.nbody import multishoot as ms
                planned = ms.plan_flight(udp, traj, system)
                if planned is not None:
                    say(tr("nbody.plan_start", seq=dv_seq, pc=traj.total_dv))
                    optimize = partial(_plan_start, setup, partial(shoot, rel0=planned[1], plan=planned[0]), shoot)
            flight, optimization, polished = multiple_shooting(setup, flight, optimize)
            if polished:
                used = "multiple_shooting"

        flight_note, lowered = check_probe_lo(system, cache, flight, probe_lo, say, setup.cruise_eph)
        if lowered is None:
            break
        probe_lo = lowered
    result = make_result(udp, traj, system, flight, raw, flight.track, started, merged, setup.rcs, flight_note,
                         method=used, dv_sequential=dv_seq, optimization=optimization, ephemeris=cache_info(cache))
    say(tr("nbody.done_s_s_dv_dv", s=result.elapsed, dv=result.total_dv, seq=dv_seq, pc=traj.total_dv))
    return result


def check_probe_lo(system, cache, flight, probe_lo, say, eph=None):
    """Checks the flight against the distances assumed in the choice of harmonics (Principia model).

    probe_lo - the lowered distances of a repeated computation (None on the first one). Returns (flight_note,
    lowered): lowered - distances for a repeated computation when the probe came closer on the first one,
    otherwise None.
    eph - ``Ephemeris`` of ``system`` (``cruise_setup``) or None: when it covers the track, the body positions come
    from it, integrated only near the bodies (Voyager 2: about 1 s instead of a 29 s pass over the mission)."""
    track = thin_track(flight.track)
    states, coarse = (lambda times: body_states(system, cache, times)), None
    if eph is not None and len(track) and eph.covers(track[0, 0], track[-1, 0]):
        bodies = model_for(system, n_particles=0)
        states, coarse = (lambda times: eph.states_at(times, bodies)), (eph.positions, eph.position_error())
    violations = probe_lo_violations(system, states, track, flight.encounters, coarse)
    if violations:
        text = violation_text(violations)
        if probe_lo is None:
            say(tr("nbody.probe_came_closer_than_harmonic", bodies=text))
            return None, lowered_lo(violations)
        say(tr("nbody.note_probe_still_comes_closer", bodies=text))
    return probe_info(system), None


def make_result(udp, traj, system, flight, raw, track, started, merged, rcs, flight_note, **fields):
    """NbodyResult of a flight (recomputation or correction from the game state); raw - the flight without
    correction, track - the probe track before thinning, started - time.time() at the start of the computation,
    fields - method, dv_sequential, optimization, resumed_from, ephemeris (``cache.cache_info``; by default Hermes'
    body motion)."""
    import time

    cfg = udp.config
    ephemeris = fields.pop("ephemeris", None) or ephemeris_info(system)
    for m in flight.maneuvers:
        if m.kind == "arrival":
            m.dv_pc = traj.arrival_dv
    return NbodyResult(
        maneuvers=flight.maneuvers, encounters=flight.encounters, uncorrected=raw.encounters,
        track=thin_track(track), converged=flight.converged, source=str(system.source),
        fingerprint=system.fingerprint, n_bodies=len(system.bodies), total_dv_pc=traj.total_dv,
        departure_dv_pc=traj.departure_dv, include_departure_burn=udp.include_departure_burn,
        elapsed=time.time() - started, burns=cfg.nbody_burns, burn_direction=cfg.nbody_burn_direction, rcs=rcs,
        geopotential="principia", merged=merged, ephemeris=ephemeris,
        flight_note=flight_note, game_epoch=system.game_epoch, final_orbit=flight.final_orbit, **fields)
