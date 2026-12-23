"""N-body recomputation report as a mission plan (the same structures as hermes.report.plan): the builders of the
recomputation report and of the correction from the game state; their events and groups are in ``nbody_events``.

This way the n-body report uses the same text and HTML rendering, including
the buttons for choosing the maneuver frame. Each group of values has a reference frame and
the Principia view in which to compare it.
"""

import math

import numpy as np

from hermes.astro import frames
from hermes.astro.bodies import CATALOG, body_name, radius as body_radius
from hermes.mission.config import TARGET_TYPES
from hermes.nbody.result import ZERO_TCM
from hermes.nbody.timescales import tt_to_utc
from hermes.report import frame_text
from hermes.report.nbody_scene import build_scene, flyby_from_encounter
from hermes.report.plan import ANGLE_TO_PROGRADE_NOTE, Group, Plan, Row, fill_times, helio_group
from hermes.i18n.fmt import fmt_date, fmt_delay, fmt_duration, fmt_game_date
from hermes.i18n import N_, tr
from hermes.report.labels import maneuver_name, plan_base_text, source_text
from hermes.report.nbody_events import (PLANNER_NOTE, Timeline, add_resonance, budget_row, burn_conventions,
                                        check_line, ephemeris_line, escape_groups, field_text, final_orbit_event,
                                        fmt_km, game_clock, hidden_tcm_line, is_capture, is_prograde,
                                        merged_systems_note, method_line, planner_offsets, rcs_line, result_line,
                                        resume_method_line, state_event, summary_rows, sun_orbit_before, utc_clock,
                                        with_escape_total)


def build_nbody_plan(udp, traj, res, check=None):
    """Report of an n-body recomputation; check - its flight in Principia's planner (``nbody_store.load_check``) or None."""
    cfg = udp.config
    utc = tt_to_utc
    clock = utc_clock()

    escape = next(m for m in res.maneuvers if m.kind == "escape")
    t_start = utc(escape.t)
    arrival = next((e for e in res.encounters if e.number == 0), None)
    scene = build_scene(udp, traj, res)
    dep = scene.departure
    flyby_geo = {fb.number: fb for fb in scene.flybys}
    if arrival is not None:
        flyby_geo[0] = flyby_from_encounter(udp, arrival, len(udp.names) - 1, None, dep.t_burn)

    maneuvers = res.shown_maneuvers
    offsets = planner_offsets(maneuvers)
    budget = [budget_row(m, res, before=[] if m.dv_pc is None else [tr("nbody_report.conic_model_dv", dv=m.dv_pc)])
              for m in maneuvers]
    # One TOTAL row as in the conic report; the conic model and the result before optimization in its notes.
    # The conic TOTAL is compared without the probe's part of the escape burn, since the n-body total does
    # not include the escape when the launcher provides it.
    excess = 0.0 if res.include_departure_burn else traj.launch_excess_dv
    total_pc = res.total_dv_pc - excess
    notes = [tr("nbody_report.total_conic_model_dv", dv=total_pc, diff=res.total_dv - total_pc)]
    if res.method == "multiple_shooting" and res.dv_sequential is not None:
        notes.append(tr("nbody_report.total_before_optimization_dv", dv=res.dv_sequential))
    totals = [(tr("nbody_report.total_n_body_objective_function"), res.total_dv, "\n".join(notes)),
              *with_escape_total(res)]

    model = tr("nbody_report.model_bodies_newtonian",
               n=res.n_bodies, ephemeris=ephemeris_line(res), field=field_text(udp, res),
               merged=merged_systems_note(res))
    method, rcs, hidden = method_line(res), rcs_line(res), hidden_tcm_line(res, maneuvers)
    principia = check_line(check)
    info = [x for x in (model, result_line(res), method, rcs, hidden, principia,
                        tr("nbody_report.computation_s_s", s=res.elapsed)) if x]
    details = [x for x in (model, method, rcs, hidden, principia) if x]
    summary = summary_rows(udp, res)
    conventions = [
        *burn_conventions(res),
        tr("nbody_report.dates_utc_integrator_time_tt"),
        tr(PLANNER_NOTE),
        tr("nbody_report.tcm_after_flyby_without_dsm"),
        tr("nbody_report.altitudes_measured_from_radius_hermes"),
        tr("nbody_report.orbits_around_sun_after_each"),
    ]

    conventions = [x for x in conventions if x]

    capture = next((m for m in maneuvers if is_capture(m)), None)
    last = len(udp.names) - 1 if cfg.target_type == "sun_orbit" else None

    def on_maneuver(ev, m):
        if m.kind == "escape":
            ev.groups += escape_groups(udp, traj, m, dep)
            add_resonance(ev, scene.legs[0])
            if is_prograde(m):
                ev.notes.append(tr("nbody_report.parking_orbit_fitted_n_body", body=body_name(udp.names[0]), dv=m.dv_norm))
            else:
                ev.notes.append(tr("nbody_report.initial_state_parking_orbit_from"))
            ev.notes.append(tr(ANGLE_TO_PROGRADE_NOTE))
        elif m.kind == "pe_burn":
            # Orbit around the Sun after the flyby without and with the impulse (planet + departure
            # v∞, as for flybys). The orbit after the flyby alone is at the flyby; here - after
            # the impulse.
            if m.leg in flyby_geo:
                ev.groups.append(helio_group(flyby_geo[m.leg].helio, N_("common.after_burn_pe")))
        elif m.kind in ("dsm", "tcm"):
            r = frames.icrf_to_ecliptic(m.r_rel)
            ev.groups.append(helio_group(frames.helio_orbit(r, frames.icrf_to_ecliptic(m.v_rel + m.dv))))
            ev.groups.append(Group("helio", [(tr("common.distance_from_sun"),
                                              frame_text.fmt_distance(np.linalg.norm(r)))], aux=True))

    def on_encounter(ev, e, fb):
        if e.number or last is not None:
            # A flyby, also the last one of a "sun_orbit" target (number 0).
            ev.groups.append(Group(None, [(tr("common.arrival_departure_vinf"), f"{fb.vinf_in:.1f} / {fb.vinf_out:.1f} m/s"),
                                          (tr("common.trajectory_turn"), f"{fb.turn_angle:.1f}°"), ("|B|", fmt_km(e.b_plane))],
                                   aux=True))
            # Flyby with an impulse at Pe: here the orbit after the flyby alone (no impulse); after the
            # impulse - at the maneuver.
            if fb.powered:
                free = flyby_from_encounter(udp, e, e.number, None, dep.t_burn)
                ev.groups.append(helio_group(free.helio, N_("common.after_flyby_without_burn_pe")))
            else:
                ev.groups.append(helio_group(fb.helio))
            if e.number and e.number < len(scene.legs):
                add_resonance(ev, scene.legs[e.number])
        else:
            rows = [Row(tr("common.arrival_vinf"), tr("nbody_report.v_m_s_conic_model", v=e.vinf,
                                              plan=traj.vinf_arrival), aux=True),
                    Row("|B|", fmt_km(e.b_plane), aux=True)]
            if cfg.target_type == "orbit" and capture:
                mu, ecc = CATALOG[e.body].mu, cfg.target_e
                radius = body_radius(e.body)
                ra = e.rp * (1 + ecc) / (1 - ecc)
                period = 2 * math.pi * math.sqrt(((e.rp + ra) / 2) ** 3 / mu) / 86400
                rows.append((tr("common.target_orbit"), tr("common.pe_ap_km_e_e",
                                                       pe=(e.rp - radius) / 1000, ap=(ra - radius) / 1000,
                                                       e=ecc, period=fmt_duration(period))))
            ev.groups.append(Group(None, rows))
            ev.groups.append(sun_orbit_before(udp, fb))
        if e.number == 0 and cfg.target_type == "orbit":
            ev.notes.append(tr("nbody_report.arrival_plane_chosen_lowest_inclination")
                            if cfg.target_inclination is None
                            else tr("nbody_report.arrival_plane_target_inclination", i=cfg.target_inclination))

    timeline = Timeline(clock, offsets, check, capture, cfg.flyby_rp_bounds[0], cfg.target_inclination, last)
    events = timeline.events(maneuvers, res.encounters, on_maneuver, lambda e: flyby_geo[e.number], on_encounter)
    final = final_orbit_event(udp, traj, res, clock) if last is not None else None
    if final is not None:
        events.append(final)

    fill_times(events, t_start)

    headline = [((tr("nbody_report.escape_burn_manoeuvre_start") if escape.finite else tr("common.escape_burn_launch")),
                 clock.precise(escape.t_start if escape.finite else escape.t), True),
                (tr("common.leaving_sphere_influence"), fmt_date(dep.t_departure))]
    info.insert(0, tr("nbody_report.target_target", target=tr(TARGET_TYPES[cfg.target_type])))
    if arrival:
        headline.append((tr("report.last_flyby") if last is not None else tr("nbody_report.arrival_periapsis"),
                         fmt_date(utc(arrival.t_pe))))
        info.insert(0, tr("nbody_report.flight_days_days_span", days=utc(arrival.t_pe) - t_start,
                          span=fmt_duration(utc(arrival.t_pe) - t_start)))
        summary.insert(0, (tr("common.summary_flight"),
                           tr("nbody_report.summary_flight_value", days=utc(arrival.t_pe) - t_start,
                              span=fmt_duration(utc(arrival.t_pe) - t_start)), "key"))
    return Plan(tr("nbody_report.name_n_body_principia", name=cfg.name), " → ".join(body_name(n) for n in udp.names), headline,
                info, budget, totals, conventions, events, summary=summary, details=details)


def build_resume_plan(udp, traj, res, check=None):
    """Report of recomputation from the state measured in the game: dates in game time and MET. check - its flight
    in Principia's planner (``nbody_store.load_check``) or None."""
    from hermes.game.ksp_state import MeasuredState

    cfg = udp.config
    info_r = res.resumed_from
    ms = MeasuredState.from_dict(info_r["state"])
    launch = None if ms.met is None else ms.t - ms.met / 86400.0
    clock = game_clock(launch)
    # Without the MET (a state from the Talaria mod before it sends one): times since the escape burn, like the
    # n-body recalculation report.
    t_start = launch if launch is not None else _escape_time(udp, traj, res)

    maneuvers = res.shown_maneuvers
    # Only the next maneuver recomputed: the rest of the plan it continues, not recomputed (shown after it).
    rest = [m for m in res.rest_maneuvers if not (m.kind == "tcm" and m.dv_norm < ZERO_TCM)]
    base = plan_base_text(info_r["plan_base"]) if info_r.get("plan_base") else ""
    offsets = planner_offsets(maneuvers + rest)
    budget = [budget_row(m, res) for m in maneuvers]
    budget += [budget_row(m, res, after=[tr("nbody_report.from_plan")]) for m in rest]
    next_only = info_r.get("scope") == "next"
    totals = ([(tr("nbody_report.total_next_manoeuvre"), sum(m.dv_norm for m in maneuvers))] if next_only else
              [(tr("nbody_report.total_remaining_manoeuvres"), res.total_dv), *with_escape_total(res)])
    if rest:
        totals.append((tr("nbody_report.total_plan_rest"), sum(m.dv_norm for m in rest)))
    phase = (tr("nbody_report.from_parking_orbit_escape_from") if info_r["phase"] == "parking" else
             tr("nbody_report.after_escape_tcm_delay_after",
                delay=fmt_delay(info_r['tcm_delay_h'])))
    described = [
        tr("nbody_report.recalculation_from_state_measured_game", source=source_text(ms.source), phase=phase),
        tr("nbody_report.only_next_manoeuvre_recomputed") if next_only else None,
        tr("nbody_report.plan_rest_info", n=len(rest), base=base) if rest else None,
        (tr("nbody_report.targets_from_conic_model_no") if not info_r.get("warm")
         else tr("nbody_report.targets_flybys_from_correction", base=plan_base_text(info_r["targets_from"]))
         if info_r.get("targets_from") else tr("nbody_report.targets_flybys_from_n_body")),
        (tr("nbody_report.bodies_positions_velocities_from_game",
            n=info_r['bodies_from_game']) if info_r.get("bodies_from_game")
         else tr("nbody_report.bodies_motion_computed_hermes_from")),
        tr("nbody_report.model_bodies_ephemeris", n=res.n_bodies, ephemeris=ephemeris_line(res),
           field=field_text(udp, res), merged=merged_systems_note(res)),
        resume_method_line(res),
    ]
    rcs, principia = rcs_line(res), check_line(check)
    details = [x for x in (*described, rcs, principia) if x]
    info = [x for x in (*described, result_line(res), rcs, principia,
                        tr("nbody_report.computation_s_s", s=res.elapsed)) if x]
    state = source_text(ms.source) + (tr("nbody_report.vessel_name", name=ms.vessel) if ms.vessel else "")
    summary = summary_rows(udp, res, [(tr("nbody_report.summary_state"), state),
                                      (tr("nbody_report.summary_scope"), tr("nbody_report.summary_scope_next")
                                       if next_only else tr("nbody_report.summary_scope_all"))], resume=True)
    conventions = [
        tr("nbody_report.dates_game_time_game_epoch"),
        tr(PLANNER_NOTE),
        *burn_conventions(res),
        tr("nbody_report.probe_s_flight_hermes_computes"),
    ]
    conventions = [x for x in conventions if x]

    events = [state_event(res, ms, launch)]
    capture = next((m for m in maneuvers + rest if is_capture(m)), None)
    last = len(udp.names) - 1 if cfg.target_type == "sun_orbit" else None
    t_ref_utc = tt_to_utc(ms.t)

    timeline = Timeline(clock, offsets, check, capture, cfg.flyby_rp_bounds[0], cfg.target_inclination, last)

    def on_maneuver(ev, m):
        if m.kind == "escape":
            ev.notes.append(tr("nbody_report.burn_from_orbit_measured_game"))
        elif m.kind in ("dsm", "tcm") and m.ref == "sun":
            r = frames.icrf_to_ecliptic(m.r_rel)
            ev.groups.append(helio_group(frames.helio_orbit(r, frames.icrf_to_ecliptic(m.v_rel + m.dv))))

    def flyby(e, maneuvers):
        leg_index = e.number if e.number else len(udp.names) - 1
        pe_burn = next((m for m in maneuvers if m.kind == "pe_burn" and m.leg == e.number), None) \
            if e.number else None
        return flyby_from_encounter(udp, e, leg_index, pe_burn, t_ref_utc)

    def on_encounter(ev, e, fb):
        ev.groups.append(Group(None, [("v∞", f"{e.vinf:.1f} m/s"), ("|B|", fmt_km(e.b_plane))], aux=True))
        if last is not None and not e.number:
            ev.groups.append(helio_group(fb.helio))

    events += timeline.events(maneuvers, res.encounters, on_maneuver, lambda e: flyby(e, maneuvers), on_encounter)
    from_plan = timeline.events(rest, res.rest_encounters, on_maneuver, lambda e: flyby(e, rest), on_encounter)
    for ev in from_plan:
        ev.notes.insert(0, tr("nbody_report.from_plan_not_recomputed", base=base))
    events += from_plan
    final = final_orbit_event(udp, traj, res, clock) if last is not None else None
    if final is not None:
        events.append(final)

    fill_times(events, t_start)
    headline = [(tr("nbody_report.state_measurement"), fmt_game_date(ms.t))]
    first = next((m for m in maneuvers if not is_capture(m)), None)
    if first is not None:
        t_first = first.t_start if first.finite else first.t
        name = maneuver_name(first.name, short=True)
        headline.append((tr("nbody_report.burn_name_manoeuvre_start", name=name) if first.finite
                         else tr("nbody_report.burn_name", name=name), fmt_game_date(t_first, True), True))
    arrival = next((e for e in res.encounters if e.number == 0), None)
    if arrival is not None:
        headline.append((tr("report.last_flyby") if last is not None else tr("nbody_report.arrival_periapsis"),
                         fmt_game_date(arrival.t_pe)))
    info.insert(0, tr("nbody_report.target_target", target=tr(TARGET_TYPES[cfg.target_type])))
    return Plan(tr("nbody_report.name_correction_from_game_state", name=cfg.name), " → ".join(body_name(n) for n in udp.names),
                headline, info, budget, totals, conventions, events, clock="game",
                summary=summary, details=details,
                start_label=None if launch is not None or t_start is None else tr("report.from_escape_burn"))


def _escape_time(udp, traj, res):
    """Escape burn [MJD2000 TT] for the times of a correction without the MET: the escape computed by the correction,
    the one of the plan it started from (resumed_from["escape_t"]), otherwise the conic model's; None if unknown."""
    escape = next((m for m in res.maneuvers if m.kind == "escape"), None)
    if escape is not None:
        return escape.t
    t = (res.resumed_from or {}).get("escape_t")
    if t is not None:
        return float(t)
    try:
        from hermes.conic.departure import departure
        from hermes.nbody.timescales import utc_to_tt
        return utc_to_tt(departure(udp, traj).t_burn)
    except Exception:
        return None


def build_plan_for(udp, traj, res, check=None):
    """Report of an n-body result: recomputation from the game state or a regular recomputation; check - its flight
    in Principia's planner (``nbody_store.load_check``) or None."""
    return (build_resume_plan(udp, traj, res, check) if res.method == "resume"
            else build_nbody_plan(udp, traj, res, check))
