"""Parts of the n-body reports (``nbody_plan``): the maneuver, encounter and measured-state events with their
groups and frames, the Principia check groups, the Δv budget notes and the description lines of the computation."""


import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from hermes.astro import frames
from hermes.astro.final_orbit import apoapsis_burn
from hermes.astro.formulas import inclination_out_of_reach
from hermes.astro.bodies import CATALOG, body_name, radius as body_radius
from hermes.nbody.cache import ephemeris_note
from hermes.nbody.constants import DAY
from hermes.nbody.physics import probe_note
from hermes.nbody.result import ZERO_TCM, rcs_limits
from hermes.nbody.shooting import NBODY_INCLINATION_TOL
from hermes.nbody.timescales import tt_to_utc
from hermes.report import frame_text
from hermes.report.encounter_text import direction_note
from hermes.report.plan import (NODES_NOTE, BurnFrame, Event, Group, Part, Row, final_orbit_rows, flyby_speed_group,
                                fmt_perihelion, helio_group, hemisphere_text, node_rows, planet_side_text,
                                resonance_text, target_summary)
from hermes.i18n.fmt import fmt_date, fmt_duration, fmt_elapsed, fmt_game_date, fmt_met, fmt_runtime, fmt_seconds
from hermes.i18n import N_, tr
from hermes.report.labels import maneuver_name, source_text, target_text
KIND = {"escape": "start", "dsm": "dsm", "tcm": "dsm", "pe_burn": "dsm", "arrival": "arrival"}

PLANNER_NOTE = N_("nbody_report.principia_planner_t_initial_interval")
RP_MIN_SLACK = 1000.0   # [m] a flyby this far below the lowest periapsis is still on it (targeting tolerance)


def engine_text(m):
    """Engine of a finite maneuver, e.g. "thrust 20 000 N, Isp 320 s"."""
    # Thousands separated by a space within the number itself - the comma before Isp stays.
    text = (tr("nbody_report.rcs_thrust_thrust_n_isp", thrust=f"{m.thrust:,.1f}".replace(",", " "), isp=m.isp)
            if m.engine == "rcs"
            else tr("nbody_report.thrust_thrust_n_isp_isp", thrust=f"{m.thrust:,.0f}".replace(",", " "), isp=m.isp))
    return tr("nbody_report.engine_escape_stage", engine=text) if m.stage else text


def burn_frame(comp, m=None, when=None):
    """Frame of maneuver components for the report. With ``m`` (a finite maneuver) and ``when``
    (formatting of an instant [MJD2000 TT], as in the rest of the report) it adds the maneuver start
    on the same clock as the report dates, the duration in seconds, the masses and the engine.
    Rows that are not useful in KSP have aux=True."""
    kind, _, key = comp["frame"].partition(":")
    if kind == "helio":
        label, frame = tr("common.heliocentric"), "helio"
    elif kind == "inertial":
        label, frame = f"{body_name(key)} inertial", frame_text.body_nonrotating(body_name(key))
    else:
        label, frame = f"{body_name(key)}–Sun orbit", frame_text.body_sun_orbit(body_name(key))
    extra = []
    if m is not None and m.finite:
        if when is not None:
            extra.append(Row(tr("nbody_report.manoeuvre_start"), when(m.t_start), bold=True))
        extra.append(Row(tr("nbody_report.duration"), fmt_seconds(m.duration)))
        extra.append(Row(tr("nbody_report.mass_before_after"), f"{m.mass_before:,.1f} / {m.mass_after:,.1f} kg".replace(",", " "),
                         aux=True))
        extra.append(Row(tr("nbody_report.engine"), engine_text(m)))
        extra.append(Row(tr("nbody_report.thrust_direction"), tr("common.constant_components_frenet_basis") if m.frenet
                         else tr("common.inertially_fixed"), aux=True))
        if m.dv_impulse is not None:
            loss = math.sqrt(comp["tangent"] ** 2 + comp["normal"] ** 2 + comp["binormal"] ** 2) - m.dv_impulse
            extra.append(Row(tr("nbody_report.gravity_losses"), tr("nbody_report.loss_m_s_relative_dv",
                                                             loss=loss, dv=m.dv_impulse), aux=True))
    if "ksp" in comp:
        pro, nor, rad = comp["ksp"]
        extra.append(Row(tr("common.ksp_terms"), f"prograde {pro:+.1f}, normal {nor:+.1f}, radial {rad:+.1f} m/s"))
    if "distance_m" in comp:
        dist = comp["distance_m"]
        extra.append(Row(tr("common.distance_from_planet"), f"{dist / 1e3:,.0f} km".replace(",", " ") if dist < 1e7
                         else tr("common.mkm_million_km", mkm=dist / 1e9), aux=True))
    if "speed_m_s" in comp:
        extra.append(Row(tr("common.speed_frame"), f"{comp['speed_m_s']:.1f} m/s", aux=True))
    return BurnFrame(label, frame, comp["tangent"], comp["normal"], comp["binormal"], extra)


def _t_begin(m):
    """Maneuver start [MJD2000 TT] (finite maneuver: start of the burn; impulse: its instant)."""
    return m.t_start if m.finite else m.t


def _t_end(m):
    return m.t_start + m.duration / 86400.0 if m.finite else m.t


def planner_offsets(maneuvers):
    """The "t initial" field in Principia's planner with the time base "End of manœuvre #k": for every
    maneuver except the first (in execution order) {id(m): (s since the end of the previous, k,
    name of the previous)}."""
    order = sorted(maneuvers, key=_t_begin)
    return {id(m): ((_t_begin(m) - _t_end(prev)) * 86400.0, k, maneuver_name(prev.name, short=True))
            for k, (prev, m) in enumerate(zip(order, order[1:]), 1)}


def planner_line(offsets, m):
    """Report line with the "t initial" field of Principia's planner (None for the first maneuver)."""
    if id(m) not in offsets:
        return None
    dt, k, name = offsets[id(m)]
    return tr("nbody_report.principia_planner_t_initial_span",
              span=fmt_elapsed(dt), k=k, name=name)


def _sky(dv):
    d = dv / np.linalg.norm(dv)
    ra = math.degrees(math.atan2(d[1], d[0])) % 360.0
    dec = math.degrees(math.asin(np.clip(d[2], -1, 1)))
    return Group("icrf", [(tr("common.burn_direction_fixed_orientation"),
                           tr("common.ra_ra_deg_dec_dec",
                              ra=ra, dec=dec))], aux=True)


def _vs_plan(e):
    """Periapsis time difference relative to the conic model, readable (seconds or d/h/min)."""
    dt = (e.t_pe - e.t_pe_plan) * 86400.0
    if abs(dt) < 60:
        return tr("nbody_report.dt_s_relative_conic_model", dt=dt)
    span = fmt_duration(abs(dt) / 86400.0)
    return (tr("nbody_report.span_later_than_conic_model", span=span) if dt > 0
            else tr("nbody_report.span_earlier_than_conic_model", span=span))


def fmt_km(m):
    return f"{m / 1000:,.1f} km".replace(",", " ")

def _pe_speed(e):
    """Speed at the periapsis [m/s]: the flown one at a reached periapsis (the state is there), otherwise of the
    osculating hyperbola (point mass)."""
    if e.hit:
        return float(np.linalg.norm(e.v_rel))
    return math.sqrt(e.vinf**2 + 2 * CATALOG[e.body].mu / e.rp)


def _encounter_groups(e, fb, vs_plan=True, target_inclination=None):
    """Flyby / arrival periapsis: the same values as in the conic model report, from the n-body run.

    fb - Flyby from nbody_scene (geometry in the planet's equatorial frame). vs_plan: the planned periapsis
    (rp_plan) is from the conic model; otherwise (correction from the game state) it is the target the
    correction aimed at."""
    radius = body_radius(e.body)
    plan_key = "nbody_report.alt_conic_model_plan" if vs_plan else "nbody_report.alt_target_plan"
    sun = math.degrees(math.acos(np.clip(fb.periapsis @ fb.sun_dir, -1, 1)))
    lead = math.degrees(math.acos(np.clip(fb.periapsis @ fb.body_velocity_dir, -1, 1)))
    inertial = Group(frame_text.body_nonrotating(body_name(e.body)), [
        Row(tr("common.pe_altitude"), tr(plan_key, alt=fmt_km(e.rp - radius), plan=fmt_km(e.rp_plan - radius))
            + ("" if e.hit else tr("nbody_report.osculating_probe_did_not_reach")), bold=True),
        Row(tr("common.speed_pe"), f"{_pe_speed(e):.1f} m/s", bold=True),
        (tr("common.side_planet"), planet_side_text(sun, lead)),
    ])
    rows = [
        Row(tr("common.inclination"), tr("nbody_report.i_deg_motion_direction_rotation", i=e.inclination,
                                 direction=direction_note(fb))
            + ("" if e.number or target_inclination is None
               else tr("nbody_report.inclination_target", i=target_inclination)), bold=True),
        Row(tr("common.argument_periapsis"), tr("common.w_deg_from_ascending_node", w=fb.arg_periapsis), bold=True),
        (tr("common.pe_over_hemisphere"), hemisphere_text(fb.pe_latitude)),
    ]
    rows += node_rows(fb)
    return [inertial, Group("body", rows)]


def sun_orbit_before(udp, fb):
    """Orbit around the Sun before arrival: planet + arrival v∞ (ecliptic J2000)."""
    basis = frames.body_equatorial_basis(fb.body)
    r_pl, v_pl = (np.asarray(x, dtype=float) for x in udp.planets[-1].eph_mjd(fb.t_pe))
    v_in = frames.icrf_to_ecliptic(basis.T @ (fb.vinf_in * fb.v_in_dir))
    return helio_group(frames.helio_orbit(r_pl, v_pl + v_in), N_("common.before_arrival"))


def is_prograde(m):
    """Impulse along the velocity relative to the reference body (no normal / binormal components)."""
    vn = float(np.linalg.norm(m.v_rel))
    return m.dv_norm > 0 and vn > 0 and m.dv @ m.v_rel >= (1 - 1e-9) * m.dv_norm * vn


def escape_groups(udp, traj, m, dep):
    """Parking orbit, asymptote and orbit around the Sun after escape (as in the conic model report)."""
    from hermes.conic.departure import departure

    pc = departure(udp, traj)
    key = udp.names[0]
    earth = key == "earth"
    point = tr("nbody_report.manoeuvre_start") if m.finite else tr("common.burn_point")
    motion = math.degrees(math.acos(np.clip(dep.asymptote @ dep.body_velocity_dir, -1, 1)))
    return [
        Group("icrf" if earth else "body", [
            Row(tr("common.parking_orbit"), tr("common.circular_alt_km_v_v",
                                             alt=(np.linalg.norm(m.r_rel) - body_radius(key)) / 1000,
                                             v=np.linalg.norm(m.v_rel)), bold=True),
            Row(tr("common.inclination"), tr("nbody_report.value_deg_conic_model_plan", value=dep.inclination,
                                     plan=pc.inclination), bold=True),
            Row("LAN", tr("nbody_report.value_deg_conic_model_plan", value=dep.lan, plan=pc.lan)
                + (tr("common.from_j2000_equinox_like_ra") if earth else ""), bold=True),
            (point, tr("nbody_report.u_u_deg_from_ascending", u=dep.u_burn,
                       plan=pc.u_burn)),
            Row(tr("common.angle_prograde"), tr("nbody_report.angle_deg_from_burn_point",
                                           angle=dep.angle_to_prograde, body=body_name(key),
                                           plan=pc.angle_to_prograde), bold=True),
            Row(tr("common.departure_asymptote_label", label=tr(dep.angle_label)),
                tr("nbody_report.deg_b_deg_conic_model", a=dep.angle_a, b=dep.angle_b,
                   pa=pc.angle_a, pb=pc.angle_b), aux=True),
        ]),
        Group(None, [
            ("v∞, C3", tr("nbody_report.v_m_s_c3_km",
                          v=dep.vinf, c3=(dep.vinf / 1000) ** 2, plan=traj.vinf_launch)),
            (tr("nbody_report.leaving_sphere_influence"), tr("common.date_span_after_burn", date=fmt_date(dep.t_departure),
                                                span=fmt_duration(dep.t_to_soi / 86400))),
        ]),
        Group("helio", [(tr("common.departure_direction"), tr("common.angle_deg_from_direction_body",
                                                   angle=motion, body=body_name(key)))], aux=True),
        helio_group(dep.helio),
    ]


def field_text(udp, res):
    """Gravity field during probe flight: the Principia model (from the result) or the old model (J2)."""
    mode = getattr(res, "geopotential", "j2")
    if mode == "principia":
        note = (probe_note(res.flight_note) if res.flight_note
                else tr("nbody_report.probe_body_geopotentials_damping"))
        return tr("nbody_report.note_bodies_same_forces_motion", note=note)
    text = tr("nbody_report.j2_sun_planets_moon_old")
    if mode == "departure":
        text += tr("nbody_report.departure_parking_orbit_escape_up", body=body_name(udp.names[0]))
    return text


def ephemeris_line(res):
    """Body-motion model: from the result, and for results from before QT12 - a description of that model."""
    if res.ephemeris:
        return ephemeris_note(res.ephemeris)
    return tr("nbody_report.body_motion_integrated_since_1950")


def merged_systems_note(res):
    merged = getattr(res, "merged", None)
    if not merged:
        return ""
    from hermes.nbody.model import merged_note
    return tr("nbody_report.probe_s_flight_moon_systems", bodies=merged_note(merged))


def burns_line(res):
    if res.burns != "finite":
        return tr("nbody_report.burns_are_instantaneous_principia")
    mode = (tr("nbody_report.constant_components_frenet_basis") if res.burn_direction == "frenet"
            else tr("nbody_report.inertially_fixed_direction"))
    return tr("nbody_report.finite_burns_principia_planner_constant", mode=mode)


def rcs_line(res):
    """Summary of RCS maneuvers (None when RCS is off)."""
    if res.burns != "finite" or not res.rcs:
        return None
    used = [m for m in res.maneuvers if m.engine == "rcs"]
    total = sum(m.dv_norm for m in used)
    budget = res.rcs["budget"]
    return (tr("nbody_report.rcs_n_manoeuvres_dv_m", n=len(used), dv=total)
            + (tr("nbody_report.budget_m_s_limit", budget=budget) if budget > 0 else "")
            + tr("nbody_report.limits_other_manoeuvres_use_main", limits=rcs_limits(res.rcs)))


def rcs_convention(res):
    if res.burns != "finite" or not res.rcs:
        return None
    return tr("nbody_report.enter_manoeuvre_marked_rcs_principia")


def method_line(res):
    if res.method != "multiple_shooting":
        text = tr("nbody_report.method_leg_leg_shooting_each")
        if res.optimization:
            o = res.optimization
            dv = o.get("dv_polished") if o.get("dv_polished") is not None else o.get("dv_end")
            text += _no_gain(dv)
        return text
    o = res.optimization or {}
    return tr("nbody_report.method_multiple_shooting_dv_optimization", n=o.get('iterations', 0)) + _cruise_note(o)


def _cruise_note(o):
    """Addendum: the optimization computed the cruise arcs with merged moon systems (the plan is in the full model)."""
    if not o.get("merged_cruise"):
        return ""
    from hermes.nbody.multishoot import CRUISE_DAYS
    return tr("nbody_report.optimization_merged_cruise", days=CRUISE_DAYS)


def _no_gain(dv):
    """Addendum: multiple-shooting optimization gave no smaller Δv (with its result, when known)."""
    if dv is None:
        return tr("nbody_report.optimization_no_lower_dv")
    return tr("nbody_report.optimization_no_lower_dv_value", dv=dv)


def resume_method_line(res):
    """Method for recomputing from the game state: leg-by-leg shooting, optionally with optimization."""
    text = tr("nbody_report.method_leg_leg_shooting_from")
    o = res.optimization
    if not o:
        return text
    if o.get("used"):
        return (tr("nbody_report.method_multiple_shooting_remaining", n=o.get('iterations', 0), dv=res.dv_sequential)
                + _cruise_note(o))
    dv = o.get("dv_polished") if o.get("dv_polished") is not None else o.get("dv_end")
    return text + _no_gain(dv)


def settings_summary(udp, res, resume=False):
    """Short list of the main settings of the computation for the report summary: [(label, value)]."""
    if resume:
        multiple = bool((res.optimization or {}).get("used"))
    else:
        multiple = res.method == "multiple_shooting"
    iterations = (res.optimization or {}).get("iterations", 0)
    method = (tr("nbody_report.summary_multiple_shooting", n=iterations) if multiple
              else tr("nbody_report.summary_leg_by_leg"))
    if res.burns != "finite":
        burns = tr("nbody_report.summary_burns_instantaneous")
    elif res.burn_direction == "frenet":
        burns = tr("nbody_report.summary_burns_frenet")
    else:
        burns = tr("nbody_report.summary_burns_inertial")
    mode = getattr(res, "geopotential", "j2")
    if mode == "principia":
        gravity = tr("nbody_report.summary_gravity_principia")
    elif mode == "departure":
        gravity = tr("nbody_report.summary_gravity_departure", body=body_name(udp.names[0]))
    else:
        gravity = tr("nbody_report.summary_gravity_j2")
    items = [(tr("nbody_report.summary_model"), tr("nbody_report.summary_model_value", n=res.n_bodies)),
             (tr("nbody_report.summary_method"), method),
             (tr("nbody_report.summary_burns"), burns),
             (tr("nbody_report.summary_gravity"), gravity)]
    if res.burns == "finite" and res.rcs:
        used = [m for m in res.maneuvers if m.engine == "rcs"]
        items.append((tr("nbody_report.summary_rcs"),
                      tr("nbody_report.summary_rcs_value", n=len(used), dv=sum(m.dv_norm for m in used))))
    return items


def hidden_tcm_line(res, shown):
    hidden = len(res.maneuvers) - len(shown)
    if not hidden:
        return None
    if hidden == 1:
        key = N_("nbody_report.omitted_tcm_one")
    elif hidden % 10 in (2, 3, 4) and hidden % 100 not in (12, 13, 14):
        key = N_("nbody_report.omitted_tcm_few")
    else:
        key = N_("nbody_report.omitted_tcm_many")
    return tr(key, n=hidden, limit=ZERO_TCM)


class _Clock(NamedTuple):
    """How a report shows instants [MJD2000 TT]: the regular recomputation in UTC, the recomputation
    from the game state in game time and MET. vs_plan - compare values with the conic model."""
    event_time: Callable       # Event.t
    precise: Callable          # maneuver instant (burn frames)
    parts: Callable            # maneuver instant in its headline (list of Part)
    burn_date: Callable        # Event.date of a maneuver
    pe_date: Callable          # periapsis instant in the event headline
    vs_plan: bool


def utc_clock():
    def precise(t):
        """Maneuver instant [MJD2000 TT]: UTC with tenths of a second."""
        return fmt_date(tt_to_utc(t), precise=True)

    def date_of(t):
        """Event instant [MJD2000 TT]: UTC to the second."""
        return fmt_date(tt_to_utc(t), seconds=True)

    return _Clock(tt_to_utc, precise, lambda t: [Part("date", precise(t))], precise, date_of, True)


def game_clock(launch):
    """Game time, with MET when the launch instant is known (launch - MJD2000 or None)."""
    def when(t, precise=False):
        return (fmt_game_date(t, precise)
                + (f",  {fmt_met((t - launch) * 86400.0, precise)}" if launch is not None else ""))

    def precise(t):
        return when(t, True)

    def parts(t):
        return [Part("date", fmt_game_date(t, True))] + (
            [Part("met", fmt_met((t - launch) * 86400.0, True))] if launch is not None else [])

    return _Clock(lambda t: t, precise, parts, lambda t: fmt_game_date(t, True), when, False)


def is_capture(m):
    """The burn at the target's periapsis (orbit insertion, velocity matching), shown at the arrival; not the burn at
    aphelion after the last flyby of a "sun_orbit" target, which is a maneuver of its own."""
    return m.kind == "arrival" and m.name.get("key") != "aphelion_burn"


def sorted_items(maneuvers, encounters):
    """Maneuvers (without the capture burn, shown at the arrival) and encounters in time order:
    [("m" | "e", t, object)]; at the same instant the encounter comes first."""
    items = [("m", _t_begin(m), m) for m in maneuvers if not is_capture(m)]
    items += [("e", e.t_pe, e) for e in encounters]
    items.sort(key=lambda it: (it[1], it[0] == "m"))
    return items


def maneuver_event(m, clock, offsets):
    """Maneuver event: headline, burn frames, direction, Δv and the miss of the next target."""
    highlight = [_burn_headline(m, clock.parts)] + [x for x in [planner_line(offsets, m)] if x]
    ev = Event(KIND[m.kind], maneuver_name(m.name), clock.event_time(_t_begin(m)), m.dv_norm, highlight=highlight,
               date=clock.burn_date(_t_begin(m)))
    ev.burn_frames = [burn_frame(c, m, clock.precise) for c in m.components]
    ev.groups.append(_sky(m.dv))
    if clock.vs_plan:
        rows = [(tr("nbody_report.n_body_dv"), f"{m.dv_norm:.3f} m/s")]
        if m.dv_pc is not None:
            rows.append(Row(tr("nbody_report.dv_conic_model"), f"{m.dv_pc:.1f} m/s", aux=True))
    else:
        rows = [("Δv", f"{m.dv_norm:.3f} m/s")]
    if m.kind != "pe_burn":
        rows.append(_miss_row(m))
    ev.groups.append(Group(None, rows))
    return ev


def _pe_warning(e, rp_min_ratio):
    """Warning line for a periapsis below the surface or (flyby) below the lowest flyby periapsis; None if fine."""
    radius = body_radius(e.body)
    if e.rp < radius:
        return tr("nbody_report.pe_below_surface", alt=fmt_km(e.rp - radius))
    if e.number and rp_min_ratio and e.rp < rp_min_ratio * radius - RP_MIN_SLACK:
        return tr("nbody_report.pe_below_min", alt=fmt_km(e.rp - radius),
                  min=fmt_km((rp_min_ratio - 1.0) * radius), ratio=rp_min_ratio)
    return None


def encounter_event(e, fb, clock, capture, offsets, rp_min_ratio=None, target_inclination=None, last=None):
    """Flyby or arrival event (with the capture burn): headline, periapsis groups and the nodes note.
    rp_min_ratio - the lowest flyby periapsis [planet radii] for the warning (None: surface only);
    target_inclination - the target orbit inclination from the settings [°] (arrival; None: not set);
    last - the arrival is the last flyby of a "sun_orbit" target, with this number."""
    if not e.number and last is not None:
        ev = Event("flyby", tr("common.flyby_n_body", n=last, body=body_name(e.body)), clock.event_time(e.t_pe),
                   highlight=[tr("common.periapsis_date", date=clock.pe_date(e.t_pe))])
    elif e.number:
        line = (tr("nbody_report.periapsis_date_vs_plan", date=clock.pe_date(e.t_pe), vs_plan=_vs_plan(e))
                if clock.vs_plan else tr("common.periapsis_date", date=clock.pe_date(e.t_pe)))
        ev = Event("flyby", tr("common.flyby_n_body", n=e.number, body=body_name(e.body)), clock.event_time(e.t_pe),
                   highlight=[line])
    else:
        ev = Event("arrival", tr("nbody_report.arrival_body", body=body_name(e.body)), clock.event_time(e.t_pe),
                   capture.dv_norm if capture else None,
                   highlight=[tr("nbody_report.arrival_periapsis_date", date=clock.pe_date(e.t_pe))])
        if capture:
            ev.highlight += [x for x in [planner_line(offsets, capture)] if x]
            ev.burn_frames = [burn_frame(c, capture, clock.precise) for c in capture.components]
            ev.groups.append(Group(None, [(maneuver_name(capture.name), f"{capture.dv_norm:.1f} m/s"
                                           + (tr("nbody_report.conic_model_dv_m_s", dv=capture.dv_pc)
                                              if clock.vs_plan and capture.dv_pc is not None else "")
                                           + (tr("nbody_report.rcs_thrusters") if capture.engine == "rcs" else ""))]))
    warning = _pe_warning(e, rp_min_ratio if e.number or last is not None else None)
    if warning:
        ev.highlight.append(warning)
    if not e.number and inclination_out_of_reach(target_inclination, e.inclination, NBODY_INCLINATION_TOL):
        ev.highlight.append(tr("nbody_report.inclination_out_of_reach", i=target_inclination, reached=e.inclination))
    ev.groups += _encounter_groups(e, fb, clock.vs_plan, target_inclination)
    if e.number or last is not None:
        ev.groups.append(flyby_speed_group(fb))
    ev.notes.append(tr(NODES_NOTE, body=body_name(e.body)))
    return ev


SUN_MU = 1.32712440018e20   # [m³/s²] μ☉ of the osculating orbit around the Sun (as frames.helio_orbit)


def final_orbit_event(udp, traj, res, clock):
    """Target "sun_orbit": the orbit around the Sun after the last flyby at its first perihelion (after the burn at
    aphelion, if any), from the n-body flight; None without one (the last flyby missed, or an older result)."""
    final = res.final_orbit
    if not final:
        return None
    cfg = udp.config
    r, v = np.asarray(final["r"], dtype=float), np.asarray(final["v"], dtype=float)
    o = apoapsis_burn(r, v, SUN_MU, cfg.target_perihelion, frames.pole_icrf("sun"), cfg.target_sun_inclination)
    h = frames.icrf_to_ecliptic(np.cross(r, v))
    i_ecl = math.degrees(math.acos(np.clip(h[2] / np.linalg.norm(h), -1.0, 1.0)))
    pe = float(np.linalg.norm(r)) if final["perihelion"] else o.pe
    ev = Event("arrival", tr("report.final_orbit_title"), clock.event_time(final["t"]))
    if final["perihelion"]:
        ev.highlight = [tr("nbody_report.first_perihelion_date", date=clock.pe_date(final["t"]))]
    rows = final_orbit_rows(pe, o.ap, o.period, o.inclination, i_ecl, cfg.target_perihelion,
                            cfg.target_sun_inclination)
    if clock.vs_plan and traj is not None and traj.v_final is not None:
        plan = udp.final_orbit(traj)
        rows.append(Row(tr("nbody_report.final_orbit_conic"),
                        tr("nbody_report.final_orbit_conic_value", pe=fmt_perihelion(plan.pe_after),
                           i=plan.inclination_after), aux=True))
    if o.bound and o.dv >= 0.05:
        rows.append(Row(tr("nbody_report.final_burn_missing"), f"{o.dv:.1f} m/s", aux=True))
    ev.groups.append(Group((tr("report.final_orbit_frame"), tr("nbody_report.principia_heliocentric_orbit_analysis")),
                           rows))
    ev.notes.append(tr("nbody_report.final_orbit_note") if final["perihelion"]
                    else tr("nbody_report.final_orbit_unbound"))
    return ev


# --- the result flown in Principia's flight planner (saved checks, ``nbody_store.load_check``) ----------------------

def fmt_tolerance(tol):
    """Tolerance [m] as Principia's planner names it ("1 µm", "1 mm", "1 m")."""
    for unit, scale in (("km", 1e3), ("m", 1.0), ("cm", 1e-2), ("mm", 1e-3), ("µm", 1e-6), ("nm", 1e-9)):
        if tol >= scale * (1 - 1e-9):
            return f"{tol / scale:g} {unit}"
    return f"{tol:g} m"


def check_line(check):
    """Report sentence on the check in Principia's flight planner, or None without one."""
    if not check:
        return None
    from hermes.nbody.library_cache import version_name
    line = tr("nbody_report.principia_check_line", version=version_name(check["principia"]),
              tolerance=fmt_tolerance(check["tolerance_m"]),
              n=sum(1 for m in check["maneuvers"] if m["t_start"] is not None))
    if check["rejected"]:
        r = check["rejected"][0]
        line += " " + tr("nbody_report.principia_check_rejected", name=r["name"], message=r["message"])
    elif not check["complete"]:
        line += " " + tr("nbody_report.principia_check_incomplete", end=fmt_date(tt_to_utc(check["actual_end"])),
                         message=check["status"]["message"] or "-")
    return line


def check_maneuver_group(check, m, clock):
    """Group with the burn as Principia's planner computed it (finite burns: start and duration) and the state at its
    start reached from the previous burn's, or None."""
    if not check:
        return None
    c = next((x for x in check["maneuvers"] if x["kind"] == m.kind and abs(x["hermes_t"] - m.t) < 1e-9), None)
    if c is None:
        return None
    rows = []
    if m.finite and c["duration"] is not None:
        rows.append(Row(tr("nbody_report.principia_burn"),
                        tr("nbody_report.principia_burn_value", start=clock.precise(c["t_start"]),
                           dt=(c["t_start"] - m.t_start) * DAY, duration=c["duration"], dd=c["duration"] - m.duration)))
    if c.get("leg_dr") is not None:
        rows.append(Row(tr("nbody_report.principia_leg_state"),
                        tr("nbody_report.principia_leg_state_value", dr=fmt_km(c["leg_dr"]), dv=c["leg_dv"])))
    return Group(None, rows) if rows else None


def check_encounter_group(check, e, clock):
    """Group with the periapsis of Principia's flight plan against Hermes' (from the previous burn's state and the
    whole plan from the start), or None without a check."""
    if not check:
        return None
    c = next((x for x in check["encounters"] if x["number"] == e.number and x["body"] == e.body), None)
    if c is None:
        return None
    radius = body_radius(e.body)
    rows = []
    for label, t, rp, shown in ((tr("nbody_report.principia_pe_leg"), c.get("leg_t_pe"), c.get("leg_rp"),
                                 c.get("leg")),
                                (tr("nbody_report.principia_pe_whole"), c["t_pe"], c["rp"], True)):
        if not shown:
            continue
        if t is None:
            rows.append(Row(label, tr("nbody_report.principia_pe_missing"), bold=True))
        else:
            rows.append(Row(label, tr("nbody_report.principia_pe_value", date=clock.pe_date(t), dt=(t - e.t_pe) * DAY,
                                      alt=fmt_km(rp - radius), d=(rp - e.rp) / 1000.0)))
    return Group(None, rows)


def add_check(ev, group):
    if group is not None:
        ev.groups.append(group)


def add_resonance(ev, leg):
    """Resonant orbit of the leg starting at this point (from the planet back to itself)."""
    res = leg.resonance
    if res is None:
        return
    ev.groups.append(Group("helio", [(tr("nbody_report.resonant_orbit_next_encounter"), resonance_text(res, leg.origin))],
                           aux=True))
    ev.notes.append(tr("nbody_report.revolutions_time_period_keplerian_orbit", body=body_name(leg.origin)))


FRENET_NOTE = N_("nbody_report.frenet_components_tangent_normal")


def budget_kind(m):
    """Colour of a Δv budget row (html_report.KIND), as for the same maneuver in the conic report."""
    return {"escape": "start", "pe_burn": "flyby", "arrival": "arrival"}.get(m.kind, "dsm")


def with_escape_total(res):
    """Second TOTAL row when the launcher provides the escape (left out of the TOTAL): including the escape burn."""
    escape = next((m for m in res.maneuvers if m.kind == "escape"), None)
    if res.include_departure_burn or escape is None:
        return []
    return [(tr("nbody_report.total_with_escape_burn"), res.total_dv + escape.dv_norm)]


def budget_notes(m, res):
    """Notes for a Δv budget entry: gravity losses, escape from the rocket, RCS."""
    note = []
    if m.finite and m.dv_impulse is not None:
        note.append(tr("nbody_report.gravity_losses_dv", dv=m.dv_norm - m.dv_impulse))
    if m.kind == "escape" and not res.include_departure_burn:
        note.append(tr("common.not_included_provided_launcher"))
    if m.engine == "rcs":
        note.append("RCS")
    return note


def result_summary(res):
    """(value, emphasis) of the summary's result row."""
    if res.converged:
        return tr("nbody_report.summary_result_hit"), "key"
    return tr("nbody_report.summary_result_not_hit"), "warn"


def result_line(res):
    return (tr("nbody_report.result_all_targets_hit_miss") if res.converged
            else tr("nbody_report.result_not_all_targets_hit"))


def _burn_headline(m, when):
    """The maneuver's most important line in parts (each in its own colour): name, instant (start of
    a finite maneuver), duration, Δv. when(t) - parts with the instant [MJD2000 TT] (date, time since start)."""
    name = maneuver_name(m.name, short=True).upper()
    if not m.finite:
        return [Part("name", name), *when(m.t), Part("dv", f"Δv {m.dv_norm:.3f} m/s")]
    return ([Part("name", name), Part("text", tr("nbody_report.start")), *when(m.t_start),
             Part("duration", tr("nbody_report.duration_s", s=fmt_seconds(m.duration))),
             Part("dv", f"Δv {m.dv_norm:.3f} m/s")]
            + ([Part("text", tr("nbody_report.with_rcs_thrusters"))] if m.engine == "rcs" else []))


def _miss_row(m):
    return Row(tr("nbody_report.miss_next_target"), fmt_km(m.miss) + ("" if m.converged else tr("common.not_converged")),
               aux=m.converged)


# --- recomputation from the state measured in the game ------------------------------------------------

# Frames (name, Principia description) - translation keys (frame_text.frame_info translates on display).
STATE_FRAME = (N_("nbody_report.barycentric_equatorial_icrf_relative"),
               N_("nbody_report.principia_no_body_positions"))


ROTATION_FRAME = (N_("nbody_report.body_rotation_game_hermes_angle"),
                  N_("nbody_report.principia_does_not_show_body"))


HELIO_STATE_FRAME = (N_("nbody_report.heliocentric_icrf_axes_centred_sun"),
                     N_("nbody_report.principia_heliocentric_non_rotating"))


def _elements_frame(ref):
    name = body_name(ref)
    if ref == "sun":
        return (tr("nbody_report.sun_s_equator_rotation_axis"),
                tr("nbody_report.principia_heliocentric_orbit_analysis"))
    return (tr("nbody_report.equatorial_body_rotation_axis_from", body=name),
            tr("nbody_report.principia_orbit_analysis_body_centred", body=name))


def state_event(res, ms, t_start_game):
    """First report event: the measured state, its orbit, calibration and ephemeris comparison."""
    from hermes.principia import config as principia_cfg
    from hermes.game.ksp_state import (CALIB_BODIES, CALIB_WARN_DEG, CHECK_BODIES, WARN_KM, WARN_KM_OTHER, body_basis,
                                       calibration_summary, osculating, velocity_fix_summary)

    system = principia_cfg.load_system(res.source)
    mu = system.body(ms.ref.capitalize()).mu
    el = osculating(ms.r, ms.v, mu, body_basis(system, ms.ref))
    radius = ms.ref_radius or (body_radius(ms.ref) if ms.ref in CATALOG else None)
    when = fmt_game_date(ms.t) + (f",  {fmt_met(ms.met)}" if ms.met is not None else "")
    ev = Event("state", tr("nbody_report.measured_state_body", body=body_name(ms.ref)), ms.t,
               highlight=[tr("nbody_report.measurement_date", date=when)])
    dist = float(np.linalg.norm(ms.r))
    rows = [(tr("nbody_report.distance_from_centre"), fmt_km(dist) if dist < 1e9 else frame_text.fmt_distance(dist)),
            (tr("nbody_report.speed"), f"{np.linalg.norm(ms.v):.2f} m/s")]
    if radius:
        from hermes.nbody.ephemeris import game_radius
        from_game = ms.ref_radius or (ms.ref in CATALOG and game_radius(ms.ref) is not None)
        rows.insert(1, (tr("nbody_report.altitude"), fmt_km(dist - radius) + (tr("nbody_report.radius_from_game") if from_game else
                                                               tr("nbody_report.radius_from_hermes_catalogue"))))
    ev.groups.append(Group(HELIO_STATE_FRAME if ms.ref == "sun" else frame_text.body_nonrotating(body_name(ms.ref)), rows))
    alt = (lambda x: fmt_km(x - radius)) if radius else fmt_km
    orbit = [(tr("nbody_report.periapsis_apoapsis_altitude") if radius else tr("nbody_report.periapsis_apoapsis_from_centre"),
              f"{alt(el.pe)} / {alt(el.ap) if el.ap else tr("common.open_orbit")}"),
             (tr("nbody_report.eccentricity"), f"{el.e:.6f}"),
             (tr("common.inclination"), f"{el.i:.3f}°"), ("LAN", f"{el.lan:.3f}°"),
             (tr("common.argument_periapsis"), f"{el.argp:.3f}°"), (tr("nbody_report.true_anomaly"), f"{el.nu:.3f}°")]
    if el.period:
        orbit.append((tr("common.period"), fmt_duration(el.period / 86400.0) + f" ({el.period:.1f} s)"))
    ev.groups.append(Group(_elements_frame(ms.ref), orbit))
    info = [(tr("nbody_report.source"), source_text(ms.source) + (tr("nbody_report.vessel_name", name=ms.vessel) if ms.vessel else "")),
            (tr("nbody_report.mass"), f"{ms.mass:,.1f} kg".replace(",", " ") if ms.mass else tr("common.from_mission_configuration"))]
    calib = calibration_summary(ms)
    if calib:
        info.append((tr("nbody_report.axes_game_icrf"), calib + (tr("nbody_report.different_game_epoch_or_different")
                                                     if ms.calib_deg > CALIB_WARN_DEG else "")))
    fix = velocity_fix_summary(ms)
    if fix:
        info.append((tr("nbody_report.velocity_from_krpc"), fix))
    if t_start_game is not None:
        info.append((tr("nbody_report.mission_launch_from_met"), fmt_game_date(t_start_game)))
    ev.groups.append(Group(None, info))
    if ms.checks:
        checks = sorted(ms.checks, key=lambda c: (c.name not in CHECK_BODIES,
                                                  CHECK_BODIES.index(c.name) if c.name in CHECK_BODIES else c.distance))
        ev.groups.append(Group(STATE_FRAME, aux=True, rows=[
            (tr("nbody_report.body_hermes_game", body=body_name(c.name.lower())),
             tr("nbody_report.dr_km_dv_m_s", dr=c.dr / 1e3, dv=c.dv, angle=c.angle)
             .replace(",", " ") + tr("nbody_report.distance_distance", distance=frame_text.fmt_distance(c.distance, compact=True))
             + (tr("nbody_report.axis_calibration") if c.calib else tr("nbody_report.excluded_from_calibration") if c.name in CALIB_BODIES
                else "")
             + ("  ⚠" if c.warn else ""))
            for c in checks]))
        if any(c.warn for c in checks):
            ev.notes.append(tr("nbody_report.ephemeris_divergence_larger_than_moon",
                               moon=WARN_KM['Moon'], other=WARN_KM_OTHER))
        ev.notes.append(tr("nbody_report.hermes_computes_body_motion_principia"))
    if ms.rotations:
        ev.groups.append(Group(ROTATION_FRAME, aux=True, rows=[
            (f"{body_name(c.name.lower())}", tr("nbody_report.prime_meridian_angle_deg_s",
                                         angle=c.angle, s=c.seconds, pole=c.pole))
            for c in ms.rotations]))
        ev.notes.append(tr("nbody_report.body_rotation_positive_angle_game"))
    unc = (res.resumed_from or {}).get("uncorrected")
    if unc:
        ev.notes.append(tr("nbody_report.check_without_correction_target_missed", target=target_text(unc['target']),
                           miss=fmt_km(unc['miss'])))
    return ev


# --- parts shared by the two reports (nbody_plan.build_nbody_plan, build_resume_plan) ------------------------

def budget_row(m, res, before=(), after=()):
    """Δv budget row of a maneuver: its name, Δv, the notes (``before``, the budget notes, ``after``) and colour."""
    return maneuver_name(m.name), m.dv_norm, ", ".join([*before, *budget_notes(m, res), *after]), budget_kind(m)


def summary_rows(udp, res, own=(), resume=False):
    """Key facts of the computation under the budget: the target, the result, the report's own rows, the settings
    and the computation time."""
    return [(tr("common.summary_target"), target_summary(udp.config), "key"),
            (tr("nbody_report.summary_result"), *result_summary(res)),
            *own,
            *settings_summary(udp, res, resume=resume),
            (tr("nbody_report.summary_computation"), fmt_runtime(res.elapsed), "key")]


def burn_conventions(res):
    """Conventions of both reports: the frames of the values, the burns, RCS and the Frenet components (empty
    lines left out by the report)."""
    return [tr("common.each_group_values_states_its"), burns_line(res), rcs_convention(res), tr(FRENET_NOTE)]


@dataclass
class Timeline:
    """What the maneuver and encounter events of a report share: the clock, the planner offsets, the Principia
    check (or None), the capture burn, the lowest flyby periapsis [planet radii], the target inclination and the
    last flyby of a "sun_orbit" target (its leg index, or None)."""
    clock: object
    offsets: dict
    check: object
    capture: object
    rp_min_ratio: float
    target_inclination: object
    last: object

    def events(self, maneuvers, encounters, on_maneuver, flyby, on_encounter):
        """Events of the maneuvers and encounters in time order, each with its Principia check group; the report adds
        its own groups: on_maneuver(ev, m), and on_encounter(ev, e, fb) with fb = flyby(e) (the encounter as a
        flyby, ``nbody_scene.flyby_from_encounter``)."""
        events = []
        for typ, _t, obj in sorted_items(maneuvers, encounters):
            if typ == "m":
                ev = maneuver_event(obj, self.clock, self.offsets)
                add_check(ev, check_maneuver_group(self.check, obj, self.clock))
                on_maneuver(ev, obj)
            else:
                fb = flyby(obj)
                ev = encounter_event(obj, fb, self.clock, self.capture, self.offsets, self.rp_min_ratio,
                                     self.target_inclination, self.last)
                add_check(ev, check_encounter_group(self.check, obj, self.clock))
                on_encounter(ev, obj, fb)
            events.append(ev)
        return events
