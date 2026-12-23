"""Mission plan as data: events, values and reference frames.

A single source for the text and HTML reports. Each group of values is assigned a
reference frame (hermes.astro.frames.FRAMES), so it is clear in which Principia
view to compare the numbers.
"""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pykep as pk

from hermes.astro import frames
from hermes.astro.bodies import EPHEMERIDES, LEG_FRAMES, body_name
from hermes.astro.final_orbit import R_SUN, time_to_apsis
from hermes.conic.analysis import resonance
from hermes.mission.config import TARGET_TYPES
from hermes.astro.formulas import angle_deg, hyperbola_time, soi_radius
from hermes.i18n.fmt import fmt_date, fmt_duration, fmt_num, fmt_offset, fmt_span
from hermes.astro.frames import frenet_components, ksp_components
from hermes.i18n import N_, tr
from hermes.report import frame_text


class Row(NamedTuple):
    label: str
    value: str
    aux: bool = False          # value computed but not useful in KSP (in the window: right column, diagnostics)
    bold: bool | str = False   # the most important values: True - the leading value bold, text - this leading part


class Part(NamedTuple):
    """Part of a highlighted event line, each in its own color."""
    kind: str                  # "name", "date", "met", "duration", "dv", "text"
    text: str


@dataclass
class Group:
    frame: str | None          # frames.FRAMES key or None (values independent of the frame)
    rows: list                 # [Row or (label, value[, aux[, bold]]), ...]
    aux: bool = False          # the whole group is diagnostic

    def __post_init__(self):
        self.rows = [row if isinstance(row, Row) else Row(*row) for row in self.rows]
        if self.aux:
            self.rows = [row._replace(aux=True) for row in self.rows]


@dataclass
class Event:
    kind: str                  # "start", "dsm", "flyby", "coast", "arrival"
    title: str
    t: float | None = None     # MJD2000
    dv: float | None = None    # maneuver burn [m/s]; None = not a maneuver
    since_prev: tuple | None = None   # (days, name of the previous maneuver)
    since_start: float | None = None  # days since the escape burn (start of the journey)
    since_point: float | None = None  # days since the previous point with a time
    since_assist: tuple | None = None # (days, name of the previous flyby); flybys only
    maneuver_no: int | None = None    # maneuver number in order of execution
    # The most important lines (maneuver time): text or a list of Parts (parts in separate colors).
    highlight: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    # Frames to choose from for the maneuver components: [BurnFrame, ...] (the first is the default).
    burn_frames: list = field(default_factory=list)
    date: str | None = None    # date for the timeline instead of Plan.date(t) (maneuvers: with tenths of a second)


@dataclass
class BurnFrame:
    label: str                 # short name on the button
    frame: object              # frames.FRAMES key or a (name, Principia description) pair
    tangent: float
    normal: float
    binormal: float
    extra: list = field(default_factory=list)   # [Row or (label, value[, aux[, bold]]), ...]

    def __post_init__(self):
        self.extra = [row if isinstance(row, Row) else Row(*row) for row in self.extra]


@dataclass
class Plan:
    name: str
    route: str
    headline: list             # [(label, date, highlight)] - highlighted burn time (>>>)
    info: list                 # mission sentences
    budget: list               # [(label, m/s, note[, kind])] - kind: row colour (html_report.KIND)
    totals: list               # [(label, m/s[, note])]
    conventions: list
    events: list
    clock: str = "utc"         # event dates: "utc" (t in MJD2000 UTC) or "game" (game time, t in MJD2000 TT)
    # Key facts of the computation shown under the budget instead of the ``info`` sentences under the key dates:
    # [(label, value[, emphasis])], emphasis: "key" (bold) or "warn" (bold, warning colour).
    summary: list = field(default_factory=list)
    details: list = field(default_factory=list)   # n-body report: the ``info`` sentences left out of the summary
    start_label: str | None = None   # header of the time since the start (default: from launch / MET)

    def date(self, t):
        from hermes.i18n.fmt import fmt_game_date
        return fmt_game_date(t) if self.clock == "game" else fmt_date(t)

    def event_date(self, ev):
        return ev.date or (self.date(ev.t) if ev.t is not None else "")

    @property
    def date_header(self):
        return tr("report.game_date") if self.clock == "game" else tr("report.date_utc")

    @property
    def since_start_label(self):
        if self.start_label:
            return self.start_label
        return tr("report.from_launch_met") if self.clock == "game" else tr("report.from_launch")


def fill_times(events, t_start):
    """Timeline event times: since the start of the journey (t_start [MJD2000]; None = unknown), since the
    previous point with a time, since the previous maneuver, since the previous assist, and maneuver numbers.

    An already set since_prev (the conic-model plan names maneuvers its own way) is kept; the remaining
    maneuvers get the time since the previous maneuver and its name (title without the parenthesized suffix)."""
    prev_t, prev_man, prev_assist, n_man = None, None, None, 0
    for ev in events:
        if ev.kind == "flyby":
            if prev_assist:
                ev.since_assist = (ev.t - prev_assist.t, prev_assist.title.split(" (")[0])
            prev_assist = ev
        if ev.t is None:
            continue
        ev.since_start = None if t_start is None else ev.t - t_start
        ev.since_point = None if prev_t is None else ev.t - prev_t
        prev_t = ev.t
        if ev.dv is not None:
            n_man += 1
            ev.maneuver_no = n_man
            if ev.since_prev is None and prev_man is not None:
                ev.since_prev = (ev.t - prev_man.t, prev_man.title.split(" (")[0])
            prev_man = ev


def _hyperbola_time(vinf, rp, mu, r):
    """Time of flight along the hyperbola from periapsis to radius r [s]."""
    return hyperbola_time(mu / vinf**2, 1 + rp * vinf**2 / mu, mu, r)


def dsm_burn_frames(udp, leg_index, leg):
    """DSM components in the frames in which a maneuver can be planned in Principia.

    Returns ([BurnFrame, ...], RA/DEC direction): heliocentric and non-rotating frames
    attached to the leg's departure and target planets.
    """
    mu_sun = pk.MU_SUN
    dv = leg.v_dsm_after - leg.v_dsm_before
    r, v = np.asarray(leg.r_dsm, dtype=float), np.asarray(leg.v_dsm_before, dtype=float)

    def g(mu, rr):
        return -mu * rr / np.linalg.norm(rr) ** 3

    # Heliocentric: for Keplerian motion normal = −radial, binormal = KSP normal (r × v).
    t, n, b = frenet_components(v, g(mu_sun, r), dv)
    pro, nor, rad = ksp_components(r, v, dv)
    out = [BurnFrame(tr("common.heliocentric"), "helio", t, n, b, [
        (tr("common.ksp_terms"), f"prograde {pro:+.1f}, normal {nor:+.1f}, radial {rad:+.1f} m/s")])]

    # Planet frames (as in Principia):
    #  * <planet>-centred inertial: origin at the planet, fixed axes; velocity and path curvature
    #    relative to the planet (the Sun acts differentially on the probe and the planet, the planet
    #    attracts the probe);
    #  * <planet>–Sun orbit: same origin, axes rotate with the angular rate ω of the Sun-planet
    #    line, so the frame velocity plus Coriolis and centrifugal forces come in.
    #    Frenet components do not depend on the axis orientation, only on ω. Origin at the planet, not
    #    at the barycenter (the difference matters in practice only for Jupiter).
    seen = set()
    for k in (leg_index, leg_index + 1):
        key = udp.names[k]
        if key in seen:
            continue
        seen.add(key)
        body = udp.planets[k]
        rb, vb = (np.asarray(x, dtype=float) for x in body.eph_mjd(leg.t_dsm))
        r_rel, v_rel = r - rb, v - vb
        a_rel = g(mu_sun, r) - g(mu_sun, rb) + g(body.mu_self, r_rel)
        info = [Row(tr("common.distance_from_planet"), tr("common.mkm_million_km", mkm=np.linalg.norm(r_rel) / 1e9), aux=True)]
        t, n, b = frenet_components(v_rel, a_rel, dv)
        out.append(BurnFrame(f"{body_name(key)} inertial", frame_text.body_nonrotating(body_name(key)), t, n, b,
                             info + [Row(tr("report.speed_relative_planet"), f"{np.linalg.norm(v_rel):.1f} m/s", aux=True)]))
        omega = np.cross(rb, vb) / (rb @ rb)
        v_rot = v_rel - np.cross(omega, r_rel)
        a_rot = a_rel - 2 * np.cross(omega, v_rot) - np.cross(omega, np.cross(omega, r_rel))
        t, n, b = frenet_components(v_rot, a_rot, dv)
        out.append(BurnFrame(f"{body_name(key)}–Sun orbit", frame_text.body_sun_orbit(body_name(key)), t, n, b,
                             info + [Row(tr("common.speed_frame"), f"{np.linalg.norm(v_rot):.1f} m/s", aux=True)]))

    d = frames.ecliptic_to_icrf(dv) / np.linalg.norm(dv)
    ra = math.degrees(math.atan2(d[1], d[0])) % 360.0
    dec = math.degrees(math.asin(np.clip(d[2], -1, 1)))
    sky = Group("icrf", [(tr("common.burn_direction_fixed_orientation"),
                          tr("common.ra_ra_deg_dec_dec",
                             ra=ra, dec=dec))], aux=True)
    return out, sky


def helio_orbit_points(udp, traj):
    """Heliocentric orbit after each point: [(name, leg index, HelioOrbit)].

    The same points and names as in the report (DSMs numbered sequentially)."""
    out = [(tr("common.launch_body", body=body_name(udp.names[0])), 0,
            frames.helio_orbit(traj.legs[0].r_start, traj.legs[0].v_out))]
    dsm_no = 0
    for i, leg in enumerate(traj.legs):
        if i > 0:
            out.append((tr("report.flyby_n_body", n=i, body=body_name(leg.origin)), i,
                        frames.helio_orbit(leg.r_start, leg.v_out)))
        if leg.dsm:
            dsm_no += 1
            out.append((f"DSM {dsm_no}", i, frames.helio_orbit(leg.r_dsm, leg.v_dsm_after)))
    if udp.target_type == "sun_orbit":
        out.append((tr("report.flyby_n_body", n=len(traj.legs), body=body_name(udp.names[-1])), len(traj.legs) - 1,
                    frames.helio_orbit(traj.r_arrival_planet, traj.v_final)))
    else:
        out.append((tr("common.arrival_body", body=body_name(udp.names[-1])), len(traj.legs) - 1,
                    frames.helio_orbit(traj.r_arrival_planet, traj.legs[-1].v_arrival)))
    return out


def resonance_text(res, body):
    """Resonance of a leg (hermes.conic.analysis.Resonance) for the report: revolutions and the ratio."""
    return tr("report.probe_craft_revolutions_body_planet",
              craft=res.craft, body=body_name(body), planet=res.planet, k=res.ratio.numerator,
              n=res.ratio.denominator)


def angle_to_prograde_text(dep):
    return tr("report.angle_deg_from_burn_point", angle=dep.angle_to_prograde, body=body_name(dep.body))


ANGLE_TO_PROGRADE_NOTE = N_(   # translation key
    "report.angle_prograde_shown_ker_mechjeb")


def sun_orbit_group(r, v, when=N_("report.after_point")):
    """Heliocentric orbit (ap/pe, period, inclination to the Sun's equator and to the ecliptic)."""
    return helio_group(frames.helio_orbit(r, v), when)


def flyby_speed_group(fb):
    """Heliocentric velocity change by a flyby and the speed relative to the Sun before / after it (auxiliary)."""
    rows = [Row(tr("common.flyby_assist_dv"), f"{fb.assist_dv:.1f} m/s", aux=True)]
    if fb.v_sun_free is not None:
        rows.append(Row(tr("common.flyby_total_dv"), f"{fb.total_dv:.1f} m/s", aux=True))
        rows.append(Row(tr("common.speed_relative_sun"),
                        tr("common.sun_speed_powered", before=fb.v_sun_in, free=fb.v_sun_free, after=fb.v_sun_out,
                           change=fb.v_sun_out - fb.v_sun_in), aux=True))
    else:
        rows.append(Row(tr("common.speed_relative_sun"),
                        tr("common.sun_speed_change", before=fb.v_sun_in, after=fb.v_sun_out,
                           change=fb.v_sun_out - fb.v_sun_in), aux=True))
    return Group("helio", rows, aux=True)


def helio_group(o, when=N_("report.after_point")):
    """Like sun_orbit_group, for a ready-made orbit (frames.HelioOrbit). when - a Polish translation key
    (e.g. N_("przed przylotem")) or a ready-made text."""
    ap, pe = frame_text.helio_orbit_text(o)
    rows = [(tr("report.apoapsis"), ap), (tr("report.periapsis"), pe)]
    if o.period:
        rows.append((tr("common.period"), f"{o.period / 86400:.1f} d"))
    rows += [(tr("report.inclination_sun_s_equator"), f"{o.i_sun:.2f}°"),
             Row(tr("report.inclination_j2000_ecliptic"), f"{o.i_ecliptic:.2f}°", aux=True)]
    principia = tr(frames.FRAMES["sun_orbit"][1])
    return Group((tr("report.orbit_around_sun_when", when=tr(when)), principia), rows)


class _Since:
    """Time since the previous burn (``Event.since_prev``); remembers the last burn passed to it."""

    def __init__(self, t, name):
        self.t, self.name = t, name

    def __call__(self, t, name):
        d = t - self.t
        prev = self.name
        self.t, self.name = t, name
        return d, prev


def _dsm_numbers(legs):
    """DSMs numbered sequentially (regardless of the leg number): {leg number: DSM number}."""
    dsm_number = {}
    for i, leg in enumerate(legs, 1):
        if leg.dsm:
            dsm_number[i] = len(dsm_number) + 1
    return dsm_number


def _budget(udp, traj, dsm_number):
    """Δv budget: (budget rows, totals). Rows (label, m/s, note, kind) - kind as in html_report.KIND (row colour);
    rows with a zero impulse are left out. Totals (label, m/s, note)."""
    legs = traj.legs
    arrival_label = {"orbit": tr("report.capture_into_target_orbit"), "rendezvous": tr("report.matching_target_s_velocity"),
                     "flyby": tr("report.exceeding_flyby_vinf_limit"),
                     "sun_orbit": tr("report.final_burn_budget")}[udp.target_type]
    budget = [(tr("report.escape_from_alt_km_parking", alt=udp.departure_alt / 1000), traj.departure_dv,
               tr("report.included") if udp.include_departure_burn else tr("common.not_included_provided_launcher"),
               "start")]
    if traj.launch_excess_dv > 0:
        budget.append((tr("report.which_beyond_launcher_s_capability"), traj.launch_excess_dv,
                       tr("report.probe_pays_in_total_notes"), "start"))
    for i, leg in enumerate(legs, 1):
        route = f"{body_name(leg.origin)} → {body_name(leg.target)}"
        if leg.dsm and leg.flyby_powered:
            budget.append((tr("report.powered_flyby_body_leg_i", body=body_name(leg.origin), i=i), leg.flyby_dv,
                           tr("report.burn_pe"), "flyby"))
        if leg.dsm:
            budget.append((tr("common.dsm_k_leg_i_route", k=dsm_number[i], i=i, route=route), leg.dsm_dv, "", "dsm"))
        elif i > 1 and leg.flyby_free:
            budget.append((tr("report.free_flyby_body_leg_i", body=body_name(leg.origin), i=i),
                           leg.flyby_dv, tr("report.vinf_mismatch_corrected_w_objective",
                                            w=udp.FREE_WEIGHT), "flyby"))
        elif i > 1:
            budget.append((tr("report.flyby_body_leg_i_without", body=body_name(leg.origin), i=i), leg.flyby_dv, "",
                           "flyby"))
    budget.append((arrival_label, traj.arrival_dv, "", "arrival"))
    encounters = [i for i, leg in enumerate(legs, 1) if leg.encounter_dv > 0]
    if encounters:
        budget.append((tr("report.mid_leg_encounters_budget"), sum(leg.encounter_dv for leg in legs),
                       tr("report.mid_leg_encounters_budget_note", legs=", ".join(map(str, encounters)))))
    budget = [row for row in budget if round(row[1], 1) != 0.0]
    total = traj.total_dv - traj.launch_excess_dv
    return budget, [(tr("report.total_objective_function"), total,
                     total_note(udp.include_departure_burn, traj.launch_excess_dv, total + traj.departure_dv))]


def target_summary(cfg):
    """Target type for the summary; for "sun_orbit" with the target perihelion and inclination."""
    text = tr(TARGET_TYPES[cfg.target_type])
    if cfg.target_type != "sun_orbit":
        return text
    text += ": " + tr("report.target_perihelion_summary", rsun=cfg.target_perihelion_rsun)
    if cfg.target_sun_inclination is not None:
        text += ", " + tr("report.target_inclination_summary", i=cfg.target_sun_inclination)
    return text


def total_note(include_departure_burn, launch_excess, with_escape):
    """Note of a TOTAL row when the escape is provided by the launcher: the probe's part of the escape burn
    (in the objective function, left out of the TOTAL) and the total including the whole escape burn."""
    if include_departure_burn:
        return ""
    parts = [tr("report.plus_beyond_launcher", dv=launch_excess)] if launch_excess > 0 else []
    return "; ".join(parts + [tr("report.including_escape_burn", dv=with_escape)])


def _departure_event(udp, traj, dep):
    """Escape burn from the parking orbit."""
    legs = traj.legs
    t0 = legs[0].t_start
    origin = udp.planets[0]
    r_park = origin.radius + udp.departure_alt
    vinf_vec = legs[0].v_out - legs[0].v_planet_start
    earth = udp.names[0] == "earth"
    start = Event("start", tr("report.launch_body", body=body_name(udp.names[0])), dep.t_burn, traj.departure_dv,
                  highlight=[[Part("name", tr("report.escape_burn")), Part("date", fmt_date(dep.t_burn)),
                              Part("dv", f"Δv {traj.departure_dv:.1f} m/s")]])
    start.groups.append(Group("icrf" if earth else "body", [
        Row(tr("common.parking_orbit"), tr("common.circular_alt_km_v_v", alt=udp.departure_alt / 1000,
                                         v=math.sqrt(origin.mu_self / r_park)), bold=True),
        Row(tr("common.inclination"), tr("report.i_deg_minimum_departure", i=dep.inclination)
            if dep.min_inclination is None
            else tr("report.i_deg_settings_minimum", i=dep.inclination, smallest=abs(dep.angle_b)), bold=True),
        Row("LAN", f"{dep.lan:.1f}°" + (tr("common.from_j2000_equinox_like_ra") if earth else ""), bold=True),
        (tr("common.burn_point"), tr("report.u_u_deg_from_ascending", u=dep.u_burn)),
        Row(tr("common.angle_prograde"), angle_to_prograde_text(dep), bold=True),
        Row(tr("common.departure_asymptote_label", label=tr(dep.angle_label)), f"{dep.angle_a:.1f}° / {dep.angle_b:+.1f}°",
            aux=True),
    ]))
    start.groups.append(Group(None, [
        (tr("report.escape_burn_2"), tr("report.dv_m_s_prograde_periapsis", dv=traj.departure_dv)
         + (tr("report.which_dv_m_s_beyond", dv=traj.launch_excess_dv)
            if traj.launch_excess_dv > 0 else "")),
        ("v∞, C3", f"{traj.vinf_launch:.1f} m/s,  {(traj.vinf_launch / 1000) ** 2:.2f} km²/s²"),
        (tr("report.leaving_sphere_influence_r_thousand", r=dep.r_soi / 1e6),
         tr("common.date_span_after_burn", date=fmt_date(t0), span=fmt_duration(dep.t_to_soi / 86400))),
    ]))
    start.groups.append(Group("helio", [
        (tr("common.departure_direction"), tr("common.angle_deg_from_direction_body",
                                   angle=angle_deg(vinf_vec, legs[0].v_planet_start), body=body_name(udp.names[0]))),
    ], aux=True))
    start.groups.append(sun_orbit_group(legs[0].r_start, legs[0].v_out))
    if earth:
        start.notes.append(tr("report.parking_orbit_must_have_inclination",
                              i=abs(dep.angle_b)))
    start.notes.append(tr(ANGLE_TO_PROGRADE_NOTE))
    start.notes.append(tr("report.body_centred_inertial_frame_escape", body=body_name(udp.names[0]),
                          dv=traj.departure_dv))
    return start


def _flyby_event(udp, fb, leg, since):
    """Flyby before leg ``leg`` (fb from ``flyby.flybys``); leg None - the last flyby of the "sun_orbit" target
    (``flyby.final_flyby``, unpowered), whose orbit around the Sun the next events show."""
    from hermes.report.encounter_text import direction_note

    ev = Event("flyby", tr("common.flyby_n_body", n=fb.number or len(udp.names) - 1, body=body_name(fb.body))
               + (tr("report.powered") if fb.powered else tr("report.unpowered")), fb.t_pe)
    t_in = fb.time_to_radius(fb.vinf_in, fb.r_soi)
    t_out = fb.time_to_radius(fb.vinf_out, fb.r_soi)
    ev.highlight = [tr("common.periapsis_date", date=fmt_date(fb.t_pe)),
                    tr("report.sphere_influence_entry_t_exit", t_in=fmt_offset(-t_in),
                       t_out=fmt_offset(t_out))]
    if fb.powered:
        ev.dv = leg.flyby_dv
        ev.since_prev = since(fb.t_pe, tr("report.flyby_body", body=body_name(fb.body)))
    sun = math.degrees(math.acos(np.clip(fb.periapsis @ fb.sun_dir, -1, 1)))
    lead = math.degrees(math.acos(np.clip(fb.periapsis @ fb.body_velocity_dir, -1, 1)))
    rows = [
        Row(tr("common.pe_altitude"), f"{(fb.rp - fb.radius) / 1000:,.0f} km", bold=True),
        Row(tr("common.speed_pe"), f"{fb.v_pe_in:.1f} m/s"
            + (tr("report.v_m_s_after_burn", v=fb.v_pe_out) if fb.powered else ""), bold=True),
        Row(tr("common.inclination"), tr("report.i_deg_motion_direction", i=fb.inclination,
                                 direction=direction_note(fb)), bold=True),
        Row(tr("common.argument_periapsis"), tr("common.w_deg_from_ascending_node", w=fb.arg_periapsis), bold=True),
        (tr("common.pe_over_hemisphere"), hemisphere_text(fb.pe_latitude)),
        (tr("common.side_planet"), planet_side_text(sun, lead)),
    ]
    rows += node_rows(fb)
    ev.groups.append(Group("body", rows))
    ev.notes.append(tr(NODES_NOTE, body=body_name(fb.body)))
    flow = [Row(tr("common.arrival_departure_vinf"), f"{fb.vinf_in:.1f} / {fb.vinf_out:.1f} m/s", aux=True),
            Row(tr("common.trajectory_turn"), f"{fb.turn_angle:.1f}°", aux=True)]
    if fb.powered:
        kind = "prograde" if fb.v_pe_out >= fb.v_pe_in else "retrograde"
        flow.insert(0, (tr("report.burn_pe"), f"{fb.burn_dv:.1f} m/s {kind}"))
        if fb.turn_dv >= 0.1:
            flow.insert(1, (tr("report.additional_vinf_rotation"), tr("report.dv_m_s_outside_sphere", dv=fb.turn_dv)))
            ev.notes.append(tr("report.allowed_periapsis_gravity_body_turns", body=body_name(fb.body), dv=fb.turn_dv))
    ev.groups.append(Group(None, flow))
    ev.groups.append(flyby_speed_group(fb))
    if leg is None:
        return ev
    if leg.flyby_free and leg.flyby_dv < 0.05:
        ev.notes.append(tr("report.free_unpowered_flyby_matched_flyby", body=body_name(leg.target)))
    elif leg.flyby_free:
        ev.notes.append(tr("report.free_unpowered_flyby_arc_body", body=body_name(leg.target),
                           dv=leg.flyby_dv))
    if fb.helio_free is not None:
        ev.groups.append(helio_group(fb.helio_free, N_("common.after_flyby_without_burn_pe")))
        ev.groups.append(sun_orbit_group(leg.r_start, leg.v_out, N_("common.after_burn_pe")))
    else:
        ev.groups.append(sun_orbit_group(leg.r_start, leg.v_out))
    if fb.powered:
        ev.notes.append(tr("report.body_centred_inertial_frame_burn", body=body_name(fb.body),
                           kind="prograde" if fb.v_pe_out >= fb.v_pe_in else "retrograde",
                           sign="+" if fb.v_pe_out >= fb.v_pe_in else "-", dv=fb.burn_dv))
    return ev


def encounter_group(leg, t_launch):
    """Mid-leg encounter of a leg (``Leg.encounter``, conic.encounter) as a group in the body-centred frame, or None
    when the leg has none worth 0.1 m/s. ``t_launch`` - the escape burn [MJD2000], for the time from launch."""
    enc = leg.encounter
    if enc is None or round(leg.encounter_dv, 1) == 0.0:
        return None
    return Group("body", [Row(tr("report.mid_leg_encounter"), tr(
        "report.mid_leg_encounter_value", body=body_name(enc.body), date=fmt_date(enc.t, seconds=True),
        span=fmt_span((enc.t - t_launch) * 86400.0), miss=fmt_num(enc.miss / 1000.0), v=enc.speed,
        dv=leg.encounter_dv), bold=True)])


def _leg_event(udp, i, leg, dsm_number, since, t_launch):
    """Leg i: a DSM event, or a coast event for a leg without a DSM. ``t_launch`` - the escape burn [MJD2000]."""
    route = f"{body_name(leg.origin)} → {body_name(leg.target)}"
    encounter = encounter_group(leg, t_launch)
    res = resonance(udp, i - 1, leg)
    res_rows = [(tr("report.resonant_orbit"), resonance_text(res, leg.origin))] if res else []
    if leg.resonance:
        k_req, n_req = leg.resonance
        res_rows.append((tr("report.required_resonance"), tr("report.k_n_probe_body", k=k_req, n=n_req,
                                                     body=body_name(leg.origin))
                         + ("" if leg.resonance_ok else tr(
                             "report.not_met_no_arc_has", k=k_req))))
    if not leg.dsm:
        return Event("coast", tr("report.leg_i_without_dsm_route", i=i, route=route), groups=[Group(None, [
            (tr("report.coasting"), tr("report.revs_full_revolutions_around_the_sun_tof_d", revs=leg.revs,
                                    tof=leg.tof)),
            (tr("report.arrival_2"), fmt_date(leg.t_end))])] + ([encounter] if encounter else [])
            + ([Group("helio", res_rows, aux=True)] if res_rows else []))
    k = dsm_number[i]
    ev = Event("dsm", tr("common.dsm_k_leg_i_route", k=k, i=i, route=route), leg.t_dsm, leg.dsm_dv,
               since_prev=since(leg.t_dsm, f"DSM {k}"),
               highlight=[[Part("name", f"DSM {k}"), Part("date", fmt_date(leg.t_dsm)),
                           Part("dv", f"Δv {leg.dsm_dv:.1f} m/s")]])
    ev.burn_frames, sky = dsm_burn_frames(udp, i - 1, leg)
    if encounter:
        ev.groups.append(encounter)
    ev.groups.append(sky)
    ev.groups.append(sun_orbit_group(leg.r_dsm, leg.v_dsm_after))
    ev.groups.append(Group("helio", [
        (tr("common.distance_from_sun"), frame_text.fmt_distance(np.linalg.norm(leg.r_dsm))),
        (tr("report.then"), tr("report.revs_full_revolutions_around_sun",
                         revs=leg.revs, date=fmt_date(leg.t_end)[:10], tof=leg.tof)), *res_rows], aux=True))
    if res:
        ev.notes.append(tr("report.revolutions_time_period_keplerian_orbit", body=body_name(leg.origin)))
    ev.notes.append(tr("report.same_burn_has_different_components"))
    if leg.dsm_dv < 5:
        ev.notes.append(tr("report.negligible_burn_can_added_next"))
    return ev


def _arrival_event(udp, traj, since):
    """Arrival: orbit insertion, rendezvous or the final flyby."""
    legs = traj.legs
    target = udp.planets[-1]
    r_soi = soi_radius(float(np.linalg.norm(traj.r_arrival_planet)), target.mu_self, pk.MU_SUN)
    if udp.target_type == "orbit":
        rp, e = udp.target_rp, udp.target_e
        mu_t = target.mu_self
        ra = rp * (1 + e) / (1 - e)
        period_d = 2 * math.pi * math.sqrt(((rp + ra) / 2) ** 3 / mu_t) / 86400
        t_in = _hyperbola_time(traj.vinf_arrival, rp, mu_t, r_soi)
        ev = Event("arrival", tr("report.arrival_orbit_insertion_body", body=body_name(udp.names[-1])), traj.t_arrival,
                   traj.arrival_dv, since_prev=since(traj.t_arrival, tr("common.orbit_insertion")),
                   highlight=[tr("report.braking_burn_pe_date", date=fmt_date(traj.t_arrival)),
                              tr("report.entering_sphere_influence_span_earlier", span=fmt_duration(t_in / 86400))])
        ev.groups.append(Group("body", [
            Row(tr("report.hyperbola_periapsis"), tr("report.alt_km_speed_v_m", alt=(rp - target.radius) / 1000,
                                                v=math.sqrt(traj.vinf_arrival**2 + 2 * mu_t / rp)), bold=True),
            (tr("report.braking_burn"), tr("report.dv_m_s_retrograde_pe", dv=traj.arrival_dv)),
            (tr("common.target_orbit"), tr("common.pe_ap_km_e_e",
                                       pe=(rp - target.radius) / 1000, ap=(ra - target.radius) / 1000, e=e,
                                       period=fmt_duration(period_d)))]))
        ev.groups.append(Group(None, [(tr("common.arrival_vinf"), f"{traj.vinf_arrival:.1f} m/s")]))
        ev.notes.append(tr("report.you_choose_inclination_target_orbit"))
        ev.notes.append(tr("report.body_centred_inertial_frame_braking", body=body_name(udp.names[-1]), dv=traj.arrival_dv))
    elif udp.target_type == "rendezvous":
        ev = Event("arrival", tr("report.rendezvous_body", body=body_name(udp.names[-1])), traj.t_arrival,
                   traj.arrival_dv, since_prev=since(traj.t_arrival, tr("report.rendezvous")),
                   groups=[Group(None, [(tr("common.arrival_vinf"), f"{traj.vinf_arrival:.1f} m/s"),
                                        (tr("report.velocity_matching_burn"), f"{traj.arrival_dv:.1f} m/s")])])
    else:
        limit = tr("report.limit_v_m_s", v=udp.flyby_vinf_max) if udp.flyby_vinf_max > 0 else ""
        ev = Event("arrival", tr("report.final_flyby_body", body=body_name(udp.names[-1])), traj.t_arrival,
                   groups=[Group(None, [(tr("common.arrival_vinf"), f"{traj.vinf_arrival:.1f} m/s{limit}")])])
    ev.groups.append(sun_orbit_group(traj.r_arrival_planet, legs[-1].v_arrival, N_("common.before_arrival")))
    return ev


FINAL_BURN_MIN = 0.05   # [m/s] a burn after the last flyby below this (0.0 in the report) is not shown
# The orbit after the last flyby reaches the target perihelion within this fraction of it and the inclination within
# this many degrees: the n-body flight reaches them only as closely as the burn at aphelion computed from the
# osculating orbit there.
PE_REACHED, INCLINATION_REACHED = 1e-4, 0.01


def fmt_perihelion(m):
    """Distance from the Sun's centre in solar radii, AU and million km, e.g. "9.86 R☉ (0.0459 AU, 6.86 million km)"."""
    return tr("report.perihelion_value", rsun=m / R_SUN, au=m / pk.AU, mkm=m / 1e9)


def final_orbit_rows(pe, ap, period, i_sun, i_ecl, pe_max, i_min):
    """Rows of the orbit around the Sun after the last flyby ("sun_orbit" target): perihelion and inclination to the
    Sun's equator with the targets (bold), aphelion, period and the inclination to the ecliptic (auxiliary)."""
    met = pe <= pe_max * (1 + PE_REACHED)
    rows = [Row(tr("report.perihelion"), fmt_perihelion(pe) + "  " + tr(
                "report.target_perihelion_met" if met else "report.target_perihelion_missed",
                rsun=pe_max / R_SUN), bold=fmt_perihelion(pe)),
            (tr("report.aphelion"), frame_text.fmt_distance(ap) if math.isfinite(ap) else tr("common.open_orbit"))]
    if period:
        rows.append((tr("common.period"), f"{period / 86400:.1f} d"))
    i_text = f"{i_sun:.2f}°"
    if i_min is not None:
        i_text += "  " + tr("report.target_inclination_met" if i_sun >= i_min - INCLINATION_REACHED
                            else "report.target_inclination_missed", i=i_min)
    rows += [Row(tr("report.inclination_sun_s_equator"), i_text, bold=f"{i_sun:.2f}°"),
             Row(tr("report.inclination_j2000_ecliptic"), f"{i_ecl:.2f}°", aux=True)]
    return rows


def _sun_orbit_events(udp, traj, since):
    """Target "sun_orbit": the last flyby, the burn at the next apoapsis when the orbit after it misses the target
    perihelion or inclination, and the orbit around the Sun at its first perihelion (around the last leg's arc centre,
    as in the model)."""
    from hermes.conic.flyby import final_flyby

    events = [_flyby_event(udp, final_flyby(udp, traj), None, since)]
    burn = udp.final_orbit(traj)
    c = udp.center_state(traj.t_arrival, udp.leg_centers[-1])
    r, v = np.asarray(traj.r_arrival_planet) - c[0], np.asarray(traj.v_final) - c[1]
    mu = udp.leg_mu[-1]
    pe_max, i_min = udp.target_perihelion, udp.target_sun_inclination
    name = tr("report.final_burn_name")
    if burn.bound and burn.dv >= FINAL_BURN_MIN:
        t_burn = traj.t_arrival + burn.t_ap / 86400
        ev = Event("arrival", tr("report.final_burn_title"), t_burn, burn.dv, since_prev=since(t_burn, name),
                   highlight=[[Part("name", name), Part("date", fmt_date(t_burn)), Part("dv", f"Δv {burn.dv:.1f} m/s")]])
        g = -mu * burn.r_ap / np.linalg.norm(burn.r_ap) ** 3
        t, n, b = frenet_components(burn.v_ap, g, burn.dv_vec)
        pro, nor, rad = ksp_components(burn.r_ap, burn.v_ap, burn.dv_vec)
        ev.burn_frames = [BurnFrame(tr("common.heliocentric"), "helio", t, n, b, [
            (tr("common.ksp_terms"), f"prograde {pro:+.1f}, normal {nor:+.1f}, radial {rad:+.1f} m/s")])]
        ev.groups.append(Group("sun_orbit", [
            Row(tr("report.perihelion"), tr("report.before_after", before=fmt_perihelion(burn.pe),
                                            after=fmt_perihelion(burn.pe_after)), bold=True),
            Row(tr("report.inclination_sun_s_equator"), tr("report.before_after", before=f"{burn.inclination:.2f}°",
                                                           after=f"{burn.inclination_after:.2f}°"), bold=True),
            (tr("report.final_burn_plane_turn"), f"{burn.turn:.2f}°"),
            (tr("common.distance_from_sun"), frame_text.fmt_distance(burn.ap))]))
        ev.notes.append(tr("report.final_burn_note"))
        events.append(ev)
        r, v = burn.r_ap, burn.v_ap + burn.dv_vec
        t_from = t_burn
    else:
        t_from = traj.t_arrival
    dt = time_to_apsis(r, v, mu, apo=False)
    after = udp.final_burn(r, v)
    i_ecl = math.degrees(math.acos(np.clip(np.cross(r, v)[2] / np.linalg.norm(np.cross(r, v)), -1.0, 1.0)))
    ev = Event("arrival", tr("report.final_orbit_title"), t_from + dt / 86400 if dt is not None else None)
    principia = tr(frames.FRAMES["sun_orbit"][1])
    ev.groups.append(Group((tr("report.final_orbit_frame"), principia),
                           final_orbit_rows(after.pe, after.ap, after.period, after.inclination, i_ecl, pe_max, i_min)))
    if dt is not None:
        ev.highlight = [tr("report.first_perihelion_date", date=fmt_date(ev.t))]
    if udp.leg_centers[-1] != "sun":
        ev.notes.append(tr("report.final_orbit_around_centre", center=tr(LEG_FRAMES[udp.leg_centers[-1]])))
    if not after.bound:
        ev.notes.append(tr("report.final_orbit_unbound", dv=burn.dv))
    events.append(ev)
    return events


def build_plan(udp, traj):
    from hermes.conic.departure import departure
    from hermes.conic.flyby import flybys

    cfg = udp.config
    legs = traj.legs
    t0 = legs[0].t_start
    dep = departure(udp, traj)
    fbs = {fb.leg_index: fb for fb in flybys(udp, traj)}
    dsm_number = _dsm_numbers(legs)
    budget, totals = _budget(udp, traj, dsm_number)

    conventions = [
        tr("common.each_group_values_states_its"),
        tr("report.dsm_burns_prograde_normal_r"),
        tr("report.orbits_around_planets_parking_orbit"),
        tr("report.ephemerides_ephemeris_patched_conics",
           ephemeris=tr(EPHEMERIDES[cfg.ephemeris])),
    ]

    since = _Since(dep.t_burn, tr("report.escape_burn_2"))
    events = [_departure_event(udp, traj, dep)]
    for i, leg in enumerate(legs, 1):
        if i > 1:
            events.append(_flyby_event(udp, fbs[i - 1], leg, since))
        events.append(_leg_event(udp, i, leg, dsm_number, since, dep.t_burn))
    events += _sun_orbit_events(udp, traj, since) if udp.target_type == "sun_orbit" else [_arrival_event(udp, traj, since)]

    fill_times(events, dep.t_burn)

    headline = [(tr("common.escape_burn_launch"), fmt_date(dep.t_burn), True),
                (tr("common.leaving_sphere_influence"), fmt_date(t0)),
                (tr("report.last_flyby") if udp.target_type == "sun_orbit" else tr("common.arrival"),
                 fmt_date(traj.t_arrival))]
    info = [tr("report.flight_days_days_years_years", days=traj.t_arrival - t0,
               years=(traj.t_arrival - t0) / 365.25),
            tr("report.target_target_ephemerides_ephemeris", target=tr(TARGET_TYPES[udp.target_type]),
               ephemeris=tr(EPHEMERIDES[cfg.ephemeris]))]
    # Centre of the Kepler arcs (bodies.leg_centers): the Sun, or the barycentre on the legs listed.
    bary = [f"{body_name(a)} → {body_name(b)}" for a, b, c in zip(udp.names, udp.names[1:], udp.leg_centers)
            if c == "barycenter"]
    arcs = tr("common.sun")
    if bary:
        arcs = tr("body.mixed_sun_inner_legs_barycentre")
        info.append(tr("report.kepler_arcs_around_center", center=arcs))
        info.append(tr("report.legs_around_barycentre_legs", legs=", ".join(bary)))
        arcs += tr("report.summary_arcs_legs", legs=", ".join(bary))
    # Key facts under the budget, as in the n-body report: the flight and the target first (bold), then the model
    # and the main settings.
    summary = [
        (tr("common.summary_flight"), tr("report.summary_flight_value", days=traj.t_arrival - t0,
                                         years=(traj.t_arrival - t0) / 365.25), "key"),
        (tr("common.summary_target"), target_summary(cfg), "key"),
        (tr("form.ephemerides"), tr(EPHEMERIDES[cfg.ephemeris])),
        (tr("form.arc_centre"), arcs),
        (tr("report.summary_escape"), tr("report.summary_escape_counted") if cfg.include_departure_burn
         else tr("report.summary_escape_launcher")),
        (tr("form.parking_orbit"), tr("report.summary_parking_value", alt=cfg.departure_alt_km)),
    ]
    return Plan(cfg.name, " → ".join(body_name(n) for n in udp.names), headline, info, budget, totals,
                conventions, events, summary=summary)


def pe_offset(seconds):
    """Time of a point relative to the periapsis, to the second: "PE − 0 d 01 h 00 min 44 s" / "PE + …"."""
    return f"PE {'−' if seconds < 0 else '+'} {fmt_span(seconds)}"


def node_rows(fb):
    """Flyby AN / DN nodes like Principia's markers: relative to the planet's equator ("<planet>-centred
    inertial" view), in parentheses relative to the planet's orbit around the Sun ("<planet>–Sun orbit" view).
    The node values first (bold), then the time from PE (no date: the markers are compared with PE)."""
    other = {node.ascending: node for node in fb.orbit_nodes()}
    rows = []
    for node in fb.node_crossings():
        label = tr("report.ascending_node") if node.ascending else tr("report.dn_descending_node")
        if node.reached:
            head = tr("report.node_values", angle=node.angle, v=node.v_normal, speed=node.speed)
            value = f"{head}  ({pe_offset(node.t)})"
        else:
            head = value = tr("report.not_flyby_trajectory_beyond_asymptote", angle=node.angle)
        vso = other.get(node.ascending)
        if vso is not None:
            value += tr("report.vso_value", value=(
                tr("report.angle_deg_offset", angle=vso.angle, offset=pe_offset(vso.t))
                if vso.reached else tr("report.not_flyby_trajectory_angle_deg", angle=vso.angle)))
        rows.append(Row(label, value, bold=head))
    return rows


NODES_NOTE = N_("report.dn_node_markers_principia_date")


def hemisphere_text(latitude):
    """"north, latitude +12.3°" - the hemisphere over which Pe lies."""
    if latitude >= 0:
        return tr("report.northern_latitude_lat_deg", lat=latitude)
    return tr("report.southern_latitude_lat_deg", lat=latitude)


def planet_side_text(sun, lead):
    """The side of the planet on which Pe lies: day / night and ahead of / behind the planet in its motion."""
    side = (tr("report.day_side_sun_deg_from", sun=sun) if sun < 90
            else tr("report.night_side_sun_deg_from", sun=sun))
    motion = (tr("report.ahead_planet_its_motion_lead", lead=lead) if lead < 90
              else tr("report.behind_planet_its_motion_lead", lead=lead))
    return f"{side}, {motion}"
