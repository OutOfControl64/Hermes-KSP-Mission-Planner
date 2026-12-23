"""Texts describing the escape and the flybys / arrival: the panel next to the plot, the parameter box on
the plot and the event times (Departure, Flybys and Arrival tabs, PNG plots, report).

The geometry comes from hermes.conic.departure (Departure) and hermes.conic.flyby (Flyby); this module only
formats it. Departure: the departure body's equatorial frame (for Earth ICRF/J2000); flybys and arrival:
the planet's equatorial frame (IAU pole).
"""

import math

import numpy as np
import pykep as pk

from hermes.astro import frames
from hermes.astro.bodies import body_name
from hermes.astro.formulas import inclination_out_of_reach
from hermes.report.frame_text import fmt_distance
from hermes.i18n import tr
from hermes.i18n.fmt import fmt_date, fmt_duration, fmt_met, fmt_offset


# --- escape from the parking orbit ----------------------------------------------------------

def departure_burn_time_lines(dep):
    """Escape burn time: the most important number for reproducing the departure in KSP."""
    return [
        tr("departure.escape_burn_date", date=fmt_date(dep.t_burn)),
        tr("departure.leaving_sphere_influence_date", date=fmt_date(dep.t_departure)),
        tr("departure.span_after_burn", span=fmt_duration(dep.t_to_soi / 86400)),
    ]


def departure_summary(dep):
    """Settings and hints for the panel next to the plot (departure settings in KSP)."""
    sun = math.degrees(math.acos(np.clip(dep.asymptote @ dep.sun_dir, -1, 1)))
    motion = math.degrees(math.acos(np.clip(dep.asymptote @ dep.body_velocity_dir, -1, 1)))
    return [
        tr("departure.departure_body_body", body=body_name(dep.body)),
        tr("departure.frame_frame", frame=tr(dep.frame)),
        "",
        tr("departure.parking_orbit_set_up_simulation"),
        tr("departure.altitude_alt_km_circular", alt=(dep.rp - dep.radius) / 1000),
        tr("departure.inclination_i_deg_lan_lan", i=dep.inclination, lan=dep.lan),
        *([tr("departure.min_inclination_applied", i=dep.min_inclination, smallest=abs(dep.angle_b))]
          if dep.min_inclination is not None else []),
        "",
        (tr("departure.burn_dv_m_s_frenet", dv=dep.burn_dv) if dep.source
         else tr("departure.prograde_burn_dv_m_s", dv=dep.burn_dv)),
        tr("departure.u_u_deg_from_ascending", u=dep.u_burn),
        tr("departure.angle_body_prograde_angle_deg", body=body_name(dep.body), angle=dep.angle_to_prograde),
        tr("departure.execute_span_before_leaving", span=fmt_duration(dep.t_to_soi / 86400)),
        tr("departure.sphere_influence_r_thousand_km", r=dep.r_soi / 1e6),
        "",
        tr("departure.departure_asymptote_label", label=tr(dep.angle_label)),
        f"  {dep.angle_a:.1f}° / {dep.angle_b:+.1f}°",
        tr("departure.sun_sun_deg_body_s", sun=sun, motion=motion),
        "",
        tr("departure.lan_measured_from_j2000_equinox"),
        tr("departure.check_game_whether_ksp_principia"),
    ]


def departure_parameters(dep):
    """Parking orbit and escape hyperbola parameters (to display on the plot)."""
    return [
        tr("departure.parking_orbit"),
        f"  h = {(dep.rp - dep.radius) / 1000:.0f} km   r = {dep.rp / 1000:,.0f} km",
        f"  i = {dep.inclination:.2f}°   LAN = {dep.lan:.2f}°",
        f"  v = {dep.v_circular:.1f} m/s   T = {dep.parking_period / 60:.1f} min",
        tr("departure.escape_hyperbola"),
        f"  rp = {dep.rp_hyperbola / 1000:,.0f} km   e = {dep.e:.4f}",
        f"  a = {dep.a_hyperbola / 1000:,.0f} km",
        f"  vp = {dep.v_periapsis:.1f} m/s   Δv = {dep.burn_dv:.1f} m/s",
        f"  v∞ = {dep.vinf:.1f} m/s   C3 = {(dep.vinf / 1000) ** 2:.2f} km²/s²",
        tr("departure.nu_deg_turn_turn_deg", nu=math.degrees(dep.nu_inf), turn=dep.turn_angle),
        tr("departure.burn_u_u_deg_from", u=dep.u_burn),
        tr("departure.angle_prograde_angle_deg", angle=dep.angle_to_prograde),
        *helio_lines(dep.helio, tr("departure.after_escape")),
    ]


def helio_lines(o, title):
    """Heliocentric orbit for the plot box (the same function as in the report)."""
    ap = fmt_distance(o.ap) if o.ap else tr("departure.open")
    return [tr("departure.orbit_around_sun_title", title=title),
            f"  pe = {fmt_distance(o.pe)}",
            f"  ap = {ap}",
            *([f"  T = {o.period / 86400:.1f} d"] if o.period else []),
            tr("departure.i_i_deg_sun_s", i=o.i_sun),
            tr("departure.i_i_deg_j2000_ecliptic", i=o.i_ecliptic)]


# --- flybys and arrival ----------------------------------------------------------------------

def direction_note(fb):
    """Direction of the orbit relative to the planet's rotation (important for Venus and Uranus)."""
    prograde_wrt_pole = fb.inclination < 90
    rotates_with_pole = fb.body not in frames.RETROGRADE_ROTATION
    same = prograde_wrt_pole == rotates_with_pole
    return tr("flyby.direction_planet_s_rotation") if same else tr("flyby.against_planet_s_rotation")


def flyby_time_lines(fb):
    t_in = fb.time_to_radius(fb.vinf_in, fb.r_soi)
    t_out = fb.time_to_radius(fb.vinf_out, fb.r_soi)
    lines = [
        tr("flyby.periapsis_date", date=fmt_date(fb.t_pe, seconds=True)),
        *([f"  {fmt_met(fb.mission_day * 86400.0)}"] if fb.mission_day is not None else []),
        tr("flyby.entering_sphere_influence_date", date=fmt_date(fb.t_pe - t_in / pk.DAY2SEC)),
        f"  ({fmt_offset(-t_in)})",
    ]
    if not fb.captured:
        lines += [tr("flyby.exit_date", date=fmt_date(fb.t_pe + t_out / pk.DAY2SEC)), f"  ({fmt_offset(t_out)})"]
    return lines


def flyby_summary(fb):
    """What to set and what to compare with in Principia."""
    sun = math.degrees(math.acos(np.clip(fb.periapsis @ fb.sun_dir, -1, 1)))
    lead = math.degrees(math.acos(np.clip(fb.periapsis @ fb.body_velocity_dir, -1, 1)))
    if fb.arrival:
        header = tr("flyby.arrival_body_kind", body=body_name(fb.body),
                    kind=tr("common.orbit_insertion") if fb.captured else tr("flyby.final_flyby"))
    else:
        header = (tr("common.flyby_n_body", n=fb.number, body=body_name(fb.body))
                  + (tr("flyby.powered") if fb.powered else tr("flyby.unpowered")))
    lines = [
        header,
        tr("flyby.frame_planet_equatorial_iau_pole"),
        tr("flyby.principia_planet_non_rotating_view"),
        tr("flyby.orbit_analysis_angles_relative_equator"),
        "",
        tr("flyby.pe_altitude_alt_km", alt=(fb.rp - fb.radius) / 1000),
        tr("flyby.speed_pe_v_m_s", v=fb.v_pe_in)
        + (tr("flyby.v_m_s_after_burn", v=fb.v_pe_out) if fb.powered else ""),
        tr("flyby.inclination_equator_i_deg", i=fb.inclination),
        *inclination_notes(fb),
        tr("flyby.motion_direction", direction=direction_note(fb)),
        tr("flyby.argument_periapsis_w_deg_from", w=fb.arg_periapsis),
        (tr("flyby.pe_over_northern_hemisphere_latitude", lat=fb.pe_latitude) if fb.pe_latitude >= 0
         else tr("flyby.pe_over_southern_hemisphere_latitude", lat=fb.pe_latitude)),
        (tr("flyby.pe_day_side_sun_deg", sun=sun) if sun < 90
         else tr("flyby.pe_night_side_sun_deg", sun=sun)),
        (tr("flyby.pe_ahead_planet_its_motion", lead=lead) if lead < 90
         else tr("flyby.pe_behind_planet_its_motion", lead=lead)),
    ]
    if fb.captured:
        lines += ["", tr("flyby.capture_burn_pe", dv=fb.capture_dv), *target_orbit_lines(fb)]
    if not fb.arrival:
        lines += ["", *flyby_speed_lines(fb)]
    if fb.powered:
        lines += ["", tr("flyby.burn_pe_dv_m_s", dv=fb.burn_dv,
                         kind="prograde" if fb.v_pe_out >= fb.v_pe_in else "retrograde")]
        if fb.turn_dv >= 0.1:
            lines.append(tr("flyby.dv_m_s_rotate_vinf", dv=fb.turn_dv))
    return lines


def flyby_speed_lines(fb):
    """Heliocentric velocity change by the flyby and the speed relative to the Sun (auxiliary values)."""
    lines = [tr("flyby.helio_speed_title"), tr("flyby.assist_dv", dv=fb.assist_dv)]
    if fb.v_sun_free is not None:
        lines += [tr("flyby.total_dv", dv=fb.total_dv),
                  tr("flyby.sun_speed_powered", before=fb.v_sun_in, free=fb.v_sun_free, after=fb.v_sun_out,
                     change=fb.v_sun_out - fb.v_sun_in)]
    else:
        lines.append(tr("flyby.sun_speed", before=fb.v_sun_in, after=fb.v_sun_out, change=fb.v_sun_out - fb.v_sun_in))
    return lines


def inclination_notes(fb):
    """Notes under the arrival inclination: how the plane was chosen and a target inclination out of reach."""
    lines = []
    if fb.plane_assumed:
        lines.append(tr("flyby.plane_assumed") if fb.target_inclination is None
                     else tr("flyby.plane_target_inclination", i=fb.target_inclination))
    if inclination_out_of_reach(fb.target_inclination, fb.inclination_reached):
        lines.append(tr("flyby.inclination_out_of_reach", i=fb.target_inclination, reached=fb.inclination_reached))
    return lines


def target_orbit_lines(fb):
    """Target orbit after the capture burn (PE and AP altitudes, eccentricity, period)."""
    e = fb.target_e
    ra = fb.rp * (1 + e) / (1 - e)
    period = 2 * math.pi * math.sqrt(((fb.rp + ra) / 2) ** 3 / fb.mu)
    return [tr("flyby.target_orbit_title"),
            f"  PE = {(fb.rp - fb.radius) / 1000:,.0f} km   AP = {(ra - fb.radius) / 1000:,.0f} km",
            f"  e = {e:.4f}   T = {period / 3600:.2f} h"]


def flyby_parameters(fb):
    """Hyperbola parameters for the plot box."""
    if fb.arrival:
        lines = [
            tr("flyby.arrival_planet_equatorial_frame"),
            f"  rp = {fb.rp / 1000:,.0f} km   h = {(fb.rp - fb.radius) / 1000:,.0f} km",
            f"  i = {fb.inclination:.2f}°   ω = {fb.arg_periapsis:.2f}°",
            tr("flyby.arrival_hyperbola"),
            f"  v∞ = {fb.vinf_in:.1f} m/s   e = {fb.e_in:.4f}",
            f"  vPE = {fb.v_pe_in:.1f} m/s   ν∞ = {math.degrees(fb.nu_inf_in):.1f}°",
        ]
        if fb.captured:
            return lines + [f"  Δv = {fb.capture_dv:.1f} m/s (retrograde)"] + target_orbit_lines(fb)
        return lines + [tr("flyby.turn_turn_deg", turn=fb.turn_angle)] + helio_lines(fb.helio, tr("flyby.after_flyby"))
    lines = [
        tr("flyby.flyby_planet_equatorial_frame"),
        f"  rp = {fb.rp / 1000:,.0f} km   h = {(fb.rp - fb.radius) / 1000:,.0f} km",
        f"  i = {fb.inclination:.2f}°   ω = {fb.arg_periapsis:.2f}°",
        tr("flyby.turn_turn_deg", turn=fb.turn_angle),
        tr("flyby.arrival_hyperbola"),
        f"  v∞ = {fb.vinf_in:.1f} m/s   e = {fb.e_in:.4f}",
        f"  vPE = {fb.v_pe_in:.1f} m/s   ν∞ = {math.degrees(fb.nu_inf_in):.1f}°",
    ]
    if fb.powered:
        lines += [
            tr("flyby.departure_hyperbola_after_burn_pe"),
            f"  v∞ = {fb.vinf_out:.1f} m/s   e = {fb.e_out:.4f}",
            f"  vPE = {fb.v_pe_out:.1f} m/s   Δv = {fb.burn_dv:.1f} m/s",
        ]
    if fb.helio_free is not None:
        return (lines + helio_lines(fb.helio_free, tr("flyby.after_flyby_without_burn"))
                + helio_lines(fb.helio, tr("flyby.after_burn_pe")))
    return lines + helio_lines(fb.helio, tr("flyby.after_flyby"))
