"""N-body results in the form drawn by the 3D Trajectory, Legs, Escape and Flybys tabs.

Escape and flybys are the same objects as in the conic model (``Departure``, ``Flyby``), but built
from the real probe states of the n-body recomputation: the plane, periapsis, v∞ and times are
those obtained in the Principia model. The path consists of n-body track fragments between flybys.

Directions are in the planet's equatorial frame (IAU pole, as in the other tabs); the path is in the
heliocentric ecliptic J2000 frame (as in the conic model's 3D view). Times are in UTC.
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pykep as pk

from hermes.astro import frames
from hermes.astro.bodies import CATALOG, body_name, radius
from hermes.conic.analysis import Resonance, nearest_ratio
from hermes.conic.departure import Departure, ZHAT, soi_exit
from hermes.conic.flyby import make_flyby, set_arrival
from hermes.nbody.timescales import tt_to_utc
from hermes.astro.formulas import G0, hyperbola_time, unit
from hermes.astro.osculating import asymptote, ecc_vector, excess_speed, specific_energy
from hermes.i18n import N_, tr
from hermes.report.labels import maneuver_name
from hermes.report.nbody_events import is_capture

SOURCE = N_("plot.n_body_principia")   # translation key


@dataclass
class NbodyLeg:
    index: int
    origin: str
    target: str
    t_start: float             # [MJD2000 UTC]
    t_end: float
    points: np.ndarray         # path [AU], heliocentric ecliptic J2000
    maneuvers: list = field(default_factory=list)   # [(name, position [AU], Δv [m/s], kind)]
    resonance: Resonance | None = None               # leg from a planet back to the same planet
    times: np.ndarray | None = None                  # times of the path points [MJD2000 UTC]
    maneuver_times: list = field(default_factory=list)   # maneuver times [MJD2000 UTC], like maneuvers


@dataclass
class NbodyScene:
    name: str
    route: str
    legs: list
    departure: Departure
    flybys: list
    total_dv: float
    include_departure_burn: bool
    orbit_points: list         # [(name, leg index, HelioOrbit, time [MJD2000 UTC])] - heliocentric orbits after the points
    arrival: np.ndarray | None # arrival position [AU]
    arrival_encounter: object = None   # Encounter at the target (None if the path does not reach it)
    arrival_flyby: object = None       # arrival hyperbola at the target (flyby.Flyby, Arrival tab); None - rendezvous
    arrival_burn: bool = False         # a burn at the target's PE (orbit insertion, velocity matching)


def _ecl(v):
    return frames.icrf_to_ecliptic(np.asarray(v, dtype=float))


def _elements(r, v, mu):
    """(e, v∞, periapsis direction, normal) of the osculating hyperbola."""
    h = np.cross(r, v)
    e_vec = ecc_vector(r, v, mu, h)
    e = float(np.linalg.norm(e_vec))
    return e, excess_speed(specific_energy(r, v, mu)), e_vec / e, unit(h)


FINITE_STEP = 1.0   # longest RK4 step of the rebuilt finite escape burn [s]
FINITE_STEPS = 200  # fewest RK4 steps (a short burn: the mass and the thrust acceleration change fast)


def _frenet(r, v, mu):
    """Frenet basis (t, n, b) of the motion in the body's point-mass field."""
    t = unit(v)
    g = -mu * r / np.linalg.norm(r) ** 3
    n = unit(g - (g @ t) * t)
    return np.array([t, n, np.cross(t, n)])


def _burn_end(maneuver, r, v, dv, mu):
    """State (r, v) relative to the departure body at the end of a finite escape burn, rebuilt from the state at its
    start (r, v) in the body's point-mass field: constant thrust and Isp, the direction in constant Frenet components
    of the motion relative to the body or fixed in space (as at the start); dv - the burn's Δv in the frame of r, v."""
    comp = next((c for c in maneuver.components if "tangent" in c), None)
    direction = unit(np.array([comp["tangent"], comp["normal"], comp["binormal"]]) if comp is not None
                     else _frenet(r, v, mu) @ dv)
    fixed = unit(dv)
    mdot = maneuver.thrust / (maneuver.isp * G0)

    def f(y, t):
        g = -mu * y[:3] / np.linalg.norm(y[:3]) ** 3
        u = direction @ _frenet(y[:3], y[3:], mu) if maneuver.frenet else fixed
        return np.concatenate([y[3:], g + maneuver.thrust / (maneuver.mass_before - mdot * t) * u])

    n = max(math.ceil(maneuver.duration / FINITE_STEP), FINITE_STEPS)
    h = maneuver.duration / n
    y = np.concatenate([r, v])
    for k in range(n):
        t = k * h
        k1 = f(y, t)
        k2 = f(y + h / 2 * k1, t + h / 2)
        k3 = f(y + h / 2 * k2, t + h / 2)
        k4 = f(y + h * k3, t + h)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y[:3], y[3:]


def _departure(udp, res, maneuver):
    key = udp.names[0]
    info = CATALOG[key]
    mu = info.mu
    basis = frames.body_equatorial_basis(key)
    r = basis @ maneuver.r_rel
    v_before = basis @ maneuver.v_rel
    dv = basis @ maneuver.dv
    # A finite burn: r, v are the state at its start and the thrust lasts along an arc of the orbit, so the hyperbola is
    # the one osculating at the burn end (the whole Δv applied at the start would turn the asymptote by up to tens of
    # degrees and change v∞).
    finite = maneuver.finite and maneuver.duration > 0 and maneuver.thrust > 0 and maneuver.isp > 0
    r_after, v_after = _burn_end(maneuver, r, v_before, dv, mu) if finite else (r, v_before + dv)
    e, vinf, p, h_hyp = _elements(r_after, v_after, mu)
    s = asymptote(p, h_hyp, e, outgoing=True)
    # Parking-orbit plane (the one set in the game): from the motion before the burn. The burn is (nearly) prograde,
    # so the hyperbola lies in this plane (in results saved before the parking orbit was fitted, the impulse could
    # have an out-of-plane component - then the hyperbola is approximate).
    h = unit(np.cross(r, v_before))
    p = unit(p - (p @ h) * h)
    rp = mu * (e - 1.0) / vinf**2
    t_burn = tt_to_utc(maneuver.t_start if finite else maneuver.t)
    body = udp.planets[0]
    r_pl, v_pl = (np.asarray(x, dtype=float) for x in body.eph_mjd(t_burn))
    r_soi, t_to_soi = soi_exit(mu, vinf, e, float(np.linalg.norm(r_pl)))
    if finite:
        # From the burn start: the burn, then the hyperbola from the burn end (before or past its periapsis).
        passed = hyperbola_time(mu / vinf**2, e, mu, float(np.linalg.norm(r_after)))
        t_to_soi += maneuver.duration - math.copysign(passed, r_after @ v_after)
    earth = key == "earth"
    node = np.cross(ZHAT, h)
    node = unit(node) if np.linalg.norm(node) > 1e-12 else np.array([1.0, 0.0, 0.0])
    burn_point = unit(r)
    vinf_ecl = _ecl(basis.T @ (vinf * s))
    return Departure(
        body=key, frame=frames.FRAMES["icrf" if earth else "body"][0], radius=radius(key), mu=mu,
        rp=float(np.linalg.norm(r)) if finite else rp,
        vinf=vinf, v_circular=float(np.linalg.norm(maneuver.v_rel)),
        v_periapsis=math.sqrt(vinf**2 + 2 * mu / rp) if finite else float(np.linalg.norm(v_after)),
        burn_dv=maneuver.dv_norm, e=e, nu_inf=math.acos(-1 / e),
        inclination=math.degrees(math.acos(np.clip(h[2], -1, 1))), asymptote=s, normal=h,
        periapsis=burn_point if finite else p,
        sun_dir=unit(frames.to_body_frame(key, -r_pl)), body_velocity_dir=unit(frames.to_body_frame(key, v_pl)),
        r_soi=r_soi, t_to_soi=t_to_soi,
        angle_label="RA / DEC" if earth else N_("common.longitude_latitude_planet_s_equator"),
        angle_a=math.degrees(math.atan2(s[1], s[0])) % 360.0,
        angle_b=math.degrees(math.asin(np.clip(s[2], -1, 1))),
        lan=math.degrees(math.atan2(node[1], node[0])) % 360.0,
        u_burn=math.degrees(math.atan2(np.cross(node, burn_point) @ h, node @ burn_point)) % 360.0,
        t_departure=t_burn + t_to_soi / 86400.0, t_burn=t_burn,
        helio=frames.helio_orbit(r_pl, v_pl + vinf_ecl), source=SOURCE,
        hyperbola_periapsis=p if finite else None, hyperbola_rp=rp if finite else None,
    )


def flyby_from_encounter(udp, enc, leg_index, pe_burn, t_mission_start):
    """Flyby (or arrival, leg_index = target index) from the n-body periapsis; pe_burn - impulse at Pe."""
    key = enc.body
    info = CATALOG[key]
    mu = info.mu
    basis = frames.body_equatorial_basis(key)
    r = basis @ enc.r_rel
    v_in = basis @ enc.v_rel
    v_out = v_in + (basis @ pe_burn.dv if pe_burn is not None else 0.0)
    e_in, vinf_in, p_in, h = _elements(r, v_in, mu)
    e_out, vinf_out, p_out, _ = _elements(r, v_out, mu)
    t_pe = tt_to_utc(enc.t_pe)
    r_pl, v_pl = (np.asarray(x, dtype=float) for x in udp.planets[leg_index].eph_mjd(t_pe))
    periapsis = unit(r) if enc.hit else p_in
    vout_ecl = _ecl(basis.T @ (vinf_out * asymptote(p_out, h, e_out, outgoing=True)))
    fb = make_flyby(
        number=enc.number, leg_index=leg_index, key=key, radius=radius(key), mu=mu, t_pe=t_pe,
        rp=float(np.linalg.norm(r)) if enc.hit else mu * (e_in - 1) / vinf_in**2,
        vinf_in=vinf_in, vinf_out=vinf_out,
        v_in_dir=asymptote(p_in, h, e_in, outgoing=False), v_out_dir=asymptote(p_out, h, e_out, outgoing=True),
        normal=h, periapsis=periapsis,
        sun_dir=unit(frames.to_body_frame(key, -r_pl)), body_velocity_dir=unit(frames.to_body_frame(key, v_pl)),
        r_planet=r_pl, v_helio_out=v_pl + vout_ecl,
        powered=pe_burn is not None and pe_burn.dv_norm >= 0.1,
        burn_dv=pe_burn.dv_norm if pe_burn is not None else 0.0, turn_dv=0.0)
    fb.t_mission_start = t_mission_start
    fb.source = SOURCE
    return fb


def _resonance(udp, i, leg, segments):
    """Revolutions of the probe and the planet on a leg from a planet back to itself (None for other legs).

    segments - [(time [MJD2000 UTC], HelioOrbit after that time)]: after launch / flyby
    and after each DSM / TCM on the leg. Probe revolutions = time / Keplerian period (as in the
    conic model). A leg the result does not reach (e.g. after the PE ending a correction up to the next flyby)
    has zero length: None."""
    if leg.origin != leg.target or not segments or leg.t_end <= leg.t_start:
        return None
    segments = sorted(segments, key=lambda s: s[0])
    ends = [t for t, _ in segments[1:]] + [leg.t_end]
    craft = 0.0
    for (t0, o), t1 in zip(segments, ends):
        if not o.period:
            return None
        craft += (t1 - t0) * 86400 / o.period
    planet = (leg.t_end - leg.t_start) / udp.planets[i].period(leg.t_start)
    return Resonance(craft, planet, nearest_ratio(craft, planet))


def with_history(res, base):
    """Result for the chart tabs: a correction computed after escape (resume from the cruise phase) starts at
    the measurement, so the flown part (escape, earlier flybys and maneuvers, path) comes from ``base`` - the
    n-body recomputation it corrects. Other results are returned unchanged. Raises ValueError when the flown
    part is needed but ``base`` is missing."""
    if res.method != "resume" or any(m.kind == "escape" for m in res.maneuvers):
        return res
    if base is None:
        raise ValueError(tr("nbody.correction_needs_recalculation"))
    t0 = res.resumed_from["state"]["t"]
    numbers = {e.number for e in res.encounters}
    track = base.track[base.track[:, 0] < t0] if len(base.track) else base.track
    return replace(res, maneuvers=[m for m in base.maneuvers if m.t < t0] + list(res.maneuvers),
                   encounters=[e for e in base.encounters if e.t_pe < t0 and e.number not in numbers]
                   + list(res.encounters),
                   track=np.concatenate([track, res.track]) if len(track) else res.track)


def build_scene(udp, traj, res):
    """N-body scene for the chart tabs."""
    track = res.track
    t_track = np.array([tt_to_utc(t) for t in track[:, 0]]) if len(track) else np.empty(0)
    pts = np.array([_ecl(p) for p in track[:, 1:]]) if len(track) else np.empty((0, 3))
    escape = next(m for m in res.maneuvers if m.kind == "escape")
    dep = _departure(udp, res, escape)
    flyby_enc = sorted((e for e in res.encounters if e.number > 0), key=lambda e: e.number)
    arrival = next((e for e in res.encounters if e.number == 0), None)
    maneuvers = res.shown_maneuvers
    pe_burns = {m.leg: m for m in maneuvers if m.kind == "pe_burn"}
    flybys = [flyby_from_encounter(udp, e, e.number, pe_burns.get(e.number), dep.t_burn) for e in flyby_enc]

    bounds = [dep.t_burn] + [fb.t_pe for fb in flybys] + [tt_to_utc(arrival.t_pe) if arrival else
                                                          (t_track[-1] if len(t_track) else dep.t_burn)]
    legs = []
    for i in range(len(udp.names) - 1):
        t0, t1 = bounds[min(i, len(bounds) - 1)], bounds[min(i + 1, len(bounds) - 1)]
        mask = (t_track >= t0 - 1e-9) & (t_track <= t1 + 1e-9)
        leg = NbodyLeg(i, udp.names[i], udp.names[i + 1], t0, t1, pts[mask], times=t_track[mask])
        segments = [(dep.t_burn, dep.helio)] if i == 0 else \
            [(fb.t_pe, fb.helio) for fb in flybys if fb.leg_index == i]
        for m in maneuvers:
            if m.leg == i and m.kind in ("dsm", "tcm"):
                leg.maneuvers.append((maneuver_name(m.name, short=True), _ecl(m.r_rel) / pk.AU, m.dv_norm, m.kind))
                leg.maneuver_times.append(tt_to_utc(m.t))
                segments.append((tt_to_utc(m.t), frames.helio_orbit(_ecl(m.r_rel), _ecl(m.v_rel + m.dv))))
            elif m.leg == i and m.kind == "pe_burn" and i > 0:
                leg.maneuvers.append((maneuver_name(m.name, short=True), leg.points[0] if len(leg.points) else None,
                                      m.dv_norm, m.kind))
                leg.maneuver_times.append(tt_to_utc(m.t))
        leg.resonance = _resonance(udp, i, leg, segments)
        legs.append(leg)

    orbit_points = [(tr("common.launch_body", body=body_name(udp.names[0])), 0, dep.helio, dep.t_burn)]
    for m in maneuvers:
        if m.kind in ("dsm", "tcm"):
            name = maneuver_name(m.name, short=True)
            orbit_points.append((name, m.leg, frames.helio_orbit(_ecl(m.r_rel), _ecl(m.v_rel + m.dv)), tt_to_utc(m.t)))
    for fb in flybys:
        orbit_points.append((tr("common.flyby_n_body_2", n=fb.number, body=body_name(fb.body)), fb.leg_index, fb.helio,
                             fb.t_pe))
    orbit_points.sort(key=lambda item: (item[1], item[3]))
    arrival_pos = pts[-1] if len(pts) else None
    if arrival is not None and len(pts) and (t_track <= tt_to_utc(arrival.t_pe) + 1e-9).any():
        # The track goes on after a last flyby ("sun_orbit": to the first perihelion).
        arrival_pos = pts[t_track <= tt_to_utc(arrival.t_pe) + 1e-9][-1]
    arrival_fb = None
    capture = next((m for m in maneuvers if is_capture(m)), None)
    if arrival is not None and udp.target_type != "rendezvous":
        arrival_fb = flyby_from_encounter(udp, arrival, len(udp.names) - 1, None, dep.t_burn)
        set_arrival(arrival_fb, udp, capture.dv_norm if capture is not None else 0.0)
    return NbodyScene(udp.config.name, " → ".join(body_name(n) for n in udp.names), legs, dep, flybys,
                      res.total_dv, res.include_departure_burn, orbit_points, arrival_pos, arrival, arrival_fb,
                      capture is not None)
