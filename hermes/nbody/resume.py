"""Recomputation of the rest of the mission from a probe state measured in the game (kRPC or manual entry).

In Principia a maneuver cannot be executed perfectly: the parking orbit drifts (KSP physics outside
"on rails" mode, Principia's full Earth geopotential), and every maneuver has an error. So from the
actual state we compute the remaining maneuvers once more, by sequential shooting in the n-body
model, with targets from the plan being flown (``warm_steps``: flybys from optimization) - the previous n-body
recomputation, or the newest correction of the whole plan once it is under way (``nbody_store.plan_base``).

Bodies: when the state comes from the game (kRPC), the positions and velocities of all bodies at the
measurement time are also taken from the game (``game_bodies``), rather than from motion computed
from 1950 - the game is the reference. Hermes computes body motion like Principia (QT12, geopotential
with damping) and in the 1969 readings all bodies agreed with the game to about 1 km, but taking them
from the game makes the relative position of the probe and bodies exactly as in the game, even when
the axis calibration has a small error.

Two phases:
  * parking - the probe orbits the departure planet: escape from this orbit (OrbitEscapeControl -
    prograde and normal Δv and the impulse time), then further maneuvers as in the plan,
  * cruise - escape already performed: a TCM correction (``tcm_delay_h`` after the measurement) to the
    target of the last executed maneuver, then the remaining maneuvers (DSM, impulses at Pe, TCMs
    after flybys, arrival). With the next DSM ahead and no such target, the flight is also tried with a TCM to the
    plan's DSM point, and the cheaper of the two kept (``dsm_tcm_steps``, ``keep_dsm_tcm``).
"""

import copy
import math
import time
from functools import partial

import numpy as np

from hermes.i18n import N_, tr
from hermes.report.labels import maneuver_name, plan_base_text, target_text, tcm_target
from hermes.i18n.fmt import fmt_game_date, fmt_num, fmt_span

from hermes.nbody import shooting as sh
from hermes.astro.formulas import soi_radius, unit
from hermes.astro.osculating import ecc_vector, period, periapsis_radius, semi_major_axis, specific_energy
from hermes.astro.bodies import body_name
from hermes.nbody.cache import body_cache, cache_info
from hermes.nbody.constants import AU, DAY, principia_name
from hermes.cancel import AnyEvent
from hermes.nbody.model import IntegrationError, model_for
from hermes.nbody.physics import NEAR_LO, principia_flight
from hermes.nbody.result import flight_dv, plan_with_correction
from hermes.nbody.run import (check_probe_lo, cruise_setup, flight_setup, make_result, multiple_shooting,
                              reduce_for_flight, uncorrected_flight)

ESCAPE_MARGIN = 600.0      # [s] the escape impulse at the earliest this long after the measurement
# Measured parking orbit against the planned one (at the planned escape time): warning thresholds.
PARKING_PLANE_WARN_DEG = 1.0   # angle between the orbit planes
PARKING_ALT_WARN_KM = 25.0     # semi-major axis
PARKING_ECC_WARN = 0.01
TRACK_WARN_KM = 10000.0    # probe this far from the planned track (and well beyond the interpolation error): warning
COST_WARN = (100.0, 0.2)   # remaining Δv above the planned one by more than max(100 m/s, 20%): warning
AIM_MARGIN = 1.0 / 24      # [days] the correction target must be at least this long after it
# A warm correction whose next maneuver is a DSM is also flown with a TCM to the plan's DSM point (``dsm_tcm_steps``)
# when that DSM is more than DSM_TCM_LEAD [days] after the TCM. The flight without that TCM is kept unless it misses or
# costs more than DSM_TCM_MARGIN [m/s] over the one with it (``keep_dsm_tcm``): on a healthy plan the DSM absorbs the
# deviation for free, and the TCM costs about 7 m/s and a burn more (Merkury 1969, B-plane 10 km off at Venus: +7 m/s
# with the TCM, -4 m/s without, on a plan with a DSM 2 that steers); a DSM about a whole revolution before its flyby
# (Merkury 1969 reference, DSM 2 362° before Mercury) cannot steer it, and the flight without the TCM cost +494 m/s.
DSM_TCM_LEAD = 1.0
DSM_TCM_MARGIN = 3.0


class ResumeError(RuntimeError):
    """The mission cannot be recomputed from this state (message for the user)."""


def _soi(system, i):
    sun = system.bodies[0]
    b = system.bodies[i]
    return soi_radius(float(np.linalg.norm(b.r0 - sun.r0)), b.mu, sun.mu)


def phase_of(system, udp, measured):
    """"parking" (in orbit around the departure planet) or "cruise". ResumeError for another body's orbit."""
    body = system.body(principia_name(measured.ref))
    if specific_energy(measured.r, measured.v, body.mu) >= 0 or measured.ref == "sun":
        return "cruise"
    if measured.ref == udp.names[0]:
        return "parking"
    if measured.ref == udp.names[-1]:
        raise ResumeError(tr("nbody.probe_already_orbit_around_target",
                             body=body_name(measured.ref)))
    raise ResumeError(tr("nbody.probe_orbits_body_which_not",
                         body=body_name(measured.ref), route=' → '.join(body_name(n) for n in udp.names)))


def _tcm_ref(model, udp, snap):
    """Correction reference body: the mission planet whose SOI contains the probe, otherwise the Sun."""
    for key in dict.fromkeys(udp.names):
        i = model.system.index(principia_name(key))
        rb = model.body_rv(snap.bodies, i)[0]
        if np.linalg.norm(snap.r - rb) < _soi(model.system, i):
            return key
    return "sun"


def game_bodies(system, V, bodies, measured):
    """Body state (Model units) from the game: bodies read via kRPC relative to the reference body,
    the rest relative to it as in the model. Barycenter determined from μ, as in the Principia state.

    V - the model's velocity unit. Returns (body state, number of bodies from the game)."""
    st = np.asarray(bodies, dtype=float).reshape(-1, 6)
    iref = system.index(principia_name(measured.ref))
    rel_r = st[:, :3] * AU - st[iref, :3] * AU
    rel_v = st[:, 3:] * V - st[iref, 3:] * V
    used = 0
    for i, b in enumerate(system.bodies):
        game = measured.bodies.get(b.name)
        if game is not None and i != iref:
            rel_r[i], rel_v[i] = game
            used += 1
    mu = np.array([b.mu for b in system.bodies])
    r_ref, v_ref = -(mu @ rel_r) / mu.sum(), -(mu @ rel_v) / mu.sum()
    out = np.concatenate([(rel_r + r_ref) / AU, (rel_v + v_ref) / V], axis=1)
    return out.reshape(-1), used


def _true_anomaly_of_direction(e, angle):
    """True anomaly at which the velocity of an orbit with eccentricity e (< 1) points at ``angle`` in the
    perifocal frame (from periapsis towards the motion)."""
    nu = angle - 0.5 * math.pi                 # circular orbit
    for _ in range(50):
        f = math.remainder(math.atan2(e + math.cos(nu), -math.sin(nu)) - angle, 2 * math.pi)
        d = (1 + e * math.cos(nu)) / (1 + 2 * e * math.cos(nu) + e * e)    # d(velocity angle)/dν
        nu -= f / d
        if abs(f) < 1e-13:
            break
    return nu


def _mean_anomaly(e, nu):
    E = 2 * math.atan2(math.sqrt(1 - e) * math.sin(nu / 2), math.sqrt(1 + e) * math.cos(nu / 2))
    return E - e * math.sin(E)


def escape_time(model, start, esc):
    """Escape impulse time from the measured parking orbit: when the probe's velocity points along the planned
    escape Δv (the planned escape point of the orbit; the escape is prograde), at the occurrence nearest to the
    planned time and at least ESCAPE_MARGIN after the measurement. The probe in the game is rarely at the
    planned orbit phase (launch time, parking orbit height): with the planned time kept, a prograde burn at
    another point of the orbit sends the hyperbola tens of degrees off, too far for the escape solver
    (OrbitEscapeControl shifts the time by at most half a period). The phase is taken one revolution before
    the planned time (the flight model coasts there), so the two-body timing error stays small."""
    t_min = start.t + ESCAPE_MARGIN / DAY
    i = model.system.index(principia_name(esc.ref))
    mu = model.system.bodies[i].mu
    guess = np.asarray(esc.guess, dtype=float)

    def orbit(snap):
        rb, vb = model.body_rv(snap.bodies, i)
        r, v = snap.r - rb, snap.v - vb
        return r, v, semi_major_axis(r, v, mu)

    r, v, a = orbit(start)
    if guess.shape != (3,) or not np.any(guess) or not a > 0:
        return esc.t if esc.t >= t_min else t_min
    days = period(a, mu) / DAY
    base = start
    if esc.t - days > start.t:
        base = sh.move(model, start, esc.t - days)
        r, v, a = orbit(base)
        days = period(a, mu) / DAY
    h = unit(np.cross(r, v))
    ev = ecc_vector(r, v, mu)
    e = float(np.linalg.norm(ev))
    p_hat = ev / e if e > 1e-9 else unit(r)
    q_hat = np.cross(h, p_hat)
    nu_now = math.atan2(r @ q_hat, r @ p_hat)
    nu_esc = _true_anomaly_of_direction(e, math.atan2(guess @ q_hat, guess @ p_hat))
    first = base.t + (_mean_anomaly(e, nu_esc) - _mean_anomaly(e, nu_now)) % (2 * math.pi) / (2 * math.pi) * days
    k = max(round((esc.t - first) / days), math.ceil((t_min - first) / days))
    return first + k * days


def check_parking(model, start, plan, t_escape, say):
    """Compares the measured parking orbit with the planned one and says the result, with warnings.

    plan - the escape maneuver of the previous n-body recomputation (orbit just before the impulse, at its
    time); t_escape - the escape time chosen from the measured orbit (``escape_time``). The measured state is
    flown to the planned escape time in the flight model (the orbit plane of a low orbit turns by degrees a
    day), then: height (semi-major axis minus the equatorial radius), eccentricity, the angle between the
    orbit planes, and the escape time against the planned one. Returns the list of warning texts."""
    i = model.system.index(principia_name(plan.ref))
    body = model.system.bodies[i]
    radius = body.reference_radius or 0.0
    snap = sh.move(model, start, plan.t)
    rb, vb = model.body_rv(snap.bodies, i)

    def elements(r, v):
        r, v = np.asarray(r, dtype=float), np.asarray(v, dtype=float)
        h = np.cross(r, v)
        return semi_major_axis(r, v, body.mu), float(np.linalg.norm(ecc_vector(r, v, body.mu, h))), unit(h)

    a_m, e_m, h_m = elements(snap.r - rb, snap.v - vb)
    a_p, e_p, h_p = elements(plan.r_rel, plan.v_rel)
    plane = math.degrees(math.acos(float(np.clip(h_m @ h_p, -1.0, 1.0))))
    name = body_name(plan.ref)
    say(tr("nbody.parking_check", body=name, date=fmt_game_date(plan.t), alt=fmt_num((a_m - radius) / 1e3, 1),
           alt_plan=fmt_num((a_p - radius) / 1e3, 1), e=f"{e_m:.4f}", e_plan=f"{e_p:.4f}",
           plane=fmt_num(plane, 2)))
    shift = (t_escape - plan.t) * 86400.0
    say(tr("nbody.parking_check_escape_time", date=fmt_game_date(t_escape),
           offset=tr("nbody.parking_escape_before" if shift < 0 else "nbody.parking_escape_after",
                     span=fmt_span(shift))))
    warnings = []
    if plane > PARKING_PLANE_WARN_DEG:
        warnings.append(tr("nbody.parking_warn_plane", plane=fmt_num(plane, 2), body=name))
    if abs(a_m - a_p) > PARKING_ALT_WARN_KM * 1e3:
        warnings.append(tr("nbody.parking_warn_altitude", diff=fmt_num((a_m - a_p) / 1e3, 1)))
    if e_m > PARKING_ECC_WARN:
        warnings.append(tr("nbody.parking_warn_eccentricity", e=f"{e_m:.4f}"))
    if shift > 0.5 * (period(a_m, body.mu) if a_m > 0 else 0.0) + 1.0:
        warnings.append(tr("nbody.parking_warn_late", span=fmt_span(shift)))
    for text in warnings:
        say(text)
    return warnings


def _track_position(track, t):
    """Planned probe position relative to the Sun [m] at time t from the result track (cubic spline), and an
    estimate of the interpolation error [m] (the same spline from every other point). None outside the track."""
    from scipy.interpolate import CubicSpline
    track = np.asarray(track, dtype=float)
    if len(track) < 8 or not track[0, 0] <= t <= track[-1, 0]:
        return None
    times, index = np.unique(track[:, 0], return_index=True)
    r = track[index, 1:] * AU
    full = CubicSpline(times, r)(t)
    half = CubicSpline(times[::2], r[::2])(t) if len(times) >= 16 else full
    return full, float(np.linalg.norm(full - half))


def check_cruise(previous, start, sun_r, say):
    """Probe after the escape: lists the maneuvers of the previous recomputation treated as done (their time
    has passed - the measurement cannot tell whether they were flown), warns about one (other than the escape)
    measured during its burn, and gives the probe's distance from the planned track at the measurement time (relative to the Sun,
    ICRF), with a warning when it is large. Returns the list of warning texts."""
    t = start.t
    done = [m for m in previous.maneuvers if m.t <= t and m.kind != "arrival"]
    names = "; ".join(f"{maneuver_name(m.name, short=True)} {fmt_game_date(m.t_start if m.finite else m.t)}"
                      for m in done)
    say(tr("nbody.cruise_done_manoeuvres", list=names or tr("nbody.cruise_none_done")))
    warnings = []
    # Not the escape: it is flown when the measured probe reaches the planned escape point (escape_time), not at the
    # planned time, and a probe on an open trajectory has done it.
    for m in previous.maneuvers:
        if m.kind != "escape" and m.finite and m.t_start is not None and m.t_start <= t < m.t_start + m.duration / DAY:
            warnings.append(tr("nbody.cruise_warn_during_burn", name=maneuver_name(m.name, short=True)))
    planned = _track_position(previous.track, t)
    if planned is not None:
        r_plan, error = planned
        dev = float(np.linalg.norm(start.r - sun_r - r_plan))
        say(tr("nbody.cruise_track_deviation", km=fmt_num(dev / 1e3), err=fmt_num(error / 1e3)))
        if dev > max(TRACK_WARN_KM * 1e3, 3 * error):
            warnings.append(tr("nbody.cruise_warn_deviation", km=fmt_num(dev / 1e3)))
    for text in warnings:
        say(text)
    return warnings


def check_cost(previous, t, result, say):
    """Δv of the corrected remaining maneuvers against the planned ones (maneuvers after time t, escape only when
    counted); a warning when it is much larger - a far-off measured state or a solver running away. Returns the
    warning text or None."""
    return _cost_check(previous, t, result.total_dv, result.include_departure_burn, say)[0]


def _cost_check(previous, t, dv, include, say):
    """``check_cost`` of the remaining Δv ``dv`` [m/s]: (warning text or None, Δv over the plan [m/s])."""
    planned = sum(m.dv_norm for m in previous.maneuvers if m.t > t and (include or m.kind != "escape"))
    say(tr("nbody.cost_against_plan", dv=fmt_num(dv, 1), plan=fmt_num(planned, 1)))
    text = None
    if dv > planned + max(COST_WARN[0], COST_WARN[1] * planned):
        text = tr("nbody.cost_warn", extra=fmt_num(dv - planned, 1))
        say(text)
    return text, dv - planned


def check_next_cost(previous, maneuver, say):
    """Only the next maneuver recomputed: its Δv against the same maneuver of the plan (matched by kind and leg; a
    correction from the current state has none), with the warning of ``check_cost``. Returns the warning or None."""
    plan = next((m for m in previous.maneuvers if (m.kind, m.leg) == (maneuver.kind, maneuver.leg)
                 and m.name.get("key") != "tcm_now"), None)
    if plan is None or maneuver.name.get("key") == "tcm_now":
        return None
    say(tr("nbody.next_cost_against_plan", name=maneuver_name(maneuver.name), dv=fmt_num(maneuver.dv_norm, 1),
           plan=fmt_num(plan.dv_norm, 1)))
    if maneuver.dv_norm > plan.dv_norm + max(COST_WARN[0], COST_WARN[1] * plan.dv_norm):
        text = tr("nbody.cost_warn", extra=fmt_num(maneuver.dv_norm - plan.dv_norm, 1))
        say(text)
        return text
    return None


def remaining_steps(model, udp, steps, start, phase, tcm_delay_h):
    """Steps to execute from state ``start``. Returns (steps with correction, steps without correction -
    for the "uncorrected" flight)."""
    steps = copy.deepcopy(steps)
    t = start.t
    if phase == "parking":
        esc = steps[0]
        esc.measured = True
        esc.t = escape_time(model, start, esc)
        return steps, steps
    done = [s for s in steps if s.t <= t]
    rest = [s for s in steps if s.t > t]
    if not rest and not any(s.aim is not None and s.aim.t > t for s in done):
        raise ResumeError(tr("nbody.all_mission_manoeuvres_are_already"))
    last = next((s for s in reversed(done) if s.aim is not None), None)
    t_tcm = t + tcm_delay_h / 24.0
    with_tcm = list(rest)
    if last is not None and last.aim.t > t_tcm + AIM_MARGIN:
        ref = _tcm_ref(model, udp, start)
        name = {"key": "tcm_now", "target": tcm_target(last.aim, last.leg)}
        # It replans the flyby only when the step whose target it takes would (a target from the conic plan, not
        # from an n-body flight - ``warm_steps``): Cassini 1997, TCM 2000-03-05 to Jupiter 6.5 m/s, 32 m/s after the
        # replan moved the flyby by 18 h.
        with_tcm.insert(0, sh.Step("tcm", name, t_tcm, ref, np.zeros(3), None, copy.deepcopy(last.aim), last.leg,
                                   replan=last.replan))
    if not with_tcm:
        raise ResumeError(tr("nbody.next_target_too_close_corrected"))
    return with_tcm, rest


def dsm_tcm_steps(model, udp, corrected, start, phase, plan, tcm_delay_h):
    """The steps of a correction with a TCM to the plan's DSM point, or None (``DSM_TCM_LEAD``).

    corrected - the correction's steps (``remaining_steps``); plan - the plan whose targets a warm correction flies
    (None: a cold one). Only in the cruise phase, when ``remaining_steps`` added no TCM (the targets of the maneuvers
    flown are passed, e.g. after a flyby) and the next step is a DSM more than DSM_TCM_LEAD after the TCM time
    (``tcm_delay_h`` after the measurement): then a TCM at that time aims at the position and time of that DSM in the
    plan (a finite burn: its start), the steps follow it unchanged (copies). The DSM alone steers the probe to its
    target only when the target is not about a whole revolution away: Merkury 1969, DSM 2 362° before Mercury, a
    B-plane error of 10 km at Venus cost +494 m/s without the TCM and +7 m/s with it."""
    if plan is None or phase == "parking" or not corrected or corrected[0].name.get("key") == "tcm_now":
        return None
    dsm = corrected[0]
    t_tcm = start.t + tcm_delay_h / 24.0
    if dsm.kind != "dsm" or not dsm.t > t_tcm + DSM_TCM_LEAD:
        return None
    m = next((m for m in plan.maneuvers if (m.kind, m.leg) == ("dsm", dsm.leg)), None)
    if m is None:
        return None
    aim = sh.Aim("position", m.t_start if m.finite else m.t, position=np.array(m.r_rel, dtype=float))
    name = {"key": "tcm_now", "target": tcm_target(aim, dsm.leg)}
    tcm = sh.Step("tcm", name, t_tcm, _tcm_ref(model, udp, start), np.zeros(3), None, aim, dsm.leg, replan=False)
    return [tcm] + copy.deepcopy(corrected)


def keep_dsm_tcm(without, with_tcm):
    """Whether the flight with the TCM of ``dsm_tcm_steps`` is kept rather than the one without it; each given as
    (converged, Δv [m/s]). The one without is kept unless it did not converge, or it converged with more than
    DSM_TCM_MARGIN over the converged one with the TCM; when neither converged, the one with the TCM."""
    (ok, dv), (ok_tcm, dv_tcm) = without, with_tcm
    return not ok or (ok_tcm and dv > dv_tcm + DSM_TCM_MARGIN)


def _multiple_shooting(setup, start, flight, dv_seq):
    """Multiple shooting from the measured state and polishing by sequential shooting.

    The ephemeris of leg-by-leg shooting (``setup.cruise_eph``, ``run.cruise_setup``) is reused when it covers the
    optimization, its cheap model iterates the polishing. Returns (flight for the result, optimization description,
    used): the polished flight when it hit and has a smaller Δv (or the sequential one missed), otherwise the
    sequential flight."""
    from hermes.nbody import multishoot as ms
    from hermes.conic.model import hyperbolic_burn

    udp, system, say, any_stop = setup.udp, setup.system, setup.say, setup.any_stop
    say(tr("nbody.multiple_shooting_dv_optimization"))
    t_hi = ms.last_node_time(flight) + ms.T_MARGIN + 2.0
    # Bodies from the state at the measurement time (also from the game), not from the 1950 table.
    eph = (setup.cruise_eph if setup.cruise_eph is not None and setup.cruise_eph.covers(start.t, t_hi)
           else ms.Ephemeris(setup.cache, start.t, t_hi, stop=any_stop, on_message=say, initial=start.bodies))
    eph_model = model_for(system, n_particles=0)
    burner = ms.NodeBurner(setup.burns) if setup.burns is not None else None
    nodes = ms.build_resume_nodes(udp, system, flight, eph_model, eph, start, burner)
    nodes = ms.add_coast_nodes(nodes, eph, system, any_stop, burner)
    escape_max = math.inf
    esc = next((n for n in nodes if n.kind == "escape"), None)
    if esc is not None:
        # As in run_nbody: the escape impulse is at most what the rocket gives at the maximum launch
        # v∞, but not smaller than after sequential shooting.
        rb = eph_model.body_rv(eph.state(esc.t, eph_model), esc.body)[0]
        escape_max = max(hyperbolic_burn(udp.vinf_bounds[1], esc.mu, float(np.linalg.norm(esc.state[:3] - rb))),
                         math.hypot(esc.dvt, esc.dvn))
    flight, optimization, used = ms.optimize_and_polish(
        setup, flight, dv_seq, eph, nodes, escape_max, lambda polish, polish_rel: start,
        N_("nbody.polishing_one_continuous_flight_from"))
    optimization["used"] = used
    return flight, optimization, used


def _uncorrected_summary(raw):
    if raw.encounters:
        e = raw.encounters[0]
        target = ({"kind": "flyby", "n": e.number, "body": e.body} if e.number
                  else {"kind": "arrival", "body": e.body})
        return {"target": target, "miss": float(e.miss)}
    if raw.maneuvers:
        return {"target": {"kind": "first_maneuver"}, "miss": float(raw.maneuvers[0].miss)}
    return None


def resume_nbody(udp, traj, measured, previous=None, tcm_delay_h=1.0, config_dir=None, cache_dir=None,
                 on_message=None, stop=None, sync_bodies=True, method=None, finish=None, probe_lo=None,
                 next_only=False, base=None):
    """Recomputes the remaining part of the mission from state ``measured`` (ksp_state.MeasuredState).

    previous (NbodyResult) - the n-body recomputation of this trajectory: its times, impulses and
    flyby targets (without it, targets from the conic model). base - (file name, NbodyResult) of the correction
    of the whole plan being flown (``nbody_store.plan_base``) or None: its maneuvers and targets replace those of
    ``previous`` it recomputed (``plan_with_correction``) - a correction aiming at the flybys of ``previous``
    instead would steer the probe off the plan it flies, while the rest of that plan stays. sync_bodies - body
    states from the game (when present in the measurement) instead of motion computed from 1950. Returns an
    NbodyResult with method="resume".

    method: "sequential" or "multiple_shooting" (default from the configuration) - as in ``run_nbody``:
    after leg-by-leg shooting, multiple shooting with Δv optimization of the remaining maneuvers
    (from the fixed measured state), also started on its own when sequential shooting misses.
    Stop as in ``run_nbody``: ``finish`` ends the optimization at the best point, ``stop`` immediately.
    probe_lo - as in ``run_nbody`` (Principia model, recomputation after too close an approach).
    next_only - only the next maneuver (the escape from the parking orbit, otherwise the correction or the next
    planned maneuver) is corrected, to its target; the result ends there and the following maneuvers are left
    for a later recomputation (e.g. after trimming the parking orbit). They are still flown leg by leg, to warn when
    the rest of the plan from this correction misses a target or costs much more (``check_cost``). No multiple
    shooting.
    ``resumed_from["check"]``: {"converged" - the corrected rest of the plan hits every target, and for a warm
    correction "cost_extra" - its Δv over the plan's [m/s], "cost_warning" - a cost warning was given}."""
    from hermes.principia import config as principia_cfg

    say = on_message or (lambda text: None)
    cfg = udp.config
    method = method or cfg.nbody_method
    any_stop = AnyEvent(stop, finish)
    while True:            # once more with the lowered distances when the probe came closer (check_probe_lo)
        started = time.time()
        system = principia_cfg.load_system(config_dir)
        phase = phase_of(system, udp, measured)
        say(tr("nbody.state_parking_orbit_recalculating_escape") if phase == "parking"
            else tr("nbody.state_after_escape_tcm_further"))
        steps = sh.build_steps(udp, traj, system, cfg.tcm_delay_days)[0]
        warm = False
        plan = previous if previous is None or base is None else plan_with_correction(previous, base[1])
        if previous is not None:
            try:
                steps, warm = sh.warm_steps(steps, plan, cfg.tcm_delay_days), True
                say(tr("nbody.targets_manoeuvres_from_n_body") if base is None
                    else tr("nbody.targets_manoeuvres_from_correction", base=plan_base_text(base[0])))
                sh.raise_low_flybys(steps, cfg.flyby_rp_bounds[0], say)
            except ValueError as e:
                say(tr("nbody.n_body_recalculation_does_not", error=e))
        else:
            say(tr("nbody.no_n_body_recalculation_result"))

        cache = body_cache(system, cache_dir)
        bodies = cache.state(measured.t, on_message=say, stop=any_stop)
        from_game = 0
        if sync_bodies and measured.bodies:
            V = AU / math.sqrt(AU**3 / system.bodies[0].mu)      # Model velocity unit
            bodies, from_game = game_bodies(system, V, bodies, measured)
            say(tr("nbody.body_states_from_game_measurement",
                   n=from_game, total=len(system.bodies) - 1))
        # Bodies from the game enter the full state; only that is merged.
        system, cache, merged = reduce_for_flight(system, cache, udp.names, cfg, say, extra=[measured.ref])
        if merged:
            bodies = cache.reduction.state(bodies)
        i = system.index(principia_name(measured.ref))
        # Closest approach to the measurement reference body: periapsis of the measured orbit (Principia
        # model).
        rp_meas = periapsis_radius(measured.r, measured.v, system.bodies[i].mu) if i else None
        extra = {system.bodies[i].name: NEAR_LO * rp_meas} if i else None
        system = principia_flight(udp, system, steps, say, extra=extra, overrides=probe_lo)
        setup = flight_setup(udp, system, cache, merged, say, stop, any_stop)
        model, burns = setup.model, setup.burns
        rb, vb = model.body_rv(bodies, i)
        mass = measured.mass or cfg.spacecraft_mass_kg
        if phase == "parking" and burns is not None and burns.escape_by_stage:
            # Before an escape by stage the game reports the ship mass including the stage: that is the mass
            # at escape, and after the stage is jettisoned the probe alone flies (mass from the configuration).
            if measured.mass:
                burns.stage_mass = measured.mass
            mass = cfg.spacecraft_mass_kg
        start = sh.Snapshot(measured.t, bodies, rb + measured.r, vb + measured.v, mass)
        corrected, plain = remaining_steps(model, udp, steps, start, phase, tcm_delay_h)
        plan_escape = next((m for m in plan.maneuvers if m.kind == "escape"), None) if warm else None
        if phase == "parking" and plan_escape is not None:
            check_parking(model, start, plan_escape, corrected[0].t, say)
        elif phase == "cruise" and warm:
            check_cruise(plan, start, bodies[0:3] * AU, say)

        say(tr("nbody.flight_from_measured_state_without"))
        raw = uncorrected_flight(setup, start, plain)
        uncorrected = _uncorrected_summary(raw)
        if uncorrected:
            say(tr("nbody.without_correction_target_missed_km", target=target_text(uncorrected['target']),
                   km=fmt_num(uncorrected['miss'] / 1e3)))

        setup.cruise_eph, setup.cheap = cruise_setup(udp, cache, model, corrected, start.t, say, any_stop,
                                                     initial=start.bodies)
        candidate = dsm_tcm_steps(model, udp, corrected, start, phase, plan if warm else None, tcm_delay_h)
        say(tr("nbody.correcting_next_manoeuvre_only") if next_only
            else tr("nbody.correcting_manoeuvres_from_measured"))
        # Aimed below 1 m (a hit is still below TOLERANCE): the error left at a flyby with a 1 km aim grows behind it,
        # Merkury 1969 (a user's plan) 5 d before Venus without a deviation +2540 m/s, 0.0 m/s with the 1 m aim.
        # Only the next maneuver: the whole rest is flown too, to check it (the result is its head).
        fly = partial(sh.fly, model, start, udp=udp, correct=True, stop=any_stop, on_message=say, burns=burns,
                      cheap=setup.cheap, tol=sh.POLISH_TOLERANCE, head=1 if next_only else None)
        include = udp.include_departure_burn
        if candidate is None:
            whole = fly(corrected)
        else:
            # A flight that breaks down (FlightFailed, IntegrationError) leaves the other one; both: the first one's
            # error.
            whole, failed = _fly_caught(fly, corrected, say)
            say(tr("nbody.correcting_with_dsm_tcm", date=fmt_game_date(candidate[0].t),
                   dsm=maneuver_name(candidate[1].name)))
            with_tcm = _fly_caught(fly, candidate, say)[0]
            if whole is None and with_tcm is None:
                raise failed
            if whole is None or with_tcm is None:
                say(tr("nbody.dsm_tcm_kept_only",
                       kept=tr("nbody.dsm_tcm_kept_with" if whole is None else "nbody.dsm_tcm_kept_without")))
            whole = (with_tcm if whole is None else whole if with_tcm is None
                     else _choose_dsm_tcm(whole, with_tcm, include, candidate[1], say))
        flight = whole.head if next_only else whole
        dv_seq = flight_dv(flight, include)
        optimization = None
        if not next_only and (method == "multiple_shooting" or not flight.converged) and flight.encounters:
            flight, optimization, _ = multiple_shooting(setup, flight,
                                                        partial(_multiple_shooting, setup, start, flight, dv_seq))
        flight_note, lowered = check_probe_lo(system, cache, flight, probe_lo, say, setup.cruise_eph)
        if lowered is None:
            break
        probe_lo = lowered
    result = make_result(
        udp, traj, system, flight, raw, [(start.t, (start.r - bodies[0:3] * AU) / AU)] + flight.track, started,
        merged, setup.rcs, flight_note, method="resume", dv_sequential=dv_seq, optimization=optimization,
        ephemeris=cache_info(cache),
        resumed_from={"state": measured.to_dict(), "phase": phase, "tcm_delay_h": tcm_delay_h, "warm": warm,
                      "uncorrected": uncorrected, "bodies_from_game": from_game,
                      **({"scope": "next"} if next_only else {}),
                      **({"targets_from": base[0]} if warm and base is not None else {}), **_escape_info(plan)})
    # The rest of the plan as corrected, for the Talaria summary (``talaria.tcm_summary``): whether it hits every
    # target, its Δv over the plan's and whether that gave a warning (warm corrections only).
    check = {"converged": bool(whole.converged if next_only else result.converged)}
    result.resumed_from["check"] = check
    if next_only:
        m = result.maneuvers[0]
        warning = None
        if warm:
            warning = check_next_cost(plan, m, say)
            say(tr("nbody.next_rest_flown"))
            text, extra = _cost_check(plan, start.t, flight_dv(whole, include), include, say)
            check.update(cost_extra=float(extra), cost_warning=text is not None or warning is not None)
        if not whole.converged:
            say(tr("nbody.next_rest_missed"))
        say(tr("nbody.done_next_manoeuvre", s=result.elapsed, name=maneuver_name(m.name), dv=fmt_num(m.dv_norm, 1))
            + ("" if result.converged else tr("nbody.not_all_targets_hit")))
        return result
    if warm:
        text, extra = _cost_check(plan, start.t, result.total_dv, result.include_departure_burn, say)
        check.update(cost_extra=float(extra), cost_warning=text is not None)
    say(tr("nbody.done_s_s_dv_remaining", s=result.elapsed, dv=result.total_dv)
        + ("" if result.converged else tr("nbody.not_all_targets_hit")))
    return result


def _fly_caught(fly, steps, say):
    """(flight, None) of ``fly(steps)``, or (None, the error) when it breaks down (said in the log): a FlightFailed or
    an IntegrationError (e.g. its trajectory passes through a body's center)."""
    try:
        return fly(steps), None
    except (sh.FlightFailed, IntegrationError) as e:
        say(str(e))
        return None, e


def _choose_dsm_tcm(without, with_tcm, include, dsm, say):
    """The flight kept of the two flights of a correction without and with the TCM to the point of the DSM ``dsm``
    (step), as ``keep_dsm_tcm`` decides on their Δv (escape only when counted); both and the choice go to the log."""
    dv, dv_tcm = flight_dv(without, include), flight_dv(with_tcm, include)
    keep = keep_dsm_tcm((without.converged, dv), (with_tcm.converged, dv_tcm))
    say(tr("nbody.dsm_tcm_choice", dsm=maneuver_name(dsm.name), dv=fmt_num(dv, 1),
           note="" if without.converged else tr("common.not_converged"), dv_tcm=fmt_num(dv_tcm, 1),
           note_tcm="" if with_tcm.converged else tr("common.not_converged"),
           kept=tr("nbody.dsm_tcm_kept_with" if keep else "nbody.dsm_tcm_kept_without")))
    return with_tcm if keep else without


def _escape_info(previous):
    """Escape burn time of the plan the correction starts from ({"escape_t": MJD2000 TT}, or empty): the start of
    the report times when the measured state has no MET."""
    escape = next((m for m in previous.maneuvers if m.kind == "escape"), None) if previous is not None else None
    return {} if escape is None else {"escape_t": float(escape.t)}
