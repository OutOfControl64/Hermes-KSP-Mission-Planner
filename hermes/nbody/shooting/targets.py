"""The maneuver plan for shooting built from the patched-conic solution (steps and their targets), warm-started
from a previous recomputation, with flybys too low for the n-body model raised."""

import math

import numpy as np

from hermes.i18n import tr
from hermes.astro import frames
from hermes.astro.formulas import inclined_normals, unit
from hermes.astro.osculating import hyperbola
from hermes.astro.bodies import body_name, radius as body_radius
from hermes.nbody.constants import principia_name
from hermes.nbody.timescales import utc_to_tt
from hermes.nbody.shooting.core import Aim, Step


# --- maneuver plan from the patched-conic solution ------------------------------------------

def _to_icrf(v):
    return frames.ecliptic_to_icrf(np.asarray(v, dtype=float))


def build_steps(udp, traj, system, tcm_delay):
    """List of steps (maneuvers with targets) and the probe state on the parking orbit at escape time.

    Returns (steps, t0 [MJD2000 TT], r_rel, v_rel) - position and velocity relative to the
    departure body (ICRF) just before the escape impulse.
    """
    from hermes.conic.departure import departure
    from hermes.conic.flyby import flybys

    cfg = udp.config
    legs = traj.legs
    names = udp.names
    n_legs = len(legs)
    dep = departure(udp, traj)
    fbs = {fb.leg_index: fb for fb in flybys(udp, traj)}

    def body(key):
        i = system.index(principia_name(key))
        return i, system.bodies[i]

    def flyby_aim(i):
        fb = fbs[i]
        idx, b = body(names[i])
        normal = frames.body_equatorial_basis(names[i]).T @ fb.normal
        return Aim("flyby", utc_to_tt(legs[i].t_start), idx, names[i], b.mu, fb.rp, normal, b.pole,
                   number=fb.number)

    def arrival_aim():
        key = names[-1]
        idx, b = body(key)
        if cfg.target_type == "sun_orbit":
            # The last flyby, aimed like the others: its periapsis radius and plane from the conic model.
            from hermes.conic.flyby import final_flyby
            fb = final_flyby(udp, traj)
            normal = frames.body_equatorial_basis(key).T @ fb.normal
            return Aim("arrival", utc_to_tt(traj.t_arrival), idx, key, b.mu, fb.rp, normal, b.pole)
        rp = cfg.target_rp
        return Aim("arrival", utc_to_tt(traj.t_arrival), idx, key, b.mu, rp, None, b.pole,
                   inclination=cfg.target_inclination)

    def end_aim(i):
        return flyby_aim(i + 1) if i + 1 < n_legs else arrival_aim()

    # Parking orbit: the directions from departure() are in the departure body's equatorial frame.
    origin = names[0]
    basis = frames.body_equatorial_basis(origin)
    p_hat = basis.T @ dep.periapsis
    n_hat = basis.T @ dep.normal
    mu0 = body(origin)[1].mu
    r_rel = dep.rp * p_hat
    v_rel = math.sqrt(mu0 / dep.rp) * unit(np.cross(n_hat, p_hat))
    t0 = utc_to_tt(dep.t_burn)

    steps = []
    leg0 = legs[0]
    aim0 = (Aim("position", utc_to_tt(leg0.t_dsm), position=_to_icrf(leg0.r_dsm))
            if leg0.dsm else end_aim(0))
    steps.append(Step("escape", {"key": "escape", "body": origin}, t0, origin,
                      unit(v_rel) * traj.departure_dv, traj.departure_dv, aim0, 0))
    dsm_no = 0
    for i, leg in enumerate(legs):
        if i > 0:
            fb = fbs[i]
            if fb.powered:
                sign = 1.0 if fb.vinf_out >= fb.vinf_in else -1.0
                steps.append(Step("pe_burn", {"key": "pe_burn", "n": fb.number, "body": fb.body},
                                  utc_to_tt(leg.t_start), fb.body, sign * fb.burn_dv, fb.burn_dv, None, i))
            if not leg.dsm:
                steps.append(Step("tcm", {"key": "tcm", "n": fb.number, "body": fb.body},
                                  utc_to_tt(leg.t_start + tcm_delay), "sun", np.zeros(3),
                                  leg.flyby_turn_dv if leg.flyby_turn_dv > 0 else None, end_aim(i), i))
        if leg.dsm:
            dsm_no += 1
            name = {"key": "dsm", "n": dsm_no, "leg": i + 1, "from": leg.origin, "to": leg.target}
            steps.append(Step("dsm", name,
                              utc_to_tt(leg.t_dsm), "sun", _to_icrf(leg.v_dsm_after - leg.v_dsm_before),
                              leg.dsm_dv, end_aim(i), i))
    return steps, t0, r_rel, v_rel


TCM_SAME_TIME = 1.0 / 1440   # [d] a previous TCM this close to its time here keeps its impulse as the guess


def warm_steps(steps, previous, tcm_delay):
    """Steps with times, impulses and targets from the previous n-body recomputation (``NbodyResult``), or from the
    plan being flown after a correction (``result.plan_with_correction``).

    Maneuvers are matched by (kind, leg) (a correction's TCM from its measured state, "tcm_now", is no planned
    maneuver and is skipped), flyby and arrival targets by number: time and periapsis
    radius and the hyperbola plane from the previous flight, the position target (DSM after escape)
    from the probe position before the DSM. The patched-conic Δv (dv_pc) is kept. ValueError when the
    previous recomputation does not match the steps (different sequence or DSM).

    A TCM after a flyby goes back to ``tcm_delay`` days after the previous flyby periapsis, as in the plan:
    the previous flight may have moved it (a small correction moved close to the next periapsis, or a quarter
    of an orbit after the flyby), and that time only suits that flight. Voyager 2: the plan's 2.8 m/s TCM
    0.4 d before Neptune became 58 km/s in a correction from the game, whose replanned Uranus flyby left
    1.3 million km to correct at Neptune. ``fly`` moves it again (``tcm_time``, ``small_tcm_decision``).
    At another time the previous impulse is no guess: it starts from zero, as from the patched-conic plan.

    The flybys keep the previous targets (``Step.replan`` False), as in the polishing after multiple shooting: the
    leg without a DSM after a flyby is already continuous in the previous n-body flight, and replanning the flyby from
    Lambert arcs aims the departure at the centre of the next body in a two-body model. Cassini 1997, corrections of
    only the next maneuver from the game: Earth flyby moved by 6 h, TCM after Venus 2 73 m/s instead of 5.9 m/s;
    Jupiter flyby (8.4 million km) moved by 18 h, the correction's TCM before it (``resume.remaining_steps``, which
    takes the flag of the step whose target it aims at) 32 m/s instead of 6.5 m/s - and in the whole-plan correction
    the TCM after Earth 370 m/s, which only multiple shooting brought back to 1.3 m/s."""
    import copy

    man = {(m.kind, m.leg): m for m in previous.maneuvers if m.kind != "arrival" and m.name.get("key") != "tcm_now"}
    enc = {e.number: e for e in previous.encounters}
    if set(man) != {(s.kind, s.leg) for s in steps}:
        raise ValueError(tr("nbody.different_manoeuvres_than_previous"))
    out = copy.deepcopy(steps)
    for step in out:
        step.replan = False
        m = man[(step.kind, step.leg)]
        step.t = m.t
        if step.kind == "pe_burn":
            step.guess = float(np.sign(m.dv @ m.v_rel) or 1.0) * m.dv_norm
        else:
            step.guess = np.array(m.dv, dtype=float)
        if step.kind == "tcm":
            fb = enc.get(step.name.get("n"))
            if fb is None or fb.body != step.name.get("body"):
                raise ValueError(tr("nbody.no_flyby_n_previous_recalculation", n=step.name.get("n")))
            step.t = fb.t_pe + tcm_delay
            if abs(step.t - m.t) > TCM_SAME_TIME:
                step.guess = np.zeros(3)
        aim = step.aim
        if aim is None:
            continue
        if aim.kind in ("flyby", "arrival"):
            e = enc.get(aim.number)
            if e is None or e.body != aim.key:
                raise ValueError(tr("nbody.no_flyby_n_previous_recalculation", n=aim.number))
            aim.t, aim.rp = e.t_pe, e.rp
            normal = unit(np.cross(e.r_rel, e.v_rel))
            if aim.kind == "arrival" and aim.inclination is not None:
                # Target inclination: the plane follows the setting (also a changed one), on the side the previous
                # recomputation chose.
                S = hyperbola(e.r_rel, e.v_rel, aim.mu).S
                normals = inclined_normals(S, aim.pole, aim.inclination)[0]
                aim.branch = 1 if len(normals) == 1 or normals[0] @ normal >= normals[1] @ normal else -1
            else:
                aim.normal = normal
        elif aim.kind == "position":
            nxt = man.get(("dsm", step.leg))
            if nxt is None:
                raise ValueError(tr("nbody.no_dsm_previous_recalculation"))
            # Finite burn: state from the burn start (before thrust), impulse: from the impulse time.
            aim.t = nxt.t_start if nxt.finite else nxt.t
            aim.position = np.array(nxt.r_rel, dtype=float)
    return out


def raise_low_flybys(steps, rp_min_ratio, on_message=None):
    """Raises flyby targets below the lowest flyby periapsis (``rp_min_ratio`` planet radii) to that periapsis.

    Targets taken from a previous recomputation (``warm_steps``) keep its periapses; a recomputation whose
    multiple shooting broke the bound (before 0.23.1) would otherwise pass the probe below it in every later
    recomputation and correction - in Hermes one even below the surface of Mercury. Returns the numbers of the
    raised flybys."""
    raised = []
    for step in steps:
        aim = step.aim
        if aim is None or aim.kind != "flyby" or aim.number in raised:
            continue
        radius = body_radius(aim.key)
        rp_min = rp_min_ratio * radius
        if aim.rp >= rp_min:
            continue
        if on_message:
            on_message(tr("nbody.flyby_target_raised", n=aim.number, body=body_name(aim.key),
                          alt=f"{(aim.rp - radius) / 1e3:.1f} km", ratio=rp_min_ratio,
                          min=f"{(rp_min - radius) / 1e3:.1f} km"))
        aim.rp = rp_min
        raised.append(aim.number)
    return raised
