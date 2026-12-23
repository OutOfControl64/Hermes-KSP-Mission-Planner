"""Replanning during the flight: a flyby before a leg without a DSM replanned from the n-body arrival v∞ (Lambert arc
to the target beyond it), the TCM time after such a flyby, and the decisions about small TCMs (moved or skipped)."""

import math
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from hermes.i18n import tr
from hermes.astro.formulas import flyby_bend, unit
from hermes.astro.osculating import asymptote, ecc_vector, hyperbola, inverse_axis, period, semi_major_axis
from hermes.astro.bodies import body_name, radius as body_radius
from hermes.report.labels import maneuver_name
from hermes.i18n.fmt import fmt_num
from hermes.nbody.constants import DAY
from hermes.nbody.result import ZERO_TCM
from hermes.nbody.shooting.core import FlightFailed, dv_size, evaluate, move, ref_index, snapshot, solve


MIN_FLYBY_ALT = 10e3  # [m] lowest altitude of a replanned flyby
REPLAN_ITER = 4       # flyby replans (the n-body correction of the arrival v∞ changes with the plane)


def _turn_rp(turn, vi, vo, mu, r_min):
    """Periapsis radius of a flyby with an impulse at Pe that turns v∞ by angle turn [rad] for arrival v∞
    vi and departure v∞ vo: turn = asin(1/eᵢ) + asin(1/eₒ), e = 1 + rp·v∞²/μ. None when rp < r_min is needed."""
    def bend(rp):
        return flyby_bend(rp, vi, vo, mu)
    if bend(r_min) < turn:
        return None
    lo, hi = r_min, r_min
    while bend(hi) > turn:
        hi *= 2.0
        if hi > 1e13:
            return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if bend(mid) > turn else (lo, mid)
    return 0.5 * (lo + hi)


REPLAN_DAYS, REPLAN_STEP = 15.0, 0.25   # flyby time search: ± days, step [d]


def _lambert_pick(r1, r2, tof, mu, max_revs, near):
    """Lambert solution (v0, v1) with v0 closest to the vector ``near`` (same branch and number of revolutions)."""
    import pykep as pk
    lp = pk.lambert_problem(list(r1), list(r2), tof, mu, False, max_revs)
    k = min(range(len(lp.v0)), key=lambda i: float(np.linalg.norm(np.array(lp.v0[i]) - near)))
    return np.array(lp.v0[k]), np.array(lp.v1[k])


def _replan_flyby(model, base, step, max_revs):
    """Flyby ``step.chain.flyby`` replanned for a leg without a DSM. The model stands at the flyby periapsis
    after the maneuver from ``base`` that hits the current flyby target.

    For flyby times t in the ±REPLAN_DAYS window: a Lambert arc from the maneuver location to the planet
    (arrival v∞, with the n-body correction - the difference between the n-body v∞ and the Lambert one
    at the current time) and an arc to the target beyond the leg (departure v∞, same branch as the
    current departure). The v∞ turn determines the periapsis radius (flyby with an impulse at Pe), the
    velocity difference - the impulse. Choice: the smallest maneuver change + |impulse at Pe| with
    periapsis ≥ body radius + MIN_FLYBY_ALT (unpowered flyby: the smallest |v∞| difference).
    Returns (flyby target, impulse at Pe [m/s, signed] or None), or None when it cannot be done."""
    chain = step.chain
    fb, target = chain.flyby, chain.target
    mu_sun = model.system.bodies[0].mu
    powered = chain.pe_burn is not None
    radius = body_radius(fb.key)
    # n-body state at the current periapsis.
    r, v = model.relative(fb.body, 0)
    hyp = hyperbola(r, v, fb.mu)
    t0 = model.time
    g0 = float(chain.pe_burn.guess) if powered else 0.0
    out0 = _outgoing(r, v + g0 * unit(v), fb.mu) * hyperbola(r, v + g0 * unit(v), fb.mu).vinf
    # Body positions: grid of flyby times and the target time (body motion in the model, from the maneuver time).
    times = sorted({t0 + k * REPLAN_STEP for k in range(-int(REPLAN_DAYS / REPLAN_STEP),
                                                       int(REPLAN_DAYS / REPLAN_STEP) + 1)} | {t0})
    times = [t for t in times if t > base.t + 1.0 and t < target.t - 1.0]
    if t0 not in times:
        return None
    grid = times + [target.t]
    table = {}
    for t, st in zip(grid, model.bodies_at(base.t, base.bodies, grid)):
        rs, vs = model.body_rv(st, 0)
        rm, vm = model.body_rv(st, fb.body)
        table[t] = (rm - rs, vm - vs, model.body_rv(st, target.body)[0] - rs)
    import pykep as pk
    model.set_state(base.t, base.bodies, [(base.r, base.v)])
    r_start = base.r - model.body(0)[0]
    r_goal = table[target.t][2]
    # Current flyby time: the approach-arc branch whose arrival v∞ is closest to the n-body v∞,
    # and the n-body correction (difference between the n-body and Lambert v∞), applied over the whole window.
    rm0, vm0, _ = table[t0]
    v_in_n = hyp.S * hyp.vinf
    lp = pk.lambert_problem(list(r_start), list(rm0), (t0 - base.t) * DAY, mu_sun, False, max_revs)
    k_in = min(range(len(lp.v1)), key=lambda i: float(np.linalg.norm(np.array(lp.v1[i]) - vm0 - v_in_n)))
    dep_ref, corr = np.array(lp.v0[k_in]), v_in_n - (np.array(lp.v1[k_in]) - vm0)
    best = None
    order = sorted(times, key=lambda t: abs(t - t0))           # from the current time outward (branch continuity)
    picked = {}
    for t in order:
        rm, vm, _ = table[t]
        near_t = min(picked, key=lambda x: abs(x - t)) if picked else None
        ref_dep, ref_out = picked[near_t] if near_t is not None else (dep_ref, vm0 + out0)
        dep, arr = _lambert_pick(r_start, rm, (t - base.t) * DAY, mu_sun, max_revs, ref_dep)
        v1, _ = _lambert_pick(rm, r_goal, (target.t - t) * DAY, mu_sun, max_revs, ref_out)
        picked[t] = (dep, v1)
        vi_vec = arr - vm + corr
        vo_vec = v1 - vm
        vi, vo = float(np.linalg.norm(vi_vec)), float(np.linalg.norm(vo_vec))
        turn = math.acos(np.clip(unit(vi_vec) @ unit(vo_vec), -1.0, 1.0))
        if powered:
            rp = _turn_rp(turn, vi, vo, fb.mu, radius + MIN_FLYBY_ALT)
            if rp is None:
                continue
            burn = math.sqrt(vo * vo + 2 * fb.mu / rp) - math.sqrt(vi * vi + 2 * fb.mu / rp)
            cost = float(np.linalg.norm(dep - dep_ref)) + abs(burn)
        else:
            rp = _turn_rp(turn, vi, vi, fb.mu, radius + MIN_FLYBY_ALT)
            if rp is None:
                continue
            burn, cost = 0.0, float(np.linalg.norm(dep - dep_ref)) + abs(vo - vi)
        if best is None or cost < best[0]:
            best = (cost, t, rp, unit(np.cross(vi_vec, vo_vec)), burn)
    if best is None:
        return None
    _, t, rp, normal, burn = best
    return replace(fb, t=t, rp=rp, normal=normal), (burn if powered else None)


def _outgoing_error(model, step, pe, max_revs):
    """The model stands at the periapsis of the replanned flyby (without the impulse at Pe). After the
    impulse ``pe``, flies a quarter of the probe's orbit around the Sun and a Lambert arc to the target
    beyond the leg: returns the missing velocity [m/s] (vector, ICRF). None, with the model not moved: the probe
    leaves the flyby on a hyperbola around the Sun, or the target is less than a quarter of an orbit away.

    Not a few days after the flyby: on a resonant leg the probe returns almost to the same place, so
    the arc from there to the target has a transfer angle close to a multiple of 360° - Lambert is nearly
    singular, and the missing velocity jumps from a few to hundreds of m/s depending on the day."""
    chain = step.chain
    fb, target = chain.flyby, chain.target
    r, v = model.particle(0)
    vb = model.body(fb.body)[1]
    if pe:
        v = v + pe * unit(v - vb)
    rs, vs = model.body(0)
    mu_sun = model.system.bodies[0].mu
    if inverse_axis(r - rs, v - vs, mu_sun) <= 0:
        return None
    t1 = model.time + 0.25 * (period(semi_major_axis(r - rs, v - vs, mu_sun), mu_sun) / DAY)
    if t1 >= target.t - 1.0:
        return None
    model.set_state(model.time, model.bodies_state(), [(r, v)])
    model.propagate(t1)
    rs, vs = model.body(0)
    r1, v1 = model.particle(0)
    bodies = model.bodies_state()
    model.propagate(target.t)
    r_goal = model.body(target.body)[0] - model.body(0)[0]
    model.set_state(t1, bodies, [(r1, v1)])
    need, _ = _lambert_pick(r1 - rs, r_goal, (target.t - t1) * DAY, model.system.bodies[0].mu, max_revs, v1 - vs)
    return need - (v1 - vs)


def tcm_time(model, snap, step, stop, on_message):
    """Time of the TCM after a flyby before a leg without a DSM: the set one (``step.t``) or a quarter of
    the probe's orbit around the Sun after the flyby - whichever makes the impulse correction cheaper.

    On a resonant leg the probe returns almost to the flyby location, so a few days after it the arc to
    the target has a transfer angle close to a multiple of 360° and the plane change costs hundreds of m/s;
    a quarter of an orbit later the same correction is usually m/s. Returns (time [MJD2000 TT], message or None)."""
    rs, vs = model.body_rv(snap.bodies, 0)
    mu_sun = model.system.bodies[0].mu
    if inverse_axis(snap.r - rs, snap.v - vs, mu_sun) <= 0:
        return step.t, None
    t_q = snap.t + 0.25 * period(semi_major_axis(snap.r - rs, snap.v - vs, mu_sun), mu_sun) / DAY
    if t_q <= step.t or t_q >= step.aim.t - 1.0:
        return step.t, None
    cost = {}
    label = maneuver_name(step.name)
    if on_message:
        on_message(tr("nbody.tcm_time_choice", label=label))
    for t in (step.t, t_q):
        dv, miss, _, _, ok, _ = solve(model, move(model, snap, t, stop=stop), np.zeros(3), step.aim, True, stop)
        cost[t] = float(np.linalg.norm(dv)) if ok else math.inf
        if on_message:
            on_message(tr("nbody.tcm_time_candidate", d=t - snap.t, dv=float(np.linalg.norm(dv)), km=miss / 1e3)
                       + ("" if ok else tr("common.not_converged")))
    if cost[t_q] >= cost[step.t]:
        return step.t, None
    return t_q, tr("nbody.label_moved_d_d_after", label=maneuver_name(step.name), d=t_q - snap.t, a=cost[step.t], b=cost[t_q])


def _outgoing(r, v, mu):
    """Departure v∞ direction from the osculating hyperbola (r, v) relative to a body."""
    hv = np.cross(r, v)
    e_vec = ecc_vector(r, v, mu, hv)
    e = np.linalg.norm(e_vec)
    return asymptote(e_vec / e, unit(hv), e, outgoing=True)


class Replan(NamedTuple):
    """Result of ``refine_chain``: the control, the miss [m], the replanned flyby target, hit, track and the Jacobian
    of the miss at that control for that target (``Solution.jac``)."""
    dv: np.ndarray
    miss: float
    aim: object
    hit: bool
    track: list
    jac: np.ndarray | None = None


def refine_chain(model, base, dv, step, stop, on_message, label, max_revs, burn=None, control=None):
    """Replanning a flyby before a leg without a DSM (``step.chain``) and aiming at it with the same
    maneuver. The model stands at the flyby periapsis for ``dv``. Returns a Replan (dv, miss [m], flyby target, hit,
    track, Jacobian) with the model standing at the periapsis of the returned dv, or None - the flyby from the plan
    then stays (the model is left anywhere), and the leg is corrected by a TCM. The plan's impulse at Pe
    (``chain.pe_burn.guess``) is replaced by the replanned one only on success.

    The replan is repeated only while its quality can be measured (``_outgoing_error``): after a flyby onto a
    hyperbola around the Sun (Voyager 2 after Jupiter) a further attempt could not be compared with the first."""
    aim, pe, result, err_best = step.aim, None, None, math.inf
    at = None                  # (hit, track) while the model stands at the periapsis of ``result``
    if on_message:
        on_message(tr("nbody.replanning_flyby", label=label, body=body_name(step.chain.flyby.key)))
    for k in range(REPLAN_ITER):
        plan = _replan_flyby(model, base, step, max_revs)
        at = None              # _replan_flyby moves the model to the maneuver
        if plan is None:
            break
        aim, pe = plan
        dv, miss, hit, track, ok, jac = solve(model, base, dv, aim, True, stop, None, label, burn, control)
        if not (ok and hit):
            if on_message:
                on_message(tr("nbody.replan_attempt_failed", n=k + 1, km=miss / 1e3))
            break
        # Quality: the missing velocity a quarter of an orbit after the flyby (the n-body correction of the arrival v∞
        # changes slightly with the flyby plane, so the next replan may be better).
        err = _outgoing_error(model, step, pe or 0.0, max_revs)
        size = float(np.linalg.norm(err)) if err is not None else math.inf
        if on_message:
            on_message(tr("nbody.replan_attempt", n=k + 1, alt=fmt_num((aim.rp - body_radius(aim.key)) / 1e3),
                          km=miss / 1e3, dv=dv_size(dv, control),
                          err=f"{size:.1f}" if math.isfinite(size) else "-"))
        if result is None or size < err_best - 0.1:
            result, err_best = (dv, miss, aim, pe, jac), size
        else:
            break
        if err is None:
            at = (hit, track)  # _outgoing_error did not move the model
            break
        _, hit, track = evaluate(model, base, dv, aim, stop, burn, control)       # back at periapsis
        at = (hit, track)
    if result is not None and step.chain.pe_burn is not None:
        step.chain.pe_burn.guess = result[3]
    if result is None:
        if on_message:
            on_message(tr("nbody.label_flyby_before_leg_without", label=label))
        return None
    dv, miss, aim, pe, jac = result
    if at is None:
        _, hit, track = evaluate(model, base, dv, aim, stop, burn, control)
        at = (hit, track)
    if on_message:
        alt = fmt_num((aim.rp - body_radius(aim.key)) / 1e3)
        on_message(tr("nbody.label_flyby_body_replanned_leg", label=label, body=body_name(aim.key), alt=alt)
                   + (tr("nbody.burn_pe_dv_m_s", dv=pe) if pe is not None else "."))
    return Replan(dv, miss, aim, *at, jac)


# [d] a TCM below the threshold is moved no closer to its target periapsis than this, and one that would reach the
# threshold only closer stays where it is: there its Δv goes into the arrival v∞, which the flyby turns into a
# larger error after it. Hermes one, Venus → Mercury: 0.37 m/s 120 d before Mercury moved to 15 d before became
# 10.9 m/s and the DSMs after Mercury +130 m/s; Voyager 2, 0.13 m/s 432 d before Saturn moved to 19 d before became
# 3.4 m/s and DSM 2 after Saturn 0.1 → 5.8 m/s (skipped: 0.2 m/s). The old floor of 0.25 d took a practically zero
# TCM next to the planet (0.42.21-0.42.23): Voyager 2, 0.00 m/s 1365.6 d before Neptune became 1.33 m/s 0.25 d
# before, the whole final Δv of the mission (the optimization ended at 0.002 m/s; 2.92 m/s at 0.32 d on 0.42.21);
# Hermes one, 0.00-0.01 m/s 120.8 d before Mercury became 0.19-0.53 m/s 0.25 d before, the final Δv +1.1 to
# +4.3 m/s over the optimum (3.08 m/s and +50 m/s twice); Cassini 1997, 0.00 m/s 48.5 d before Earth became
# 0.09 m/s 0.25 d before.
NEAR_LEAD = 20.0
SKIP_TCM = "skip"     # small_tcm_decision: the TCM is not made
# Moves of one TCM below the threshold: Δv grows faster than 1 / (time to periapsis), so a move may overshoot and be
# moved back (TCM_OVERSHOOT), or fall short and be moved on.
MAX_TCM_MOVES = 4
# A moved TCM above this many times the threshold is moved back: it went too close. Its Δv goes into the arrival v∞
# and the flyby magnifies it - Hermes one, Venus → Mercury: 0.37 m/s 120 d before Mercury moved by 1 / T to 15 d
# before became 10.9 m/s and the DSMs after Mercury +130 m/s; 2.8 m/s 40 d before cost +6 m/s.
TCM_OVERSHOOT = 2.0
# A moved TCM at or above this fraction of the threshold stays: a further move only nudges it over the threshold, at
# the cost of a whole attempt - Cassini, TCM after Jupiter: 0.96 m/s 29.9 d before Saturn moved on to 28.8 d and to
# 28.7 d, 1.00 m/s both times (just below 1 m/s), ~20 s per move.
TCM_REACHED = 0.85


def _threshold_lead(lead, dv, min_tcm, tried):
    """Time to periapsis [d] at which a TCM of Δv ``dv`` [m/s] ``lead`` days before it reaches ``min_tcm``: Δv grows
    as lead^-p, p from the previous attempt (``tried``: (lead [d], Δv [m/s]) of the earlier attempts), 1 without one."""
    p = 1.0
    if tried:
        lead0, dv0 = tried[-1]
        if dv0 > 0 and dv > 0 and abs(math.log(lead0 / lead)) > 1e-6:
            p = float(np.clip(math.log(dv / dv0) / math.log(lead0 / lead), 0.5, 3.0))
    return lead * (dv / min_tcm) ** (1.0 / p)


def small_tcm_decision(later, step, dv, min_tcm, on_message, skip_cost=None, max_increase=0.0, tried=()):
    """What to do with a TCM correction of Δv ``dv`` [m/s] below the threshold ``min_tcm``, or above
    TCM_OVERSHOOT x the threshold after a move (``tried`` not empty); writes it to the log.

    Returns SKIP_TCM, the time [MJD2000 TT] to compute it at, or None (it stays as it is).
    Aimed at a DSM point (``step.aim.kind`` "position"): skipped when a later TCM or DSM (``later``: the following
    steps) takes over its error - the DSM corrects it cheaply; otherwise it stays. ``skip_cost()`` gives
    (increase of the next maneuver's Δv [m/s], its name, its Δv with the TCM [m/s]) or None when it cannot be
    estimated; the increase goes to the log. With ``max_increase`` > 0 the TCM stays when the increase is larger
    or unknown.
    Aimed at a flyby or the arrival: skipping is usually expensive - the flyby magnifies the error (0.04 m/s before
    Venus became +88 m/s after it) - so the correction moves closer to the periapsis, to where it reaches the
    threshold, but never closer than NEAR_LEAD before; after a move ``fly`` passes it here only below TCM_REACHED x
    the threshold. The Δv needed grows as (time to periapsis)^-p: p = 1 for the first move, then from the attempts
    so far (``tried``: (time to periapsis [d], Δv [m/s]) of the earlier times of this TCM). A move that overshot the
    threshold goes back, no earlier than the first time. At the planned time (``tried`` empty), in this order:
    - Δv exactly 0: the TCM's zero guess already flies within the aim, ``solve`` made no step (TCMs start from a
      zero guess, and any Newton step moves it) - the flight without it is the same flight, it is not made.
    - Δv below ``result.ZERO_TCM`` (0.0 m/s in the report, hidden there): it stays where it is, neither moved nor
      skipped. Moved, it reached the threshold only next to the planet (0.25 d before, the floor before NEAR_LEAD)
      and cost m/s after the flyby; skipped, it left 1-5 km at the target - Hermes one, 0.00-0.01 m/s 120.8 d
      before the powered Mercury flyby (polishing, 0.42.21-0.42.23): skipped on an estimate of -2.5 to +1.5 m/s, Mercury missed by 1.95-4.89 km and
      the DSM after it 1.67-4.14 instead of 0.83-0.87 m/s; kept (threshold off), the final Δv the optimum's.
      Cassini 1997, 0.00-0.04 m/s 48.5 d before Earth skipped: Earth missed by 1220.6 m, the next TCM 0.0 → 0.68 m/s.
    - Before a flyby with a TCM or DSM after it, the skip is estimated (``skip_cost``): the TCM is skipped when that
      maneuver grows by at most the threshold (and ``max_increase``, if set). A moved TCM costs at least the
      threshold itself, and close to the planet its Δv goes into the arrival v∞, which the flyby turns into a larger
      error after it - Voyager 2, 0.13 m/s 432 d before Saturn: moved 19 d before it became 3.4 m/s and DSM 2 after
      Saturn 0.1 → 5.8 m/s; skipped, DSM 2 0.2 m/s.
    - Where it would reach the threshold less than NEAR_LEAD before the periapsis (``_threshold_lead``), it stays
      at the planned time below the threshold; so does a later move that would have to go there.
    - Otherwise it is moved, as above."""
    label = maneuver_name(step.name)
    aim = step.aim
    if aim.kind == "position":
        if any(s.kind in ("tcm", "dsm") for s in later):
            cost = skip_cost() if skip_cost is not None else None
            if max_increase > 0 and skip_cost is not None and (cost is None or cost[0] > max_increase):
                if on_message:
                    on_message(tr("nbody.tcm_below_threshold_kept_increase", label=label, dv=dv, limit=min_tcm,
                                  next=cost[1], increase=cost[0], max=max_increase) if cost is not None
                               else tr("nbody.tcm_below_threshold_kept_unknown", label=label, dv=dv, limit=min_tcm))
                return None
            if on_message:
                on_message(tr("nbody.tcm_below_threshold_skipped", label=label, dv=dv, limit=min_tcm)
                           + (tr("nbody.tcm_skip_increase", next=cost[1], increase=cost[0]) if cost else ""))
            return SKIP_TCM
        if on_message:
            on_message(tr("nbody.tcm_below_threshold_kept_last", label=label, dv=dv, limit=min_tcm))
        return None
    lead = aim.t - step.t
    target = _threshold_lead(lead, dv, min_tcm, tried)
    if dv >= min_tcm:
        target = min(target, tried[0][0]) if tried else target
        if target <= lead + 1.0 / 24:
            return None
        if on_message:
            on_message(tr("nbody.tcm_above_threshold_moved_back", label=label, dv=dv, limit=min_tcm,
                          body=body_name(aim.key), d0=lead, d=target))
        return aim.t - target
    if not tried and dv == 0.0:
        if on_message:
            on_message(tr("nbody.tcm_not_needed", label=label, body=body_name(aim.key)))
        return SKIP_TCM
    if not tried and dv < ZERO_TCM:
        if on_message:
            on_message(tr("nbody.tcm_practically_zero_kept", label=label, dv=dv, limit=min_tcm,
                          body=body_name(aim.key)))
        return None
    cost = None
    if aim.kind == "flyby" and not tried and skip_cost is not None and any(s.kind in ("tcm", "dsm") for s in later):
        cost = skip_cost()
        limit = min(min_tcm, max_increase) if max_increase > 0 else min_tcm
        if cost is not None and cost[0] <= limit:
            if on_message:
                on_message(tr("nbody.tcm_below_threshold_skipped_flyby", label=label, dv=dv, limit=min_tcm,
                              body=body_name(aim.key), next=cost[1], increase=cost[0]))
            return SKIP_TCM
    if target < NEAR_LEAD:
        if on_message:
            on_message(tr("nbody.tcm_below_threshold_kept_far", label=label, dv=dv, limit=min_tcm,
                          body=body_name(aim.key), d=target, near=NEAR_LEAD, d0=lead)
                       + (tr("nbody.tcm_moved_skip_increase", next=cost[1], increase=cost[0]) if cost else ""))
        return None
    t_later = aim.t - target
    if t_later <= step.t + 1.0 / 24:
        if on_message:
            on_message(tr("nbody.tcm_below_threshold_kept_close", label=label, dv=dv, limit=min_tcm,
                          body=body_name(aim.key)))
        return None
    if on_message:
        on_message(tr("nbody.tcm_below_threshold_moved", label=label, dv=dv, limit=min_tcm,
                      body=body_name(aim.key), d=aim.t - t_later)
                   + (tr("nbody.tcm_moved_skip_increase", next=cost[1], increase=cost[0]) if cost else ""))
    return t_later


def tcm_skip_cost(model, snap, step, later, stop):
    """Δv increase of the next maneuver after the TCM ``step`` if the TCM were skipped: (increase [m/s], its name, its
    Δv with the TCM [m/s]), or None when it cannot be estimated. The model stands at the TCM's target with the TCM done (after ``solve``) and is
    left so. Impulsive estimate: the next TCM or DSM solved from the target point with and without the TCM (from
    ``snap``, the state before it). The impulse at Pe of the target flyby (a ``pe_burn`` step before that maneuver)
    is made in both flights, as ``fly`` makes it: without it that maneuver would have to replace the whole impulse
    (Hermes one, 840 m/s at Mercury: DSM 1 4610 m/s instead of 25 m/s). Not estimated with the impulse of another
    flyby before that maneuver, or when its Newton iterations do not converge."""
    k = next((j for j, s in enumerate(later) if s.aim is not None and s.kind in ("tcm", "dsm")), None)
    if k is None:
        return None
    nxt, pe_burns = later[k], [s for s in later[:k] if s.kind == "pe_burn"]
    if any(s.ref != step.aim.key for s in pe_burns):
        return None
    with_tcm = snapshot(model)
    try:
        evaluate(model, snap, np.zeros(3), step.aim, stop)
        without = snapshot(model)
        dvs = []
        for s in (with_tcm, without):
            for burn in pe_burns:
                vb = model.body_rv(s.bodies, ref_index(model, burn.ref))[1]
                s = replace(s, v=s.v + burn.guess * unit(s.v - vb))
            s0 = move(model, s, nxt.t, None, stop) if nxt.t != s.t else s
            dv, _, _, _, ok, _ = solve(model, s0, nxt.guess, nxt.aim, True, stop)
            if not ok:
                return None
            dvs.append(float(np.linalg.norm(dv)))
    except FlightFailed:
        return None
    finally:
        model.set_state(with_tcm.t, with_tcm.bodies, [(with_tcm.r, with_tcm.v)])
    return dvs[1] - dvs[0], maneuver_name(nxt.name), dvs[0]


def taken_over_text(label, dv, tcm, tcm_dv, cost):
    """Log line of the maneuver that took over a skipped TCM: its Δv and the increase against the flight with the
    TCM (impulsive estimate of this maneuver with it, from tcm_skip_cost)."""
    if cost is None:
        return tr("nbody.took_over_skipped_tcm_unknown", label=label, dv=dv, tcm=tcm, tcm_dv=tcm_dv)
    return tr("nbody.took_over_skipped_tcm", label=label, dv=dv, tcm=tcm, tcm_dv=tcm_dv, increase=dv - cost[2],
              with_dv=cost[2])
