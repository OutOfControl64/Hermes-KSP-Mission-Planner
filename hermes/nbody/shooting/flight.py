"""The whole flight leg by leg (``fly``): escape, DSMs, TCMs and flybys solved in order on the n-body model."""

from dataclasses import replace
from typing import NamedTuple

import numpy as np

from hermes.i18n import tr
from hermes.astro.formulas import inclination_out_of_reach, unit
from hermes.report.labels import maneuver_name
from hermes.nbody.constants import DAY
from hermes.nbody.model import IntegrationError
from hermes.nbody.shooting.arrival import NBODY_INCLINATION_TOL, arrival_burn, arrival_burn_finite, choose_arrival_plane
from hermes.nbody.shooting.core import (Flight, FlightFailed, Snapshot, TOLERANCE, evaluate, finish_in_full,
                                        link_chains, make_encounter, make_maneuver, move, parking_control, ref_index,
                                        snapshot, solve)
from hermes.nbody.shooting.final import fly_final
from hermes.nbody.shooting.finite import finite_maneuver, finite_setup, finite_solve, rcs_fits
from hermes.nbody.shooting.replan import (MAX_TCM_MOVES, SKIP_TCM, TCM_OVERSHOOT, TCM_REACHED, refine_chain,
                                          small_tcm_decision, taken_over_text, tcm_skip_cost, tcm_time)

# With the cheap model, a TCM below this fraction of the threshold there is moved or skipped without finishing it in
# the full model, which would only confirm a Δv that differs by mm/s (Voyager 2, TCM after Uranus: 28 s).
CHEAP_TCM_DECISION = 0.9


def fly(model, start, steps, udp, correct=True, stop=None, on_message=None, burns=None, limit=None, cheap=None,
        tol=TOLERANCE, head=None):
    """Executes the steps from the ``start`` state.

    correct=False: patched-conic impulses without corrections, up to the first flyby/arrival
    (the flight beyond makes no sense anyway, since the probe misses the target).
    burns (BurnSettings): finite burns as in the Principia planner, centered on the impulse
    time; the control is the Frenet components in the maneuver frame.
    limit: only the first ``limit`` maneuvers are flown (up to the target of the last of them; a TCM skipped below
    the threshold does not count); the flyby chains are still linked over all the steps, so a maneuver before a
    leg without a DSM aims as in the full flight.
    head: the whole flight is flown, and ``Flight.head`` is the flight as it stood where ``limit=head`` would have
    ended it (a correction of only the next maneuver that also checks the rest, ``resume.resume_nbody``); a flight
    that breaks down past it (FlightFailed) ends there, not converged.
    A TCM correction smaller than the mission's ``min_tcm_dv_ms`` is moved closer to its target flyby, no closer than
    NEAR_LEAD (back again when it then grew above TCM_OVERSHOOT x the threshold, on again below TCM_REACHED x the
    threshold), skipped before a DSM or when it is zero, or kept where it is when practically zero or when it
    would reach the threshold only near the planet (``small_tcm_decision``); not a correction's TCM from the measured
    state (``tcm_now``), which stays where and as it is (only one of exactly zero Δv is not made). A moved TCM coasts
    from the probe's state without it at the latest earlier time of the TCM, not from the state after the previous
    maneuver.
    cheap (``model.CruiseModel`` of ``model``): each maneuver is solved in it - the Newton iterations, the flyby
    replan, the engine, the TCM time and the arrival plane - and then finished in ``model`` from that solution
    (``finish_in_full``: one or two flights of the probe alone), so the flight is the full model's. A TCM clearly
    below the threshold in it (CHEAP_TCM_DECISION) is moved or skipped on that Δv, without the full model.
    tol - the miss every maneuver aims below [m] (``core.solve``): POLISH_TOLERANCE when polishing; a hit is still
    below TOLERANCE.
    """
    return _SequentialFlight(model, start, steps, udp, correct, stop, on_message, burns, cheap, tol).run(limit, head)


def _cut(flight):
    """A copy of the flight as it stands (``fly(head=...)``): the lists copied, their items shared."""
    return Flight(maneuvers=list(flight.maneuvers), encounters=list(flight.encounters), track=list(flight.track),
                  converged=flight.converged, parking=flight.parking, final_orbit=flight.final_orbit)


class Outcome(NamedTuple):
    """One maneuver solved (``_SequentialFlight``): the control, the miss [m], hit, the track to its target,
    convergence, the size of the burn [m/s] and the probe mass after it [kg]."""
    dv: np.ndarray
    miss: float
    hit: bool
    track: list
    ok: bool
    dv_norm: float
    m_after: float


class _SequentialFlight:
    """One ``fly`` call: the settings fixed for the whole flight and the flight being built."""

    def __init__(self, model, start, steps, udp, correct, stop, say, burns, cheap, tol=TOLERANCE):
        self.model, self.start, self.steps, self.udp, self.tol = model, start, steps, udp, tol
        self.correct, self.stop, self.say, self.burns = correct, stop, say, burns
        self.it = cheap if correct and cheap is not None else model    # the model of the iterations and decisions
        self.max_revs = getattr(udp, "max_revs", 5)
        self.min_tcm = float(udp.config.min_tcm_dv_ms)
        self.max_skip = float(udp.config.max_tcm_skip_increase_ms)
        self.flight = Flight()
        self.taken_over = None     # TCM skipped before a DSM point: (its name, Δv, cost estimate) until the next one

    def run(self, limit, head=None):
        flight, steps = self.flight, self.steps
        snap = self.start
        if self.correct:
            link_chains(steps)
        if self.burns is not None:
            self.burns.rcs_used = 0.0
        flown = 0
        try:
            for k, step in enumerate(steps):
                if limit is not None and flown >= limit:
                    break
                if head is not None and flown >= head and flight.head is None:
                    flight.head = _cut(flight)
                flown += 1
                if self.it is not self.model:
                    # Near these times the cheap model flies in the full one: the start (maybe at a planet), the flybys
                    # passed and the planned ones.
                    self.it.encounters = ([self.start.t] + [e.t_pe for e in flight.encounters]
                                          + [s.aim.t for s in steps[k:]
                                             if s.aim is not None and s.aim.kind in ("flyby", "arrival")])
                if step.kind == "pe_burn":
                    snap = self._pe_burn(step, snap)
                    continue
                step = self._retime_and_plane(step, snap)
                step, out, skipped = self._maneuver(k, step, snap)
                if skipped:
                    flown -= 1
                flight.converged &= out.ok or not self.correct
                flight.track += out.track
                self._log_result(step, out, skipped)
                snap = snapshot(self.model)
                snap.m = out.m_after
                if not self._finish_target(step, out, snap):
                    break
        except (FlightFailed, IntegrationError, ValueError) as e:
            # Past the head (``fly(head=...)``) the rest is only checked: a flight breaking down there ends unconverged.
            # An integration error or a ValueError counts the same, because a correction of the next maneuver alone must
            # not fail on the part it only checks; ``Cancelled`` (the user's stop) is not caught.
            if flight.head is None:
                raise
            flight.converged = False
            if self.say:
                self.say(str(e))
        if head is not None and flight.head is None:
            flight.head = _cut(flight)
        return flight

    def _pe_burn(self, step, snap):
        """The burn at the periapsis of a flyby, as planned (the maneuver before the flyby aims with it). Returns the
        state after it."""
        model, burns, flight = self.model, self.burns, self.flight
        i = ref_index(model, step.ref)
        rb, vb = model.body_rv(snap.bodies, i)
        dv = step.guess * unit(snap.v - vb)
        if burns is None:
            flight.maneuvers.append(make_maneuver(model, step, snap, dv, 0.0, True, self.udp))
            return Snapshot(snap.t, snap.bodies, snap.r, snap.v + dv, snap.m)
        use_rcs = rcs_fits(burns, step.kind, abs(step.guess), snap.m)
        s0, ctx, comps, stage = finite_setup(model, burns, step, snap, snap.t, dv, self.stop, use_rcs=use_rcs)
        if ctx.engine_kind == "rcs":
            burns.rcs_used += abs(step.guess)
        (r, v, m1, bodies), dur = ctx.burn.run(s0.t, s0.bodies, s0.r, s0.v, s0.m, comps,
                                               s0.t + ctx.burn.engine.duration(abs(step.guess), s0.m) / DAY,
                                               ctx.basis, self.stop)
        ctx.last = (m1, dur)
        flight.maneuvers.append(finite_maneuver(model, step, s0, ctx, comps, 0.0, True, abs(step.guess),
                                                 stage, self.udp))
        return Snapshot(s0.t + dur / DAY, bodies, r, v, m1)

    def _retime_and_plane(self, step, snap):
        """The TCM after a flyby at its cheapest time (``tcm_time``) and the arrival plane (``choose_arrival_plane``)
        before solving the maneuver. Returns the step, retimed when needed."""
        if self.correct and step.retime and step.t > snap.t:
            t_tcm, note = tcm_time(self.it, snap, step, self.stop, self.say)
            if note is not None:
                step = replace(step, t=t_tcm)
                if self.say:
                    self.say(note)
        if self.correct:
            choose_arrival_plane(self.it, snap, step, self.stop, self.say)
        return step

    def _decide(self, k, step, tried, cost, dv_norm, at):
        """small_tcm_decision of the TCM of step k with Δv dv_norm, solved from the state ``at``; cost - the
        tcm_skip_cost of this TCM, computed once."""
        return small_tcm_decision(self.steps[k + 1:], step, dv_norm, self.min_tcm, self.say,
                                  lambda: cost.setdefault("cost", tcm_skip_cost(self.it, at, step, self.steps[k + 1:],
                                                                                self.stop)),
                                  self.max_skip, tried)

    def _maneuver(self, k, step, snap):
        """Solves the maneuver of step k from ``snap``. A small TCM is moved to another time (and solved there) or
        skipped. Returns (the step as flown, its Outcome, whether it was skipped)."""
        flight, burns, say = self.flight, self.burns, self.say
        pe_guess = step.chain.pe_burn.guess if step.chain is not None and step.chain.pe_burn is not None else None
        skipped, moves = None, 0
        # A correction's TCM from the measured state is not moved or skipped below the threshold: Merkury 1969 (a user's
        # plan), 1 d after DSM 1 burnt 0.1 % long, it was moved by weeks and the correction cost +998 m/s, +0.4 without.
        # Only one of exactly zero Δv (no Newton step: the flight without it is the same flight) is not made, as by
        # small_tcm_decision.
        fixed = step.name.get("key") == "tcm_now"
        tried = []             # (time to the target [d], Δv [m/s]) of this TCM at its earlier times
        cost = {}              # tcm_skip_cost of a TCM below the threshold, computed once per attempt
        coasts = [snap]        # the probe without this TCM: before it and at the burn starts of its earlier times
        while True:
            if moves:
                # A move to a later time coasts on from the latest of them (Cassini, TCM after Jupiter: 930 days to
                # 30 d before Saturn, 12 s each time); a move back from an earlier one.
                snap = max((s for s in coasts if s.t <= step.t), key=lambda s: s.t, default=coasts[0])
                flight.track = [p for p in flight.track if p[0] <= snap.t]

            def decide(dv_norm, at, step=step, tried=tried, k=k, cost=cost):
                return self._decide(k, step, tried, cost, dv_norm, at)

            early = []         # the decision on a small TCM taken on the cheap model's Δv (``unneeded``)

            def unneeded(dv_norm, at=snap, step=step, moves=moves, early=early, decide=decide):
                """Whether the TCM converged in the cheap model from ``at`` will not be made (decided on its Δv). Not
                for a zero Δv (no step from the zero guess): whether the flight without it is within the aim is the
                full model's flight to tell, the two models differ by kilometres."""
                if not (self.correct and step.kind == "tcm" and not fixed and moves < MAX_TCM_MOVES and dv_norm > 0.0
                        and dv_norm < CHEAP_TCM_DECISION * (TCM_REACHED if moves else 1.0) * self.min_tcm):
                    return False
                early.append(decide(dv_norm, at))
                return early[0] is not None

            if burns is None:
                snap, out = self._solve_impulse(step, snap, coasts, unneeded)
            else:
                out = self._solve_finite(step, snap, coasts, unneeded)
            tcm = self.correct and out.ok and step.kind == "tcm"
            small = (tcm and out.dv_norm < (TCM_REACHED if moves else 1.0) * self.min_tcm
                     and (not fixed or out.dv_norm == 0.0))
            if early:
                decision = early[0]
            elif not (small or (tcm and moves > 0 and out.dv_norm > TCM_OVERSHOOT * self.min_tcm)):
                if tcm and moves and out.dv_norm < self.min_tcm and say:
                    say(tr("nbody.tcm_moved_reached", label=maneuver_name(step.name), dv=out.dv_norm,
                           limit=self.min_tcm, pct=TCM_REACHED * 100))
                break
            else:
                decision = None if moves >= MAX_TCM_MOVES else decide(out.dv_norm, snap)
            if decision is None:
                break
            # The correction is not made now: the maneuver is removed (the flyby chain keeps the plan's
            # impulse at Pe) and the track recorded after the state it started from is dropped (for a move, when the
            # next time picks its starting state).
            removed = flight.maneuvers.pop()
            if burns is not None and removed.engine == "rcs":
                burns.rcs_used -= float(out.dv_norm)
            if pe_guess is not None:
                step.chain.pe_burn.guess = pe_guess
            if decision == SKIP_TCM:
                # The probe flies on without it and the next DSM or TCM corrects the trajectory (a zero TCM leaves
                # nothing to take over: the flight without it is the same).
                flight.track = [p for p in flight.track if p[0] <= snap.t]
                if out.dv_norm > 0.0:
                    self.taken_over = (maneuver_name(step.name), float(out.dv_norm), cost.get("cost"))
                res, hit, track = evaluate(self.model, snap, np.zeros(3), step.aim, self.stop)
                out = out._replace(miss=float(np.linalg.norm(res[0])), hit=hit, track=track, m_after=snap.m)
                skipped = True
                break
            # Before a flyby: the same correction later, closer to the target, where it is larger (or back after
            # an overshoot).
            tried.append((step.aim.t - step.t, float(out.dv_norm)))
            step, moves = replace(step, t=decision), moves + 1
        return step, out, skipped

    def _solve_impulse(self, step, snap, coasts, unneeded):
        """An impulsive maneuver at step.t solved for its target (with the replanned flyby chain); escape from a
        parking orbit with its control. Returns (the state of the burn, Outcome)."""
        model, it, stop, say, flight = self.model, self.it, self.stop, self.say, self.flight
        if step.t > snap.t:
            snap = move(model, snap, step.t, flight.track, stop)
            coasts.append(snap)
        control = parking_control(model, step, snap, stop=stop)
        guess = step.guess if control is None else np.array([float(np.linalg.norm(step.guess)), 0.0, 0.0])
        label = maneuver_name(step.name)
        dv, miss, hit, track, ok, jac = solve(it, snap, guess, step.aim, self.correct, stop, say, label,
                                              control=control, tol=self.tol)
        target = step.aim
        if self.correct and ok and hit and step.chain is not None and step.replan:
            refined = refine_chain(it, snap, dv, step, stop, say, label, self.max_revs, control=control)
            if refined is not None:
                dv, miss, target, hit, track, jac = refined
            elif it is model:
                _, hit, track = evaluate(model, snap, dv, step.aim, stop, control=control)
        if it is not model and not (ok and unneeded(float(np.linalg.norm(dv)), snap)):
            dv, miss, hit, track, ok, _ = finish_in_full(model, snap, dv, target, jac, stop, say,
                                                         tr("nbody.label_full_model", label=label), control=control,
                                                         tol=self.tol)
        if control is not None:
            flight.parking = control.matrix(dv)
            snap, dv = control.snapshot(dv), control.impulse(dv)[2]
        flight.maneuvers.append(make_maneuver(model, step, snap, dv, miss, ok, self.udp))
        return snap, Outcome(dv, miss, hit, track, ok, np.linalg.norm(dv), snap.m)

    def _solve_finite(self, step, snap, coasts, unneeded):
        """A finite burn solved for its target (``finite_solve``, with the engine choice). Returns its Outcome."""
        model, burns, flight = self.model, self.burns, self.flight
        s0, ctx, dv, miss, hit, track, ok, stage = finite_solve(model, burns, step, snap, self.correct, self.stop,
                                                                 self.say, flight.track, self.max_revs,
                                                                 None if self.it is model else self.it, unneeded,
                                                                 self.tol)
        if step.kind == "tcm":
            coasts.append(s0)
        if ctx.engine_kind == "rcs":
            burns.rcs_used += float(np.linalg.norm(dv))
        if ctx.parking is not None:
            flight.parking = ctx.parking
        flight.maneuvers.append(finite_maneuver(model, step, s0, ctx, dv, miss, ok,
                                                 float(np.linalg.norm(step.guess)), stage, self.udp))
        return Outcome(dv, miss, hit, track, ok, np.linalg.norm(dv), snap.m if stage else ctx.last[0])

    def _log_result(self, step, out, skipped):
        """The maneuver's result in the log, and the note on the maneuver that takes a skipped TCM over."""
        say = self.say
        if say and self.correct and not skipped:
            say(tr("nbody.label_result_dv_dv_m",
                   label=maneuver_name(step.name), dv=out.dv_norm, km=out.miss / 1e3, tol=TOLERANCE / 1e3)
                + ("" if out.ok else tr("common.not_converged")))
        if self.taken_over is not None and not skipped and step.kind in ("tcm", "dsm"):
            if say and self.correct:
                say(taken_over_text(maneuver_name(step.name), float(out.dv_norm), *self.taken_over))
            self.taken_over = None

    def _finish_target(self, step, out, snap):
        """The encounter at the maneuver's target (with the arrival inclination check) and the burn at the arrival
        (orbit insertion or the orbit around the Sun after the last flyby). Returns False when the flight ends there:
        a flight without corrections ends at its first encounter."""
        aim, model, flight, say = step.aim, self.model, self.flight, self.say
        if aim.kind not in ("flyby", "arrival"):
            return True
        flight.encounters.append(make_encounter(model, aim, out.hit, out.miss, out.ok))
        enc = flight.encounters[-1]
        if say and self.correct and aim.kind == "arrival" and inclination_out_of_reach(
                aim.inclination, enc.inclination, NBODY_INCLINATION_TOL):
            say(tr("nbody.inclination_out_of_reach", i=aim.inclination, reached=enc.inclination))
        if not self.correct:
            return False
        if aim.kind == "arrival":
            udp, burns = self.udp, self.burns
            if udp.config.target_type == "sun_orbit":
                # The last flyby: the orbit around the Sun after it (and the burn at aphelion when it misses
                # the target), only when its periapsis is hit.
                arrival = None
                if out.hit:
                    arrival, flight.final_orbit = fly_final(model, snap, aim, udp, burns, flight.track, self.stop)
            else:
                # Finite burn only when the periapsis is hit: after a miss (probe far
                # from the target) choosing the burn time makes no sense - the impulse stays.
                arrival = (arrival_burn(model, aim, udp.config) if burns is None or not (out.hit and out.ok)
                           else arrival_burn_finite(model, aim, udp, burns, snap, self.stop))
            if arrival is not None:
                flight.maneuvers.append(arrival)
        return True
