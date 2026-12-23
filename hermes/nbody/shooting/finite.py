"""Finite burns in shooting: the burn set up from an impulse, solved for the target (with the replanned chain) and
recorded; the check whether a burn fits within the RCS limits, the engine choice and the engines and masses of a
plan's burns (the plan start of multiple shooting)."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from hermes.i18n import tr
from hermes.astro.bodies import body_name
from hermes.report.labels import maneuver_name
from hermes.nbody.constants import DAY
from hermes.nbody.result import Maneuver
from hermes.nbody.shooting.core import (BurnContext, Snapshot, evaluate, finish_in_full, gravity, move, parking_control,
                                        ref_index, solve, TOLERANCE)
from hermes.nbody.shooting.replan import refine_chain


def rcs_fits(burns, kind, dv, m0):
    """Whether a maneuver of kind kind with Δv [m/s] at mass m0 [kg] fits within the RCS limits and budget.

    Escape with a rocket stage never uses RCS."""
    return rcs_misfit(burns, kind, dv, m0) is None


def rcs_misfit(burns, kind, dv, m0):
    """Why a maneuver (as in ``rcs_fits``) cannot use RCS: the exceeded limit as a log text, "" when RCS is not
    used for this maneuver at all (disabled, kind not in the list, escape by a rocket stage), None when it fits."""
    if burns is None or burns.rcs is None or kind not in burns.rcs_kinds:
        return ""
    if kind == "escape" and burns.escape_by_stage:
        return ""
    if burns.rcs_max_dv > 0 and dv > burns.rcs_max_dv:
        return tr("nbody.rcs_over_dv", max=burns.rcs_max_dv)
    if burns.rcs_max_burn > 0 and (t := burns.rcs.duration(dv, m0)) > burns.rcs_max_burn:
        return tr("nbody.rcs_over_burn", t=t, max=burns.rcs_max_burn, m=m0)
    if burns.rcs_budget > 0 and burns.rcs_used + dv > burns.rcs_budget:
        return tr("nbody.rcs_over_budget", used=burns.rcs_used, dv=dv, budget=burns.rcs_budget)
    return None


def burn_engine(burns, kind, use_rcs, mass):
    """Engine of a finite burn of a maneuver of ``kind``: (engine, engine kind "main" / "rcs" / "stage", whether the
    escape stage performs it, mass at the burn start [kg]). use_rcs - the burn fits the RCS limits (``rcs_fits``),
    mass - the probe's mass (the stage burns from ``burns.stage_mass``)."""
    stage = kind == "escape" and burns.escape_by_stage
    use_rcs = use_rcs and not stage and burns.rcs is not None
    engine = burns.escape_engine if stage else burns.rcs if use_rcs else burns.engine
    engine_kind = "stage" if stage else "rcs" if use_rcs else "main"
    return engine, engine_kind, stage, (burns.stage_mass if stage else mass)


def planned_burns(burns, plan, mass):
    """Engines and start masses of a plan's finite burns, as sequential shooting first chooses them: plan - [(maneuver
    kind, Δv [m/s])] in time order, mass - the probe's mass before the first one [kg]. The engine is chosen on the
    planned Δv (``rcs_fits``, ``burn_engine``, with the RCS budget used by the burns before), the mass is carried
    from burn to burn by the rocket equation (the escape stage leaves the probe's mass as it is). Returns
    [(engine, mass at the burn start)]."""
    burns = replace(burns, rcs_used=0.0)
    out = []
    for kind, dv in plan:
        engine, engine_kind, stage, m0 = burn_engine(burns, kind, rcs_fits(burns, kind, dv, mass), mass)
        out.append((engine, m0))
        if engine_kind == "rcs":
            burns.rcs_used += dv
        if not stage:
            mass = engine.mass_after(dv, m0)
    return out


def finite_setup(model, burns, step, snap, t_imp, guess_vec, stop, track=None, use_rcs=False):
    """Preparation of a finite burn centered on the impulse time t_imp.

    Returns (state at the burn start, BurnContext, Frenet components from the impulse, probe mass
    after the burn computed separately for the escape stage). use_rcs: burn with RCS engines
    (engine kind in BurnContext.engine_kind)."""
    from hermes.nbody.burns import FiniteBurn

    engine, engine_kind, stage, m0 = burn_engine(burns, step.kind, use_rcs, snap.m)
    fb = FiniteBurn(burns.model, engine, ref_index(model, step.ref), burns.frenet)

    def grav(bodies, r):
        return gravity(model, bodies, r)

    at_imp = move(model, snap, t_imp, track, stop)
    t, n, b = fb.basis(at_imp.bodies, at_imp.r, at_imp.v, grav)
    comps = np.array([guess_vec @ t, guess_vec @ n, guess_vec @ b])
    t_start = t_imp - engine.duration(float(np.linalg.norm(comps)), m0) / 2 / DAY
    start = move(model, at_imp, t_start, stop=stop)
    start = Snapshot(start.t, start.bodies, start.r, start.v, m0)
    ctx = BurnContext(fb, fb.basis(start.bodies, start.r, start.v, grav), engine_kind=engine_kind)
    return start, ctx, comps, stage


def finite_maneuver(model, step, start, ctx, comps, miss, converged, dv_impulse, stage, udp):
    """Record of a finite burn: Frenet components in its frame, duration, masses, engine."""
    m1, dur = ctx.last
    i = ref_index(model, step.ref)
    rb, vb = model.body_rv(start.bodies, i)
    t, n, b = ctx.basis
    comps = np.asarray(comps, dtype=float)
    dv_vec = comps[0] * t + comps[1] * n + comps[2] * b
    eng = ctx.burn.engine
    frame = "helio" if step.ref == "sun" else f"inertial:{step.ref}"
    comp = {"frame": frame, "tangent": float(comps[0]), "normal": float(comps[1]), "binormal": float(comps[2])}
    return Maneuver(kind=step.kind, name=step.name, t=start.t + dur / 2 / DAY, ref=step.ref,
                    dv=dv_vec, r_rel=start.r - rb, v_rel=start.v - vb, mu_ref=model.system.bodies[i].mu,
                    dv_pc=step.dv_pc, leg=step.leg, miss=miss, converged=converged, components=[comp],
                    finite=True, t_start=start.t, duration=dur, mass_before=start.m, mass_after=m1,
                    dv_impulse=dv_impulse, engine=ctx.engine_kind, thrust=float(eng.thrust), isp=float(eng.isp),
                    stage=bool(stage), frenet=bool(ctx.burn.frenet))


class FiniteSolution(NamedTuple):
    """Result of ``finite_solve``: the state at the burn start, its BurnContext, the Frenet components, the miss [m],
    hit, track, convergence and whether a rocket stage performs it (escape)."""
    s0: Snapshot
    ctx: BurnContext
    comps: np.ndarray
    miss: float
    hit: bool
    track: list
    ok: bool
    stage: bool


@dataclass
class _Attempt:
    """A finite burn solved with one engine (``finite_solve``): u - the control (Frenet components, or the escape
    control), aim - the target it reached, replanned - the flyby target replanned by it or before it (or None),
    jac - the Jacobian of the miss at u for aim in the model it was solved in (``Solution.jac``)."""
    s0: Snapshot
    ctx: BurnContext
    control: object
    label: str
    aim: object
    replanned: object
    u: np.ndarray
    miss: float
    hit: bool
    track: list
    ok: bool
    stage: bool
    jac: np.ndarray | None = None

    def burn(self):
        """(Frenet components, their basis) of the burn."""
        return (self.u, self.ctx.basis) if self.control is None else self.control.burn(self.u)[2:]

    def size(self):
        return float(np.linalg.norm(self.burn()[0]))

    def vector(self):
        """The burn's Δv vector (ICRF): the guess of an attempt with another engine."""
        comps, (t, n, b) = self.burn()
        return comps[0] * t + comps[1] * n + comps[2] * b


def finite_solve(model, burns, step, snap, correct, stop, on_message, track, max_revs=5, cheap=None, unneeded=None,
                 tol=TOLERANCE):
    """Finite burn corrected by shooting, with engine choice (RCS or main).

    Δv is known only after the correction, so the first attempt uses the engine indicated by the
    plan's Δv (TCM: zero → RCS first), and when the result does not match the choice - one retry
    with the other engine. An RCS result that exceeds the limits after the correction is performed by the
    main engine. The retry aims at the flyby the first attempt replanned (``refine_chain``): it arrives the same
    within the tolerance, so a second replan gives the same target (Voyager 2, DSM 2: the same periapsis, almost
    4 minutes later).
    cheap (``model.CruiseModel`` of ``model``): the attempts are solved in it and the chosen one is finished in
    ``model``; when the full model's Δv no longer fits the RCS limits (a borderline Δv), the main engine finishes it.
    unneeded(Δv [m/s]) - with ``cheap``: True when the converged burn will not be made (a small TCM moved or
    skipped, decided on the cheap model's Δv); it is then returned as solved in the cheap model, without the full
    one.
    tol - the miss the attempts aim below [m] (``core.solve``).
    Returns a FiniteSolution (state at the burn start, BurnContext, Frenet components, miss, hit, track, convergence,
    escape stage)."""
    solver = _FiniteSolver(model, burns, step, snap, correct, stop, on_message, max_revs, cheap, tol)
    return solver.run(track, unneeded)


class _FiniteSolver:
    """One ``finite_solve`` call: the settings fixed for the burn and its attempts with one engine each."""

    def __init__(self, model, burns, step, snap, correct, stop, say, max_revs, cheap, tol=TOLERANCE):
        self.model, self.burns, self.step, self.snap, self.tol = model, burns, step, snap, tol
        self.correct, self.stop, self.say, self.max_revs = correct, stop, say, max_revs
        self.it = cheap if correct and cheap is not None else model    # the model the attempts are solved in
        self.t_imp = max(step.t, snap.t)

    def run(self, track, unneeded):
        """The burn with the engine choice (``finite_solve``); track - the flight's track, extended by the first
        attempt's flight to the burn. Returns a FiniteSolution."""
        burns, step, snap, say = self.burns, self.step, self.snap, self.say
        guess = np.asarray(step.guess, dtype=float)
        use_rcs = rcs_fits(burns, step.kind, float(np.linalg.norm(guess)), snap.m)
        first = chosen = self.attempt(guess, use_rcs, track)
        if (self.correct and burns.rcs is not None and first.ctx.engine_kind != "stage"
                and self.fits(first.ok, first.size()) != use_rcs):
            if use_rcs:
                self.repeating(first.size())
                chosen = self.retry(first, False)
            else:
                if say:
                    say(tr("nbody.label_dv_dv_m_s", label=maneuver_name(step.name), dv=first.size()))
                chosen = self.retry(first, True)
                if not self.fits(chosen.ok, chosen.size()):
                    chosen = self.retry(first, False)
        if self.it is not self.model and unneeded is not None and chosen.ok and unneeded(chosen.size()):
            return self.conclude(chosen, full=False)
        out = self.conclude(chosen)
        if (self.it is not self.model and out.ctx.engine_kind == "rcs"
                and not self.fits(out.ok, float(np.linalg.norm(out.comps)))):
            self.repeating(float(np.linalg.norm(out.comps)))
            out = self.conclude(self.retry(first, False))
        return out

    def attempt(self, vec, use_rcs, rec=None, aim=None):
        """One attempt with the given engine, solved in ``it``; vec - the Δv guess (ICRF), rec - the track the
        flight to the burn is recorded in, aim - a flyby target replanned earlier, aimed at without replanning.
        Returns an _Attempt."""
        model, it, step, stop, say = self.model, self.it, self.step, self.stop, self.say
        correct = self.correct
        s0, ctx, comps0, stage = finite_setup(model, self.burns, step, self.snap, self.t_imp, vec, stop, rec, use_rcs)
        label = maneuver_name({**step.name, "rcs": ctx.engine_kind == "rcs"})
        control = None
        if step.kind == "escape":
            def basis(r, v):
                return ctx.burn.basis(s0.bodies, r, v, lambda b, x: gravity(model, b, x))
            control = parking_control(model, step, s0, basis, stop)
            comps0 = np.array([float(np.linalg.norm(comps0)), 0.0, 0.0])
        dv, miss, hit, trk, ok, jac = solve(it, s0, comps0, aim or step.aim, correct, stop, say, label, ctx, control,
                                            tol=self.tol)
        replanned = aim
        if aim is None and correct and ok and hit and step.chain is not None and step.replan:
            refined = refine_chain(it, s0, dv, step, stop, say, label, self.max_revs, ctx, control)
            if refined is not None:
                dv, miss, replanned, hit, trk, jac = refined
            elif it is model:
                _, hit, trk = evaluate(model, s0, dv, step.aim, stop, ctx, control)
        return _Attempt(s0, ctx, control, label, replanned or step.aim, replanned, dv, miss, hit, trk, ok, stage, jac)

    def retry(self, a, use_rcs):
        """Attempt ``a`` with the other engine, at the flyby it replanned; when it does not reach it, replanning
        again. Returns the new _Attempt."""
        if a.replanned is not None:
            if self.say:
                self.say(tr("nbody.label_aims_replanned_flyby", label=maneuver_name(self.step.name),
                            body=body_name(a.replanned.key)))
            b = self.attempt(a.vector(), use_rcs, aim=a.replanned)
            if b.ok and b.hit:
                return b
        return self.attempt(a.vector(), use_rcs)

    def conclude(self, a, full=True):
        """The result of attempt ``a``: finished in ``model`` when it was solved in the cheap one (and ``full``),
        with the escape control turned into the burn. Returns a FiniteSolution."""
        if self.it is not self.model and full:
            a.u, a.miss, a.hit, a.track, a.ok = self.finish(a)
        s0, ctx = a.s0, a.ctx
        comps, basis = a.burn()
        if a.control is not None:
            ctx.parking = a.control.matrix(a.u)
            s0, ctx.basis = a.control.snapshot(a.u), basis
        return FiniteSolution(s0, ctx, comps, a.miss, a.hit, a.track, a.ok, a.stage)

    def finish(self, a):
        """Attempt ``a``, solved in the cheap model, finished in ``model`` from its control and at its target, with
        the probe alone (``finish_in_full``). Returns (control, miss [m], hit, track, convergence)."""
        return finish_in_full(self.model, a.s0, a.u, a.aim, a.jac, self.stop, self.say,
                              tr("nbody.label_full_model", label=a.label), a.ctx, a.control, tol=self.tol)[:5]

    def fits(self, ok, size):
        """Whether a burn of Δv size [m/s] that converged (ok) fits within the RCS limits."""
        return ok and rcs_fits(self.burns, self.step.kind, size, self.snap.m)

    def repeating(self, size):
        """The log note that the burn of Δv size [m/s] is repeated with the main engine, and why."""
        if self.say:
            reason = rcs_misfit(self.burns, self.step.kind, size, self.snap.m) or tr("nbody.rcs_not_converged")
            self.say(tr("nbody.label_dv_dv_m_s_repeating_with_the", label=maneuver_name(self.step.name), dv=size,
                        reason=reason))
