"""The optimization of the multiple-shooting problem (trust-region steps from SLSQP subproblems in the null space of
the junctions, judged by a merit function; continuity restored when a step fails; stop criteria) and the polishing by
sequential shooting into one continuous flight (``optimize_and_polish``)."""

import math
from dataclasses import asdict, dataclass, field
from typing import NamedTuple

import numpy as np

from hermes.i18n import tr
from hermes.nbody import shooting as sh
from hermes.astro.formulas import unit
from hermes.report.labels import optimization_message
from hermes.nbody.constants import DAY
from hermes.cancel import Cancelled
from hermes.nbody.model import IntegrationError, merged_note, minor_reduction
from hermes.nbody.stages import CRUISE_DAYS, cruise_reduction
from hermes.nbody.result import flight_dv
from hermes.nbody.shooting import Aim, Step, lstsq
from hermes.nbody.multishoot.nodes import NodeBurner, POS, T_MARGIN, VEL, cruise_stretches
from hermes.nbody.multishoot.problem import Problem


# --- polishing: one continuous flight with targets from the optimization --------------------

def polish_steps(problem, x, udp, tcm_delay):
    """Sequential shooting steps with impulses and targets from the optimization solution.

    The flybys keep their targets from the optimization (``Step.replan`` False): a leg without a DSM after a flyby
    is already continuous there, and replanning the flyby from Lambert arcs (as sequential shooting does from the
    conic plan) would lose that - Voyager 2 got an 11 m/s TCM after Uranus on a ballistic optimum.

    Returns (steps, start state relative to the planet on the rotated parking orbit [m, m/s]; None when
    the flight starts from a state measured in the game - the "start" node)."""
    states = problem.node_states(x)
    eph_model = problem.ephemeris_model()
    nodes = problem.nodes
    steps = []
    start_rel = None
    esc = next((k for k, node in enumerate(nodes) if node.kind == "escape"), None)
    if esc is not None and not nodes[esc].measured:
        planet = np.concatenate(eph_model.body_rv(states[esc].bodies, nodes[esc].body))
        start_rel = states[esc].Xm - planet

    def aim_for(k):
        node, s = nodes[k], states[k]
        if node.kind == "dsm":
            rs = eph_model.body_rv(s.bodies, 0)[0]
            return Aim("position", s.t, position=s.Xm[:3] - rs)
        r, v = s.rel[:3], s.rel[3:]
        h = unit(np.cross(r, v))
        return Aim("flyby" if node.kind == "flyby" else "arrival", s.t, node.body, node.key, node.mu,
                   float(np.linalg.norm(r)), h, node.pole, number=node.number)

    def following(k):
        """Index of the next node that is a target (skipping free-flight nodes)."""
        k += 1
        while nodes[k].kind == "coast":
            k += 1
        return k

    phys = problem.physical(x)

    def guess(node, s):
        """Maneuver Δv vector for the polishing step. Finite burn: Xp − Xm is not the Δv - for a DSM the variable
        vector, for the escape the variable magnitude (only it is used) along the velocity change."""
        dv = s.Xp[3:] - s.Xm[3:]
        if node.burn is None:
            return dv
        v = phys[node.offset:node.offset + node.size]
        if node.kind == "dsm":
            return np.array(v[7:10])
        size = math.hypot(v[7], v[8]) if node.measured else abs(v[1])
        return size * unit(dv) if np.linalg.norm(dv) > 0 else np.array([size, 0.0, 0.0])

    for k, (node, s) in enumerate(zip(nodes, states)):
        if node.kind == "escape":
            steps.append(Step("escape", node.name, s.t, node.key, guess(node, s), node.dv_pc,
                              aim_for(following(k)), 0, measured=node.measured))
        elif node.kind == "dsm":
            steps.append(Step(node.maneuver or "dsm", node.name, s.t, node.ref, guess(node, s), node.dv_pc,
                              aim_for(following(k)), node.leg))
        elif node.kind == "flyby":
            if node.powered:
                steps.append(Step("pe_burn", node.name, s.t, node.key, float(problem.physical(x)[node.offset + 7]),
                                  node.dv_pc, None, node.leg))
            nxt = following(k)
            if nodes[nxt].kind != "dsm":
                steps.append(Step("tcm", {"key": "tcm", "n": node.number, "body": node.key},
                                  s.t + tcm_delay, "sun", np.zeros(3), None, aim_for(nxt), node.leg))
    for step in steps:
        step.replan = False
    return steps, start_rel


@dataclass
class OptimizeResult:
    x: np.ndarray
    dv_start: float            # sum of Δv before optimization [m/s]
    dv_end: float
    defect_r: float            # largest position discontinuity [m]
    defect_v: float            # largest velocity discontinuity [m/s]
    iterations: int
    evaluations: int
    success: bool
    message: dict | None       # end code (labels.optimization_message)
    history: list = field(default_factory=list)
    stopped: bool = False      # interrupted by Stop - x is the best accepted point so far
    worst: str = ""            # junction with the largest discontinuity at x (Problem.worst_junction)
    full_subproblems: int = 0  # steps from the subproblem over all variables (``_subproblem``: the reduced one failed)


# Penalty in the merit function: m/s per unit of discontinuity (1000 km or 1 m/s). Small, because continuity
# is enforced anyway by the subproblem (its normal step closes the linearized junctions), and the arcs are nearly
# linear (prediction error on the order of kilometers) - at 100, hundred-kilometer residuals on over a hundred
# components ate up the gain from the step and the trust region did not grow.
MERIT = 10.0
# Penalty for violated explicit inequalities (flyby periapsis bounds, node order): 10 m/s per km below the bound.
# With MERIT a flyby 75 km below its lowest periapsis cost less than 1 m/s, less than the Δv it saved.
INEQ_MERIT = 1e4
INEQ_TOL = 1e-6        # tolerated violation in the correction step (1 m, 1 ms)
INEQ_PASSES = 4        # correction step: at most this many rounds of adding violated inequalities
# The subproblem in the null space of the junctions (``_reduced_subproblem``).
# Share of the box the normal step (toward continuity) may use; the rest is left to the step that lowers Δv. With
# the whole box the tangential SLSQP failed far more often on subproblems far from continuity (it has to restore the
# explicit constraints from a corner of the box).
NORMAL_SHARE = 0.8
# Singular values of the continuity Jacobian below this fraction of the largest count as its null space: at the
# largest box (1e4) such a direction changes the linearized junctions by less than a millimetre.
RANK_TOL = 1e-12
# The tangential variables are scaled so that the first SLSQP step (steepest descent with a unit Hessian) spans
# this many boxes. Unscaled, that step is the gradient itself (about 1 against a box of 10-1000) and SLSQP needed
# 150-380 iterations to walk to the box; with 10 it takes 35-95, with 100 and more it starts to give up on roundoff.
STEP_BOXES = 10.0
FLAT_GRADIENT = 1e-6   # objective gradient in the null space [m/s per unit] below which it does not set that scale
# Quadratic penalty for violating the linearized continuity in the subproblem over all variables
# (``_penalty_subproblem``).
PENALTY = 1e4
# SLSQP iterations per subproblem (MissionConfig.nbody_subproblem_iter). At the former 200 the subproblem of Voyager 2
# (165 variables) hit the limit in 33 of 34 iterations and its truncated steps stalled the optimization at 1.9 m/s;
# with 1000 it converged after 300-600 SLSQP iterations and the optimization reached zero Δv.
SUBPROBLEM_ITER = 500
DEFECT_TOL = 1e-3      # permitted discontinuity: 1 km and 1 mm/s
# Discontinuity below which the stagnation criterion may end the optimization: 10 km and 1 cm/s. Steps near the
# optimum keep leaving a few mm/s at the junctions; the final Newton steps close them (changing Δv by mm/s).
STALL_TOL = 10 * DEFECT_TOL
# Default stagnation stop: Δv fell by less than STALL_DV [m/s] over the last STALL_ITERS accepted steps. A rejected
# step leaves x and Δv as they were while the box shrinks, so it does not count: counted per iteration, the box
# swinging between a too large step (rejected) and a half as large one (accepted) ended 20 of 26 such stops in the
# user's runs (Cassini 1997, Juno 2011) with only one or two accepted steps in the window, e.g. Cassini 1997 at 0.6 m/s
# over 5 iterations with 21 m/s over its last 5 accepted steps. Which big steps are rejected also hinges on roundoff
# (Merkury 1969: 4634.5 m/s with one BLAS thread count, 4620.2 m/s with another).
STALL_ITERS, STALL_DV = 5, 2.0
# Default stop after this many rejected steps in a row (MissionConfig.nbody_max_rejected, 0 = no limit). In the user's
# runs the 155 runs of rejected steps were at most 5 long, each ended by an accepted step (after 4-5: 0.1-0.4 m/s);
# 8 never ends those runs and bounds an endless one (the box then shrank 256 times).
MAX_REJECTED = 8
ZERO_DV = 1e-2        # Δv of all maneuvers together [m/s] below which there is nothing left to optimize
NO_STEP_ITERS = 3      # stop after this many iterations in a row in which the subproblem gave no step and x did not move
RESTORE_STEPS = 5      # Newton steps on continuity alone: when the subproblem gives no step, and at the end
# Radial velocity of a flyby or arrival node [m/s] at the end of the optimization above which the log warns that the
# node is off its periapsis (polishing burns at the real periapsis, so it then flies another flyby).
PERIAPSIS_TOL = 1.0


def _box_lstsq(a, b, lb, ub):
    """Least-squares solution of a·d = b inside the box lb ≤ d ≤ ub: the minimum-norm one when it fits, otherwise
    bounded least squares (BVLS)."""
    from scipy.optimize import lsq_linear

    d = np.linalg.lstsq(a, b, rcond=RANK_TOL)[0]
    if np.all(d >= lb) and np.all(d <= ub):
        return d
    return np.clip(lsq_linear(a, b, bounds=(lb, ub), method="bvls").x, lb, ub)


def _reduced_subproblem(problem, x, c, Jc, delta, lo, hi, maxiter=SUBPROBLEM_ITER):
    """Composite step d = dn + Z·y (Byrd-Omojokun) with the linearized continuity as an equality instead of a penalty.

    Normal step dn: least squares on the linearized continuity c + Jc·d = 0 together with the linearized explicit
    equalities (the nodes stay at their periapsis while the junctions close, as in ``_correction``), inside
    NORMAL_SHARE of the box. Tangential step: SLSQP over y only, Z - an orthonormal basis of the null space of Jc, so
    the continuity stays where the normal step left it; the objective and the explicit constraints are computed
    exactly at x + d, and the box |d| ≤ Δ becomes linear inequalities in y. Variables that the bounds hold in place
    (the time of the "start" node) are left out of both steps.

    The null space has as many dimensions as the problem has degrees of freedom (variables − 6 per junction: 40 of
    160 for Merkury 1969), against all the variables of ``_penalty_subproblem``, whose penalty Hessian SLSQP also has
    to learn by BFGS updates: the step is the same within the solver tolerance (the linearized continuity closed
    exactly instead of to about 1.5 km) in 8-10 times less time, see development notes.

    Returns (d, None), or (d, SLSQP message) when SLSQP gave up (iteration limit, no descent direction) - such a
    step may violate the explicit constraints; None when Jc has no null space among the free variables (nothing to
    optimize once the junctions are closed)."""
    from scipy.optimize import minimize

    n = len(x)
    lb, ub = np.maximum(-delta, lo - x), np.minimum(delta, hi - x)
    free = ub > lb
    lb, ub = np.minimum(lb[free], 0.0), np.maximum(ub[free], 0.0)
    Jf = Jc[:, free]
    _, _, eq, Jeq, _, _ = problem.explicit(x)
    dn = np.zeros(n)
    dn[free] = _box_lstsq(np.vstack([Jf, Jeq[:, free]]), -np.concatenate([c, eq]), NORMAL_SHARE * lb,
                          NORMAL_SHARE * ub)
    _, sv, vt = np.linalg.svd(Jf)
    rank = int(np.count_nonzero(sv > RANK_TOL * sv[0])) if sv.size else 0
    if rank == vt.shape[0]:
        return None
    Z = np.zeros((n, vt.shape[0] - rank))
    Z[free] = vt[rank:].T
    start = problem.explicit(x + dn)
    # y in units that make the first SLSQP step about STEP_BOXES boxes long (see STEP_BOXES).
    unit = math.sqrt(STEP_BOXES * delta / max(float(np.linalg.norm(Z.T @ start[1])), FLAT_GRADIENT))
    Zu = Z * unit
    box = np.vstack([Z[free], -Z[free]])
    y0 = np.zeros(Z.shape[1])
    last = [y0.tobytes(), (dn, start)]

    def point(y):
        # SLSQP asks for the objective, the gradient and both constraint groups at the same point one after
        # another; problem.explicit computes all of them at once, so compute it once per point.
        key = y.tobytes()
        if last[0] != key:
            d = dn + Zu @ y
            last[:] = key, (d, problem.explicit(x + d))
        return last[1]

    def inequalities(y):
        d, e = point(y)
        return np.concatenate([e[4], (d[free] - lb) / unit, (ub - d[free]) / unit])

    cons = [{"type": "eq", "fun": lambda y: point(y)[1][2], "jac": lambda y: point(y)[1][3] @ Zu},
            {"type": "ineq", "fun": inequalities, "jac": lambda y: np.vstack([point(y)[1][5] @ Zu, box])}]
    res = minimize(lambda y: point(y)[1][0], y0, jac=lambda y: Zu.T @ point(y)[1][1], method="SLSQP",
                   constraints=cons, options={"maxiter": maxiter, "ftol": 1e-10})
    d = dn + Zu @ res.x
    d[free] = np.clip(d[free], lb, ub)
    return d, (None if res.success else str(res.message))


def _penalty_subproblem(problem, x, c, Jc, delta, lo, hi, maxiter=SUBPROBLEM_ITER):
    """Step d: min f(x+d) + PENALTY·|c + Jc·d|² subject to the explicit constraints at x+d and |d| ≤ Δ, at most
    ``maxiter`` SLSQP iterations. Over all variables, so several times slower than ``_reduced_subproblem``, but
    always feasible at d = 0: the continuity is only penalized."""
    from scipy.optimize import minimize

    last = [None, None]

    def explicit(d):
        # See ``_reduced_subproblem``: problem.explicit once per point.
        key = d.tobytes()
        if last[0] != key:
            last[:] = key, problem.explicit(x + d)
        return last[1]

    def fun(d):
        r = c + Jc @ d
        return explicit(d)[0] + PENALTY * (r @ r)

    def jac(d):
        r = c + Jc @ d
        return explicit(d)[1] + 2 * PENALTY * (Jc.T @ r)

    cons = [{"type": "eq", "fun": lambda d: explicit(d)[2], "jac": lambda d: explicit(d)[3]},
            {"type": "ineq", "fun": lambda d: explicit(d)[4], "jac": lambda d: explicit(d)[5]}]
    bounds = list(zip(np.maximum(-delta, lo - x), np.minimum(delta, hi - x)))
    res = minimize(fun, np.zeros_like(x), jac=jac, method="SLSQP", constraints=cons, bounds=bounds,
                   options={"maxiter": maxiter, "ftol": 1e-10})
    return res.x, (None if res.success else str(res.message))


def _keeps_explicit(problem, x):
    """Whether point x satisfies the explicit constraints within INEQ_TOL."""
    if not np.all(np.isfinite(x)):
        return False
    _, _, eq, _, ineq, _ = problem.explicit(x)
    return bool(np.all(np.abs(eq) <= INEQ_TOL) and np.all(ineq >= -INEQ_TOL))


def _subproblem(problem, x, c, Jc, delta, lo, hi, maxiter=SUBPROBLEM_ITER, count=None):
    """Step d of an iteration from point x with the discontinuity c and its Jacobian Jc, inside the box
    max(−Δ, lo − x) ≤ d ≤ min(Δ, hi − x): (d, SLSQP failure message or None).

    The step in the null space of the junctions (``_reduced_subproblem``). When it fails - SLSQP gave up at a step
    that violates the explicit constraints, Jc has no null space, or the linear algebra broke down - the subproblem
    over all variables (``_penalty_subproblem``) takes over: with the continuity fixed by the normal step the
    explicit constraints may have no solution inside the box (far from continuity), while the penalized one always
    has d = 0. A step SLSQP gave up on that keeps the explicit constraints is used as it is (as the penalized one
    always was): the merit function judges it.

    count - dict of the optimization; its "full" counts the steps that came from the subproblem over all variables."""
    try:
        step = _reduced_subproblem(problem, x, c, Jc, delta, lo, hi, maxiter)
    except (ValueError, np.linalg.LinAlgError):
        step = None
    if step is not None and (step[1] is None or _keeps_explicit(problem, x + step[0])):
        return step
    if count is not None:
        count["full"] = count.get("full", 0) + 1
    return _penalty_subproblem(problem, x, c, Jc, delta, lo, hi, maxiter)


def _merit(obj, c, eq, ineq):
    """Merit function: objective + penalty for discontinuities and violated explicit constraints."""
    return obj + MERIT * (np.abs(c).sum() + np.abs(eq).sum()) + INEQ_MERIT * np.maximum(0.0, -ineq).sum()


def _correction(problem, lo, hi, x):
    """Second-order correction: the minimum-norm step zeroing the linearized discontinuity
    at point x (Jacobian from the last integration, i.e. at x).

    The explicit equalities (periapsis r·v = 0 of the flyby and arrival nodes, the arrival radius and inclination)
    are linearized alongside, so closing the junctions keeps the nodes at their periapsis. Without them, closing the
    119 000 km discontinuity of Hermes one moved the node of a Mercury flyby 50 s before its periapsis (radial
    velocity 1100 m/s); the subproblems then failed to bring it back, and polishing, which burns at the real
    periapsis, flew another flyby (the DSMs after it grew by over 1000 m/s).
    The explicit inequalities (flyby periapsis bounds, node order) the plain step would violate are added
    as linearized equalities that put them on their bound, so closing the junctions cannot push a flyby
    below its lowest periapsis (in Hermes one a 119 000 km discontinuity closed this way put the flyby of
    Mercury 75 km below the 1.02 R bound, 27 km under the surface). Constraints already violated at x
    are brought back to the bound the same way."""
    _, _, eq, Jeq, ineq, Jin = problem.explicit(x)
    a, b = np.vstack([problem._Jc, Jeq]), np.concatenate([-problem._c, -eq])
    active = np.zeros(len(ineq), dtype=bool)
    xc = np.clip(x + lstsq(a, b), lo, hi)
    for _ in range(INEQ_PASSES):
        violated = problem.explicit(xc)[4] < -INEQ_TOL
        if not np.any(violated & ~active):
            break
        active |= violated
        xc = np.clip(x + lstsq(np.vstack([a, Jin[active]]), np.concatenate([b, -ineq[active]])), lo, hi)
    return xc


def _off_periapsis(problem):
    """(radial velocity [m/s], node index) of the flyby or arrival node farthest from its periapsis at the problem's
    current point, or None."""
    worst = None
    nodes = getattr(problem, "nodes", None)
    for k, s in enumerate(problem._states or []):
        # The "final" node is relative to the Sun, not at a periapsis.
        if s.rel is not None and (nodes is None or nodes[k].kind != "final"):
            vr = abs(s.rel[:3] @ s.rel[3:]) / float(np.linalg.norm(s.rel[:3]))
            if worst is None or vr > worst[0]:
                worst = vr, k
    return worst


def _restore_continuity(problem, lo, hi, x, steps=RESTORE_STEPS):
    """Newton steps on the arc continuity alone from point x (the problem stands at x; Jacobian from the
    integration at every new point), regardless of the merit function. Stops when the discontinuity is within
    DEFECT_TOL or a step does not decrease it (that step is discarded). Leaves the problem at the returned x."""
    def defect():
        dr, dvv = problem.max_defect(problem._x)
        return max(dr / POS, dvv / VEL)

    best = defect()
    for _ in range(steps):
        if best < DEFECT_TOL:
            break
        saved = problem.snapshot()
        xc = _correction(problem, lo, hi, x)
        if not _try_evaluate(problem, xc) or defect() >= best:
            problem.restore(saved)
            break
        x, best = xc, defect()
    return x


def _try_evaluate(problem, x):
    """problem.evaluate(x); False when some arc passes through a body's center (infinite
    values in the integration) - such a trial point is rejected like a step with no gain."""
    try:
        problem.evaluate(x)
    except IntegrationError as e:
        if not e.non_finite:
            raise
        return False
    return True


def _iteration(problem, x, phi, delta, lo, hi, feasible_now, merit_now, maxiter=SUBPROBLEM_ITER, count=None):
    """One trust-region step from point x. Leaves the problem at the new point when the step is
    accepted (ρ > 0.1), or at x; returns (step length, ρ, predicted decrease, SLSQP failure message or None).
    count - see ``_subproblem``."""
    c, Jc = problem._c.copy(), problem._Jc.copy()
    d, failure = _subproblem(problem, x, c, Jc, delta, lo, hi, maxiter, count)
    o, _, eq, _, ineq, _ = problem.explicit(x + d)
    pred = phi - _merit(o, c + Jc @ d, eq, ineq)
    step = float(np.max(np.abs(d)))
    saved = problem.snapshot()
    if not _try_evaluate(problem, x + d):
        problem.restore(saved)
        return step, -1.0, pred, failure
    best_phi, best = merit_now(), problem.snapshot()
    if not feasible_now():
        xc = _correction(problem, lo, hi, x + d)
        if _try_evaluate(problem, xc) and merit_now() < best_phi:
            best_phi, best = merit_now(), problem.snapshot()
    rho = (phi - best_phi) / pred if pred > 1e-12 else (1.0 if best_phi <= phi else -1.0)
    problem.restore(best if rho > 0.1 else saved)
    return step, rho, pred, failure


@dataclass
class OptimizeSettings:
    """Limits of ``optimize``: the iteration limit, the stall criterion (Δv fell by less than stall_dv [m/s] over the
    last stall_iters accepted steps), the SLSQP iterations per subproblem and the rejected steps in a row
    (0: no limit)."""
    max_iter: int = 80
    stall_iters: int = STALL_ITERS
    stall_dv: float = STALL_DV
    subproblem_iter: int = SUBPROBLEM_ITER
    max_rejected: int = MAX_REJECTED

    @classmethod
    def from_config(cls, cfg):
        """The settings of a MissionConfig (nbody_max_iter, nbody_stall_iters ...)."""
        return cls(cfg.nbody_max_iter, cfg.nbody_stall_iters, cfg.nbody_stall_dv, cfg.nbody_subproblem_iter,
                   cfg.nbody_max_rejected)


class _IterationState(NamedTuple):
    """What the stop criteria of ``optimize`` see after an iteration."""
    obj: float           # Δv [m/s]
    floor: object        # the smallest possible Δv (``Problem.dv_floor``) or None
    moves: list          # Δv after each iteration that moved x
    feasible: bool       # discontinuity below DEFECT_TOL
    near: bool           # discontinuity below STALL_TOL
    restored: object     # the discontinuity before continuity was restored instead of an SQP step, or None
    rho: float           # actual / predicted decrease of the merit function
    pred: float          # predicted decrease
    step: float          # step size (box units)
    delta: float         # box size after the iteration
    rejected: int        # rejected steps in a row
    no_step: int         # iterations in a row without a step
    failure: object = None   # why SLSQP gave up on the subproblem of the iteration, or None when it solved it


def _end_of_optimization(settings, state):
    """Whether ``optimize`` ends after an iteration (``_IterationState``): (message, success) or None to go on."""
    # End when the step is not limited by the box and the model no longer sees any gain (not right after
    # closing the junctions: that iteration made no SQP step). Only a subproblem SLSQP solved says so: one it gave
    # up on returns a zero step with no predicted gain as well. The short mission ended that way 249 m/s early
    # (development notes): the subproblem failed 1860 km from continuity, the correction of the
    # iteration closed the junctions (x moved, ρ = 1), and Δv had been falling by 146 m/s per iteration. Such an
    # iteration goes on; a real dead end repeats without x moving, the box shrinks and it ends as "no_step".
    if state.restored is None and state.failure is None and state.feasible and state.rho > 0.1 \
            and state.pred < 0.01 and state.step < 0.5 * state.delta:
        return {"code": "converged_no_gain"}, True
    # All maneuvers at zero Δv (e.g. a ballistic flight when the escape is not counted): no gain is possible,
    # while the stagnation window would still need stall_iters iterations to see that.
    if state.near and state.floor is not None and state.obj - state.floor < ZERO_DV:
        return {"code": "converged_zero_dv"}, state.feasible
    # A rejected step leaves x and the window as they were, so a run of them cannot end the optimization here;
    # max_rejected does, or without it step_too_small (it halves the box each time).
    n, moves = settings.stall_iters, state.moves
    if state.near and len(moves) > n and moves[-n - 1] - state.obj < settings.stall_dv:
        return {"code": "converged_gain_below_steps", "n": n, "dv": settings.stall_dv}, state.feasible
    if settings.max_rejected and state.rejected >= settings.max_rejected:
        return {"code": "rejected_steps", "n": state.rejected}, state.feasible
    if state.delta < 2e-3:
        return {"code": "step_too_small"}, state.feasible
    if state.no_step >= NO_STEP_ITERS:
        return {"code": "no_step", "n": state.no_step}, state.feasible
    return None


def _stall_text(moves, n, threshold, near):
    """Δv decrease over the last ``n`` accepted steps (``moves``: Δv after each step that moved x) against the stall
    threshold - the same one ``optimize`` checks (near: discontinuity below STALL_TOL, which the stagnation criterion
    requires)."""
    if len(moves) <= n:
        return tr("nbody.decrease_over_n_from_iteration", n=n)
    gain = moves[-n - 1] - moves[-1]
    if gain >= threshold:
        return tr("nbody.decrease_over_n_it_gain_m_s_ge", n=n, gain=gain, dv=threshold)
    if not near:
        return tr("nbody.decrease_over_n_it_gain_m_s_lt", n=n, gain=gain, dv=threshold)
    return tr("nbody.decrease_over_n_gain_m", n=n, gain=gain, dv=threshold)


def optimize(problem, on_message=None, max_iter=80, stall_iters=STALL_ITERS, stall_dv=STALL_DV, on_progress=None,
             subproblem_iter=SUBPROBLEM_ITER, max_rejected=MAX_REJECTED):
    """SQP with a trust region and a second-order correction.

    The objective and explicit constraints are computed exactly in the subproblem, the arc continuity is
    linearized (Jacobian from the integration) and closed by the step's normal part, while SLSQP lowers Δv in its
    null space (``_subproblem``); the step is limited by the box |d| ≤ Δ in units of the variable
    scales (chosen by ``Problem.rescale``). Arcs from periapses are strongly nonlinear: after a step the
    junctions diverge by kilometers, so we immediately take a Newton step on continuity alone
    (Jacobian from the trial point) and evaluate the better of the two points. The box grows when the model
    predicts the decrease of the merit function well, and shrinks when it does not.

    Ends after ``max_iter`` iterations, when over the last ``stall_iters`` accepted steps Δv fell by less than
    ``stall_dv`` [m/s] (rejected steps do not count, see STALL_ITERS), after ``max_rejected`` rejected steps in a
    row (0: no limit), or when the Δv of all maneuvers is zero (below ZERO_DV). A Stop (``problem.stop``)
    during an iteration ends the optimization at the last accepted point (``stopped=True``) instead of
    discarding it.

    on_progress(iteration, Δv [m/s]) - progress for the chart (iteration 0: the starting point).
    subproblem_iter - SLSQP iterations per subproblem (``_subproblem``).
    """
    settings = OptimizeSettings(max_iter, stall_iters, stall_dv, subproblem_iter, max_rejected)
    say = on_message or (lambda text: None)
    progress = on_progress or (lambda it, dv: None)
    problem.rescale()
    lo, hi = (np.array(b) for b in zip(*_bounds(problem)))
    x = np.zeros(problem.n)
    problem.evaluate(x)
    dv0 = problem._obj
    dr, dvv = problem.max_defect(x)
    say(tr("nbody.multiple_shooting_nodes_nodes_n", nodes=len(problem.nodes), n=problem.n, workers=problem.workers,
           dv=dv0, dr=dr / 1e3, dvv=dvv))
    say(tr("nbody.largest_discontinuity_at", where=problem.worst_junction(x)))
    say(tr("nbody.stops_after_max_iterations_or", max=max_iter,
           n=stall_iters, dv=stall_dv, first=stall_iters + 1))
    if max_rejected:
        say(tr("nbody.stops_after_rejected", n=max_rejected))
    progress(0, dv0)

    def merit_now():
        return _merit(problem._obj, problem._c, problem._eq[len(problem._c):], problem._ineq)

    def feasible_now():
        dr, dvv = problem.max_defect(problem._x)
        return dr / POS < DEFECT_TOL and dvv / VEL < DEFECT_TOL

    delta, history, it, message, success = 10.0, [], 0, None, False
    moves = []                         # Δv after each iteration that moved x: the stagnation window
    floor = problem.dv_floor() if hasattr(problem, "dv_floor") else None
    phi = merit_now()
    stopped = False
    no_step = rejected = 0
    count = {}                         # "full": steps from the subproblem over all variables
    for it in range(1, max_iter + 1):
        current = problem.snapshot()   # state at the accepted point x - we return to it after a Stop
        x_before = x
        try:
            step, rho, pred, failure = _iteration(problem, x, phi, delta, lo, hi, feasible_now, merit_now,
                                                  subproblem_iter, count)
            # The subproblem gave no step (SLSQP failed) and the continuity correction did not move x either.
            stuck = step < 1e-9 and np.array_equal(problem._x, x_before)
            restored = None
            if stuck and not feasible_now():
                # Far from continuity (e.g. a TCM left out of the nodes) the subproblem may give no step at
                # all, and a smaller box does not help - close the junctions first, keep the box.
                before = problem.max_defect(x_before)
                if not np.array_equal(_restore_continuity(problem, lo, hi, x_before), x_before):
                    restored, stuck = before, False
        except Cancelled:
            problem.restore(current)
            it -= 1
            dr, dvv = problem.max_defect(x)
            stopped, message = True, {"code": "stopped"}
            success = dr / POS < DEFECT_TOL and dvv / VEL < DEFECT_TOL
            say(tr("nbody.stop_finishing_iteration_dv_dv",
                   it=it, dv=problem._obj, dr=dr / 1e3, dvv=dvv))
            break
        x, phi = problem._x, merit_now()
        moved = not np.array_equal(x, x_before)
        if moved:
            moves.append(problem._obj)
        # Rejected: a step that left x where it was (not the subproblem giving none, counted by no_step).
        rejected = rejected + 1 if not moved and not stuck else 0
        # Still no step: the same iteration would repeat - shrink the box.
        no_step = no_step + 1 if stuck else 0
        if stuck:
            delta = max(0.5 * delta, 1e-3)
        elif restored is not None:
            pass                       # no SQP step to judge the box by
        elif rho < 0.25:
            delta = max(0.5 * step, 1e-3)
        elif rho > 0.75 and step > 0.9 * delta:
            delta = min(2.0 * delta, 1e4)
        dr, dvv = problem.max_defect(x)
        history.append((problem._obj, dr, dvv))
        progress(it, problem._obj)
        feasible = dr / POS < DEFECT_TOL and dvv / VEL < DEFECT_TOL
        near = dr / POS < STALL_TOL and dvv / VEL < STALL_TOL
        prev = history[-2][0] if len(history) > 1 else dv0
        # accepted: x moved by the SQP step; rejected: the step left x where it was; no step: the subproblem gave none
        # (the box shrinks, or the continuity correction moved x instead).
        verdict = (tr("nbody.step_no_step") if stuck or restored is not None
                   else tr("nbody.step_accepted") if moved else tr("nbody.step_rejected"))
        say(tr("nbody.iteration_dv_dv_m_s", it=it, dv=problem._obj,
               change=problem._obj - prev, stall=_stall_text(moves, stall_iters, stall_dv, near),
               dr=dr / 1e3, dvv=dvv, step=step, delta=delta, rho=rho, verdict=verdict,
               where=problem.worst_junction(x)))
        if stuck:
            say(tr("nbody.subproblem_no_step", reason=failure or "-"))
        elif restored is not None:
            say(tr("nbody.subproblem_no_step_restored", reason=failure or "-", dr0=restored[0] / 1e3,
                   dvv0=restored[1], dr=dr / 1e3, dvv=dvv))
        end = _end_of_optimization(settings, _IterationState(problem._obj, floor, moves, feasible, near, restored, rho,
                                                             pred, step, delta, rejected, no_step, failure))
        if end is not None:
            message, success = end
            break
    else:
        message = {"code": "iteration_limit"}   # i18n: ok (code)
        success = dr / POS < DEFECT_TOL and dvv / VEL < DEFECT_TOL
    # The last steps may have left a discontinuity on the order of a kilometer - close it with Newton
    # (not after a Stop - polishing by sequential shooting will close the rest).
    if not stopped:
        x = _restore_continuity(problem, lo, hi, x)
    dr, dvv = problem.max_defect(x)
    success = success or (dr / POS < DEFECT_TOL and dvv / VEL < DEFECT_TOL)
    off = _off_periapsis(problem)
    if off is not None and off[0] > PERIAPSIS_TOL:
        say(tr("nbody.node_off_periapsis", where=problem.node_label(off[1]), v=off[0]))
    full = count.get("full", 0)
    if full:
        say(tr("nbody.steps_over_all_variables", n=full))
    return OptimizeResult(x, dv0, problem._obj, dr, dvv, it, problem.evaluations, success, message, history,
                          stopped, problem.worst_junction(x), full)


def _bounds(problem):
    """Node times at most ±T_MARGIN days from the initial ones, the rest unconstrained."""
    lo = np.full(problem.n, -np.inf)
    hi = np.full(problem.n, np.inf)
    for node in problem.nodes:
        margin = 0.0 if node.kind == "start" else T_MARGIN * DAY / problem.scale[node.offset]
        lo[node.offset], hi[node.offset] = -margin, margin
    return list(zip(lo, hi))


# --- optimization and polishing (recomputation and correction from the game state) -----------------

def optimization_summary(opt, problem):
    """Multiple-shooting progress as stored in NbodyResult.optimization (nbody.json); nodes and variables - the size
    of the problem, full_subproblems - the steps that needed the subproblem over all variables (the performance guard
    of the slow tests)."""
    return {"iterations": opt.iterations, "evaluations": opt.evaluations, "dv_start": opt.dv_start,
            "dv_end": opt.dv_end, "defect_r": opt.defect_r, "defect_v": opt.defect_v, "success": opt.success,
            "message": opt.message, "dv_polished": None, "polished_converged": False,
            "nodes": len(problem.nodes), "variables": problem.n, "full_subproblems": opt.full_subproblems}


def optimize_and_polish(setup, flight, dv_seq, eph, nodes, escape_max, polish_start, polish_message, on_progress=None):
    """Δv optimization of the nodes by multiple shooting and polishing of its solution by sequential shooting.

    setup - the ``run.FlightSetup`` of the computation (mission, model, burns, log, Stop events, cheap model),
    flight - the sequential shooting result (Δv dv_seq), polish_start(steps, start_rel) - the Snapshot from
    which polishing flies (start_rel from ``polish_steps``), polish_message - translation key of the polishing log
    line. Stop: ``setup.any_stop`` interrupts the optimization, then only ``setup.stop`` (the second Stop) interrupts
    polishing.

    Returns (flight, optimization, used): the polished flight when it hit all targets with a smaller Δv (or the
    sequential flight missed), otherwise ``flight``; optimization - ``optimization_summary`` with the polishing
    result; used - whether the polished flight was taken. For the report comparison the polished flight keeps the
    targets of ``flight`` (conic model or previous recomputation).

    With ``nbody_merged_cruise`` the arcs are integrated with the minor moons of the giant planets merged
    (``model.minor_reduction``) and, with a planet with fast moons in the flight model
    (``stages.cruise_reduction``), their cruise stretches (``nodes.cruise_stretches``) with every moon system
    merged; polishing finishes every maneuver in the full model (``setup.cheap`` - its ``CruiseModel`` for the
    iterations)."""
    udp, system, model, burns = setup.udp, setup.system, setup.model, setup.burns
    say, stop, any_stop = setup.say, setup.stop, setup.any_stop
    cfg = udp.config
    include = udp.include_departure_burn
    burner = NodeBurner(burns) if burns is not None else None
    merged_cruise = cfg.nbody_merged_cruise
    minor = minor_reduction(system) if merged_cruise else None
    cruise = cruise_reduction(minor.system if minor is not None else system) if merged_cruise else None
    n_cruise = len(cruise_stretches(nodes)) if cruise is not None else 0
    if n_cruise:
        say(tr("nbody.arcs_cruise_merged", n=n_cruise, days=CRUISE_DAYS, bodies=merged_note(cruise.merged)))
    else:
        cruise = None
    if minor is not None:
        say(tr("nbody.arcs_minor_moons_merged", bodies=merged_note(minor.minor)))
    problem = Problem(system, nodes, eph, cfg, include, escape_max, any_stop, workers=cfg.nbody_threads or None,
                      burner=burner, cruise=cruise, near=minor)
    try:
        opt = optimize(problem, say, on_progress=on_progress, **asdict(OptimizeSettings.from_config(cfg)))
        problem.stop = stop            # after the first Stop ("finish") polishing continues
        polish, polish_rel = polish_steps(problem, opt.x, udp, cfg.tcm_delay_days)
    finally:
        problem.close()
    say(tr("nbody.optimization_dv_b_m_s", a=opt.dv_start, b=opt.dv_end, dr=opt.defect_r / 1e3, dv=opt.defect_v,
           message=optimization_message(opt.message)))
    if not opt.success:
        say(tr("nbody.largest_discontinuity_at", where=opt.worst))
    optimization = optimization_summary(opt, problem)
    if cruise is not None:
        optimization["merged_cruise"] = n_cruise
    if flight.converged and opt.dv_end >= dv_seq - 0.5:
        say(tr("nbody.optimization_did_not_reduce_dv"))
        return flight, optimization, False
    say(tr(polish_message))
    try:
        polished = sh.fly(model, polish_start(polish, polish_rel), polish, udp, correct=True, stop=stop,
                          on_message=say, burns=burns, cheap=setup.cheap, tol=sh.POLISH_TOLERANCE)
    except (sh.FlightFailed, IntegrationError) as e:
        say(tr("nbody.polishing_failed_error_keeping", error=e))
        return flight, optimization, False
    except Cancelled:
        if not flight.converged:
            raise
        say(tr("nbody.polishing_interrupted_keeping_sequential"))
        return flight, optimization, False
    dv_pol = flight_dv(polished, include)
    optimization["dv_polished"] = dv_pol
    optimization["polished_converged"] = bool(polished.converged)
    if polished.converged and (not flight.converged or dv_pol < dv_seq):
        plan = {e.number: e for e in flight.encounters}
        for e in polished.encounters:
            if e.number in plan:
                e.t_pe_plan, e.rp_plan = plan[e.number].t_pe_plan, plan[e.number].rp_plan
        return polished, optimization, True
    say(tr("nbody.multiple_shooting_result_not_better"))
    return flight, optimization, False
