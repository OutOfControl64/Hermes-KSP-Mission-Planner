"""Multiple shooting (hermes.nbody.multishoot): Jacobian, nodes, stop criteria."""

import math

import numpy as np
import pytest

from nbody_cases import sun_planet, parking, mission_config

from hermes import nbody
from hermes.cancel import Cancelled
from hermes.i18n import tr
from hermes.principia import config as principia_cfg


def test_multiple_shooting_jacobian(system, tmp_path):
    """Derivatives of the constraints and objective agree with finite differences (Sun + Venus)."""
    import pykep as pk
    from hermes.nbody import multishoot as ms

    sun, venus = system.body("Sun"), system.body("Venus")
    r_v = np.array([1.08e11, 0.0, 0.0])
    v_v = np.array([0.0, math.sqrt(sun.mu / 1.08e11), 0.0])
    bodies = [principia_cfg.PrincipiaBody("Sun", sun.mu, 0, math.pi / 2, 696e6, 2e-7, np.zeros(3), np.zeros(3)),
              principia_cfg.PrincipiaBody("Venus", venus.mu, 0.3, 1.2, 6.05e6, 4.4e-6, r_v, v_v)]
    s = principia_cfg.PrincipiaSystem(bodies, 0.0, system.source, "ms-test")
    cache = nbody.BodyCache(s, tmp_path)
    eph = ms.Ephemeris(cache, 0.0, 60.0)
    model = nbody.Model(s, 0)
    iv = s.index("Venus")
    # Flyby past Venus on day 30: periapsis 8000 km, v∞ 4 km/s.
    rp, vinf = 8.0e6, 4000.0
    v_pe = math.sqrt(vinf**2 + 2 * venus.mu / rp)
    rel = np.array([0.0, rp, 1e6, -v_pe, 0.0, 300.0])
    bv = eph.state(30.0, model)
    P = np.concatenate([bv[6 * iv:6 * iv + 3] * nbody.AU, bv[6 * iv + 3:6 * iv + 6] * model.V])
    # DSMs 10 days earlier and 10 days later, on the flyby trajectory (approximately).
    a, _ = pk.propagate_lagrangian([rel[:3], rel[3:]], -10 * 86400, venus.mu), None
    b = pk.propagate_lagrangian([rel[:3], rel[3:]], 10 * 86400, venus.mu)
    Xa = np.concatenate([np.array(a[0]) + P[:3] - 10 * 86400 * P[3:], np.array(a[1]) + P[3:]])
    Xb = np.concatenate([np.array(b[0]) + P[:3] + 10 * 86400 * P[3:], np.array(b[1]) + P[3:]])
    nodes = [ms.Node("dsm", 20.0, state=Xa, dv=np.array([5.0, -3.0, 1.0])),
             ms.Node("flyby", 30.0, iv, "venus", venus.mu, rel, powered=True, dvt=20.0,
                     rp_bounds=(6.5e6, 6e7), pole=bodies[1].pole),
             ms.Node("dsm", 40.0, state=Xb, dv=np.array([-2.0, 4.0, 0.5]))]
    cfg = mission_config(target_type="orbit", target_e=0.0)
    p = ms.Problem(s, nodes, eph, cfg, True, 1e4, workers=2)
    try:
        x0 = np.zeros(p.n)
        p.evaluate(x0)
        J = np.vstack([p._Jeq, p._Jin, p._grad[None, :]])
        h = 1e-3
        for j in range(p.n):
            vals = []
            for sgn in (1, -1):
                x = x0.copy()
                x[j] += sgn * h
                p.evaluate(x)
                vals.append(np.concatenate([p._eq, p._ineq, [p._obj]]))
            fd = (vals[0] - vals[1]) / (2 * h)
            scale = max(np.abs(fd).max(), 1e-6)
            assert np.abs(fd - J[:, j]).max() / scale < 2e-3, j
    finally:
        p.close()


def test_multiple_shooting_node_time_with_harmonics(system, tmp_path):
    """Low flyby of Jupiter in the Principia flight model (J2 and degrees 3–8 acting on the probe): the derivatives
    of the junctions with respect to the node times agree with finite differences. The probe acceleration
    subtracted in them must come from the integrator's equations: with J2 alone (``shooting.gravity``) the
    missing J4 left an error growing with the time shift, and the optimization could not enlarge its step."""
    import dataclasses
    import pykep as pk
    from nbody_cases import planet_full
    from hermes.nbody import multishoot as ms
    from hermes.nbody.shooting import gravity

    s = planet_full(system, "Jupiter")
    jup = s.bodies[1]
    rp, vinf = 1.3 * jup.reference_radius, 6000.0
    s = dataclasses.replace(s, flight=nbody.FlightPhysics((("Jupiter", 0.5 * rp),), s.numerics.geopotential_tolerance))
    eph = ms.Ephemeris(nbody.BodyCache(s, tmp_path), 0.0, 25.0)
    model = nbody.Model(s, 0)
    v_pe = math.sqrt(vinf**2 + 2 * jup.mu / rp)
    rel = np.array([0.0, rp, 0.0, -v_pe, 0.0, 0.0])
    t = 12.0
    bj = eph.state(t, model)
    P = np.concatenate(model.body_rv(bj, 1))
    # The J2-only acceleration at periapsis misses Jupiter's higher harmonics.
    a = model.probe_acceleration(bj, P[:3] + rel[:3], t)
    assert np.linalg.norm(a - gravity(model, bj, P[:3] + rel[:3])[0]) > 1e-3
    nodes = []
    for dt in (-5.0, 5.0):
        r, v = pk.propagate_lagrangian([rel[:3], rel[3:]], dt * 86400, jup.mu)
        X = np.concatenate([np.array(r) + P[:3] + dt * 86400 * P[3:], np.array(v) + P[3:]])
        nodes.append(ms.Node("coast", t + dt, state=X))
    nodes.insert(1, ms.Node("flyby", t, 1, "jupiter", jup.mu, rel, rp_bounds=(jup.reference_radius, 1e9),
                            pole=jup.pole))
    p = ms.Problem(s, nodes, eph, mission_config(target_type="flyby"), True, 1e4, workers=2)
    try:
        x0 = np.zeros(p.n)
        p.evaluate(x0)
        J = p._Jc.copy()
        h = 1e-2                        # 8.64 s
        for node in nodes:
            j = node.offset
            vals = []
            for sgn in (1, -1):
                x = x0.copy()
                x[j] += sgn * h
                p.evaluate(x)
                vals.append(p._c.copy())
            fd = (vals[0] - vals[1]) / (2 * h)
            assert np.abs(fd - J[:, j]).max() / np.abs(fd).max() < 1e-4, node.kind
    finally:
        p.close()


def test_multiple_shooting_escape_node(system, tmp_path):
    """Escape node (prograde delta-v + parking-orbit rotation): derivatives agree with finite differences,
    the burn is always along the velocity relative to the planet."""
    from hermes.nbody import multishoot as ms
    s, earth = sun_planet(system, "Earth")
    eph = ms.Ephemeris(nbody.BodyCache(s, tmp_path), 0.0, 4.0)
    model = nbody.Model(s, 0)
    r, v, _ = parking(s, earth)
    rel0 = np.concatenate([r - s.bodies[1].r0, v - s.bodies[1].v0])
    node = ms.Node("escape", 1.0, 1, "earth", earth.mu, dvt=3200.0, rel0=rel0, w=np.array([0.1, -0.05, 0.3]))
    node.layout()
    v0 = node.reference()
    st = ms.node_state(node, v0, eph, model)
    rb = np.concatenate(model.body_rv(st.bodies, 1))
    rel_v = st.Xm[3:] - rb[3:]
    assert np.linalg.norm(st.Xm[:3] - rb[:3]) == pytest.approx(np.linalg.norm(rel0[:3]), abs=1e-3)
    assert np.allclose(st.Xp[3:] - st.Xm[3:], 3200.0 * rel_v / np.linalg.norm(rel_v), atol=1e-6)
    for j, h in enumerate([1.0, 1e-3, 1e-6, 1e-6, 1e-6]):
        vals = []
        for sgn in (1, -1):
            x = v0.copy()
            x[j] += sgn * h
            vals.append(ms.node_state(node, x, eph, model))
        for fd, J in (((vals[0].Xm - vals[1].Xm) / (2 * h), st.Jm[:, j]),
                      ((vals[0].Xp - vals[1].Xp) / (2 * h), st.Jp[:, j])):
            assert np.abs(fd - J).max() / max(np.abs(fd).max(), 1e-6) < 1e-5, j


class _ToyProblem:
    """Stand-in problem for ms.optimize: linear objective (there is always a gain), matchings always continuous.
    After ``stop_after`` integrations it sets Stop, like a user in the middle of an iteration."""

    from hermes.nbody.multishoot import Problem as _P
    _FIELDS, snapshot, restore = _P._FIELDS, _P.snapshot, _P.restore
    n, nodes, workers = 2, [], 1

    def __init__(self, stop_after=None, stuck=False):
        import threading
        self.stop, self.stop_after, self.evaluations, self._x = threading.Event(), stop_after, 0, None
        # stuck: a discontinuity no variable affects and a flat objective - the subproblem gives no step.
        self.stuck = stuck

    def rescale(self):
        pass

    def explicit(self, x):
        n = self.n
        if self.stuck:
            return 1000.0, np.zeros(n), np.zeros(0), np.zeros((0, n)), np.zeros(0), np.zeros((0, n))
        return 1000.0 - x.sum(), -np.ones(n), np.zeros(0), np.zeros((0, n)), np.zeros(0), np.zeros((0, n))

    def evaluate(self, x):
        if self._x is not None and np.array_equal(x, self._x):
            return
        if self.stop.is_set():
            raise Cancelled()
        self.evaluations += 1
        if self.evaluations == self.stop_after:
            self.stop.set()
        self._x, self._c, self._Jc = np.array(x), np.full(1, 1.0 if self.stuck else 0.0), np.zeros((1, self.n))
        self._obj, self._grad, eq, self._Jeq, self._ineq, self._Jin = self.explicit(self._x)
        self._eq, self._states, self._arcs = np.concatenate([self._c, eq]), None, None

    def max_defect(self, x):
        return (1e6, 0.0) if self.stuck else (0.0, 0.0)

    def worst_junction(self, x):
        return "A → B"


def test_multishoot_stop_criteria():
    """Iteration limit, stagnation threshold and Stop, keeping the best point."""
    from hermes.nbody import multishoot as ms

    res = ms.optimize(_ToyProblem(), max_iter=3, stall_dv=0.0)
    assert res.iterations == 3 and res.message == {"code": "iteration_limit"} and not res.stopped

    log = []
    res = ms.optimize(_ToyProblem(), log.append, stall_iters=2, stall_dv=1e9)
    assert res.iterations == 3 and res.success
    assert res.message == {"code": "converged_gain_below_steps", "n": 2, "dv": 1e9}
    # Log: the delta-v change relative to the previous iteration and the drop in the stagnation window against the threshold.
    iters = [line for line in log if line.lstrip().startswith("iteracja")]
    assert "| 2 it.:      —" in iters[0] and "| 2 it.:      —" in iters[1]
    assert "m/s < 1e+09, zastój)" in iters[2]
    dv = [h[0] for h in res.history]
    assert f"({dv[1] - dv[0]:+7.1f} | " in iters[1]
    assert f"| 2 it.: {dv[0] - dv[2]:6.1f} m/s" in iters[2]
    # Discontinuity and the junction where it is largest at the end of the line.
    assert iters[2].endswith("nieciągłość   0.00 km / 0.000 m/s w A → B")

    # Stop set in the 2nd iteration (3rd integration): the result is the point after the 2nd iteration, not discarded.
    toy = _ToyProblem(stop_after=3)
    res = ms.optimize(toy, stall_dv=0.0)
    assert res.stopped and res.iterations == 2 and res.success and res.message == {"code": "stopped"}
    assert np.array_equal(res.x, toy._x) and res.dv_end == pytest.approx(1000.0 - res.x.sum())
    assert res.dv_end < res.dv_start - 1.0


def _scripted_iterations(monkeypatch, gains):
    """``_iteration`` replaced by a script of full-box steps: a gain in Δv (rho 1) or None - a rejected step (the
    problem stays at x). Returns the list the box Δ of every iteration is appended to."""
    from hermes.nbody.multishoot import optimization
    gains, deltas = iter(gains), []

    def scripted(problem, x, phi, delta, *args):
        deltas.append(delta)
        gain = next(gains)
        if gain is None:
            return delta, -1.0, 1.0, None
        problem.evaluate(x + np.array([gain, 0.0]))
        return delta, 1.0, gain, None

    monkeypatch.setattr(optimization, "_iteration", scripted)
    return deltas


def test_multishoot_stall_counts_accepted_steps(monkeypatch):
    """The stagnation window counts accepted steps, not iterations: a run of rejected steps (x and Δv unchanged,
    the box halving) does not end the optimization, as it did when counted per iteration (here at iteration 7,
    Δv 900 m/s); it goes on until the last 5 accepted steps gain less than 2 m/s."""
    from hermes.nbody import multishoot as ms

    deltas = _scripted_iterations(monkeypatch, [50.0, 50.0, None, None, None, None, None, 10.0, 0.5, 0.5, 0.3, 0.2,
                                                0.2, 5.0])
    log = []
    res = ms.optimize(_ToyProblem(), log.append, stall_iters=5, stall_dv=2.0)
    assert res.message == {"code": "converged_gain_below_steps", "n": 5, "dv": 2.0} and res.success
    # Accepted steps 950, 900, (5 rejected), 890, 889.5, 889, 888.7, 888.5, 888.3: 890 − 888.3 < 2 m/s.
    assert res.iterations == 13 and res.dv_end == pytest.approx(888.3)
    assert [h[0] for h in res.history[2:7]] == [900.0] * 5
    assert deltas[2:8] == [40.0, 20.0, 10.0, 5.0, 2.5, 1.25]      # the box halves on every rejected step
    iters = [line for line in log if "Δv" in line and "ρ" in line]
    assert len(iters) == 13 and "   1.7 m/s < 2" in iters[12]
    assert all("< 2" not in line for line in iters[:12])


def test_multishoot_log_shows_step_verdict(monkeypatch):
    """The iteration line says whether the step was accepted, rejected (x stays) or the subproblem gave none."""
    from hermes import i18n
    from hermes.nbody import multishoot as ms

    def verdicts(log):
        return [line.split(" ρ ")[1].split()[1:3] for line in log if line.lstrip().startswith("iteration")]

    i18n.set_language("en")
    try:
        with monkeypatch.context() as scripted:
            _scripted_iterations(scripted, [50.0, None, None, 10.0, 0.1])
            log = []
            ms.optimize(_ToyProblem(), log.append, max_iter=5, max_rejected=0)
        assert [v[0] for v in verdicts(log)] == ["accepted", "rejected", "rejected", "accepted", "accepted"]

        log = []
        ms.optimize(_ToyProblem(stuck=True), log.append, max_iter=30)
        assert [v[:2] for v in verdicts(log)] == [["no", "step"]] * ms.NO_STEP_ITERS
    finally:
        i18n.set_language("pl")


def test_multishoot_max_rejected(monkeypatch):
    """``max_rejected`` (MissionConfig.nbody_max_rejected) ends the optimization after that many rejected steps in a
    row; an accepted step in between starts the count again; 0 - no limit (here the box shrinking ends the run)."""
    from hermes.mission.config import MissionConfig
    from hermes.nbody import multishoot as ms

    _scripted_iterations(monkeypatch, [50.0, None, None, 10.0] + [None] * 3)
    log = []
    res = ms.optimize(_ToyProblem(), log.append, max_iter=30, max_rejected=3)
    assert res.message == {"code": "rejected_steps", "n": 3} and res.success
    assert res.iterations == 7 and res.dv_end == pytest.approx(940.0)
    assert any(line.strip() == tr("nbody.stops_after_rejected", n=3).strip() for line in log)

    _scripted_iterations(monkeypatch, [50.0] + [None] * 30)
    log = []
    res = ms.optimize(_ToyProblem(), log.append, max_iter=30, max_rejected=0)
    assert res.message == {"code": "step_too_small"} and res.iterations == 15 and res.dv_end == pytest.approx(950.0)
    assert not any(line.strip() == tr("nbody.stops_after_rejected", n=0).strip() for line in log)

    assert ms.MAX_REJECTED == MissionConfig().nbody_max_rejected == 8
    negative = tr("mission.n_body_max_rejected_negative")
    assert negative in MissionConfig(nbody_max_rejected=-1).validate()
    assert negative not in MissionConfig(nbody_max_rejected=0).validate()


class _ZeroProblem(_ToyProblem):
    """Objective |3 − x0 − x1| smoothed like the |Δv| of a maneuver: the optimum is a flight without Δv."""

    def explicit(self, x):
        from hermes.nbody import multishoot as ms
        n, u = self.n, 3.0 - x.sum()
        f = math.sqrt(u * u + ms.EPS**2)
        return f, np.full(n, -u / f), np.zeros(0), np.zeros((0, n)), np.zeros(0), np.zeros((0, n))

    def dv_floor(self):
        from hermes.nbody import multishoot as ms
        return ms.EPS


def test_subproblem_iteration_limit(monkeypatch):
    """The SLSQP iteration limit of the subproblem comes from ``optimize`` (MissionConfig.nbody_subproblem_iter):
    at 200 most of Voyager 2's subproblems were cut short and the optimization stalled at 1.9 m/s."""
    import scipy.optimize
    from hermes.mission.config import MissionConfig
    from hermes.nbody import multishoot as ms

    seen = []
    minimize = scipy.optimize.minimize

    def recording(*args, **kw):
        seen.append(kw["options"]["maxiter"])
        return minimize(*args, **kw)

    monkeypatch.setattr(scipy.optimize, "minimize", recording)
    ms.optimize(_ToyProblem(), max_iter=2, stall_dv=0.0, subproblem_iter=37)
    assert seen and set(seen) == {37}
    seen.clear()
    ms.optimize(_ToyProblem(), max_iter=1, stall_dv=0.0)
    assert set(seen) == {ms.SUBPROBLEM_ITER} == {MissionConfig().nbody_subproblem_iter} == {500}


class _StepProblem:
    """Stand-in for the subproblem tests, 6 variables: the objective is the Δv of two "maneuvers" ((x0, x1) − (3, −1)
    and (x2, x3), smoothed) plus a bowl in x4, x5; one explicit equality (x4² + x5 = 1) and one inequality
    (x3 ≥ −0.5). The junctions (2 equations) come with the call."""

    X = np.array([0.0, 0.0, 1.0, 1.0, 0.5, 0.75])
    JC = np.array([[1.0, 0.5, -1.0, 0.0, 0.3, 0.0], [0.0, 1.0, 0.5, -1.0, 0.0, 0.2]])

    def __init__(self):
        self.calls = 0

    def explicit(self, x):
        self.calls += 1
        a, b = x[:2] - np.array([3.0, -1.0]), x[2:4]
        na, nb = math.sqrt(a @ a + 1.0), math.sqrt(b @ b + 1.0)
        g = np.concatenate([a / na, b / nb, [x[4] - 0.2, x[5] - 0.9]])
        return (na + nb + 0.5 * (x[4] - 0.2)**2 + 0.5 * (x[5] - 0.9)**2, g, np.array([x[4]**2 + x[5] - 1.0]),
                np.array([[0.0, 0.0, 0.0, 0.0, 2 * x[4], 1.0]]), np.array([x[3] + 0.5]),
                np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]))


def _model_merit(problem, x, c, Jc, d):
    """Merit function of the linearized model at step d, as ``_iteration`` predicts the decrease."""
    from hermes.nbody.multishoot import optimization
    o, _, eq, _, ineq, _ = problem.explicit(x + d)
    return optimization._merit(o, c + Jc @ d, eq, ineq)


@pytest.mark.parametrize("delta", [0.3, 1.0, 50.0])
def test_reduced_subproblem_matches_penalty(delta):
    """The step in the null space of the junctions is the step of the penalized subproblem over all variables
    within that one's tolerance (it leaves about λ/2·PENALTY of the linearized discontinuity open), with the box
    limiting the step (0.3, 1) or not (50); the linearized junctions are closed exactly, the explicit constraints
    hold, and the step stays in the box."""
    from hermes.nbody.multishoot import optimization

    p, x, Jc = _StepProblem(), _StepProblem.X, _StepProblem.JC
    c = np.array([0.04, -0.03])
    lo, hi = np.full(6, -np.inf), np.full(6, np.inf)
    d, failure = optimization._reduced_subproblem(p, x, c, Jc, delta, lo, hi)
    dp, failure_p = optimization._penalty_subproblem(p, x, c, Jc, delta, lo, hi)
    assert failure is None and failure_p is None
    assert d == pytest.approx(dp, abs=2e-3)
    assert np.abs(c + Jc @ d).max() < 1e-9 and 1e-7 < np.abs(c + Jc @ dp).max() < 1e-3
    assert np.abs(d).max() <= delta + 1e-12 and optimization._keeps_explicit(p, x + d)
    assert (np.abs(d).max() == pytest.approx(delta)) == (delta < 50.0)
    # Never a worse step for the merit function of the optimization.
    assert _model_merit(p, x, c, Jc, d) <= _model_merit(p, x, c, Jc, dp) + 1e-6
    # ``_subproblem`` returns the reduced step and counts no step over all variables.
    count = {}
    assert np.array_equal(optimization._subproblem(p, x, c, Jc, delta, lo, hi, count=count)[0], d) and not count


def test_reduced_subproblem_bounds_and_rank():
    """Variables the bounds hold in place (the time of a "start" node) stay exactly where they are and a bound
    closer than the box limits the step; a continuity Jacobian of incomplete rank (two junction equations that
    say the same) still gives the step of the penalized subproblem."""
    from hermes.nbody.multishoot import optimization

    p, x = _StepProblem(), _StepProblem.X
    lo, hi = np.full(6, -np.inf), np.full(6, np.inf)
    lo[1] = hi[1] = x[1]               # held in place
    hi[0] = x[0] + 0.1                 # 0.1 from its upper bound, the gain is beyond it
    Jc, c = _StepProblem.JC, np.array([0.04, -0.03])
    d, failure = optimization._reduced_subproblem(p, x, c, Jc, 2.0, lo, hi)
    dp, _ = optimization._penalty_subproblem(p, x, c, Jc, 2.0, lo, hi)
    assert failure is None and d[1] == 0.0 and d[0] == pytest.approx(0.1, abs=1e-12)
    assert d == pytest.approx(dp, abs=2e-3) and np.abs(c + Jc @ d).max() < 1e-9

    Jc = np.vstack([_StepProblem.JC[0], 2.0 * _StepProblem.JC[0]])
    c = np.array([0.04, 0.08])
    lo, hi = np.full(6, -np.inf), np.full(6, np.inf)
    d, failure = optimization._reduced_subproblem(p, x, c, Jc, 2.0, lo, hi)
    dp, _ = optimization._penalty_subproblem(p, x, c, Jc, 2.0, lo, hi)
    assert failure is None and d == pytest.approx(dp, abs=2e-3) and np.abs(c + Jc @ d).max() < 1e-9
    # As many independent junction equations as variables: no null space, nothing for the reduced step to optimize.
    assert optimization._reduced_subproblem(p, x, np.zeros(6), np.eye(6), 2.0, lo, hi) is None


def test_reduced_subproblem_far_from_continuity():
    """A junction 100 units apart with a box of 10: the normal step closes what NORMAL_SHARE of the box allows (the
    rest of the box is left to the Δv), the explicit constraints still hold, and the merit function of the model
    falls - where the penalized subproblem, as steep as it is there, may give no step at all."""
    from hermes.nbody.multishoot import optimization

    p, x = _StepProblem(), _StepProblem.X
    Jc, c = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), np.array([100.0])
    lo, hi = np.full(6, -np.inf), np.full(6, np.inf)
    d, failure = optimization._reduced_subproblem(p, x, c, Jc, 10.0, lo, hi)
    assert failure is None and d[0] == pytest.approx(-optimization.NORMAL_SHARE * 10.0)
    assert optimization._keeps_explicit(p, x + d) and np.abs(d).max() <= 10.0 + 1e-12
    assert _model_merit(p, x, c, Jc, d) < _model_merit(p, x, c, Jc, np.zeros(6)) - 70.0
    # The other variables go where the Δv is lowest with x0 held by the junction: the unconstrained optimum.
    assert d[1:4] == pytest.approx([-1.0, -1.0, -1.0], abs=1e-4)


def test_subproblem_falls_back_to_penalty(monkeypatch):
    """``_subproblem`` returns the step of the subproblem over all variables when the reduced one fails: SLSQP gave
    up at a step that violates the explicit constraints (here they cannot hold once the junction is closed: the
    equality fixes the variable the junction has to move), the Jacobian has no null space, or the linear algebra
    broke down. A step SLSQP gave up on that keeps the explicit constraints is used as it is."""
    from types import SimpleNamespace

    from hermes.nbody.multishoot import optimization

    # x0 closes the junction (c = x0 − 1), the explicit equality holds it at 0; x1 is free and changes nothing.
    conflict = SimpleNamespace(explicit=lambda y: (y[1]**2, np.array([0.0, 2 * y[1]]), np.array([y[0]]),
                                                   np.array([[1.0, 0.0]]), np.zeros(0), np.zeros((0, 2))))
    x, c, Jc = np.zeros(2), np.array([-1.0]), np.array([[1.0, 0.0]])
    lo, hi = np.full(2, -np.inf), np.full(2, np.inf)
    d, failure = optimization._reduced_subproblem(conflict, x, c, Jc, 10.0, lo, hi)
    assert failure is not None and not optimization._keeps_explicit(conflict, x + d)
    count = {}
    d, failure = optimization._subproblem(conflict, x, c, Jc, 10.0, lo, hi, count=count)
    assert count == {"full": 1} and d == pytest.approx([0.0, 0.0], abs=1e-6)
    assert optimization._keeps_explicit(conflict, x + d)

    p, x = _StepProblem(), _StepProblem.X
    Jc, c = _StepProblem.JC, np.array([0.04, -0.03])
    lo, hi = np.full(6, -np.inf), np.full(6, np.inf)
    dp, _ = optimization._penalty_subproblem(p, x, c, Jc, 2.0, lo, hi)

    def broken(*args):
        raise np.linalg.LinAlgError("SVD did not converge")

    feasible = np.array([0.0, 0.0, 0.0, 0.0, 0.1, -0.11])            # x4² + x5 = 1 again, x3 unchanged
    for reduced, full in ((broken, 1), (lambda *a: None, 1), (lambda *a: (np.full(6, np.nan), "gave up"), 1),
                          (lambda *a: (np.array([0.0, 0.0, 0.0, -2.0, 0.0, 0.0]), "gave up"), 1),
                          (lambda *a: (feasible, "Iteration limit reached"), 0)):
        monkeypatch.setattr(optimization, "_reduced_subproblem", reduced)
        count = {}
        d, failure = optimization._subproblem(p, x, c, Jc, 2.0, lo, hi, count=count)
        assert count.get("full", 0) == full
        if full:
            assert np.array_equal(d, dp) and failure is None
        else:
            assert d is feasible and failure == "Iteration limit reached"


def test_optimize_counts_steps_over_all_variables(monkeypatch):
    """The optimization reports how many of its steps needed the subproblem over all variables (log line, result
    and the stored summary); none in a run where the reduced step works."""
    from hermes.nbody import multishoot as ms
    from hermes.nbody.multishoot import optimization

    log = []
    res = ms.optimize(_ToyProblem(), log.append, max_iter=3, stall_dv=0.0)
    line = tr("nbody.steps_over_all_variables", n=3)
    assert res.full_subproblems == 0 and line not in log
    toy = _ToyProblem()
    assert optimization.optimization_summary(res, toy)["full_subproblems"] == 0

    monkeypatch.setattr(optimization, "_reduced_subproblem", lambda *a: None)
    log = []
    res = ms.optimize(_ToyProblem(), log.append, max_iter=3, stall_dv=0.0)
    assert res.iterations == 3 and res.full_subproblems == 3 and line in log
    assert optimization.optimization_summary(res, toy)["full_subproblems"] == 3
    assert res.dv_end < res.dv_start - 1.0


def test_explicit_time_inequalities_built_once():
    """The inequalities between node times (order: a day apart, or half the initial gap of closer nodes) have
    constant coefficients: ``Problem.explicit`` builds their rows once per set of scales and returns the same
    values and Jacobian rows as before."""
    from hermes.nbody import multishoot as ms
    from hermes.nbody.constants import DAY
    from hermes.nbody.multishoot.nodes import TIME

    state = np.array([1e11, 0.0, 0.0, 0.0, 3e4, 0.0])
    nodes = [ms.Node("coast", 0.0, state=state), ms.Node("coast", 0.3, state=state),
             ms.Node("dsm", 5.0, state=state, dv=np.array([10.0, 0.0, 0.0]))]
    p = ms.Problem(None, nodes, None, mission_config(target_type="flyby"), True, 5000.0, workers=1)
    try:
        x = np.zeros(p.n)
        x[nodes[1].offset], x[nodes[2].offset] = 2.0, -3.0
        _, _, _, _, ineq, Jin = p.explicit(x)
        t = p.physical(x)[[n.offset for n in nodes]]
        gaps = [0.15 * DAY, DAY]
        assert ineq == pytest.approx([(t[1] - t[0] - gaps[0]) / TIME, (t[2] - t[1] - gaps[1]) / TIME], rel=1e-12)
        rows = np.zeros((2, p.n))
        for k in range(2):
            rows[k, nodes[k + 1].offset], rows[k, nodes[k].offset] = 1.0 / TIME, -1.0 / TIME
        assert np.array_equal(Jin, rows * p.scale)
        first = p._linear
        assert p.explicit(x + 1.0)[5] is Jin and p._linear is first          # the same rows, not rebuilt
        with pytest.raises(ValueError):
            Jin[0, 0] = 1.0                                                  # shared between calls: read-only
        p.scale = 2.0 * p.scale                                              # as ``rescale`` does: new scales
        assert np.array_equal(p.explicit(x)[5], rows * p.scale) and p._linear is not first
    finally:
        p.close()


def test_multishoot_stops_at_zero_dv():
    """When the Δv of all maneuvers reaches zero (a ballistic flight with the escape not counted), the
    optimization ends at once instead of waiting for the stagnation window; the floor of the objective is
    one smoothing EPS per maneuver of the objective, none with a target orbit (its cost is not zero)."""
    from hermes.nbody import multishoot as ms

    res = ms.optimize(_ZeroProblem(), stall_dv=2.0)
    assert res.iterations == 1 and res.message == {"code": "converged_zero_dv"} and res.success
    assert res.dv_end - ms.EPS < ms.ZERO_DV

    p = ms.Problem.__new__(ms.Problem)
    p.cfg, p.include_escape = mission_config(target_type="flyby"), False
    p.nodes = [ms.Node("escape", 0.0), ms.Node("coast", 1.0), ms.Node("dsm", 2.0),
               ms.Node("flyby", 3.0, powered=True), ms.Node("arrival", 4.0)]
    assert p.dv_floor() == pytest.approx(2 * ms.EPS)
    p.include_escape = True
    assert p.dv_floor() == pytest.approx(3 * ms.EPS)
    p.cfg.target_type = "orbit"
    assert p.dv_floor() is None


def test_worst_junction_labels():
    """Junction with the largest discontinuity: an arc to a free-flight node placed by its neighbor as
    the time span from that neighbor, other arcs as "A → B"."""
    from hermes.nbody import multishoot as ms

    problem = ms.Problem.__new__(ms.Problem)
    problem.evaluate = lambda x: None
    problem.nodes = [ms.Node("dsm", 0.0), ms.Node("coast", 2.0, anchor=1), ms.Node("coast", 7.0, anchor=-1),
                     ms.Node("dsm", 10.0)]
    labels = []
    for k in range(3):
        problem._arcs = [(np.full(6, 1.0 if j == k else 0.0), None, None) for j in range(3)]
        labels.append(problem.worst_junction(None))
    assert labels == ["dsm 0…+2.0 d", "dsm + 2.0 d → dsm − 3.0 d", "dsm −3.0 d…0"]


def test_cruise_stretches_and_labels():
    """Cruise stretches: from 20 days after a planet node to 20 days before the next one, at the node times given;
    and the log label of a free-flight node, by the node it is placed by."""
    from hermes.nbody import multishoot as ms
    from hermes.nbody.multishoot.nodes import planet_node

    nodes = [ms.Node("flyby", 0.0, key="jupiter", number=1), ms.Node("coast", 3.0, anchor=1), ms.Node("dsm", 50.0),
             ms.Node("coast", 97.0, anchor=-1), ms.Node("arrival", 100.0, key="saturn")]
    assert ms.cruise_stretches(nodes) == [(20.0, 80.0)]
    assert ms.cruise_stretches(nodes, [1.0, 4.0, 50.0, 97.0, 99.0]) == [(21.0, 79.0)]      # they follow the node times
    assert ms.cruise_stretches(nodes, [0.0, 3.0, 20.0, 37.0, 40.0]) == []                  # planets 40 days apart
    assert ms.cruise_stretches(nodes, [0.0, 3.0, 20.0, 37.0, 40.5]) == [(20.0, 20.5)]
    # A stretch follows the measured state, the escape or a flyby and ends before a flyby or the arrival.
    kinds = ["start", "escape", "coast", "flyby", "arrival", "final"]
    flight = [ms.Node(kind, t) for kind, t in zip(kinds, [0.0, 50.0, 53.0, 200.0, 400.0, 500.0])]
    assert ms.cruise_stretches(flight) == [(70.0, 180.0), (220.0, 380.0)]
    assert planet_node(nodes, 1) == 0 and planet_node(nodes, 3) == 4
    problem = ms.Problem.__new__(ms.Problem)
    problem.nodes = nodes
    assert problem.node_label(1).endswith("+ 3.0 d") and problem.node_label(3).endswith("− 3.0 d")


@pytest.mark.parametrize("minor", [False, True])
def test_cruise_arcs_with_merged_moons(system, tmp_path, minor):
    """Sun + Jupiter + Callisto, the probe on a wide orbit around Jupiter (4.8 Callisto distances), nodes from its
    flight in the full model: with ``cruise`` the arcs fly the stretch from day 20 to day 80 with Callisto merged
    into Jupiter's barycentre, changing the model on the way (a small discontinuity at x = 0, none without
    ``cruise``), and the derivatives - also with respect to the node times, which move the stretch - agree with
    finite differences. minor: with a minor moon too (Sol's Amalthea), merged into Jupiter in the rest of the arcs
    (``near``); the cruise stretches then merge that system."""
    from hermes.nbody import multishoot as ms

    sun, jup, cal = system.body("Sun"), system.body("Jupiter"), system.body("Callisto")
    a_j, a_c = 7.78e11, 1.883e9
    r_j, v_j = np.array([a_j, 0.0, 0.0]), np.array([0.0, math.sqrt(sun.mu / a_j), 0.0])
    r_c, v_c = r_j + np.array([0.0, a_c, 0.0]), v_j + np.array([-math.sqrt(jup.mu / a_c), 0.0, 0.0])
    bodies = [principia_cfg.PrincipiaBody("Sun", sun.mu, 0, math.pi / 2, None, 0.0, np.zeros(3), np.zeros(3)),
              principia_cfg.PrincipiaBody("Jupiter", jup.mu, 0, math.pi / 2, jup.reference_radius, jup.j2, r_j, v_j),
              principia_cfg.PrincipiaBody("Callisto", cal.mu, 0, math.pi / 2, None, 0.0, r_c, v_c)]
    if minor:
        a_m = 1.82e8
        bodies.append(principia_cfg.PrincipiaBody("Amalthea", 1.388e8, 0, math.pi / 2, None, 0.0,
                                                  r_j - np.array([0.0, a_m, 0.0]),
                                                  v_j + np.array([math.sqrt(jup.mu / a_m), 0.0, 0.0])))
    s = principia_cfg.PrincipiaSystem(bodies, 0.0, system.source, "ms-cruise-test" + ("-minor" if minor else ""))
    eph = ms.Ephemeris(nbody.BodyCache(s, tmp_path), 0.0, 100.0)
    near = nbody.minor_reduction(s)
    assert (near is not None) == minor
    red = nbody.cruise_reduction(near.system if minor else s)
    assert red.merged == ["Jupiter"] and len(red.system.bodies) == 2
    d = 9.0e9
    X0 = np.concatenate([r_j + np.array([d, 0.0, 0.0]), v_j + np.array([0.0, math.sqrt(jup.mu / d), 0.0])])
    model = nbody.Model(s, 1)
    model.set_state(0.0, eph.state(0.0, nbody.Model(s, 0)), [(X0[:3], X0[3:])])
    model.propagate(50.0)
    X1 = np.concatenate(model.particle(0))
    model.propagate(100.0)
    r, v = model.relative(1)
    # The middle node lies in the cruise stretch: its arcs start in the merged model.
    nodes = [ms.Node("start", 0.0, state=X0), ms.Node("dsm", 50.0, state=X1, dv=np.zeros(3)),
             ms.Node("arrival", 100.0, 1, "jupiter", jup.mu, np.concatenate([r, v]), pole=bodies[1].pole)]
    assert ms.cruise_stretches(nodes) == [(20.0, 80.0)]
    cfg = mission_config(target_type="flyby")
    full = ms.Problem(s, nodes, eph, cfg, True, 1e4, workers=2)
    p = ms.Problem(s, nodes, eph, cfg, True, 1e4, workers=2, cruise=red, near=near)
    try:
        x0 = np.zeros(p.n)
        full.evaluate(x0)
        assert np.abs(np.array([res for res, _, _ in full._arcs])[:, :3]).max() < 1.0
        p.evaluate(x0)
        res = np.array([res for res, _, _ in p._arcs])
        assert np.all((1.0 < np.abs(res[:, :3]).max(axis=1)) & (np.abs(res[:, :3]).max(axis=1) < 1e6))
        assert len(p._ineq) == len(full._ineq)          # no constraints on the stretches
        J = p._Jc
        h = 1e-3
        for j in range(p.n):
            vals = []
            for sgn in (1, -1):
                x = x0.copy()
                x[j] += sgn * h
                p.evaluate(x)
                vals.append(p._c.copy())
            fd = (vals[0] - vals[1]) / (2 * h)
            scale = max(np.abs(fd).max(), 1e-6)
            assert np.abs(fd - J[:, j]).max() / scale < 2e-3, j
    finally:
        p.close()
        full.close()


def test_arcs_with_minor_moons_merged(system, tmp_path, monkeypatch):
    """Sun + Jupiter + a minor moon (Sol's Amalthea): with ``near`` the arc is integrated with the moon merged into
    Jupiter (a tiny discontinuity against the full model's nodes) and its derivatives agree with finite
    differences; RSS-like systems have no minor moons and keep the full model."""
    from hermes.nbody import multishoot as ms

    sun, jup = system.body("Sun"), system.body("Jupiter")
    a_j, a_m = 7.78e11, 1.82e8
    r_j, v_j = np.array([a_j, 0.0, 0.0]), np.array([0.0, math.sqrt(sun.mu / a_j), 0.0])
    r_m, v_m = r_j + np.array([0.0, a_m, 0.0]), v_j + np.array([-math.sqrt(jup.mu / a_m), 0.0, 0.0])
    bodies = [principia_cfg.PrincipiaBody("Sun", sun.mu, 0, math.pi / 2, None, 0.0, np.zeros(3), np.zeros(3)),
              principia_cfg.PrincipiaBody("Jupiter", jup.mu, 0, math.pi / 2, jup.reference_radius, jup.j2, r_j, v_j),
              principia_cfg.PrincipiaBody("Amalthea", 1.388e8, 0, math.pi / 2, None, 0.0, r_m, v_m)]
    s = principia_cfg.PrincipiaSystem(bodies, 0.0, system.source, "ms-minor-test")
    near = nbody.minor_reduction(s)
    assert near.minor == ["Amalthea"]
    eph = ms.Ephemeris(nbody.BodyCache(s, tmp_path), 0.0, 30.0)
    d = 3.0e9
    X0 = np.concatenate([r_j + np.array([d, 0.0, 0.0]), v_j + np.array([0.0, math.sqrt(jup.mu / d), 0.0])])
    model = nbody.Model(s, 1)
    model.set_state(0.0, eph.state(0.0, nbody.Model(s, 0)), [(X0[:3], X0[3:])])
    model.propagate(30.0)
    r, v = model.relative(1)
    nodes = [ms.Node("start", 0.0, state=X0),
             ms.Node("arrival", 30.0, 1, "jupiter", jup.mu, np.concatenate([r, v]), pole=bodies[1].pole)]
    cfg = mission_config(target_type="flyby")
    from hermes.nbody.multishoot import problem as problem_mod
    asked = []                 # (bodies, particles) of the models the arcs ask for

    def spy(system, n_particles=nbody.N_PARTICLES):
        asked.append((len(system.bodies), n_particles))
        return nbody.flight_model(system, n_particles)
    monkeypatch.setattr(problem_mod, "flight_model", spy)
    p = ms.Problem(s, nodes, eph, cfg, True, 1e4, workers=1, near=near)
    try:
        x0 = np.zeros(p.n)
        p.evaluate(x0)
        assert [n for n, k in asked if k == problem_mod.N_ARC] == [len(near.system.bodies)]
        assert np.abs(np.array([res for res, _, _ in p._arcs])[:, :3]).max() < 1e3
        J = p._Jc
        h = 1e-3
        for j in range(p.n):
            vals = []
            for sgn in (1, -1):
                x = x0.copy()
                x[j] += sgn * h
                p.evaluate(x)
                vals.append(p._c.copy())
            fd = (vals[0] - vals[1]) / (2 * h)
            scale = max(np.abs(fd).max(), 1e-6)
            assert np.abs(fd - J[:, j]).max() / scale < 2e-3, j
    finally:
        p.close()

def test_multishoot_stops_without_step():
    """When the subproblem gives no step and x does not move, the box shrinks and after NO_STEP_ITERS such
    iterations the optimization ends instead of repeating the same iteration up to the limit."""
    from hermes.nbody import multishoot as ms

    log = []
    res = ms.optimize(_ToyProblem(stuck=True), log.append, max_iter=30)
    assert res.iterations == ms.NO_STEP_ITERS and res.message == {"code": "no_step", "n": ms.NO_STEP_ITERS}
    assert not res.success and res.worst == "A → B"
    assert any("A → B" in line for line in log)
    deltas = [line for line in log if line.lstrip().startswith("iteracja")]
    assert "Δ 5 " in deltas[0] and "Δ 2.5 " in deltas[1]



class _FarProblem(_ToyProblem):
    """Junction 1000 km apart (c = x0 - 1, in units of POS) that a Newton step closes exactly, while closing it
    costs more Δv than the merit function gains - the continuity correction of the iteration is rejected."""

    def explicit(self, x):
        n = self.n
        return 1000.0 + 100.0 * x[0], np.array([100.0, 0.0]), np.zeros(0), np.zeros((0, n)), np.zeros(0), \
            np.zeros((0, n))

    def evaluate(self, x):
        self.evaluations += 1
        self._x, self._c, self._Jc = np.array(x), np.array([x[0] - 1.0]), np.array([[1.0, 0.0]])
        self._obj, self._grad, eq, self._Jeq, self._ineq, self._Jin = self.explicit(self._x)
        self._eq, self._states, self._arcs = np.concatenate([self._c, eq]), None, None

    def max_defect(self, x):
        from hermes.nbody import multishoot as ms
        return abs(self._c[0]) * ms.POS, 0.0


def test_multishoot_closes_junctions_without_step(monkeypatch):
    """When the subproblem gives no step far from continuity, the junctions are closed by Newton steps and the
    box stays and the optimization goes on from the continuous point: here to a solved subproblem that sees no
    gain, or, when SLSQP keeps giving up, to the end after NO_STEP_ITERS iterations without a step."""
    from hermes.nbody import multishoot as ms
    from hermes.nbody.multishoot import optimization

    failures = iter(["no step"])
    monkeypatch.setattr(optimization, "_subproblem",
                        lambda problem, x, *a: (np.zeros_like(x), next(failures, None)))
    log = []
    res = ms.optimize(_FarProblem(), log.append, max_iter=30)
    assert res.x[0] == pytest.approx(1.0) and res.success and res.defect_r == pytest.approx(0.0)
    assert res.iterations == 2 and res.message == {"code": "converged_no_gain"}
    restored = [line for line in log if "→ 0.00 km" in line]
    assert len(restored) == 1 and "1000.00 km" in restored[0]
    deltas = [line for line in log if line.lstrip().startswith("iteracja")]
    assert "Δ 10 " in deltas[0] and "nieciągłość 1000.00 km" not in deltas[0]

    # SLSQP gives up every time: a zero step from a failed subproblem is not "the model sees no gain".
    monkeypatch.setattr(optimization, "_subproblem", lambda problem, x, *a: (np.zeros_like(x), "no step"))
    res = ms.optimize(_FarProblem(), max_iter=30)
    assert res.x[0] == pytest.approx(1.0) and res.success
    assert res.iterations == 1 + ms.NO_STEP_ITERS and res.message == {"code": "no_step", "n": ms.NO_STEP_ITERS}


class _OpenProblem(_FarProblem):
    """Junction 1000 km apart that costs no Δv to close (the correction of the iteration is accepted), and a Δv
    that falls with x1 without end."""

    def explicit(self, x):
        n = self.n
        return 1000.0 - x[1], np.array([0.0, -1.0]), np.zeros(0), np.zeros((0, n)), np.zeros(0), np.zeros((0, n))


def test_multishoot_goes_on_after_failed_subproblem(monkeypatch):
    """A subproblem SLSQP gave up on (zero step) whose iteration the continuity correction turns into a continuous
    point does not end the optimization as converged: no step and no predicted gain say nothing about the gain
    there. The short mission ended that way at 3661 m/s, 1860 km from continuity, with Δv falling by 146 m/s per
    iteration."""
    from hermes.nbody import multishoot as ms
    from hermes.nbody.multishoot import optimization

    real, calls = optimization._subproblem, []

    def failing_first(problem, x, *args):
        calls.append(1)
        if len(calls) == 1:
            return np.zeros_like(x), "Positive directional derivative for linesearch"
        return real(problem, x, *args)

    monkeypatch.setattr(optimization, "_subproblem", failing_first)
    log = []
    res = ms.optimize(_OpenProblem(), log.append, max_iter=4, stall_dv=0.0)
    lines = [line for line in log if line.lstrip().startswith("iteracja")]
    # Iteration 1: no SQP step, the correction closed the junction (accepted, ρ = 1, no predicted gain).
    assert "krok 0 " in lines[0] and "nieciągłość   0.00 km" in lines[0] and res.history[0][0] == 1000.0
    assert res.iterations == 4 and res.message == {"code": "iteration_limit"} and res.success
    assert res.x[0] == pytest.approx(1.0) and res.dv_end < 1000.0 - 3 * 10.0 + 1e-6


def test_polishing_aims_below_polish_tolerance(monkeypatch):
    """Polishing flies the optimum with ``tol`` = POLISH_TOLERANCE, far below the TOLERANCE of a hit: the miss a hit
    leaves at a flyby comes back after it as a TCM below the minimum, which the TCM rule turns into Δv."""
    from types import SimpleNamespace
    from hermes.nbody import shooting as sh
    from hermes.nbody.multishoot import optimization as opt
    flown = []

    def fly(model, start, steps, udp, **kwargs):
        flown.append((model, start, steps, kwargs))
        return SimpleNamespace(converged=True, encounters=[], maneuvers=[SimpleNamespace(kind="dsm", dv_norm=90.0)])

    result = opt.OptimizeResult(np.zeros(1), 120.0, 90.0, 0.0, 0.0, 3, 5, True, None)
    monkeypatch.setattr(opt, "Problem", lambda *args, **kwargs: SimpleNamespace(nodes=[], n=1, close=lambda: None))
    monkeypatch.setattr(opt, "optimize", lambda *args, **kwargs: result)
    monkeypatch.setattr(opt, "polish_steps", lambda *args: (["steps"], "rel"))
    monkeypatch.setattr(sh, "fly", fly)
    cfg = mission_config(nbody_merged_cruise=False, nbody_threads=0)
    setup = SimpleNamespace(udp=SimpleNamespace(config=cfg, include_departure_burn=True), system=None, model="full",
                            burns=None, say=lambda text: None, stop=None, any_stop=None, cheap="cheap")
    sequential = SimpleNamespace(converged=True, encounters=[])
    flight, summary, used = opt.optimize_and_polish(setup, sequential, 100.0, None, [], 1e4,
                                                    lambda steps, rel: (steps, rel),
                                                    "nbody.polishing_one_continuous_flight_burns")
    assert used and summary["dv_polished"] == 90.0 and len(flown) == 1
    model, start, steps, kwargs = flown[0]
    assert (model, start, steps, kwargs["cheap"]) == ("full", (["steps"], "rel"), ["steps"], "cheap")
    assert kwargs["tol"] == sh.POLISH_TOLERANCE < sh.TOLERANCE


def test_continuity_correction_keeps_periapsis_bound():
    """Closing the junctions keeps the explicit inequalities: the minimum-norm step alone would put the
    variable x1 (here a flyby periapsis, bound x1 ≥ 0.6) below its bound; the step that keeps it ends on the
    bound and still closes the junction. A bound already violated at the start is restored the same way."""
    from types import SimpleNamespace

    from hermes.nbody import multishoot as ms
    from hermes.nbody.multishoot import optimization

    def problem(x):
        return SimpleNamespace(_c=np.array([x[0] + x[1] - 1.0]), _Jc=np.array([[1.0, 1.0]]),
                               explicit=lambda y: (0.0, None, np.zeros(0), np.zeros((0, 2)), np.array([y[1] - 0.6]),
                                                   np.array([[0.0, 1.0]])))

    lo, hi = np.full(2, -np.inf), np.full(2, np.inf)
    for x in (np.zeros(2), np.array([0.9, 0.1])):
        xc = optimization._correction(problem(x), lo, hi, x)
        assert xc.sum() == pytest.approx(1.0) and xc[1] == pytest.approx(0.6)
    # Inactive bound: the plain minimum-norm step.
    xc = optimization._correction(problem(np.array([0.0, 0.8])), lo, hi, np.array([0.0, 0.8]))
    assert xc == pytest.approx([0.1, 0.9])
    # A violated bound costs more than the Δv a flyby below it saves (10 m/s per km).
    assert optimization._merit(0.0, np.zeros(1), np.zeros(0), np.array([-1e3 / ms.POS])) == pytest.approx(10.0)

def test_continuity_correction_keeps_periapsis_equality():
    """Closing the junctions keeps the explicit equalities: x2 stands for the radial velocity of a flyby node
    (r·v = 0). The minimum-norm step alone would spread the correction over all variables and move the node off its
    periapsis; with the equality it stays there, and one already violated at the start is restored."""
    from types import SimpleNamespace

    from hermes.nbody.multishoot import optimization

    def problem(x):
        return SimpleNamespace(_c=np.array([x.sum() - 1.0]), _Jc=np.ones((1, 3)),
                               explicit=lambda y: (0.0, None, np.array([y[2]]), np.array([[0.0, 0.0, 1.0]]),
                                                   np.zeros(0), np.zeros((0, 3))))

    lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    for x in (np.zeros(3), np.array([0.0, 0.0, 0.3])):
        assert optimization._correction(problem(x), lo, hi, x) == pytest.approx([0.5, 0.5, 0.0])
    # The node farthest from its periapsis, for the log warning: radial velocity (r·v)/|r| [m/s] and its index.
    states = [SimpleNamespace(rel=None), SimpleNamespace(rel=np.array([2e6, 0.0, 0.0, -50.0, 3e3, 0.0])),
              SimpleNamespace(rel=np.array([0.0, 3e6, 0.0, 4e3, 0.5, 0.0]))]
    vr, k = optimization._off_periapsis(SimpleNamespace(_states=states))
    assert vr == pytest.approx(50.0) and k == 1
    assert optimization._off_periapsis(SimpleNamespace(_states=None)) is None


def test_multiple_shooting_resume_nodes(system, tmp_path):
    """Multiple shooting from the game state: a fixed start node, escape from the measured orbit
    (prograde + normal, without orbit rotation) and a correction like a DSM - derivatives agree with finite
    differences, the start instant is fixed, polishing gives "measured" escape and TCM steps."""
    from types import SimpleNamespace
    from hermes.nbody import multishoot as ms
    from hermes.nbody.multishoot import optimization
    s, earth = sun_planet(system, "Earth")
    eph = ms.Ephemeris(nbody.BodyCache(s, tmp_path), 0.0, 6.0)
    model = nbody.Model(s, 0)
    r, v, rp = parking(s, earth)
    period = 2 * math.pi * math.sqrt(rp**3 / earth.mu) / 86400
    t_esc = 0.5 + 0.25 * period
    # State before escape: a quarter revolution further (approximately - the matching need not be continuous).
    b1 = eph.state(t_esc, model)
    P = np.concatenate(model.body_rv(b1, 1))
    vc = math.sqrt(earth.mu / rp)
    Xe = P + np.array([0.0, rp, 0.0, -vc, 0.0, 0.0])
    b0 = eph.state(0.5, model)
    Xs = np.concatenate(model.body_rv(b0, 1)) + np.array([rp, 0.0, 0.0, 0.0, vc, 0.0])
    esc = ms.Node("escape", t_esc, 1, "earth", earth.mu, state=Xe, dvt=3200.0, dvn=15.0, measured=True, ref="earth")
    esc.layout()
    st = ms.node_state(esc, esc.reference(), eph, model)
    rel_v = st.Xm[3:] - P[3:]
    h = np.cross(st.Xm[:3] - P[:3], rel_v)
    assert np.allclose(st.Xp[3:] - st.Xm[3:], 3200.0 * rel_v / np.linalg.norm(rel_v) + 15.0 * h / np.linalg.norm(h),
                       atol=1e-6)
    assert st.cost == pytest.approx(math.hypot(3200.0, 15.0), abs=1e-6)

    Xd = P + np.array([3e8, 2e8, 0.0, 800.0, 900.0, 0.0])
    nodes = [ms.Node("start", 0.5, state=Xs),
             esc,
             ms.Node("dsm", 3.0, state=Xd, dv=np.array([1.0, -2.0, 0.5]), maneuver="tcm", ref="sun", name={"key": "tcm_now"}),
             ms.Node("arrival", 5.5, 1, "earth", earth.mu, np.array([2e7, 0.0, 1e6, 0.0, 6500.0, 100.0]),
                     rp_target=7e6, pole=s.bodies[1].pole)]
    cfg = mission_config(target_type="orbit", target_e=0.0)
    p = ms.Problem(s, nodes, eph, cfg, True, 1e4, workers=2)
    try:
        x0 = np.zeros(p.n)
        p.evaluate(x0)
        J = np.vstack([p._Jeq, p._Jin, p._grad[None, :]])
        assert p.n == 1 + 9 + 10 + 7
        for j in range(p.n):
            hx = 1e-3
            vals = []
            for sgn in (1, -1):
                x = x0.copy()
                x[j] += sgn * hx
                p.evaluate(x)
                vals.append(np.concatenate([p._eq, p._ineq, [p._obj]]))
            fd = (vals[0] - vals[1]) / (2 * hx)
            assert np.abs(fd - J[:, j]).max() / max(np.abs(fd).max(), 1e-6) < 2e-3, j
        lo, hi = zip(*optimization._bounds(p))
        assert lo[0] == hi[0] == 0.0 and hi[1] > 0
        # Escape 0.25 revolution after the start: the allowed gap is half the initial one, not 1 day.
        assert np.all(p._ineq[-3:] > 0)
        steps, start_rel = ms.polish_steps(p, x0, SimpleNamespace(names=["earth", "venus"]), 5.0)
        assert start_rel is None
        assert [(st.kind, st.ref, st.measured) for st in steps] == [("escape", "earth", True), ("tcm", "sun", False)]
        assert steps[0].aim.kind == "position" and steps[1].aim.kind == "arrival"
        # Polishing keeps the optimized flyby targets: no replanning before a leg without a DSM.
        assert not any(st.replan for st in steps)
    finally:
        p.close()


def test_build_resume_nodes(system, tmp_path):
    """Nodes from the game state from a sequential flight: start, first correction like a DSM, DSM, flyby with a burn
    at Pe, arrival; the TCM after the flyby is omitted."""
    from types import SimpleNamespace
    from hermes.nbody import multishoot as ms
    from hermes.nbody import shooting as sh
    s, earth = sun_planet(system, "Earth")
    eph = ms.Ephemeris(nbody.BodyCache(s, tmp_path), 0.0, 12.0)
    model = nbody.Model(s, 0)

    def man(kind, t, ref="sun", leg=0, dv=(1.0, 0.0, 0.0)):
        return nbody.Maneuver(kind=kind, name={"key": kind}, t=t, ref=ref, dv=np.array(dv), r_rel=np.array([1e9, 0, 0]),
                              v_rel=np.array([0, 3e4, 0]), mu_ref=1.0, dv_pc=None, leg=leg, miss=0.0,
                              converged=True)

    def enc(number, t):
        return nbody.Encounter(number=number, body="earth", t_pe=t, t_pe_plan=t, rp=7e6, rp_plan=7e6, vinf=4e3,
                               inclination=0.0, r_rel=np.array([7e6, 0, 0]), v_rel=np.array([0, 1.2e4, 0]),
                               hit=True, miss=0.0, converged=True)

    flight = sh.Flight(maneuvers=[man("tcm", 1.0), man("dsm", 3.0), man("pe_burn", 5.0, "earth", 1, (0, 50.0, 0)),
                                  man("tcm", 6.0, leg=1), man("arrival", 9.0, "earth", 1)],
                       encounters=[enc(1, 5.0), enc(0, 9.0)])
    start = sh.Snapshot(0.5, eph.state(0.5, model), np.array([1.4e11, 1e9, 0]), np.array([0, 3e4, 0]))
    from hermes.mission.config import Leg, MissionConfig
    cfg = MissionConfig(legs=[Leg("earth"), Leg("earth")], target="earth", flyby_rp_bounds=[1.05, 10.0],
                        target_periapsis_alt_km=200.0)
    udp = SimpleNamespace(config=cfg, names=cfg.sequence)
    nodes = ms.build_resume_nodes(udp, s, flight, model, eph, start)
    assert [n.kind for n in nodes] == ["start", "dsm", "dsm", "flyby", "arrival"]
    assert nodes[1].maneuver == "tcm" and nodes[2].maneuver == "dsm"
    assert nodes[3].powered and nodes[3].dvt == pytest.approx(50.0) and nodes[3].leg == 1
    assert nodes[4].leg == 1 and nodes[4].rp_target > 6.3e6
    assert np.allclose(nodes[0].state, np.concatenate([start.r, start.v]))


def test_node_burner_models_per_thread(system):
    """Every thread integrates in its own copy of the burn model, with results equal to the template's."""
    import threading
    from types import SimpleNamespace
    from hermes.nbody import burns as nb
    from hermes.nbody import multishoot as ms
    s, earth = sun_planet(system, "Earth")
    eph_model = nbody.Model(s, 0)
    bodies = eph_model.initial_bodies()
    r, v, _ = parking(s, earth)
    X = np.concatenate([r, v])
    burner = ms.NodeBurner(SimpleNamespace(model=nb.BurnModel(s), frenet=True))
    expected = burner.coast(0.0, bodies, X, 2e4, 0.2, 1)
    out, mdls = {}, {}

    def work(k):
        out[k] = burner.coast(0.0, bodies, X, 2e4, 0.2, 1)
        mdls[k] = burner._model()
        assert burner._model() is mdls[k]          # one copy per thread, not one per call

    threads = [threading.Thread(target=work, args=(k,)) for k in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(np.array_equal(out[k], expected) for k in out) and len(out) == 3
    assert len({id(m) for m in mdls.values()}) == 3
    assert all(m is not burner.model for m in mdls.values())


def test_finite_burn_node(system, tmp_path):
    """Node with a finite burn: the state "after" at the middle of the burn is the coast state continuing the
    trajectory after the burn, and its derivatives (Δv, node time) agree with direct differences."""
    from types import SimpleNamespace
    from hermes.nbody import burns as nb
    from hermes.nbody import multishoot as ms
    s, earth = sun_planet(system, "Earth")
    eph = ms.Ephemeris(nbody.BodyCache(s, tmp_path), 0.0, 1.0)
    eph_model, model = nbody.Model(s, 0), nbody.Model(s, 1)
    t = 0.3
    model.set_state(0.0, model.initial_bodies(), [parking(s, earth)[:2]])
    model.propagate(t)
    r, v = model.particle(0)
    bodies = eph.state(t, eph_model)
    vb = eph_model.body_rv(bodies, 1)[1]
    eng, mass = nb.Engine(1e5, 450.0), 2e4                     # 3200 m/s in about 7.5 min
    node = ms.Node("dsm", t, state=np.concatenate([r, v]), dv=3200.0 * (v - vb) / np.linalg.norm(v - vb),
                   ref="earth", burn=ms.NodeBurn(eng, mass, 1))
    node.layout()
    burner = ms.NodeBurner(SimpleNamespace(model=nb.BurnModel(s), frenet=True))
    v0 = node.reference()
    st = ms.node_state(node, v0, eph, eph_model, burner)

    # Reference: the same burn flown forward from its start, then coasting.
    dur = eng.duration(3200.0, mass)
    t_start, t_end = t - dur / 2 / 86400, t + 0.1
    X0 = burner.coast(t, bodies, st.Xm, mass, t_start, 1)
    fb = nb.FiniteBurn(burner.model, eng, 1)
    b0 = eph.state(t_start, eph_model)
    tb, nb_, bb = burner.basis(eph_model, bodies, st.Xm, 1)
    comps = [node.dv @ tb, node.dv @ nb_, node.dv @ bb]
    (r1, v1, _, _), _ = fb.run(t_start, b0, X0[:3], X0[3:], mass, comps, t_end,
                              burner.basis(eph_model, b0, X0, 1))
    model.set_state(t, bodies, [(st.Xp[:3], st.Xp[3:])])
    model.propagate(t_end)
    assert np.linalg.norm(model.particle(0)[0] - r1) < 10.0
    assert np.linalg.norm(model.particle(0)[1] - v1) < 0.01
    # The burn differs from an impulse: the pre-thrust state is not Xp minus Δv.
    assert np.linalg.norm(st.Xp[3:] - st.Xm[3:] - node.dv) > 10.0

    def xp(dt=0.0, d=np.zeros(3)):
        w = v0.copy()
        w[0] += dt
        w[7:10] += d
        return ms.node_state(node, w, eph, eph_model, burner).Xp

    col = (xp(d=np.array([1.0, 0, 0])) - xp(d=np.array([-1.0, 0, 0]))) / 2.0
    assert np.allclose(st.Jp[:, 7], col, rtol=1e-3, atol=1e-3 * np.abs(col).max())
    col = (xp(dt=1.0) - xp(dt=-1.0)) / 2.0
    assert np.allclose(st.Jp[:, 0], col, rtol=1e-3, atol=1e-3 * np.abs(col).max())


def test_arrival_inclination_constraint():
    """Arrival inclination equality of the multiple shooting: zero at the target inclination, its Jacobian row
    matches finite differences in the node's relative position and velocity."""
    import math
    from hermes.nbody import multishoot as ms
    from hermes.nbody.multishoot import nodes
    pole = np.array([0.0, 0.3, 1.0]) / np.linalg.norm([0.0, 0.3, 1.0])
    node = ms.Node("arrival", 0.0, pole=pole, inclination=0.0, offset=0)
    r, v = np.array([2.6e6, 1.0e5, -3.0e5]), np.array([-200.0, 3800.0, 1500.0])
    h = np.cross(r, v)
    node.inclination = math.degrees(math.acos(h @ pole / np.linalg.norm(h)))
    c, row = nodes.inclination_constraint(node, r, v, 7)
    assert c == pytest.approx(0.0, abs=1e-9)
    x = np.concatenate([r, v])
    for k, step in enumerate([1.0] * 3 + [1e-3] * 3):
        dx = np.zeros(6)
        dx[k] = step
        cp = nodes.inclination_constraint(node, (x + dx)[:3], (x + dx)[3:], 7)[0]
        cm = nodes.inclination_constraint(node, (x - dx)[:3], (x - dx)[3:], 7)[0]
        assert row[1 + k] == pytest.approx((cp - cm) / (2 * step), rel=1e-5, abs=1e-12)
    # A plane 0.1° off: about 1.7 units (INCL_UNIT = 1 mrad).
    node.inclination += 0.1
    assert abs(nodes.inclination_constraint(node, r, v, 7)[0]) == pytest.approx(math.radians(0.1) / ms.INCL_UNIT, rel=1e-2)



def test_parking_plane_constraints():
    """The parking orbit plane in the optimization: a turn about the escape asymptote is held within PLANE_TURN_TOL of
    the conic model's plane (also when sequential shooting started from a plane already turned, as in a recomputation
    from a previous one), while turns that move the asymptote (about the orbit normal, about the in-plane axis across
    it) leave that constraint as it is; the launch site latitude bounds the inclination from below; the Jacobian rows
    match finite differences in w."""
    import math
    from scipy.spatial.transform import Rotation
    from hermes.nbody import multishoot as ms
    from hermes.nbody.multishoot import nodes
    pole = np.array([0.0, 0.0, 1.0])
    # A parking orbit of 28.6° inclination (line of nodes along x), turned by sequential shooting to 30.4°.
    inc0 = math.radians(28.6)
    rel0 = np.concatenate([[6.6e6, 0.0, 0.0], 7.8e3 * np.array([0.0, math.cos(inc0), math.sin(inc0)])])
    seq = Rotation.from_euler("x", 1.8, degrees=True)
    w = seq.as_rotvec()
    h = seq.apply(np.cross(rel0[:3], rel0[3:]))
    h /= np.linalg.norm(h)
    # The asymptote in that plane, 40° past the ascending node.
    s = math.cos(math.radians(40.0)) * np.array([1.0, 0.0, 0.0]) + math.sin(math.radians(40.0)) * np.cross(h, [1, 0, 0])
    # The conic model's plane here is the sequential one (the plane followed the asymptote).
    tol = math.sin(math.radians(nodes.PLANE_TURN_TOL))
    axis, limits, incl_min = nodes.parking_plane_limits(pole, rel0, w, s, h, i_min=28.6)
    assert axis @ h == pytest.approx(0.0, abs=1e-12) and axis @ s == pytest.approx(0.0, abs=1e-12)
    assert limits == pytest.approx((-tol, tol), rel=1e-12)
    assert incl_min == pytest.approx(28.6)
    assert nodes.parking_plane_limits(pole, rel0, w, s, h, i_min=35.0)[2] is None    # sequential plane below it
    assert nodes.parking_plane_limits(pole, rel0, w, s, h)[2] is None

    node = ms.Node("escape", 0.0, rel0=rel0, w=w, pole=pole, turn_axis=axis, turn_limits=limits, incl_min=incl_min,
                   offset=2)
    margin = tol / ms.INCL_UNIT
    c, rows = nodes.parking_plane_constraints(node, w, 9)
    assert c[:2] == pytest.approx([margin, margin], rel=1e-9)
    assert c[2] > 0

    def turned(axis_vec, deg):
        return (Rotation.from_rotvec(math.radians(deg) * axis_vec) * seq).as_rotvec()

    # A turn about the asymptote: 0.5° allowed, 2° past the bound (on the side of the turn's sign).
    c = nodes.parking_plane_constraints(node, turned(s, 0.5), 9)[0]
    assert c[0] == pytest.approx(margin - math.sin(math.radians(0.5)) / ms.INCL_UNIT, rel=1e-6)
    assert nodes.parking_plane_constraints(node, turned(s, 2.0), 9)[0][0] < 0
    assert nodes.parking_plane_constraints(node, turned(s, -2.0), 9)[0][1] < 0
    # Turns that move the asymptote do not count as a turn about it.
    for other in (h, np.cross(s, h)):
        c = nodes.parking_plane_constraints(node, turned(other, 10.0), 9)[0]
        assert c[:2] == pytest.approx([margin, margin], rel=1e-9)
    # Turned about the line of nodes to 27.6°: below the launch site latitude.
    low = (Rotation.from_euler("x", -2.8, degrees=True) * seq).as_rotvec()
    assert nodes.parking_plane_constraints(node, low, 9)[0][2] < 0

    for k in range(3):
        d = np.zeros(3)
        d[k] = 1e-5
        cp = nodes.parking_plane_constraints(node, w + d, 9)[0]
        cm = nodes.parking_plane_constraints(node, w - d, 9)[0]
        for j in range(3):
            assert rows[j][4 + k] == pytest.approx((cp[j] - cm[j]) / 2e-5, rel=1e-4, abs=1e-6)
            assert rows[j][:4] == pytest.approx(0.0) and rows[j][7:] == pytest.approx(0.0)

    # A sequential orbit already turned from the conic model's plane (a recomputation started from a previous one):
    # the turn still counts from the conic model's plane. At 0.6° there is 0.4° of room on that side and 1.6° on the
    # other; at the limit none is left; past it (a result of an older version) the limit is that orbit, which may
    # stay or turn back but not turn further.
    def started(deg):
        w1 = turned(s, deg)
        a1, lim, i1 = nodes.parking_plane_limits(pole, rel0, w1, s, h, i_min=28.6)
        assert a1 == pytest.approx(axis, abs=1e-12)
        n1 = ms.Node("escape", 0.0, rel0=rel0, w=w1, pole=pole, turn_axis=a1, turn_limits=lim, incl_min=i1, offset=2)
        return nodes.parking_plane_constraints(n1, w1, 9)[0][:2], n1

    def sin_deg(deg):
        return math.sin(math.radians(deg)) / ms.INCL_UNIT

    assert started(0.6)[0] == pytest.approx([margin - sin_deg(0.6), margin + sin_deg(0.6)], rel=1e-6)
    assert started(-1.0)[0] == pytest.approx([2 * margin, 0.0], rel=1e-6, abs=1e-9)
    c, far = started(-3.0)
    assert c == pytest.approx([margin + sin_deg(3.0), 0.0], rel=1e-6, abs=1e-9)
    assert nodes.parking_plane_constraints(far, turned(s, -3.5), 9)[0][1] < 0
    assert min(nodes.parking_plane_constraints(far, turned(s, 0.9), 9)[0][:2]) > 0
    assert nodes.parking_plane_constraints(far, turned(s, 1.5), 9)[0][0] < 0

    # Wired into the problem: its explicit inequalities carry the three, with rows in the scaled variables.
    esc = ms.Node("escape", 0.0, rel0=rel0, w=w, pole=pole, turn_axis=axis, turn_limits=limits, incl_min=incl_min,
                  dvt=4000.0)
    p = ms.Problem(None, [esc, ms.Node("coast", 1.0, state=np.zeros(6))], None, mission_config(target_type="flyby"),
                   True, 5000.0)
    try:
        x = np.zeros(p.n)
        x[2:5] = (turned(s, 2.0) - w) / p.scale[2:5]
        ineq, Jin = p.explicit(x)[4:]
        values, rows = nodes.parking_plane_constraints(esc, turned(s, 2.0), p.n)
        assert ineq[:3] == pytest.approx(values) and ineq[0] < 0
        assert Jin[:3] == pytest.approx(np.array(rows) * p.scale)
    finally:
        p.close()


# --- plan start: nodes from the conic plan ---------------------------------------------------

class _SunAt:
    """Ephemeris and its model for ``build_nodes`` without an n-body table: the Sun at a fixed barycentric state."""

    def __init__(self):
        self.r, self.v = np.array([1.0e9, -2.0e9, 3.0e8]), np.array([1.0, 2.0, -0.5])

    def state(self, t, model):
        return t

    def body_rv(self, bodies, i):
        assert i == 0
        return self.r, self.v


def _no_dsm_mission(**changes):
    """Merkury 2x without a DSM on its resonant leg: DSMs on the first two legs, a powered flyby before the leg
    without one."""
    import json
    from reference import DATA
    from hermes.mission.config import MissionConfig
    from hermes.conic.model import Mga1dsm
    cfg = MissionConfig.load(DATA / "merkury_2x_bez_dsm.json")
    for k, v in changes.items():
        setattr(cfg, k, v)
    udp = Mga1dsm(cfg)
    return udp, udp.trajectory(json.loads((DATA / "merkury_2x_bez_dsm_reference.json").read_text())["x"])


def test_plan_nodes_from_the_conic_plan(system):
    """Plan start: every node at the conic plan's time and state - the escape on the plan's parking orbit (not rotated)
    with its Δv, the DSMs at the plan's heliocentric state with its impulse, the flybys and the arrival at the plan's
    periapsis (radius, plane, periapsis direction, v∞), the powered flyby with its burn; no node for the TCM of the
    leg without a DSM."""
    from hermes.nbody import multishoot as ms
    from hermes.astro import frames
    from hermes.astro.formulas import unit
    from hermes.conic.flyby import arrival, flybys
    from hermes.nbody import shooting as sh
    from hermes.nbody.timescales import utc_to_tt

    udp, traj = _no_dsm_mission()
    steps, t0, r_rel, v_rel = sh.build_steps(udp, traj, system, udp.config.tcm_delay_days)
    assert [s.kind for s in steps] == ["escape", "dsm", "dsm", "pe_burn", "tcm"]
    plan, rel0 = ms.plan_flight(udp, traj, system)
    assert not plan.converged and plan.parking is None and plan.final_orbit is None
    assert rel0 == pytest.approx(np.concatenate([r_rel, v_rel]))
    sun = _SunAt()
    out = ms.plan_nodes(udp, traj, system, plan, sun, sun, rel0, np.cross(r_rel, v_rel))
    assert [n.kind for n in out] == ["escape", "dsm", "flyby", "dsm", "flyby", "arrival"]
    assert [n.powered for n in out] == [False, False, False, False, True, False]
    assert all(n.burn is None for n in out)

    esc = out[0]
    assert esc.t == t0 and esc.dvt == pytest.approx(traj.departure_dv)
    assert esc.rel0 == pytest.approx(rel0) and not np.any(esc.w)

    def icrf(v):
        return frames.ecliptic_to_icrf(np.asarray(v, dtype=float))

    for node, leg in zip([n for n in out if n.kind == "dsm"], [leg for leg in traj.legs if leg.dsm]):
        assert node.t == utc_to_tt(leg.t_dsm)
        assert node.state[:3] - sun.r == pytest.approx(icrf(leg.r_dsm), rel=1e-12)
        assert node.state[3:] - sun.v == pytest.approx(icrf(leg.v_dsm_before), rel=1e-12)
        assert node.dv == pytest.approx(icrf(np.asarray(leg.v_dsm_after) - leg.v_dsm_before), rel=1e-9, abs=1e-9)

    conic = flybys(udp, traj) + [arrival(udp, traj)]
    for node, fb in zip([n for n in out if n.kind in ("flyby", "arrival")], conic):
        basis = frames.body_equatorial_basis(fb.body)
        r, v = node.state[:3], node.state[3:]
        rp = fb.rp if fb.number else udp.config.target_rp         # the arrival at the set periapsis
        assert node.t == utc_to_tt(fb.t_pe) and node.number == fb.number and node.key == fb.body
        assert np.linalg.norm(r) == pytest.approx(rp, rel=1e-12)
        assert unit(r) == pytest.approx(basis.T @ fb.periapsis, abs=1e-12)
        assert unit(np.cross(r, v)) == pytest.approx(basis.T @ fb.normal, abs=1e-12)
        assert np.linalg.norm(v) ** 2 - 2 * node.mu / rp == pytest.approx(fb.vinf_in**2, rel=1e-9)
        assert abs(r @ v) < 1e-6 * np.linalg.norm(r) * np.linalg.norm(v)
    pe = next(s for s in steps if s.kind == "pe_burn")
    assert out[4].dvt == pytest.approx(pe.guess) and out[4].name == pe.name and out[4].dv_pc == pe.dv_pc


def test_plan_nodes_finite_burn_masses(system):
    """Plan start with finite burns: each maneuver node burns with the engine sequential shooting chooses on the plan's
    Δv (the escape stage from its own mass), the probe's mass carried through the plan's burns in order by the rocket
    equation."""
    from hermes.nbody import multishoot as ms
    from hermes.nbody import shooting as sh
    from hermes.nbody.burns import Engine

    udp, traj = _no_dsm_mission()
    cfg = udp.config
    main, stage = Engine(cfg.engine_thrust_n, cfg.engine_isp_s), Engine(cfg.escape_thrust_n, cfg.escape_isp_s)
    burns = sh.BurnSettings(None, main, stage, 5000.0, escape_by_stage=True)
    plan, rel0 = ms.plan_flight(udp, traj, system)
    sun = _SunAt()
    out = ms.plan_nodes(udp, traj, system, plan, sun, sun, rel0, np.cross(rel0[:3], rel0[3:]), burns, 900.0)
    burning = [n for n in out if n.burn is not None]
    assert [n.kind for n in burning] == ["escape", "dsm", "dsm", "flyby"] and burning[3].powered
    assert burning[0].burn.engine is stage and burning[0].burn.mass == 5000.0
    assert burning[0].burn.ref == burning[0].body and burning[1].burn.ref == 0
    assert burning[3].burn.ref == burning[3].body
    dvs = [m.dv_norm for m in plan.maneuvers]
    mass = 900.0
    for node, dv in zip(burning[1:], dvs[1:]):
        assert node.burn.engine is main and node.burn.mass == pytest.approx(mass, rel=1e-12)
        mass = main.mass_after(dv, mass)


def test_planned_burns_engine_rule():
    """The engines of a plan's finite burns follow sequential shooting's rule on the planned Δv: RCS for the kinds in
    its list within the per-burn limits and the budget left by the burns before, the main engine otherwise, the escape
    stage with its own mass; the probe's mass goes down only by the probe's burns."""
    from hermes.nbody import shooting as sh
    from hermes.nbody.burns import Engine
    from hermes.nbody.shooting.finite import planned_burns

    main, stage, rcs = Engine(18500.0, 312.0), Engine(70050.0, 442.2), Engine(198.0, 295.0)
    burns = sh.BurnSettings(None, main, stage, 6239.0, escape_by_stage=True, rcs=rcs, rcs_max_dv=20.0,
                            rcs_max_burn=90.0, rcs_budget=30.0, rcs_kinds=frozenset({"dsm", "pe_burn"}),
                            rcs_used=12.0)
    plan = [("escape", 4800.0), ("dsm", 15.0), ("dsm", 400.0), ("pe_burn", 10.0), ("dsm", 10.0), ("dsm", 3.0)]
    out = planned_burns(burns, plan, 955.0)
    assert [e for e, _ in out] == [stage, rcs, main, rcs, main, rcs]   # 15 + 10 used: 10 more is over the budget
    m = [955.0]
    for (_, dv), (engine, _) in zip(plan[1:], out[1:]):
        m.append(engine.mass_after(dv, m[-1]))
    assert [m0 for _, m0 in out] == pytest.approx([6239.0] + m[:-1], rel=1e-12)
    assert burns.rcs_used == 12.0                     # the settings of the flight are not touched


def test_plan_flight_target_types(system):
    """Target "sun_orbit": the plan's final node time is where sequential shooting reads the orbit around the Sun
    (``final_delay`` after the last periapsis); a rendezvous has no periapsis in the plan, so no plan start."""
    from hermes.nbody import multishoot as ms
    import json
    from reference import DATA
    from hermes.mission.config import MissionConfig
    from hermes.conic.model import Mga1dsm
    from hermes.nbody.shooting.final import FINAL_DAYS

    udp = Mga1dsm(MissionConfig.load(DATA / "sun_orbit_venus.json"))
    traj = udp.trajectory(json.loads((DATA / "sun_orbit_venus_reference.json").read_text())["x"])
    plan, _ = ms.plan_flight(udp, traj, system)
    last = plan.encounters[-1]
    assert last.number == 0 and plan.final_orbit["t_read"] >= last.t_pe + FINAL_DAYS
    assert ms.last_node_time(plan) == plan.final_orbit["t_read"]
    udp, traj = _no_dsm_mission(target_type="rendezvous")
    assert ms.plan_flight(udp, traj, system) is None


def test_plan_start_threshold():
    """The plan start is taken when sequential shooting ended over the conic Δv by more than half of it and by more
    than PLAN_START_MARGIN."""
    from hermes.nbody.run import plan_start_wanted

    assert plan_start_wanted(35855.8, 2317.4)          # Hermes One v12
    assert not plan_start_wanted(2717.7, 2754.6)
    assert not plan_start_wanted(3400.0, 2317.4)       # 1083 m/s over, below half of the conic Δv
    assert plan_start_wanted(3480.0, 2317.4)
    assert not plan_start_wanted(799.0, 300.0) and plan_start_wanted(801.0, 300.0)


def _through_body(where=None):
    """A non-finite IntegrationError (trajectory through a body's center), with the junction of its arc."""
    import heyoka as hy
    from hermes.nbody.model import IntegrationError
    e = IntegrationError("non-finite", hy.taylor_outcome.err_nf_state)
    e.where = where
    return e


def test_arc_through_body_names_junction(monkeypatch):
    """An arc of multiple shooting that passes through a body's center raises its IntegrationError with the junction
    it belongs to (``Problem.junction_label``) in ``where``."""
    from types import SimpleNamespace
    from hermes.nbody.multishoot import problem as pr

    def arc(*args):
        raise _through_body()

    monkeypatch.setattr(pr, "arc", arc)
    node = SimpleNamespace(t=0.0, bodies=None, fp=np.zeros(6), fm=np.zeros(6), Xp=None, Xm=None,
                           Jp=np.zeros((6, 1)), Jm=np.zeros((6, 1)))
    fake = SimpleNamespace(cruise=None, near=None, stop=None, _arc_model=lambda: None,
                           junction_label=lambda k: f"junction {k}")
    with pytest.raises(nbody.IntegrationError) as raised:
        pr.Problem._arc(fake, 3, node, node)
    assert raised.value.where == "junction 3" and raised.value.non_finite


def test_multiple_shooting_through_body_keeps_flight():
    """Multiple shooting whose trajectory passes through a body's center (a non-finite IntegrationError, e.g. at the
    first evaluation of the start point) keeps the sequential flight, hit or not, and says why; any other
    integration error passes on."""
    from types import SimpleNamespace
    import heyoka as hy
    from hermes.nbody.run import multiple_shooting

    said = []
    setup = SimpleNamespace(say=said.append)
    flight = SimpleNamespace(converged=False)

    def optimize(error):
        def run():
            raise error
        return run

    assert multiple_shooting(setup, flight, optimize(_through_body("DSM 4 → flyby 5 (Venus)"))) == (flight, None,
                                                                                                    False)
    reason = tr("nbody.arc_through_body", where="DSM 4 → flyby 5 (Venus)")
    assert said[-1] == tr("nbody.multiple_shooting_through_body", reason=reason)
    multiple_shooting(setup, flight, optimize(_through_body()))
    assert said[-1] == tr("nbody.multiple_shooting_through_body", reason=tr("nbody.trajectory_through_body"))
    with pytest.raises(nbody.IntegrationError):
        multiple_shooting(setup, flight, optimize(nbody.IntegrationError("limit", hy.taylor_outcome.time_limit)))


def test_plan_start_through_body_falls_back_to_sequential_flight():
    """Multiple shooting from the conic plan whose trajectory passes through a body's center starts from the
    sequential flight instead; any other integration error passes on."""
    from types import SimpleNamespace
    import heyoka as hy
    from hermes.nbody.run import _plan_start

    said = []
    setup = SimpleNamespace(say=said.append)

    def from_plan(error):
        def run():
            raise error
        return run

    assert _plan_start(setup, from_plan(_through_body("flyby 4 (Venus) → DSM 5")), lambda: "sequential") == \
        "sequential"
    assert said == [tr("nbody.plan_start_through_body",
                       reason=tr("nbody.arc_through_body", where="flyby 4 (Venus) → DSM 5"))]
    assert _plan_start(setup, lambda: "plan", lambda: "sequential") == "plan"
    with pytest.raises(nbody.IntegrationError):
        _plan_start(setup, from_plan(nbody.IntegrationError("limit", hy.taylor_outcome.time_limit)),
                    lambda: "sequential")
