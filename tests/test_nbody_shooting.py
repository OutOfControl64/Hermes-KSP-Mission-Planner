"""Leg-by-leg shooting (hermes.nbody.shooting): hyperbolas, aiming, escape, flyby turn."""

import json
from dataclasses import replace
import math

import numpy as np
import pytest

from reference import DATA
from nbody_cases import sun_planet, parking, fake_udp

from hermes import nbody
from hermes.nbody.shooting import hyperbola


def test_hyperbola_elements():
    mu = 3.24859e14
    rp, vinf = 7.0e6, 4000.0
    e = 1 + rp * vinf**2 / mu
    v_pe = math.sqrt(vinf**2 + 2 * mu / rp)
    h = hyperbola(np.array([rp, 0, 0]), np.array([0, v_pe, 0]), mu)
    assert h.rp == pytest.approx(rp, rel=1e-12)
    assert h.vinf == pytest.approx(vinf, rel=1e-12)
    assert h.e == pytest.approx(e, rel=1e-12)
    assert h.t_from_pe == pytest.approx(0.0, abs=1e-6)
    assert np.linalg.norm(h.B) == pytest.approx(rp * math.sqrt(1 + 2 * mu / (rp * vinf**2)), rel=1e-12)
    assert h.B @ h.S == pytest.approx(0.0, abs=1e-3)
    # A point before periapsis: negative time, the same elements.
    import pykep as pk
    r1, v1 = pk.propagate_lagrangian([[rp, 0, 0], [0, v_pe, 0]], -3 * 86400, mu)
    h1 = hyperbola(np.array(r1), np.array(v1), mu)
    assert h1.t_from_pe == pytest.approx(-3 * 86400, rel=1e-9)
    assert np.allclose(h1.B, h.B, rtol=1e-8)


def test_approach_point():
    """Approach target: the B point of the planned flyby (|B| = b, B ⊥ S, in the plane with the given normal),
    not the planet center; without a periapsis radius - the center."""
    from hermes.nbody.shooting import Aim, approach_point
    mu, rp, vinf = 3.24859e14, 7.0e6, 4000.0

    class FakeModel:
        def relative(self, body, k):
            return np.array([-5e8, 2e7, 1e6]), np.array([vinf, 0.0, 0.0])

    normal = np.array([0.0, 0.3, 1.0]) / math.hypot(0.3, 1.0)
    aim = Aim("approach", 0.0, 2, "venus", mu, rp, normal, np.array([0.0, 0.0, 1.0]))
    p = approach_point(FakeModel(), aim)
    h = hyperbola(*FakeModel().relative(2, 0), mu)
    b = rp * math.sqrt(1 + 2 * mu / (rp * h.vinf**2))
    assert np.linalg.norm(p) == pytest.approx(b, rel=1e-12)
    assert p @ h.S == pytest.approx(0.0, abs=1e-3)
    assert p @ normal == pytest.approx(0.0, abs=1e-3 * b)
    assert np.all(approach_point(FakeModel(), Aim("approach", 0.0, 2, "venus", mu)) == 0.0)


def test_warm_steps(system):
    """Start from the previous recomputation: instants, burns and targets from the stored n-body result."""
    from hermes.nbody import shooting as sh
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    prev = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_1969_nbody.json").read_text()))
    steps = sh.build_steps(udp, traj, system, 5.0)[0]
    warm = sh.warm_steps(steps, prev, 5.0)
    man = {(m.kind, m.leg): m for m in prev.maneuvers}
    enc = {e.number: e for e in prev.encounters}
    for s0, s in zip(steps, warm):
        m = man[(s.kind, s.leg)]
        assert s.t == m.t and np.allclose(s.guess, m.dv) and s.dv_pc == s0.dv_pc
        if s.aim is not None and s.aim.kind in ("flyby", "arrival"):
            e = enc[s.aim.number]
            assert s.aim.t == e.t_pe and s.aim.rp == e.rp
            assert s.aim.normal @ e.r_rel == pytest.approx(0.0, abs=1e-6 * np.linalg.norm(e.r_rel))
            assert s0.aim.t != s.aim.t                # the original steps unchanged
    esc = warm[0]
    if esc.aim.kind == "position":
        assert np.allclose(esc.aim.position, man[("dsm", 0)].r_rel)
    # Different maneuvers (e.g. no DSM) - the previous recomputation does not fit.
    prev.maneuvers = [m for m in prev.maneuvers if (m.kind, m.leg) != ("dsm", 2)]
    with pytest.raises(ValueError):
        sh.warm_steps(steps, prev, 5.0)


def test_warm_steps_tcm_back_to_plan_time(system):
    """A TCM after a flyby starts from tcm_delay after the previous flyby periapsis, not from where the previous
    flight moved it (here to a later part of the leg by the small-TCM rule; Voyager 2: 0.4 d before Neptune, which a
    correction from the game turned into 58 km/s); its impulse from the other time is not the guess."""
    from hermes.nbody import shooting as sh
    from hermes.mission.config import MissionConfig
    from hermes.conic.model import Mga1dsm

    ref = json.loads((DATA / "merkury_2x_bez_dsm_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(DATA / "merkury_2x_bez_dsm.json"))
    traj = udp.trajectory(ref["x"])
    prev = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_2x_bez_dsm_nbody.json").read_text()))
    steps = sh.build_steps(udp, traj, system, 5.0)[0]
    warm = {s.kind: s for s in sh.warm_steps(steps, prev, 5.0)}
    tcm = next(m for m in prev.maneuvers if m.kind == "tcm")
    flyby = next(e for e in prev.encounters if e.number == tcm.name["n"])
    assert tcm.t - flyby.t_pe > 30.0            # the previous flight moved it away from the plan's 5 d
    assert warm["tcm"].t == pytest.approx(flyby.t_pe + 5.0, abs=1e-9)
    assert np.all(warm["tcm"].guess == 0.0)
    assert warm["pe_burn"].t == next(m.t for m in prev.maneuvers if m.kind == "pe_burn")
    # The same time (a previous flight that kept the TCM there): its impulse stays the guess.
    tcm.t = flyby.t_pe + 5.0
    assert np.allclose(next(s for s in sh.warm_steps(steps, prev, 5.0) if s.kind == "tcm").guess, tcm.dv)


def test_warm_steps_keep_flybys(system):
    """Targets from a previous n-body flight are not replanned before a leg without a DSM (``Step.replan`` False):
    that leg is already continuous there. The flyby is still chained (the TCM after it picks its time); the steps
    from the conic plan keep replanning."""
    from hermes.nbody import shooting as sh
    from hermes.mission.config import MissionConfig
    from hermes.conic.model import Mga1dsm

    ref = json.loads((DATA / "merkury_2x_bez_dsm_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(DATA / "merkury_2x_bez_dsm.json"))
    traj = udp.trajectory(ref["x"])
    prev = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_2x_bez_dsm_nbody.json").read_text()))
    steps = sh.build_steps(udp, traj, system, 5.0)[0]
    warm = sh.warm_steps(steps, prev, 5.0)
    assert all(s.replan for s in steps) and not any(s.replan for s in warm)
    chained = [s for s in sh.link_chains(warm) if s.chain is not None]
    assert len(chained) == 1 and chained[0].aim.kind == "flyby"
    assert any(s.retime for s in warm if s.kind == "tcm")


def test_warm_steps_from_flown_correction(system):
    """Targets from the plan being flown after a correction of the whole plan: its flybys (here Venus 6 h later than
    in the n-body recomputation), the escape before it from the recomputation; its TCM from the measured state is no
    planned step."""
    from nbody_cases import cruise_correction
    from hermes.nbody import shooting as sh
    from hermes.nbody.result import plan_with_correction
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    prev = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_1969_nbody.json").read_text()))
    esc = next(m for m in prev.maneuvers if m.kind == "escape")
    corr = cruise_correction(prev, esc.t + 10.0, system)
    tcm_now = replace(corr.maneuvers[0], kind="tcm", name={"key": "tcm_now", "target": {"kind": "dsm", "leg": 1}},
                      t=esc.t + 10.1, leg=0)
    corr.maneuvers = [tcm_now] + corr.maneuvers
    corr.encounters = [replace(e, t_pe=e.t_pe + 0.25) if e.number == 1 else e for e in corr.encounters]
    steps = sh.build_steps(udp, traj, system, 5.0)[0]
    warm = sh.warm_steps(steps, plan_with_correction(prev, corr), 5.0)
    assert warm[0].kind == "escape" and warm[0].t == esc.t
    venus = next(s for s in warm if s.aim is not None and s.aim.number == 1)
    assert venus.aim.t == next(e.t_pe for e in prev.encounters if e.number == 1) + 0.25
    assert len(warm) == len(steps)


def test_raise_low_flybys():
    """Flyby targets below the lowest flyby periapsis (e.g. from a recomputation whose multiple shooting broke the
    bound) are raised to it, with a message; targets above it and the arrival stay."""
    from hermes.astro.bodies import CATALOG
    from hermes.nbody import shooting as sh

    radius = CATALOG["mercury"].radius
    low = sh.Aim("flyby", 0.0, 1, "mercury", 2.2e13, radius - 26.6e3, number=2)
    high = sh.Aim("flyby", 10.0, 1, "mercury", 2.2e13, 1.2 * radius, number=3)
    arrival = sh.Aim("arrival", 20.0, 1, "mercury", 2.2e13, 1.01 * radius)
    steps = [sh.Step("tcm", {}, -1.0, "sun", np.zeros(3), None, low, 1),
             sh.Step("dsm", {}, 1.0, "sun", np.zeros(3), None, high, 2),
             sh.Step("dsm", {}, 11.0, "sun", np.zeros(3), None, arrival, 3)]
    log = []
    assert sh.raise_low_flybys(steps, 1.02, log.append) == [2]
    assert low.rp == pytest.approx(1.02 * radius) and high.rp == 1.2 * radius and arrival.rp == 1.01 * radius
    assert len(log) == 1 and "-26.6 km" in log[0] and "48.8 km" in log[0]


def test_escape_parking_control(system):
    """Escape hits a target outside the parking-orbit plane: a purely prograde burn,
    while the orbit plane rotates (instead of the normal / binormal components)."""
    from hermes.nbody import shooting as sh
    s, earth = sun_planet(system, "Earth")
    model = nbody.Model(s, nbody.N_PARTICLES)
    r, v, _ = parking(s, earth)
    start = sh.Snapshot(0.0, model.initial_bodies(), r, v, 1000.0)
    vb = s.bodies[1].v0
    vc = float(np.linalg.norm(v - vb))
    # Target: where the probe will be 3 days after a prograde burn from an orbit inclined by 3° (rotation about
    # the direction to the burn point, here the x axis).
    tilt = np.array([0.0, math.cos(math.radians(3)), math.sin(math.radians(3))])
    model.set_state(0.0, start.bodies, [(r, vb + (vc + 3300.0) * tilt)])
    model.propagate(3.0)
    aim = sh.Aim("position", 3.0, position=model.particle(0)[0] - model.body(0)[0])
    step = sh.Step("escape", {"key": "escape", "body": "earth"}, 0.0, "earth", np.array([0.0, 3300.0, 0.0]), 3300.0, aim, 0)
    flight = sh.fly(model, start, [step], fake_udp())
    man = flight.maneuvers[0]
    assert man.converged and man.miss < 1000.0
    assert abs(man.dv @ man.v_rel) / (man.dv_norm * np.linalg.norm(man.v_rel)) == pytest.approx(1.0, abs=1e-12)
    h = np.cross(man.r_rel, man.v_rel)
    assert math.degrees(math.acos(h[2] / np.linalg.norm(h))) == pytest.approx(3.0, abs=0.3)
    assert flight.parking is not None


def test_flyby_derivatives_at_own_periapsis(system, monkeypatch):
    """Low periapsis at an oblate planet (Saturn, J2): the ±δ particles' misses are taken to their own periapses,
    so the Jacobian from them matches the derivatives of separate flights; read at particle 0's periapsis it was
    far off (Cassini: 60 %, Newton cut the miss only to 0.3-0.45 per iteration)."""
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import core
    s, saturn = sun_planet(system, "Saturn")
    model = nbody.Model(s, nbody.N_PARTICLES)
    rb, vb = s.bodies[1].r0, s.bodies[1].v0
    rp, vinf = 7.7e7, 5500.0
    b = rp * math.sqrt(1 + 2 * saturn.mu / (rp * vinf**2))
    # 5 days before Saturn, on an asymptote passing b from the centre (periapsis about rp, out of the equator).
    tilt = math.radians(30)
    start = sh.Snapshot(0.0, model.initial_bodies(),
                        rb + np.array([-vinf * 5 * 86400, b * math.cos(tilt), b * math.sin(tilt)]),
                        vb + np.array([vinf, 0.0, 0.0]), 1000.0)
    model.set_state(0.0, start.bodies, [(start.r, start.v)])
    assert model.propagate(10.0, periapsis_of=1)
    aim = sh.Aim("flyby", model.time, 1, "saturn", saturn.mu, rp, None, np.array([0.0, 0.0, 1.0]), number=1)
    dv = np.array([0.02, -0.01, 0.015])

    def jacobians():
        res, hit, _ = sh.evaluate(model, start, dv, aim)
        assert hit
        code = np.column_stack([(res[1 + 2 * j] - res[2 + 2 * j]) / (2 * sh.DELTA) for j in range(3)])
        alone = np.column_stack([(sh.evaluate(model, start, dv + d, aim)[0][0]
                                  - sh.evaluate(model, start, dv - d, aim)[0][0]) / (2 * sh.DELTA)
                                 for d in sh.DELTA * np.eye(3)])
        return np.linalg.norm(code - alone, axis=0) / np.linalg.norm(alone, axis=0)

    assert np.all(jacobians() < 1e-4)
    monkeypatch.setattr(core, "_at_own_periapsis", lambda model, aim, res, stop=None: res)
    assert np.max(jacobians()) > 0.05


def test_newton_rejects_trajectory_through_body(system):
    """A Newton step leading through the planet center is rejected, and a starting trajectory through the planet
    gives a readable FlightFailed error instead of an integration exception."""
    from hermes.nbody import shooting as sh
    s, venus = sun_planet(system, "Venus")
    model = nbody.Model(s, nbody.N_PARTICLES)
    rb, vb = s.bodies[1].r0, s.bodies[1].v0
    # Probe 1 day before Venus, flying straight at its center.
    r0 = rb + np.array([3.0e8, 0.0, 0.0])
    start = sh.Snapshot(0.0, model.initial_bodies(), r0, vb + np.array([-3500.0, 0.0, 0.0]), 1000.0)
    aim = sh.Aim("position", 2.0, position=rb * 0 + np.array([1.08e11, 1e9, 0.0]))
    with pytest.raises(sh.FlightFailed):
        sh.solve(model, start, np.zeros(3), aim, True)


def test_solve_aims_closer_after_coarse_aim_through_body(system, monkeypatch):
    """A TCM whose trajectory without a burn passes through Mercury's centre 30 min after the planned periapsis (Sun +
    Mercury with the full field, Principia flight model): no scale changes a zero guess, so the coarse aiming starts
    from it, and its miss is already below the threshold; the trajectory still passes through the planet, so the
    coarse aiming goes on closer and the flyby is hit at the planned periapsis. Without that the flight fails, with
    the message that the probe's own trajectory breaks down."""
    import dataclasses
    from nbody_cases import planet_full
    from hermes.i18n import tr
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import core
    s = planet_full(system, "Mercury")
    merc = s.bodies[1]
    rp = merc.reference_radius + 200e3
    s = dataclasses.replace(s, flight=nbody.FlightPhysics(((merc.name, 0.5 * rp),), s.numerics.geopotential_tolerance))
    model = nbody.Model(s, nbody.N_PARTICLES)
    # The probe an hour before Mercury's centre on a straight line through it at 5 km/s, there at t_c; flown back to 0.
    t_c, vinf = 3.0 + 30 / 1440, 5000.0
    model.set_state(0.0, model.initial_bodies(), [(merc.r0 + np.array([1e10, 0.0, 0.0]), merc.v0)])
    model.propagate(t_c)
    rb, vb = model.body(1)
    model.set_state(t_c, model.bodies_state(), [(rb - np.array([vinf * 3600.0, 0.0, 0.0]), vb + np.array([vinf, 0, 0]))])
    model.propagate(0.0)
    start = sh.Snapshot(0.0, model.bodies_state(), *model.particle(0), 1000.0)
    aim = sh.Aim("flyby", 3.0, 1, "mercury", merc.mu, rp, None, np.array([0.0, 0.0, 1.0]), number=1)
    said = []
    dv, miss, hit, _, ok, _ = sh.solve(model, start, np.zeros(3), aim, True, None, said.append, "TCM")
    assert ok and hit and miss < sh.TOLERANCE
    assert abs(float(np.linalg.norm(model.relative(1)[0])) - rp) < 5e3 and model.time == pytest.approx(3.0, abs=1e-4)
    closer = tr("nbody.label_approach_through_body_closer", label="TCM", km="@").split("@")[0]
    assert sum(m.startswith(closer) for m in said) == 1
    monkeypatch.setattr(core, "APPROACH_RETRIES", 0)
    with pytest.raises(sh.FlightFailed) as failed:
        sh.solve(model, start, np.zeros(3), aim, True, None, None, "TCM")
    assert str(failed.value) == tr("nbody.label_initial_trajectory_passes_through", label="TCM")


@pytest.mark.parametrize("passes, floor, tols, evaluations", [
    (3.0, 0.0, [1e6, 5e4, 2.5e3], 4),                  # the trajectory passes after the second retry
    (math.inf, 0.0, [1e6, 5e4, 2.5e3, 1.25e2], 15),    # never: all the retries, then the 10 scaled guesses
    (math.inf, 4e4, [1e6, 5e4, 4e3], 13),              # the coarse aiming gets no closer than 40 km: scaled guesses
])
def test_approach_retries_then_scaled_guess(monkeypatch, passes, floor, tols, evaluations):
    """After a coarse aim whose trajectory still passes through a body, the coarse aiming goes on down to
    APPROACH_SHRINK x the miss it reached, at most APPROACH_RETRIES times and only while it gets closer; then the
    scaled guesses are tried. ``passes`` - the first Δv whose trajectory does not break down."""
    from hermes.nbody.shooting import core
    approach_tols, flyby = [], []

    def newton(model, base, dv, aim, tol, *a, **k):
        if aim.kind == "approach":
            approach_tols.append(tol)
            return core.Solution(dv + 1.0, max(0.5 * tol, floor), False, [], True)
        return core.Solution(dv, 0.0, True, [], True)

    def safe_evaluate(model, base, dv, aim, stop, burn, control=None):
        flyby.append(float(dv[0]))
        return core.Evaluation(np.full((7, 3), 1e9 if dv[0] == 0.0 or dv[0] >= passes else np.inf), False, [])

    monkeypatch.setattr(core, "_newton", newton)
    monkeypatch.setattr(core, "_safe_evaluate", safe_evaluate)
    monkeypatch.setattr(core, "approach_distance", lambda model, aim: 1e6)
    aim = core.Aim("flyby", 0.0, 1, "mercury", 1.0, 1.0)
    core.solve(None, None, np.zeros(3), aim)
    assert approach_tols == pytest.approx(tols) and len(flyby) == evaluations


def test_flight_failed_tells_probe_from_derivative_particle(monkeypatch):
    """A starting trajectory that breaks down: FlightFailed says whether the probe's own trajectory passes through a
    body's centre or only one of the ±δ particles of the derivatives does (all particles flown as the probe)."""
    from types import SimpleNamespace
    import heyoka as hy
    from hermes.i18n import tr
    from hermes.nbody.model import IntegrationError
    from hermes.nbody.shooting import core
    alone = []

    def evaluate(model, base, dv, aim, stop=None, burn=None, control=None, delta=core.DELTA):
        if delta == 0.0 and alone:
            return core.Evaluation(np.zeros((7, 3)), False, [])
        raise IntegrationError("non-finite", hy.taylor_outcome.err_nf_state)

    monkeypatch.setattr(core, "evaluate", evaluate)
    aim = core.Aim("position", 1.0, position=np.zeros(3))
    for probe_finite, key in ((False, "nbody.label_initial_trajectory_passes_through"),
                              (True, "nbody.label_derivative_particle_through_body")):
        alone[:] = [True] if probe_finite else []
        with pytest.raises(core.FlightFailed) as failed:
            core.solve(SimpleNamespace(K=7), None, np.zeros(3), aim, True, label="DSM 2")
        assert str(failed.value) == tr(key, label="DSM 2")


def _measured_escape(system):
    """Parking orbit inclined by 3°; target: position 3 days after a burn 7 min after the measurement
    (prograde 3300 m/s + 5 m/s normal). Returns (system, Model, state, escape step)."""
    from hermes.nbody import shooting as sh
    s, earth = sun_planet(system, "Earth")
    model = nbody.Model(s, nbody.N_PARTICLES)
    r, v, _ = parking(s, earth)
    vb = s.bodies[1].v0
    v = vb + float(np.linalg.norm(v - vb)) * np.array([0.0, math.cos(math.radians(3)), math.sin(math.radians(3))])
    start = sh.Snapshot(0.0, model.initial_bodies(), r, v, 1000.0)
    ref = nbody.Model(s, 1)
    ref.set_state(0.0, start.bodies, [(r, v)])
    ref.propagate(420 / 86400)
    rr, vv = ref.relative(1)
    dv = 3300.0 * vv / np.linalg.norm(vv) + 5.0 * np.cross(rr, vv) / np.linalg.norm(np.cross(rr, vv))
    ref.set_state(ref.time, ref.bodies_state(), [(ref.particle(0)[0], ref.particle(0)[1] + dv)])
    ref.propagate(3.0)
    aim = sh.Aim("position", 3.0, position=ref.particle(0)[0] - ref.body(0)[0])
    step = sh.Step("escape", {"key": "escape", "body": "earth"}, 300 / 86400, "earth", np.array([0.0, 3290.0, 0.0]), 3300.0, aim, 0,
                   measured=True)
    return s, model, start, step


def test_orbit_escape_control(system):
    """Escape from the measured orbit: the orbit does not rotate, the burn instant and the normal component hit the target;
    the same with a finite burn of the escape stage."""
    from hermes.nbody import burns as nb
    from hermes.nbody import shooting as sh
    s, model, start, step = _measured_escape(system)
    flight = sh.fly(model, start, [step], fake_udp())
    man = flight.maneuvers[0]
    assert man.converged and man.miss < 1000.0
    assert man.t * 86400 == pytest.approx(420.0, abs=0.01)
    t_hat = man.v_rel / np.linalg.norm(man.v_rel)
    assert man.dv @ t_hat == pytest.approx(3300.0, abs=0.01)
    assert np.linalg.norm(man.dv - (man.dv @ t_hat) * t_hat) == pytest.approx(5.0, abs=0.01)
    assert flight.parking is None
    burns = sh.BurnSettings(nb.BurnModel(s), nb.Engine(400.0, 320.0), nb.Engine(2e5, 450.0), 2e4, True)
    flight = sh.fly(model, start, [step], fake_udp(), burns=burns)
    man = flight.maneuvers[0]
    assert man.converged and man.miss < 1000.0 and man.finite and man.engine == "stage"
    assert man.t_start * 86400 < 420.0 < (man.t_start * 86400 + man.duration)
    assert man.dv_norm > 3300.0                           # gravity losses


def test_link_chains():
    """A maneuver aiming at a flyby before a leg without a DSM gets a "through the flyby" target: the TCM correction
    target after the flyby and the Pe burn of that flyby; the other steps - without the chain."""
    from hermes.nbody import shooting as sh
    fb1 = sh.Aim("flyby", 10.0, 1, "venus", 1.0, number=1)
    fb2 = sh.Aim("flyby", 20.0, 2, "mercury", 1.0, number=2)
    fb3 = sh.Aim("flyby", 30.0, 2, "mercury", 1.0, number=3)
    arr = sh.Aim("arrival", 40.0, 2, "mercury", 1.0)
    steps = [sh.Step("escape", {"key": "escape", "body": "earth"}, 0.0, "earth", np.zeros(3), None, fb1, 0),
             sh.Step("dsm", {"key": "dsm", "n": 1, "leg": 2, "from": "venus", "to": "mercury"}, 5.0, "sun", np.zeros(3), None, fb2, 1),
             sh.Step("pe_burn", {"key": "pe_burn", "n": 2, "body": "mercury"}, 20.0, "mercury", -100.0, None, None, 2),
             sh.Step("tcm", {"key": "tcm", "n": 2, "body": "mercury"}, 25.0, "sun", np.zeros(3), None, fb3, 2),
             sh.Step("tcm", {"key": "tcm", "n": 3, "body": "mercury"}, 35.0, "sun", np.zeros(3), None, arr, 3)]
    sh.link_chains(steps)
    esc, dsm, pe, tcm2, tcm3 = steps
    assert esc.chain is None and pe.chain is None and tcm3.chain is None
    assert dsm.chain.flyby is fb2 and dsm.chain.target is fb3 and dsm.chain.pe_burn is pe
    # Flyby 3 also before a leg without a DSM, without a Pe burn.
    assert tcm2.chain.flyby is fb3 and tcm2.chain.target is arr and tcm2.chain.pe_burn is None
    steps[3] = sh.Step("dsm", {"key": "dsm", "n": 2, "leg": 4, "from": "mercury", "to": "mercury"}, 25.0, "sun", np.zeros(3), None, fb3, 3)
    sh.link_chains(steps)
    assert steps[1].chain is None


def test_small_tcm_decision():
    """A TCM below the threshold: before a flyby moved to where it reaches the threshold (Δv ~ 1 / time to Pe, no
    closer than NEAR_LEAD), before a DSM point skipped, and kept when nothing later could correct the trajectory."""
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import replan
    log = []
    fb = sh.Aim("flyby", 640.0, 1, "venus", 1.0, number=1)
    pos = sh.Aim("position", 100.0)
    tcm = sh.Step("tcm", {"key": "tcm_now"}, 40.0, "sun", np.zeros(3), None, fb, 0)
    dsm = sh.Step("dsm", {"key": "dsm", "n": 1, "leg": 1, "from": "earth", "to": "venus"}, 100.0, "sun",
                  np.zeros(3), None, fb, 1)
    # 0.05 m/s 600 d before Pe -> 0.5 m/s 60 d before; no later maneuver is needed for that.
    assert replan.small_tcm_decision([], tcm, 0.05, 0.5, log.append) == pytest.approx(580.0)
    assert "60.0 d" in log[-1] and "Wenus" in log[-1]
    # After a move: Δv ~ lead^-p with p from the previous attempt. 2 m/s 60 d before (0.05 m/s 600 d before: p = 1.6)
    # overshot 2 x 0.5 m/s - moved back to where it reaches 0.5 m/s; at most back to the first time; a second move
    # that fell short goes on with p from the overshoot.
    p = math.log(2.0 / 0.05) / math.log(600.0 / 60.0)
    moved = sh.Step("tcm", {"key": "tcm_now"}, 580.0, "sun", np.zeros(3), None, fb, 0)
    back = 640.0 - 60.0 * 4.0 ** (1.0 / p)
    assert replan.small_tcm_decision([], moved, 2.0, 0.5, log.append, tried=[(600.0, 0.05)]) == pytest.approx(back)
    assert "60.0 d" in log[-1] and f"{640.0 - back:.1f} d" in log[-1]
    assert replan.small_tcm_decision([], moved, 1000.0, 0.5, log.append, tried=[(600.0, 0.05)]) == pytest.approx(40.0)
    again = sh.Step("tcm", {"key": "tcm_now"}, back, "sun", np.zeros(3), None, fb, 0)
    lead = 640.0 - back
    p2 = math.log(0.3 / 2.0) / math.log(60.0 / lead)
    assert replan.small_tcm_decision([], again, 0.3, 0.5, log.append, tried=[(600.0, 0.05), (60.0, 2.0)]) \
        == pytest.approx(640.0 - lead * 0.6 ** (1.0 / p2))
    # Aimed at a DSM point: skipped when a DSM follows, kept when nothing follows.
    to_dsm = sh.Step("tcm", {"key": "tcm_now"}, 40.0, "sun", np.zeros(3), None, pos, 0)
    assert replan.small_tcm_decision([dsm], to_dsm, 0.2, 0.5, log.append) == sh.SKIP_TCM and "pominięty" in log[-1]
    assert replan.small_tcm_decision([], to_dsm, 0.2, 0.5, log.append) is None and "zostaje" in log[-1]
    # Limit of the next maneuver's Δv increase: skipped within it (the increase in the log), kept above it or when the
    # cost is unknown; without a limit always skipped, the increase still in the log.
    cost = (12.5, "DSM 1", 130.0)
    assert replan.small_tcm_decision([dsm], to_dsm, 0.2, 3.0, log.append, lambda: cost, 40.0) == sh.SKIP_TCM
    assert "pominięty" in log[-1] and "DSM 1 zmienia się o +12.5 m/s" in log[-1]
    assert replan.small_tcm_decision([dsm], to_dsm, 0.2, 3.0, log.append, lambda: (55.0, "DSM 1", 130.0), 40.0) is None
    assert "zostaje" in log[-1] and "o 55.0 m/s (limit 40 m/s)" in log[-1]
    assert replan.small_tcm_decision([dsm], to_dsm, 0.2, 3.0, log.append, lambda: None, 40.0) is None
    assert "nie udało się oszacować" in log[-1]
    assert replan.small_tcm_decision([dsm], to_dsm, 0.2, 3.0, log.append, lambda: (55.0, "DSM 1", 130.0), 0.0) \
        == sh.SKIP_TCM and "+55.0 m/s" in log[-1]
    assert replan.small_tcm_decision([dsm], to_dsm, 0.2, 3.0, log.append, lambda: None, 0.0) == sh.SKIP_TCM
    # The maneuver that takes the skipped TCM over: its Δv and the increase against the flight with the TCM.
    text = replan.taken_over_text("DSM 1", 145.3, "TCM 1", 1.2, cost)
    assert "DSM 1 przejmuje pominiętą TCM 1 (1.20 m/s): Δv 145.3 m/s, +15.3 m/s" in text and "130.0 m/s" in text
    assert "nie udało się oszacować" in replan.taken_over_text("DSM 1", 145.3, "TCM 1", 1.2, None)


def test_moved_tcm_stays_near_threshold(monkeypatch):
    """A moved TCM stays once it reaches TCM_REACHED of the threshold (no more moves to nudge it over it), and every
    move coasts on from the burn start of the previous time instead of again from the state before the TCM."""
    from types import SimpleNamespace
    from hermes.i18n import tr
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import flight as fl
    aim = sh.Aim("flyby", 1000.0, 1, "saturn", 1.0, number=5)
    step = sh.Step("tcm", {"key": "tcm", "n": 4, "body": "jupiter"}, 5.0, "sun", np.zeros(3), None, aim, 4)
    start = sh.Snapshot(0.0, np.zeros(6), np.zeros(3), np.zeros(3), 700.0)
    sizes = iter([0.1, 0.5, 0.9])      # Δv [m/s] at the first, second and third time; the threshold is 1 m/s
    starts, burn_starts = [], []

    def finite_solve(model, burns, step, snap, *args):
        starts.append(snap.t)
        s0 = sh.Snapshot(step.t - 0.01, snap.bodies, snap.r, snap.v, snap.m)
        burn_starts.append(s0.t)
        ctx = SimpleNamespace(engine_kind="main", parking=None, last=(snap.m, 1.0))
        return s0, ctx, np.array([next(sizes), 0.0, 0.0]), 10.0, True, [], True, False

    monkeypatch.setattr(fl, "finite_solve", finite_solve)
    monkeypatch.setattr(fl, "finite_maneuver", lambda *args: SimpleNamespace(engine="main"))
    monkeypatch.setattr(fl, "choose_arrival_plane", lambda *args: None)
    monkeypatch.setattr(fl, "snapshot", lambda model: replace(start))
    monkeypatch.setattr(fl, "make_encounter", lambda *args: SimpleNamespace())
    udp = fake_udp(min_tcm_dv_ms=1.0, max_tcm_skip_increase_ms=0.0)
    log = []
    flight = sh.fly(None, start, [step], udp, on_message=log.append, burns=SimpleNamespace(rcs_used=0.0))
    assert len(flight.maneuvers) == 1 and len(starts) == 3
    assert starts == [0.0] + burn_starts[:2]
    assert log[-2] == tr("nbody.tcm_moved_reached", label=fl.maneuver_name(step.name), dv=0.9, limit=1.0, pct=85.0)


def test_tcm_now_not_moved_or_skipped(monkeypatch):
    """A correction's TCM from the measured state (tcm_now) below the threshold stays where and as it is, before a
    flyby and before a DSM, where a planned TCM is moved or skipped (Merkury 1969, a user's plan: the correction's TCM
    moved by weeks cost +998 m/s)."""
    from types import SimpleNamespace
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import flight as fl
    start = sh.Snapshot(0.0, np.zeros(6), np.zeros(3), np.zeros(3), 700.0)
    solved = []

    def finite_solve(model, burns, step, snap, *args):
        solved.append((step.kind, step.t))
        s0 = sh.Snapshot(step.t - 0.01, snap.bodies, snap.r, snap.v, snap.m)
        ctx = SimpleNamespace(engine_kind="main", parking=None, last=(snap.m, 1.0))
        return s0, ctx, np.array([0.5, 0.0, 0.0]), 10.0, True, [], True, False

    monkeypatch.setattr(fl, "finite_solve", finite_solve)
    monkeypatch.setattr(fl, "finite_maneuver", lambda model, step, *args: SimpleNamespace(engine="main", kind=step.kind))
    monkeypatch.setattr(fl, "choose_arrival_plane", lambda *args: None)
    monkeypatch.setattr(fl, "snapshot", lambda model: replace(start))
    monkeypatch.setattr(fl, "make_encounter", lambda *args: SimpleNamespace())
    monkeypatch.setattr(fl, "evaluate", lambda *args: (np.full((1, 3), 10.0), True, []))
    monkeypatch.setattr(fl, "tcm_skip_cost", lambda *args: None)
    udp = fake_udp(min_tcm_dv_ms=3.0, max_tcm_skip_increase_ms=0.0)
    planned, now = {"key": "tcm", "n": 4, "body": "jupiter"}, {"key": "tcm_now", "target": {"kind": "dsm", "leg": 6}}

    def fly(name, aim, later=()):
        solved.clear()
        step = sh.Step("tcm", name, 5.0, "sun", np.zeros(3), None, aim, 4)
        flight = sh.fly(None, start, [step, *later], udp, burns=SimpleNamespace(rcs_used=0.0))
        return [m.kind for m in flight.maneuvers], list(solved)

    flyby = sh.Aim("flyby", 1000.0, 1, "saturn", 1.0, number=5)
    kinds, times = fly(planned, flyby)                     # 0.5 m/s below 3 m/s, 995 d before Saturn: moved
    assert kinds == ["tcm"] and len(times) > 1 and times[-1][1] > 5.0
    assert fly(now, flyby) == (["tcm"], [("tcm", 5.0)])
    dsm = sh.Step("dsm", {"key": "dsm", "n": 3, "leg": 5, "from": "saturn", "to": "uranus"}, 100.0, "sun",
                  np.zeros(3), None, sh.Aim("position", 200.0), 5)
    point = sh.Aim("position", 99.0)
    assert fly(planned, point, [dsm])[0] == ["dsm"]        # skipped: the DSM takes it over
    assert fly(now, point, [dsm]) == (["tcm", "dsm"], [("tcm", 5.0), ("dsm", 100.0)])


def test_fly_head(monkeypatch):
    """fly(head=1) flies every step and keeps the flight as limit=1 would have ended it; a breakdown past the head
    ends the flight unconverged instead of failing it, one within the head still fails."""
    from types import SimpleNamespace
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import flight as fl
    start = sh.Snapshot(0.0, np.zeros(6), np.zeros(3), np.zeros(3), 700.0)
    broken = set()

    def finite_solve(model, burns, step, snap, *args):
        if step.t in broken:
            raise sh.FlightFailed("through the body")
        s0 = sh.Snapshot(step.t, snap.bodies, snap.r, snap.v, snap.m)
        ctx = SimpleNamespace(engine_kind="main", parking=None, last=(snap.m, 1.0))
        return s0, ctx, np.array([5.0, 0.0, 0.0]), 10.0, True, [(step.t, np.zeros(3))], True, False

    monkeypatch.setattr(fl, "finite_solve", finite_solve)
    monkeypatch.setattr(fl, "finite_maneuver", lambda model, step, *args: SimpleNamespace(engine="main", t=step.t))
    monkeypatch.setattr(fl, "snapshot", lambda model: replace(start))
    udp = fake_udp(min_tcm_dv_ms=0.0, max_tcm_skip_increase_ms=0.0)
    steps = [sh.Step("dsm", {"key": "dsm", "n": n, "leg": n}, 10.0 * n, "sun", np.zeros(3), None,
                     sh.Aim("position", 10.0 * n + 5.0), n) for n in (1, 2, 3)]

    def fly():
        return sh.fly(None, start, steps, udp, burns=SimpleNamespace(rcs_used=0.0), head=1)

    flight = fly()
    assert [m.t for m in flight.maneuvers] == [10.0, 20.0, 30.0] and flight.converged
    assert [m.t for m in flight.head.maneuvers] == [10.0] and [p[0] for p in flight.head.track] == [10.0]
    broken.add(20.0)
    flight = fly()
    assert not flight.converged and [m.t for m in flight.head.maneuvers] == [10.0] and flight.head.converged
    broken.add(10.0)
    with pytest.raises(sh.FlightFailed):
        fly()


def test_fly_head_rest_breaks_down(monkeypatch):
    """An integration error past the head ends the flight unconverged; without a head it propagates."""
    from types import SimpleNamespace
    from hermes.nbody import shooting as sh
    from hermes.nbody.model import IntegrationError
    from hermes.nbody.shooting import flight as fl
    start = sh.Snapshot(0.0, np.zeros(6), np.zeros(3), np.zeros(3), 700.0)

    def finite_solve(model, burns, step, snap, *args):
        if step.t == 20.0:
            raise IntegrationError("x", None)
        ctx = SimpleNamespace(engine_kind="main", parking=None, last=(snap.m, 1.0))
        return (sh.Snapshot(step.t, snap.bodies, snap.r, snap.v, snap.m), ctx, np.array([5.0, 0.0, 0.0]), 10.0, True,
                [(step.t, np.zeros(3))], True, False)

    monkeypatch.setattr(fl, "finite_solve", finite_solve)
    monkeypatch.setattr(fl, "finite_maneuver", lambda model, step, *args: SimpleNamespace(engine="main", t=step.t))
    monkeypatch.setattr(fl, "snapshot", lambda model: replace(start))
    udp = fake_udp(min_tcm_dv_ms=0.0, max_tcm_skip_increase_ms=0.0)
    steps = [sh.Step("dsm", {"key": "dsm", "n": n, "leg": n}, 10.0 * n, "sun", np.zeros(3), None,
                     sh.Aim("position", 10.0 * n + 5.0), n) for n in (1, 2)]
    burns = SimpleNamespace(rcs_used=0.0)
    flight = sh.fly(None, start, steps, udp, burns=burns, head=1)
    assert not flight.converged and flight.head is not None
    with pytest.raises(IntegrationError):
        sh.fly(None, start, steps, udp, burns=burns)


def test_small_tcm_before_flyby_skipped_when_cheap():
    """Before a flyby with a DSM after it: skipped when the DSM grows by at most the threshold (a moved TCM costs at
    least that, and its Δv goes into the arrival v∞ - Voyager 2 before Saturn); moved otherwise, with the estimate in
    the log (600 d before Pe it reaches the threshold 26 d before, beyond NEAR_LEAD). Estimated only at the first time,
    not for the arrival or without a maneuver after the flyby."""
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import replan
    from hermes.i18n import tr
    log = []
    fb = sh.Aim("flyby", 640.0, 1, "saturn", 1.0, number=2)
    tcm = sh.Step("tcm", {"key": "tcm_now"}, 40.0, "sun", np.zeros(3), None, fb, 0)
    dsm = sh.Step("dsm", {"key": "dsm", "n": 2, "leg": 3, "from": "saturn", "to": "uranus"}, 700.0, "sun",
                  np.zeros(3), None, sh.Aim("flyby", 1500.0, 2, "uranus", 1.0, number=3), 2)
    cheap = (0.11, "DSM 2", 0.1)
    assert replan.small_tcm_decision([dsm], tcm, 0.13, 3.0, log.append, lambda: cheap, 40.0) == sh.SKIP_TCM
    assert log[-1] == tr("nbody.tcm_below_threshold_skipped_flyby", label=replan.maneuver_name(tcm.name), dv=0.13,
                         limit=3.0, body=replan.body_name("saturn"), next="DSM 2", increase=0.11)
    # More than the threshold (or than a smaller max_increase), or unknown: moved as before.
    t = replan.small_tcm_decision([dsm], tcm, 0.13, 3.0, log.append, lambda: (12.0, "DSM 2", 0.1), 40.0)
    assert t == pytest.approx(640.0 - 600.0 * 0.13 / 3.0) and log[-1].endswith(
        tr("nbody.tcm_moved_skip_increase", next="DSM 2", increase=12.0))
    assert replan.small_tcm_decision([dsm], tcm, 0.13, 3.0, log.append, lambda: cheap, 0.05) == pytest.approx(t)
    assert replan.small_tcm_decision([dsm], tcm, 0.13, 3.0, log.append, lambda: None, 40.0) == pytest.approx(t)

    def never():
        raise AssertionError("the skip is estimated only at the first time")
    assert replan.small_tcm_decision([dsm], tcm, 0.13, 3.0, log.append, never, 40.0, tried=[(800.0, 0.05)]) != sh.SKIP_TCM
    assert replan.small_tcm_decision([], tcm, 0.13, 3.0, log.append, never, 40.0) == pytest.approx(t)
    arrival = sh.Step("tcm", {"key": "tcm_now"}, 40.0, "sun", np.zeros(3), None,
                      sh.Aim("arrival", 640.0, 1, "neptune", 1.0), 3)
    assert replan.small_tcm_decision([dsm], arrival, 0.13, 3.0, log.append, never, 40.0) == pytest.approx(t)


def test_small_tcm_practically_zero_stays():
    """At its planned time a TCM of zero Δv (no step from its zero guess: the flight without it is within the aim) is
    not made, and a practically zero one (below ZERO_TCM, 0.0 m/s in the report) stays there, neither moved next to
    the planet nor skipped on the noisy estimate - measured in polishing, 0.42.21-0.42.23."""
    from hermes.i18n import tr
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import replan

    def never():
        raise AssertionError("no skip estimate for a practically zero TCM")
    log = []
    # Voyager 2: 0.00 m/s after Uranus, 1365.6 d before Neptune (the arrival); moved to 0.25 d before it became
    # 1.33 m/s, the whole final Δv.
    neptune = sh.Aim("arrival", 1370.6, 1, "neptune", 1.0)
    v2 = sh.Step("tcm", {"key": "tcm", "n": 4, "body": "uranus"}, 5.0, "sun", np.zeros(3), None, neptune, 4)
    assert replan.small_tcm_decision([], v2, 0.004, 3.0, log.append, never, 40.0) is None
    assert log[-1] == tr("nbody.tcm_practically_zero_kept", label=replan.maneuver_name(v2.name), dv=0.004, limit=3.0,
                         body=replan.body_name("neptune"))
    assert replan.small_tcm_decision([], v2, 0.0, 3.0, log.append, never, 40.0) == sh.SKIP_TCM
    assert log[-1] == tr("nbody.tcm_not_needed", label=replan.maneuver_name(v2.name), body=replan.body_name("neptune"))
    # Hermes one: 0.01 m/s after Venus, 120.8 d before the powered Mercury flyby with DSM 1 after it; skipped (estimate
    # -2.5 to +1.5 m/s) it missed Mercury by 2-5 km, moved to 0.25 d it cost +1.1 to +50 m/s.
    mercury = sh.Aim("flyby", 125.8, 1, "mercury", 1.0, number=2)
    h1 = sh.Step("tcm", {"key": "tcm", "n": 1, "body": "venus"}, 5.0, "sun", np.zeros(3), None, mercury, 1)
    dsm = sh.Step("dsm", {"key": "dsm", "n": 1, "leg": 2, "from": "mercury", "to": "mercury"}, 200.0, "sun",
                  np.zeros(3), None, sh.Aim("position", 300.0), 2)
    assert replan.small_tcm_decision([dsm], h1, 0.01, 3.0, log.append, never, 40.0) is None
    assert "0.01 m/s" in log[-1] and replan.body_name("mercury") in log[-1]
    assert replan.small_tcm_decision([dsm], h1, 0.0, 3.0, log.append, never, 40.0) == sh.SKIP_TCM
    # After a move the rule on the planned time does not apply (the move logic decides).
    assert replan.small_tcm_decision([dsm], h1, 0.0, 3.0, log.append, never, 40.0, tried=[(200.0, 0.1)]) is None


def test_small_tcm_threshold_near_planet_not_moved():
    """A TCM that would reach the threshold less than NEAR_LEAD before the periapsis stays at its planned time: before
    a flyby with a maneuver after it the skip estimate still decides; a TCM that reaches it farther out is moved
    there, and a later move that would have to go below NEAR_LEAD leaves it where it is."""
    from hermes.i18n import tr
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import replan
    log = []
    # Hermes one, 0.37 m/s 120 d before Mercury (threshold 3 m/s): it reaches 3 m/s 14.8 d before; moved to 15 d it
    # became 10.9 m/s and the DSMs after Mercury +130 m/s.
    mercury = sh.Aim("flyby", 125.0, 1, "mercury", 1.0, number=2)
    h1 = sh.Step("tcm", {"key": "tcm", "n": 1, "body": "venus"}, 5.0, "sun", np.zeros(3), None, mercury, 1)
    dsm = sh.Step("dsm", {"key": "dsm", "n": 1, "leg": 2, "from": "mercury", "to": "mercury"}, 200.0, "sun",
                  np.zeros(3), None, sh.Aim("position", 300.0), 2)
    label, body = replan.maneuver_name(h1.name), replan.body_name("mercury")
    assert replan.small_tcm_decision([dsm], h1, 0.37, 3.0, log.append, lambda: (1.5, "DSM 1", 0.85), 40.0) \
        == sh.SKIP_TCM
    assert replan.small_tcm_decision([dsm], h1, 0.37, 3.0, log.append, lambda: (52.3, "DSM 1", 0.85), 40.0) is None
    assert log[-1] == (tr("nbody.tcm_below_threshold_kept_far", label=label, dv=0.37, limit=3.0, body=body,
                          d=120.0 * 0.37 / 3.0, near=sh.NEAR_LEAD, d0=120.0)
                       + tr("nbody.tcm_moved_skip_increase", next="DSM 1", increase=52.3))
    assert "14.8 d" in log[-1]
    assert replan.small_tcm_decision([], h1, 0.37, 3.0, log.append) is None
    # Voyager 2, 0.13 m/s 432 d before Saturn: it reaches 3 m/s 18.7 d before; moved to 19 d it became 3.4 m/s and
    # DSM 2 after Saturn 0.1 → 5.8 m/s. Not moved, also without a maneuver after the flyby.
    saturn = sh.Aim("flyby", 437.0, 1, "saturn", 1.0, number=2)
    v2 = sh.Step("tcm", {"key": "tcm", "n": 1, "body": "jupiter"}, 5.0, "sun", np.zeros(3), None, saturn, 1)
    assert replan.small_tcm_decision([], v2, 0.13, 3.0, log.append) is None and "18.7 d" in log[-1]
    # 0.5 m/s 240 d before: it reaches 3 m/s 40 d before, beyond NEAR_LEAD - moved there.
    far = sh.Step("tcm", {"key": "tcm", "n": 1, "body": "jupiter"}, 197.0, "sun", np.zeros(3), None, saturn, 1)
    assert replan.small_tcm_decision([], far, 0.5, 3.0, log.append) == pytest.approx(437.0 - 40.0)
    # There 2.0 m/s (p = 0.77): on to 23.7 d before, still beyond NEAR_LEAD; 1.0 m/s (p 0.39, clipped to 0.5) would
    # need 4.4 d before - it stays 40 d before.
    moved = sh.Step("tcm", {"key": "tcm", "n": 1, "body": "jupiter"}, 397.0, "sun", np.zeros(3), None, saturn, 1)
    p = math.log(2.0 / 0.5) / math.log(240.0 / 40.0)
    t = replan.small_tcm_decision([], moved, 2.0, 3.0, log.append, tried=[(240.0, 0.5)])
    assert t == pytest.approx(437.0 - 40.0 * (2.0 / 3.0) ** (1.0 / p)) and 437.0 - t > sh.NEAR_LEAD
    assert replan.small_tcm_decision([], moved, 1.0, 3.0, log.append, tried=[(240.0, 0.5)]) is None
    assert "40.0 d" in log[-1] and "4.4 d" in log[-1]
    # A planned time already closer than NEAR_LEAD: no move either.
    close = sh.Step("tcm", {"key": "tcm", "n": 1, "body": "jupiter"}, 427.0, "sun", np.zeros(3), None, saturn, 1)
    assert replan.small_tcm_decision([], close, 1.0, 3.0, log.append) is None


def test_zero_tcm_not_made(monkeypatch):
    """A TCM whose solve made no step from its zero guess (the flight without it is within the aim) is not made, and
    nothing is reported as taking it over; with the cheap model this is decided on the full model's flight, not on
    the cheap model's zero Δv."""
    from types import SimpleNamespace
    from hermes.i18n import tr
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import flight as fl, replan
    aim = sh.Aim("flyby", 1000.0, 1, "saturn", 1.0, number=5)
    step = sh.Step("tcm", {"key": "tcm_now"}, 5.0, "sun", np.zeros(3), None, aim, 4)
    dsm = sh.Step("dsm", {"key": "dsm", "n": 3, "leg": 5, "from": "saturn", "to": "uranus"}, 1100.0, "sun",
                  np.zeros(3), None, sh.Aim("position", 1200.0), 5)
    start = sh.Snapshot(0.0, np.zeros(6), np.zeros(3), np.zeros(3), 700.0)
    early = []

    def finite_solve(model, burns, step, snap, correct, stop, say, track, max_revs, cheap, unneeded, tol):
        early.append(unneeded(0.0))
        s0 = sh.Snapshot(step.t, snap.bodies, snap.r, snap.v, snap.m)
        ctx = SimpleNamespace(engine_kind="main", parking=None, last=(snap.m, 0.0))
        return s0, ctx, np.zeros(3), 10.0, True, [], True, False

    flown = []
    monkeypatch.setattr(fl, "finite_solve", finite_solve)
    monkeypatch.setattr(fl, "finite_maneuver", lambda *args: SimpleNamespace(engine="main"))
    monkeypatch.setattr(fl, "choose_arrival_plane", lambda *args: None)
    monkeypatch.setattr(fl, "snapshot", lambda model: replace(start))
    monkeypatch.setattr(fl, "make_encounter", lambda *args: SimpleNamespace(t_pe=aim.t))
    monkeypatch.setattr(fl, "evaluate", lambda *args: flown.append(args[2]) or (np.full((1, 3), 10.0), True, []))
    udp = fake_udp(min_tcm_dv_ms=3.0, max_tcm_skip_increase_ms=40.0)
    log = []
    flight = sh.fly(None, start, [step, dsm], udp, on_message=log.append, burns=SimpleNamespace(rcs_used=0.0),
                    cheap=SimpleNamespace())
    assert early == [False, False] and len(flight.maneuvers) == 1 and len(flown) == 1 and not np.any(flown[0])
    assert tr("nbody.tcm_not_needed", label=fl.maneuver_name(step.name), body=replan.body_name("saturn")) in log
    assert not any(line.startswith(fl.maneuver_name(dsm.name)) and fl.maneuver_name(step.name) in line for line in log)


def test_tcm_skip_cost_makes_pe_burn(monkeypatch):
    """The skip estimate makes the impulse at Pe of the target flyby in both flights before the next maneuver (Hermes
    one: without the 840 m/s at Mercury DSM 1 came out 4610 m/s instead of 25 m/s and the TCM was skipped); with
    another flyby's impulse in between or unconverged iterations - no estimate. The model is left with the TCM."""
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import core, replan
    states = {"with": sh.Snapshot(10.0, np.zeros(12), np.ones(3), np.array([0.0, 10.0, 0.0])),
              "without": sh.Snapshot(10.1, np.zeros(12), np.ones(3), np.array([0.0, 12.0, 0.0]))}

    class Fake:
        state = "with"

        def set_state(self, t, bodies, parts):
            self.state = "with" if t == 10.0 else "without"

        def body_rv(self, bodies, i):
            return np.zeros(3), np.array([0.0, 4.0, 0.0])
    converged = [True]

    def solve(model, s0, guess, aim, correct, stop):
        assert s0.t == 30.0
        return core.Solution(np.array([s0.v[1] - 845.0, 0.0, 0.0]), 0.0, True, [], converged[0])
    monkeypatch.setattr(replan, "snapshot", lambda model: states[model.state])
    monkeypatch.setattr(replan, "evaluate", lambda model, *a: model.set_state(10.1, None, None))
    monkeypatch.setattr(replan, "move", lambda model, s, t, track, stop: replace(s, t=t))
    monkeypatch.setattr(replan, "ref_index", lambda model, ref: 1)
    monkeypatch.setattr(replan, "solve", solve)
    fb = sh.Aim("flyby", 10.0, 1, "mercury", 1.0, number=2)
    tcm = sh.Step("tcm", {"key": "tcm", "n": 1, "body": "venus"}, 5.0, "sun", np.zeros(3), None, fb, 1)
    pe = sh.Step("pe_burn", {"key": "pe_burn", "n": 2, "body": "mercury"}, 10.0, "mercury", 840.0, 840.0, None, 2)
    dsm = sh.Step("dsm", {"key": "dsm", "n": 1, "leg": 3, "from": "mercury", "to": "mercury"}, 30.0, "sun",
                  np.zeros(3), None, sh.Aim("flyby", 90.0, 1, "mercury", 1.0, number=3), 2)
    model = Fake()
    # 10 + 840 m/s along the velocity relative to Mercury (4 m/s) with the TCM, 12 + 840 without: DSM 5 and 7 m/s.
    increase, name, with_dv = replan.tcm_skip_cost(model, None, tcm, [pe, dsm], None)
    assert (increase, with_dv) == pytest.approx((2.0, 5.0)) and name == replan.maneuver_name(dsm.name)
    assert model.state == "with"
    venus = replace(pe, ref="venus")
    assert replan.tcm_skip_cost(model, None, tcm, [venus, dsm], None) is None
    converged[0] = False
    assert replan.tcm_skip_cost(model, None, tcm, [pe, dsm], None) is None and model.state == "with"


def test_turn_rp():
    """Periapsis radius of a flyby with a Pe burn for a given v∞ turn: the turn from this rp equals the
    given one; a turn that is too large (below r_min) - None."""
    from hermes.nbody.shooting import replan
    mu, vi, vo = 2.2032e13, 6432.0, 5867.0

    def bend(rp):
        return math.asin(1 / (1 + rp * vi**2 / mu)) + math.asin(1 / (1 + rp * vo**2 / mu))
    for turn_deg in (5.0, 21.46, 22.0):
        rp = replan._turn_rp(math.radians(turn_deg), vi, vo, mu, 2450e3)
        assert rp is not None and math.degrees(bend(rp)) == pytest.approx(turn_deg, abs=1e-6)
    assert replan._turn_rp(math.radians(24.9), vi, vo, mu, 2450e3) is None


def test_lstsq_minimum_norm():
    """shooting.lstsq (LAPACK gelsy): the minimum-norm least-squares solution like numpy's lstsq, also for a wide
    Jacobian (multiple shooting) and a rank-deficient one."""
    from hermes.nbody.shooting import lstsq
    rng = np.random.default_rng(3)
    for a in (rng.normal(size=(132, 173)), rng.normal(size=(3, 3)),
              np.column_stack([np.ones(5), np.ones(5), rng.normal(size=5)])):
        b = rng.normal(size=a.shape[0])
        assert lstsq(a, b) == pytest.approx(np.linalg.pinv(a) @ b, abs=1e-9)


def test_target_normal_inclination():
    """Arrival aim with a target inclination: the plane normal is perpendicular to the asymptote S with the
    inclination to the pole, branch -1 the mirror plane; a fixed plane (normal) takes precedence."""
    import math
    from hermes.nbody.shooting import Aim, target_normal
    pole = np.array([0.1, -0.2, 1.0]) / np.linalg.norm([0.1, -0.2, 1.0])
    S = np.array([0.6, 0.7, -0.2]) / np.linalg.norm([0.6, 0.7, -0.2])
    aims = [Aim("arrival", 0.0, 1, "mercury", 2.2e13, 2.6e6, None, pole, inclination=70.0, branch=b) for b in (1, -1)]
    normals = [target_normal(a, S) for a in aims]
    for n in normals:
        assert n @ S == pytest.approx(0.0, abs=1e-12) and math.degrees(math.acos(n @ pole)) == pytest.approx(70.0)
    assert not np.allclose(normals[0], normals[1])
    assert np.allclose(target_normal(replace(aims[0], branch=0), S), normals[0])
    fixed = replace(aims[1], normal=np.array([0.0, 0.0, 1.0]))
    assert target_normal(fixed, S) @ S == pytest.approx(0.0, abs=1e-12)
    assert not np.allclose(target_normal(fixed, S), normals[1])


def test_solve_evaluates_guess_once(monkeypatch):
    """solve evaluates the guess to choose the approach and hands that evaluation to Newton: a linear miss is solved
    with two integrations (the guess and one step), not three."""
    from hermes.nbody.shooting import core
    A = np.array([[2e5, 1e4, 0.0], [0.0, 3e5, 5e3], [1e3, 0.0, 1e5]])      # miss [m] per m/s
    solution = np.array([12.0, -7.0, 3.0])
    calls = []

    def evaluate(model, base, dv, aim, stop=None, burn=None, control=None):
        calls.append(np.array(dv, dtype=float))
        variants = [np.asarray(dv, dtype=float)] + [dv + s * core.DELTA * e for e in np.eye(3) for s in (1.0, -1.0)]
        return np.array([A @ (u - solution) for u in variants]), True, ["track"]

    monkeypatch.setattr(core, "evaluate", evaluate)
    monkeypatch.setattr(core, "approach_distance", lambda model, aim: math.inf)
    aim = core.Aim("flyby", 0.0, 1, "venus", 3.2e14, 7e6)
    dv, miss, hit, track, ok, jac = core.solve(None, None, np.zeros(3), aim)
    assert ok and hit and miss < core.TOLERANCE and track == ["track"]
    assert jac == pytest.approx(A, rel=1e-6)                # the Jacobian of the solution's evaluation
    assert dv == pytest.approx(solution, abs=1e-6)
    assert len(calls) == 2


class _StandInModel:
    """Model stand-in of ``finish_in_full``: K particles, a one-particle version of itself and the models whose state
    it was told to take."""

    def __init__(self, K=7, one=True):
        self.K = K
        self.one = _StandInModel(1, False) if one else self
        self.taken = []

    def coast_model(self):
        return self.one

    def take_state(self, other):
        self.taken.append(other)


def _finish_stubs(monkeypatch, breaks=()):
    """``core.evaluate`` and ``core.solve`` stubbed for ``finish_in_full``: the miss is linear in the control (matrix
    A [m per m/s], zero at ``solution``), evaluated for as many particles as the model has; solve returns a marked
    Solution. breaks - numbers of the evaluations (from 0) that raise IntegrationError. Returns (core, A, solution,
    flyby aim, the evaluations (particles, dv), the solve calls (model, dv, correct, label), the log)."""
    from hermes.nbody.model import IntegrationError
    from hermes.nbody.shooting import core
    A = np.array([[2e5, 1e4, 0.0], [0.0, 3e5, 5e3], [1e3, 0.0, 1e5]])
    solution = np.array([12.0, -7.0, 3.0])
    flown, solved, log = [], [], []

    def evaluate(model, base, dv, aim, stop=None, burn=None, control=None):
        flown.append((model.K, np.array(dv, dtype=float)))
        if len(flown) - 1 in breaks:
            raise IntegrationError("through a body", None)
        variants = [np.asarray(dv, dtype=float)] + [dv + s * core.DELTA * e for e in np.eye(3) for s in (1.0, -1.0)]
        return core.Evaluation(np.array([A @ (u - solution) for u in variants[:model.K]]), True,
                               [("track", len(flown))])

    def solve(model, base, dv, aim, correct, stop, on_message, label, burn, control, tol=None):
        solved.append((model, np.array(dv, dtype=float), correct, label))
        return core.Solution(solution, 1.0, True, ["solve"], True, A)

    monkeypatch.setattr(core, "evaluate", evaluate)
    monkeypatch.setattr(core, "solve", solve)
    return core, A, solution, core.Aim("flyby", 0.0, 1, "venus", 3.2e14, 7e6), flown, solved, log


def test_finish_in_full_probe_alone_hits():
    """A cheap-model solution that hits in the full model is finished by one flight of the probe alone: no ±δ
    particles, no Newton step, nothing in the log, and the full model takes the state of that flight."""
    with pytest.MonkeyPatch.context() as mp:
        core, A, solution, aim, flown, solved, log = _finish_stubs(mp)
        model = _StandInModel()
        dv0 = solution + np.array([2e-3, 0.0, -1e-3])              # misses by 0.4 km
        dv, miss, hit, track, ok, jac = core.finish_in_full(model, None, dv0, aim, A, None, log.append, "DSM 1")
        assert [K for K, _ in flown] == [1] and not solved and not log
        assert np.array_equal(dv, dv0) and ok and hit and jac is None
        assert miss == pytest.approx(np.max(np.abs(A @ (dv0 - solution)))) and miss < core.TOLERANCE
        assert track == [("track", 1)] and model.taken == [model.one]


def test_finish_in_full_newton_step_with_cheap_jacobian():
    """Above the tolerance the probe alone takes one Newton step with the cheap model's Jacobian and flies again;
    the result is that second flight (control, miss, track, state), reported as the first iteration."""
    from hermes.i18n import tr
    from hermes.i18n.fmt import fmt_num
    with pytest.MonkeyPatch.context() as mp:
        core, A, solution, aim, flown, solved, log = _finish_stubs(mp)
        model = _StandInModel()
        dv0 = solution + np.array([0.05, -0.02, 0.03])             # misses by 10 km
        cheap_jac = A * (1 + 1e-3)                                  # the cheap model's derivatives, close to A
        dv, miss, hit, track, ok, jac = core.finish_in_full(model, None, dv0, aim, cheap_jac, None, log.append,
                                                            "DSM 1")
        assert [K for K, _ in flown] == [1, 1] and not solved
        assert np.array_equal(flown[0][1], dv0) and np.array_equal(flown[1][1], dv)
        assert dv == pytest.approx(solution, abs=1e-4) and ok and hit and jac is None
        assert miss == pytest.approx(np.max(np.abs(A @ (dv - solution)))) and 0.0 < miss < core.TOLERANCE
        assert track == [("track", 2)] and model.taken == [model.one]
        size, before = float(np.linalg.norm(dv)), float(np.linalg.norm(dv0))
        assert log == ["DSM 1:", tr("nbody.iteration_n_miss_km_km", n=1, km=fmt_num(miss / 1e3, 1), dv=size,
                                    change=size - before)]


@pytest.mark.parametrize("case", ["second_misses", "no_jacobian", "step_too_large", "first_breaks", "second_breaks",
                                  "not_finite"])
def test_finish_in_full_falls_back_to_solve(case):
    """When the probe alone does not hit after its one step - or cannot take it - ``solve`` finishes the maneuver from
    the cheap model's solution with the ±δ particles as before, with a note; the full model takes no state from the
    one-particle flight."""
    from hermes.i18n import tr
    breaks = {"first_breaks": (0,), "second_breaks": (1,)}.get(case, ())
    with pytest.MonkeyPatch.context() as mp:
        core, A, solution, aim, flown, solved, log = _finish_stubs(mp, breaks)
        model = _StandInModel()
        dv0 = solution + np.array([0.05, -0.02, 0.03])
        jac = A
        if case == "second_misses":
            jac = 2.0 * A                                           # half a step: still 5 km off
        elif case == "no_jacobian":
            jac = None
        elif case == "step_too_large":
            dv0 = solution + np.array([60.0, 0.0, 0.0])             # a step above the 50 m/s limit of Newton
        elif case == "not_finite":
            jac = np.full((3, 3), np.nan)
        out = core.finish_in_full(model, "base", dv0, aim, jac, None, log.append, "DSM 1", "burn", "control")
        evaluations = {"second_misses": 2, "second_breaks": 2}.get(case, 1)
        assert [K for K, _ in flown] == [1] * evaluations
        assert len(solved) == 1 and solved[0][0] is model and np.array_equal(solved[0][1], dv0)
        assert solved[0][2:] == (True, "DSM 1")
        assert out.track == ["solve"] and out.dv is solution and not model.taken
        assert log[-1] == tr("nbody.label_probe_alone_missed", label="DSM 1")
        assert len(log) == (3 if case == "second_misses" else 1)   # the iteration of the step, then the note


def test_finish_in_full_without_one_particle_model():
    """A model that is its own one-particle version (already one particle) is finished
    by ``solve`` as before, without a note."""
    with pytest.MonkeyPatch.context() as mp:
        core, A, solution, aim, flown, solved, log = _finish_stubs(mp)
        model = _StandInModel(one=False)
        out = core.finish_in_full(model, None, solution, aim, A, None, log.append, "DSM 1")
        assert not flown and len(solved) == 1 and solved[0][0] is model and not log and out.track == ["solve"]


def test_finish_in_full_aims_below_polish_tolerance():
    """Polishing (``tol`` = POLISH_TOLERANCE): a probe alone 0.4 km off, a hit at the usual tolerance, takes the Newton
    step and counts only below 1 m; when it does not get there, ``solve`` finishes the maneuver with the same aim.
    The iteration log then shows the miss to 0.1 m (0.1 km would read 0.0 on every line)."""
    with pytest.MonkeyPatch.context() as mp:
        core, A, solution, aim, flown, solved, log = _finish_stubs(mp)
        dv0 = solution + np.array([2e-3, 0.0, -1e-3])              # misses by 0.4 km
        out = core.finish_in_full(_StandInModel(), None, dv0, aim, A * (1 + 1e-3), None, log.append, "DSM 1",
                                  tol=core.POLISH_TOLERANCE)
        assert [K for K, _ in flown] == [1, 1] and not solved and out.ok
        assert out.miss < core.POLISH_TOLERANCE < np.max(np.abs(A @ (dv0 - solution)))
        assert out.miss == pytest.approx(0.4, rel=0.01) and " 0.0004 km" in log[-1]
        tols = []
        mp.setattr(core, "solve", lambda *a, tol=None: tols.append(tol) or core.Solution(solution, 0.1, True, [],
                                                                                          True, A))
        core.finish_in_full(_StandInModel(), None, dv0, aim, 2.0 * A, None, log.append, "DSM 1",
                            tol=core.POLISH_TOLERANCE)              # half a step: 0.2 km off
        assert tols == [core.POLISH_TOLERANCE]


@pytest.mark.parametrize("through_solve", [False, True])
def test_newton_aim_below_noise_still_hits(through_solve):
    """Newton aiming below a miss it cannot reach (a floor of 5 m, e.g. noise) stops when the line search finds no
    smaller miss: on its own it has then not converged, through ``solve`` (aiming at POLISH_TOLERANCE, a hit still
    below TOLERANCE) it has."""
    from hermes.nbody.shooting import core
    solve = core.solve                                             # the stubs replace it
    with pytest.MonkeyPatch.context() as mp:
        core, A, solution, aim, flown, solved, log = _finish_stubs(mp)

        def miss(u):
            m = A @ (u - solution)
            size = np.max(np.abs(m))
            return m * (5.0 / size) if 0.0 < size < 5.0 else (m if size else np.array([5.0, 0.0, 0.0]))

        def evaluate(model, base, dv, aim, stop=None, burn=None, control=None):
            variants = [np.asarray(dv, dtype=float)] + [dv + s * core.DELTA * e for e in np.eye(3) for s in (1.0, -1.0)]
            return core.Evaluation(np.array([miss(u) for u in variants[:model.K]]), True, [])
        mp.setattr(core, "evaluate", evaluate)
        dv0 = solution + np.array([0.05, -0.02, 0.03])
        if through_solve:
            out = solve(_StandInModel(), None, dv0, replace(aim, kind="position"), label="DSM 1",
                        tol=core.POLISH_TOLERANCE)
        else:
            out = core._newton(_StandInModel(), None, dv0, aim, core.POLISH_TOLERANCE, None, None, "DSM 1")
        assert out.miss == pytest.approx(5.0, rel=1e-6)
        assert out.ok == through_solve


def test_solve_takes_a_first_flight_within_its_tolerance():
    """``solve`` iterates below its ``tol``: a guess 0.4 km off is taken as it is at the usual tolerance (what left
    the miss at a flyby that polishing paid for) and corrected below 1 m with POLISH_TOLERANCE."""
    from hermes.nbody.shooting import core
    solve = core.solve                                             # the stubs replace it
    with pytest.MonkeyPatch.context() as mp:
        core, A, solution, aim, flown, solved, log = _finish_stubs(mp)
        aim = replace(aim, kind="position")                        # no coarse aiming at a planet
        dv0 = solution + np.array([2e-3, 0.0, -1e-3])
        out = solve(_StandInModel(), None, dv0, aim)
        assert len(flown) == 1 and out.ok and out.miss == pytest.approx(400.0) and np.array_equal(out.dv, dv0)
        out = solve(_StandInModel(), None, dv0, aim, tol=core.POLISH_TOLERANCE)
        assert len(flown) == 3 and out.ok and out.miss < core.POLISH_TOLERANCE


def test_fly_hands_its_tolerance_to_the_solvers(monkeypatch):
    """``fly(tol=...)``, as polishing calls it, reaches the solvers of an impulse (``solve`` in the cheap model,
    ``finish_in_full`` in the full one) and of a finite burn (``finite_solve``); without it they keep TOLERANCE."""
    from types import SimpleNamespace
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import core, flight as fl
    aim = sh.Aim("flyby", 1000.0, 1, "saturn", 1.0, number=5)
    step = sh.Step("dsm", {"key": "dsm", "n": 2, "leg": 3, "from": "jupiter", "to": "saturn"}, 0.0, "sun",
                   np.zeros(3), None, aim, 3)
    start = sh.Snapshot(0.0, np.zeros(6), np.zeros(3), np.zeros(3), 700.0)
    tols = []

    def solve(model, base, dv, aim, *args, control=None, tol=core.TOLERANCE):
        tols.append(("solve", tol))
        return core.Solution(np.ones(3), 0.5, True, [], True, np.eye(3))

    def finish(model, base, dv, aim, jac, *args, control=None, tol=core.TOLERANCE):
        tols.append(("finish", tol))
        return core.Solution(np.ones(3), 0.5, True, [], True)

    def finite_solve(model, burns, step, snap, correct, stop, say, track, max_revs, cheap, unneeded,
                     tol=core.TOLERANCE):
        tols.append(("finite", tol))
        ctx = SimpleNamespace(engine_kind="main", parking=None, last=(snap.m, 1.0))
        return snap, ctx, np.ones(3), 0.5, True, [], True, False

    monkeypatch.setattr(fl, "solve", solve)
    monkeypatch.setattr(fl, "finish_in_full", finish)
    monkeypatch.setattr(fl, "finite_solve", finite_solve)
    monkeypatch.setattr(fl, "parking_control", lambda *args, **kwargs: None)
    monkeypatch.setattr(fl, "make_maneuver", lambda *args: SimpleNamespace())
    monkeypatch.setattr(fl, "finite_maneuver", lambda *args: SimpleNamespace(engine="main"))
    monkeypatch.setattr(fl, "choose_arrival_plane", lambda *args: None)
    monkeypatch.setattr(fl, "snapshot", lambda model: replace(start))
    monkeypatch.setattr(fl, "make_encounter", lambda *args: SimpleNamespace())
    full, cheap, burns = object(), SimpleNamespace(), SimpleNamespace(rcs_used=0.0)
    for given, tol in (({}, core.TOLERANCE), ({"tol": sh.POLISH_TOLERANCE}, sh.POLISH_TOLERANCE)):
        tols.clear()
        sh.fly(full, start, [step], fake_udp(), cheap=cheap, **given)
        sh.fly(full, start, [step], fake_udp(), burns=burns, cheap=cheap, **given)
        assert tols == [("solve", tol), ("finish", tol), ("finite", tol)]


def test_jacobian_of_evaluation():
    """``jacobian``: central differences of the ±δ rows; None for the probe alone or a row that is not finite."""
    from hermes.nbody.shooting import core
    A = np.array([[2e5, 1e4, 0.0], [0.0, 3e5, 5e3], [1e3, 0.0, 1e5]])
    res = np.array([A @ u for u in [np.zeros(3)] + [s * core.DELTA * e for e in np.eye(3) for s in (1.0, -1.0)]])
    assert core.jacobian(res) == pytest.approx(A, rel=1e-9)
    assert core.jacobian(res[:1]) is None
    res[4, 1] = np.inf
    assert core.jacobian(res) is None


def _replan_stubs(monkeypatch, errors):
    """refine_chain with its integrations replaced: each replan raises the periapsis by 1 m, solve and evaluate
    count their calls; errors - what _outgoing_error returns for the successive attempts."""
    from hermes.nbody.shooting import replan as rp
    from hermes.nbody.shooting import Aim, Chain, Step
    from hermes.nbody.shooting.core import Solution
    fb = Aim("flyby", 100.0, 1, "uranus", 5.8e15, 1.3e8)
    step = Step("dsm", {"key": "dsm", "n": 2, "leg": 3, "from": "saturn", "to": "uranus"}, 0.0, "sun", np.zeros(3),
                0.0, fb, 2, chain=Chain(fb, Aim("arrival", 1500.0, 2, "neptune", 6.8e15, 2.9e7)))
    calls = {"replan": 0, "solve": 0, "evaluate": 0}

    def replan(model, base, step, max_revs):
        calls["replan"] += 1
        return replace(fb, rp=fb.rp + calls["replan"]), None

    def solve(model, base, dv, aim, *args, tol=None):
        calls["solve"] += 1
        return Solution(dv + 1.0, 10.0, True, ["solve", calls["solve"]], True, np.eye(3) * calls["solve"])

    def evaluate(model, base, dv, aim, *args):
        calls["evaluate"] += 1
        return None, True, ["evaluate", calls["evaluate"]]

    monkeypatch.setattr(rp, "_replan_flyby", replan)
    monkeypatch.setattr(rp, "solve", solve)
    monkeypatch.setattr(rp, "evaluate", evaluate)
    monkeypatch.setattr(rp, "_outgoing_error", lambda *args: errors.pop(0))
    return rp, step, fb, calls


def test_refine_chain_unmeasurable_replans_once(monkeypatch):
    """After a flyby onto a hyperbola around the Sun the replan quality cannot be measured (_outgoing_error None): a
    second replan could not be compared with the first, so there is one, and its flight is not integrated again."""
    rp, step, fb, calls = _replan_stubs(monkeypatch, [None, None])
    dv, miss, aim, hit, track, jac = rp.refine_chain(None, None, np.zeros(3), step, None, None, "DSM 2", 5)
    assert calls == {"replan": 1, "solve": 1, "evaluate": 0}
    assert aim.rp == fb.rp + 1 and dv == pytest.approx(np.ones(3)) and hit and track == ["solve", 1]
    assert np.array_equal(jac, np.eye(3))


def test_refine_chain_measurable_returns_best(monkeypatch):
    """A measurable replan repeats while the correction left after the flyby decreases; the model is brought back to
    the best attempt, also when the last attempt is the best (then by its own back-evaluation, not a second one)."""
    rp, step, fb, calls = _replan_stubs(monkeypatch, [np.array([5.0, 0, 0]), np.array([3.0, 0, 0]),
                                                      np.array([4.0, 0, 0])])
    dv, miss, aim, hit, track, jac = rp.refine_chain(None, None, np.zeros(3), step, None, None, "DSM 2", 5)
    assert calls == {"replan": 3, "solve": 3, "evaluate": 3}
    assert aim.rp == fb.rp + 2 and track == ["evaluate", 3]
    assert np.array_equal(jac, 2 * np.eye(3))               # the Jacobian of the best attempt's solution, the second
    errors = [np.array([5.0 - k, 0, 0]) for k in range(rp.REPLAN_ITER)]
    rp, step, fb, calls = _replan_stubs(monkeypatch, errors)
    dv, miss, aim, hit, track, jac = rp.refine_chain(None, None, np.zeros(3), step, None, None, "DSM 2", 5)
    assert calls == {"replan": rp.REPLAN_ITER, "solve": rp.REPLAN_ITER, "evaluate": rp.REPLAN_ITER}
    assert aim.rp == fb.rp + rp.REPLAN_ITER and track == ["evaluate", rp.REPLAN_ITER]


def test_finite_retry_aims_at_replanned_flyby(monkeypatch):
    """An RCS attempt whose correction exceeds the RCS limit is repeated with the main engine aimed at the flyby the
    RCS attempt replanned, without replanning it again."""
    from hermes.nbody.shooting import finite as fs
    from hermes.nbody.shooting import Aim, BurnContext, Chain, Snapshot, Step
    from hermes.nbody.shooting.core import Solution
    from hermes.nbody.shooting.replan import Replan
    fb = Aim("flyby", 100.0, 1, "uranus", 5.8e15, 1.3e8)
    replanned = replace(fb, rp=1.4e8)
    step = Step("dsm", {"key": "dsm", "n": 2, "leg": 3, "from": "saturn", "to": "uranus"}, 0.0, "sun", np.zeros(3),
                0.0, fb, 2, chain=Chain(fb, Aim("arrival", 1500.0, 2, "neptune", 6.8e15, 2.9e7)))
    snap = Snapshot(0.0, np.zeros(6), np.zeros(3), np.zeros(3), 700.0)
    aims, engines, replans = [], [], []

    def setup(model, burns, step, snap, t_imp, vec, stop, track=None, use_rcs=False):
        engines.append("rcs" if use_rcs else "main")
        return snap, BurnContext(None, tuple(np.eye(3)), engine_kind=engines[-1]), np.asarray(vec, float), False

    def solve(model, base, dv, aim, *args, tol=None):
        aims.append(aim)
        return Solution(np.array([262.0, 0.0, 0.0]), 10.0, True, [], True)

    def refine(model, base, dv, step, *args):
        replans.append(step)
        return Replan(dv, 20.0, replanned, True, [])

    monkeypatch.setattr(fs, "finite_setup", setup)
    monkeypatch.setattr(fs, "solve", solve)
    monkeypatch.setattr(fs, "refine_chain", refine)
    monkeypatch.setattr(fs, "rcs_fits", lambda burns, kind, dv, m0: dv <= 10.0)
    burns = type("Burns", (), {"rcs": object()})()
    out = fs.finite_solve(None, burns, step, snap, True, None, None, [])
    assert engines == ["rcs", "main"] and out[1].engine_kind == "main"
    assert aims == [fb, replanned] and len(replans) == 1


def test_finite_unneeded_skips_full_model(monkeypatch):
    """With the cheap model, a burn ``unneeded`` rejects (a small TCM to be moved) is not finished in the full one."""
    from hermes.nbody.shooting import finite as fs
    from hermes.nbody.shooting import Aim, BurnContext, Snapshot, Step
    from hermes.nbody.shooting.core import Solution
    aim = Aim("arrival", 1500.0, 2, "neptune", 6.8e15, 2.9e7)
    step = Step("tcm", {"key": "tcm", "n": 3, "body": "uranus"}, 0.0, "sun", np.zeros(3),
                0.0, aim, 3)
    snap = Snapshot(0.0, np.zeros(6), np.zeros(3), np.zeros(3), 700.0)
    models = []

    def setup(model, burns, step, snap, t_imp, vec, stop, track=None, use_rcs=False):
        return snap, BurnContext(None, tuple(np.eye(3)), engine_kind="rcs"), np.asarray(vec, float), False

    def solve(model, base, dv, aim, *args, tol=None):
        models.append(model)
        return Solution(np.array([0.004, 0.0, 0.0]), 10.0, True, [], True)

    monkeypatch.setattr(fs, "finite_setup", setup)
    monkeypatch.setattr(fs, "solve", solve)
    monkeypatch.setattr(fs, "finish_in_full",
                        lambda model, base, dv, aim, jac, *args, tol=None: solve(model, base, dv, aim))
    monkeypatch.setattr(fs, "rcs_fits", lambda burns, kind, dv, m0: True)
    burns = type("Burns", (), {"rcs": object()})()
    full, cheap = object(), object()
    sizes = []
    out = fs.finite_solve(full, burns, step, snap, True, None, None, [], cheap=cheap,
                          unneeded=lambda dv: sizes.append(dv) or True)
    assert models == [cheap] and sizes == [pytest.approx(0.004)] and out[6]
    models.clear()
    fs.finite_solve(full, burns, step, snap, True, None, None, [], cheap=cheap, unneeded=lambda dv: False)
    assert models == [cheap, full]


def _finite_stubs(monkeypatch, sizes):
    """finite_setup, solve and finish_in_full stubbed for ``finite._FiniteSolver``: both return the Δv [m/s]
    sizes[model] along the tangent, solve with the Jacobian sizes[model] x identity; returns (finite module, TCM
    step, start Snapshot, the solve and finish_in_full calls (model, label), the engines set up, the Jacobians handed
    to finish_in_full)."""
    from hermes.nbody.shooting import finite as fs
    from hermes.nbody.shooting import Aim, BurnContext, Snapshot, Step
    from hermes.nbody.shooting.core import Solution
    aim = Aim("arrival", 1500.0, 2, "neptune", 6.8e15, 2.9e7)
    step = Step("tcm", {"key": "tcm", "n": 3, "body": "uranus"}, 0.0, "sun", np.zeros(3), 0.0, aim, 3)
    snap = Snapshot(0.0, np.zeros(6), np.zeros(3), np.zeros(3), 700.0)
    calls, engines, jacs = [], [], []

    def setup(model, burns, step, snap, t_imp, vec, stop, track=None, use_rcs=False):
        engines.append("rcs" if use_rcs else "main")
        return snap, BurnContext(None, tuple(np.eye(3)), engine_kind=engines[-1]), np.asarray(vec, float), False

    def solve(model, base, dv, aim, correct, stop, on_message, label, *args, tol=None):
        calls.append((model, label))
        return Solution(np.array([sizes[model], 0.0, 0.0]), 10.0 * len(calls), True, [len(calls)], True,
                        sizes[model] * np.eye(3))

    def finish(model, base, dv, aim, jac, stop, on_message, label, *args, tol=None):
        jacs.append(jac)
        return solve(model, base, dv, aim, True, stop, on_message, label)._replace(jac=None)

    monkeypatch.setattr(fs, "finite_setup", setup)
    monkeypatch.setattr(fs, "solve", solve)
    monkeypatch.setattr(fs, "finish_in_full", finish)
    monkeypatch.setattr(fs, "rcs_fits", lambda burns, kind, dv, m0: dv <= 10.0)
    monkeypatch.setattr(fs, "rcs_misfit", lambda burns, kind, dv, m0: "over")
    return fs, step, snap, calls, engines, jacs


def test_finite_solver_conclude(monkeypatch):
    """``conclude`` finishes an attempt solved in the cheap model in the full one (``finish``: ``finish_in_full``
    with the full-model label and the attempt's Jacobian) and returns its result; with full=False, or without a cheap
    model, it returns the attempt as solved."""
    from hermes.i18n import tr
    full, cheap = object(), object()
    fs, step, snap, calls, engines, jacs = _finite_stubs(monkeypatch, {full: 3.0, cheap: 2.0})
    burns = type("Burns", (), {"rcs": object()})()
    solver = fs._FiniteSolver(full, burns, step, snap, True, None, None, 5, cheap)
    a = solver.attempt(np.zeros(3), True)
    label = fs.maneuver_name({**step.name, "rcs": True})
    assert calls == [(cheap, label)] and a.size() == 2.0 and a.aim is step.aim and a.replanned is None
    assert np.array_equal(a.jac, 2.0 * np.eye(3))
    out = solver.conclude(a, full=False)
    assert len(calls) == 1 and not jacs and isinstance(out, fs.FiniteSolution)
    assert out.comps == pytest.approx([2.0, 0, 0]) and (out.miss, out.track, out.ok) == (10.0, [1], True)
    out = solver.conclude(a)
    assert calls[1] == (full, tr("nbody.label_full_model", label=label)) and len(jacs) == 1 and jacs[0] is a.jac
    assert out.comps == pytest.approx([3.0, 0, 0]) and (out.miss, out.track) == (20.0, [2])
    assert out.ctx.engine_kind == "rcs" and out.s0 is snap and out.ctx.parking is None
    calls.clear()
    for solver in (fs._FiniteSolver(full, burns, step, snap, True, None, None, 5, None),
                   fs._FiniteSolver(full, burns, step, snap, False, None, None, 5, cheap)):
        assert solver.it is full
        solver.conclude(solver.attempt(np.zeros(3), False))
    assert calls == [(full, fs.maneuver_name(step.name))] * 2 and len(jacs) == 1


def test_finite_solve_hands_its_tolerance_on(monkeypatch):
    """``finite_solve(tol=...)`` reaches the attempt's ``solve`` and its finish in the full model; without it both keep
    TOLERANCE."""
    from hermes.nbody.shooting import core
    full, cheap = object(), object()
    fs, step, snap, calls, engines, jacs = _finite_stubs(monkeypatch, {full: 3.0, cheap: 2.0})
    tols = []
    for name in ("solve", "finish_in_full"):
        monkeypatch.setattr(fs, name, lambda *args, stub=getattr(fs, name), tol=core.TOLERANCE:
                            tols.append(tol) or stub(*args))
    burns = type("Burns", (), {"rcs": object()})()
    fs.finite_solve(full, burns, step, snap, True, None, None, [], cheap=cheap)
    fs.finite_solve(full, burns, step, snap, True, None, None, [], cheap=cheap, tol=core.POLISH_TOLERANCE)
    assert [m for m, _ in calls] == [cheap, full] * 2
    assert tols == [core.TOLERANCE] * 2 + [core.POLISH_TOLERANCE] * 2


def test_finite_full_model_over_rcs_limit_repeats_with_main(monkeypatch):
    """An RCS burn that fits in the cheap model but not after the full model's finish is solved again with the main
    engine (in the cheap model, then finished in the full one), with the note why."""
    from hermes.i18n import tr
    full, cheap = object(), object()
    fs, step, snap, calls, engines, jacs = _finite_stubs(monkeypatch, {full: 12.0, cheap: 8.0})
    burns = type("Burns", (), {"rcs": object()})()
    log = []
    out = fs.finite_solve(full, burns, step, snap, True, None, log.append, [], cheap=cheap)
    assert engines == ["rcs", "main"] and [m for m, _ in calls] == [cheap, full, cheap, full]
    assert len(jacs) == 2 and all(np.array_equal(j, 8.0 * np.eye(3)) for j in jacs)     # each attempt's own
    assert out.ctx.engine_kind == "main" and out.comps == pytest.approx([12.0, 0, 0])
    assert log == [tr("nbody.label_dv_dv_m_s_repeating_with_the", label=fs.maneuver_name(step.name), dv=12.0,
                      reason="over")]
