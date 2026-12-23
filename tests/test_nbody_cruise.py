"""Leg-by-leg shooting with the moon systems merged on the cruise stretches (model.CruiseModel): the ephemeris, the
cheap propagation and a flyby solved in the cheap model and finished in the full one."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from nbody_cases import fake_udp, mission_config

from hermes import nbody
from hermes.nbody.constants import DAY
from hermes.principia import config as principia_cfg

T_PE = 120.0               # flyby periapsis [d]
RP = 1.0e9                 # [m], beyond Europa


def jupiter_system(system, minor=False):
    """Sun, Jupiter on a circular 5.2 AU orbit, Io and Europa on circular orbits in its xy plane (minor: also an
    Amalthea, a minor moon as in the Sol planet pack)."""
    sun, jup = system.body("Sun"), system.body("Jupiter")
    rj = np.array([5.2 * nbody.AU, 0.0, 0.0])
    vj = np.array([0.0, math.sqrt(sun.mu / rj[0]), 0.0])
    bodies = [principia_cfg.PrincipiaBody("Sun", sun.mu, 0, math.pi / 2, None, 0.0, np.zeros(3), np.zeros(3)),
              principia_cfg.PrincipiaBody("Jupiter", jup.mu, 0, math.pi / 2, jup.reference_radius, jup.j2, rj, vj)]
    moons = [("Io", system.body("Io").mu, 4.217e8, 0.3), ("Europa", system.body("Europa").mu, 6.709e8, 2.0)]
    if minor:
        moons.append(("Amalthea", 1.388e8, 1.82e8, 4.0))
    for name, mu_moon, a, phase in moons:
        r = a * np.array([math.cos(phase), math.sin(phase), 0.0])
        v = math.sqrt(jup.mu / a) * np.array([-math.sin(phase), math.cos(phase), 0.0])
        bodies.append(principia_cfg.PrincipiaBody(name, mu_moon, 0, math.pi / 2, None, 0.0, rj + r, vj + v))
    return principia_cfg.PrincipiaSystem(bodies, 0.0, system.source,
                                         "test-jupiter-moons" + ("-amalthea" if minor else ""))


def _flyby(s):
    """(system, full model, cheap model, start Snapshot T_PE days before a Jupiter flyby at RP, flyby Aim) in ``s``:
    the start state is the flyby flown backwards in the full model; the cheap model with the cruise merged and, when
    ``s`` has minor moons, the rest with them merged."""
    from hermes.nbody import shooting as sh
    model = nbody.Model(s)
    bodies = model.initial_bodies()
    planets = nbody.Model(s, n_particles=0)
    planets.set_state(0.0, bodies)
    planets.propagate(T_PE)
    rj, vj = planets.body(1)
    mu = s.bodies[1].mu
    r_pe = np.array([0.0, -RP, 0.0])
    v_pe = np.array([math.sqrt(6000.0**2 + 2 * mu / RP), 0.0, 0.0])
    ref = nbody.Model(s, 1)
    ref.set_state(T_PE, planets.bodies_state(), [(rj + r_pe, vj + v_pe)])
    ref.propagate(0.0)
    start = sh.Snapshot(0.0, bodies, *ref.particle(0), 1000.0)
    aim = sh.Aim("flyby", T_PE, 1, "jupiter", mu, RP, np.cross(r_pe, v_pe) / np.linalg.norm(np.cross(r_pe, v_pe)),
                 s.bodies[1].pole, number=1)
    eph = nbody.Ephemeris(SimpleNamespace(system=s), 0.0, T_PE + 60.0, initial=bodies)
    cheap = nbody.CruiseModel(model, eph, nbody.cruise_reduction(s), nbody.minor_reduction(s))
    return s, model, cheap, start, aim


@pytest.fixture(scope="module")
def flyby(system):
    return _flyby(jupiter_system(system))


@pytest.fixture(scope="module")
def minor_flyby(system):
    return _flyby(jupiter_system(system, minor=True))


def test_cruise_reduction(system):
    """The cheap model merges every moon system, but only a planet with fast moons makes it worth it."""
    s = jupiter_system(system)
    assert nbody.cruise_reduction(s).merged == ["Jupiter"]
    earth = principia_cfg.PrincipiaSystem([s.bodies[0], system.body("Earth"), system.body("Moon")], 0.0,
                                          system.source, "test-earth-moon")
    assert nbody.cruise_reduction(earth) is None


def test_cruise_stretches_only_with_fast_moons(system, monkeypatch):
    """Multiple shooting merges the moon systems on the cruise stretches of its arcs only when a planet with fast
    moons stays in the flight model and the nodes leave room for a stretch: a Sun + Earth + Moon system or a short
    flight keeps the plain problem."""
    from hermes.nbody import multishoot as ms
    from hermes.nbody.multishoot import optimization as opt

    class Stop(Exception):
        pass

    calls = []

    def fake_problem(*args, **kwargs):
        calls.append(kwargs["cruise"])
        raise Stop

    monkeypatch.setattr(opt, "Problem", fake_problem)

    def run(s, merged_cruise=True, days=100.0):
        calls.clear()
        said = []
        cfg = mission_config(nbody_merged_cruise=merged_cruise, nbody_threads=0)
        setup = SimpleNamespace(udp=SimpleNamespace(config=cfg, include_departure_burn=True), system=s, model=None,
                                burns=None, say=said.append, stop=None, any_stop=None, cheap=None)
        nodes = [ms.Node("escape", 0.0), ms.Node("arrival", days)]
        with pytest.raises(Stop):
            opt.optimize_and_polish(setup, None, 0.0, None, nodes, 1e4, None, "")
        return calls[0], said

    earth = principia_cfg.PrincipiaSystem([system.body("Sun"), system.body("Earth"), system.body("Moon")], 0.0,
                                          system.source, "test-earth-moon")
    assert run(earth) == (None, [])
    cruise, said = run(jupiter_system(system))
    assert cruise.merged == ["Jupiter"] and len(said) == 1
    assert run(jupiter_system(system), days=40.0) == (None, [])
    assert run(jupiter_system(system), merged_cruise=False) == (None, [])
    # Minor moons: merged into their planet in every arc, and the cruise stretches merge that system.
    cruise, said = run(jupiter_system(system, minor=True))
    assert cruise.merged == ["Jupiter"] and len(cruise.full.bodies) == 4 and len(said) == 2


def test_ephemeris_states(flyby):
    """Body states from the ephemeris nodes agree with one pass of the model from the start (up to the integration
    noise of the other step sequence: Io's velocity differs by 4e-10 of the unit after 150 days)."""
    s, model, cheap, start, aim = flyby
    times = [0.5, 0.75, 3.0, 47.1, 47.2, 150.0]
    one = nbody.Model(s, n_particles=0)
    direct = one.bodies_at(0.0, start.bodies, times)
    assert np.allclose(cheap.eph.states_at(times, one), direct, rtol=0, atol=1e-8)
    assert cheap.eph.covers(0.0, 180.0) and not cheap.eph.covers(-1.0, 10.0)
    assert np.allclose(cheap.bodies_at(0.0, start.bodies, times), direct, rtol=0, atol=1e-8)


def test_cruise_propagation(flyby):
    """A propagation flies its cruise stretch (20 days after the start to 20 days before its end) in the merged
    model and ends in the full one close to the full model's flight; a short one stays in the full model."""
    s, model, cheap, start, aim = flyby
    cheap.encounters = [start.t, aim.t]
    assert cheap.stretch(start.t, 80.0) == (20.0, 60.0)
    assert cheap.stretch(start.t, 45.0) is None and cheap.stretch(30.0, 10.0) is None
    track = []
    cheap.set_state(start.t, start.bodies, [(start.r, start.v)])
    cheap.propagate(80.0, record=track)
    assert cheap.far.time == pytest.approx(60.0) and cheap.time == pytest.approx(80.0)
    r_cheap = cheap.particle(0)[0]
    model.set_state(start.t, start.bodies, [(start.r, start.v)])
    model.propagate(80.0)
    assert np.linalg.norm(r_cheap - model.particle(0)[0]) < 5e3
    assert cheap.body(2)[0] == pytest.approx(model.body(2)[0], abs=1.0)    # Io from the ephemeris
    assert track[0][0] < 20.0 < 60.0 < track[-1][0] and all(a[0] < b[0] for a, b in zip(track, track[1:]))


def test_given_cruise_stretches(flyby):
    """With the stretches given (``cruise``: the arcs of multiple shooting) a propagation flies the part of each
    that lies on its way in the merged model, forward and back in time, and ``probe_acceleration`` answers from the
    equations that fly at the time asked for."""
    s, model, _, start, aim = flyby
    red = nbody.cruise_reduction(s)
    eph = nbody.Ephemeris(SimpleNamespace(system=s), 0.0, T_PE + 60.0, initial=start.bodies)
    cheap = nbody.CruiseModel(nbody.flight_model(s, 1), eph, red)
    cheap.cruise = [(90.0, 100.0), (20.0, 60.0)]
    assert cheap.stretches(0.0, 80.0) == [(20.0, 60.0)]
    assert cheap.stretches(30.0, 50.0) == [(30.0, 50.0)] and cheap.stretches(50.0, 30.0) == [(50.0, 30.0)]
    assert cheap.stretches(110.0, 10.0) == [(100.0, 90.0), (60.0, 20.0)]
    assert cheap.stretches(0.0, 20.0) == [] and cheap.stretches(60.0, 90.0) == []
    assert cheap.stretches(170.0, 190.0) == []      # beyond the ephemeris

    full, far, planets = nbody.Model(s, 1), nbody.Model(red.system, 1), nbody.Model(s, 0)
    model.set_state(start.t, start.bodies, [(start.r, start.v)])
    model.propagate(80.0)
    end = model.particle(0)
    # (start time, state, end time, where the model changes): forward into the stretch, back through all of it
    for t0, state, t1, change in ((start.t, (start.r, start.v), 50.0, 20.0), (80.0, end, 10.0, 60.0)):
        bodies = eph.state(t0, planets)
        cheap.set_state(t0, bodies, [state])
        assert cheap.propagate(t1) is False
        assert cheap.time == pytest.approx(t1)
        full.set_state(t0, bodies, [state])
        full.propagate(change)
        far.set_state(change, red.state(full.bodies_state()), [full.particle(0)])
        far.propagate(max(t1, 20.0))
        if t1 < 20.0:
            full.set_state(20.0, eph.state(20.0, planets), [far.particle(0)])
            full.propagate(t1)
        by_hand = (full if t1 < 20.0 else far).particle(0)
        assert np.allclose(cheap.particle(0)[0], by_hand[0], rtol=0, atol=1e-2)
        assert np.allclose(cheap.particle(0)[1], by_hand[1], rtol=0, atol=1e-8)
        assert cheap.body(2)[0] == pytest.approx(eph.state(t1, planets)[12:15] * nbody.AU, abs=1.0)    # Io
        model.set_state(t0, bodies, [state])
        model.propagate(t1)
        assert 1e-3 < np.linalg.norm(cheap.particle(0)[0] - model.particle(0)[0]) < 5e3

    r = np.asarray(start.r)
    for t, merged in ((10.0, False), (20.0, True), (40.0, True), (60.0, True), (70.0, False), (95.0, True)):
        bodies = eph.state(t, planets)
        a = cheap.probe_acceleration(bodies, r, t)
        expected = far.probe_acceleration(red.state(bodies), r, t) if merged else full.probe_acceleration(bodies, r, t)
        assert np.array_equal(a, expected)
    cheap.cruise = None
    bodies = eph.state(40.0, planets)
    assert np.array_equal(cheap.probe_acceleration(bodies, r, 40.0), full.probe_acceleration(bodies, r, 40.0))


def test_fly_finishes_in_full_model(flyby, monkeypatch):
    """A correction solved in the cheap model and finished in the full one lands on the full model's solution; the
    finish flies the probe alone (``shooting.finish_in_full``) and the encounter is read from that flight."""
    from hermes.i18n import tr
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import core
    s, model, cheap, start, aim = flyby
    kick = np.array([0.5, -0.3, 0.2])
    base = sh.Snapshot(start.t, start.bodies, start.r, start.v + kick, start.m)
    udp = fake_udp(min_tcm_dv_ms=0.0)
    udp.names = ["jupiter", "jupiter"]

    def steps():
        name = {"key": "dsm", "n": 1, "leg": 1, "from": "jupiter", "to": "jupiter"}
        return [sh.Step("dsm", name, 0.0, "sun", np.zeros(3), 0.0, aim, 0)]

    log, flown = [], []
    real_evaluate = core.evaluate

    def evaluate(m, *args, **kwargs):
        flown.append((type(m).__name__, m.K))
        return real_evaluate(m, *args, **kwargs)

    full = sh.fly(model, base, steps(), udp)
    monkeypatch.setattr(core, "evaluate", evaluate)
    fast = sh.fly(model, base, steps(), udp, on_message=log.append, cheap=cheap)
    monkeypatch.undo()
    assert full.converged and fast.converged
    # The iterations fly the cheap model with the ±δ particles; the full model flies the probe alone, once (the
    # cheap model's solution hits in it), and stands where that flight ended.
    assert ("CruiseModel", 7) in flown and [f for f in flown if f[0] == "Model"] == [("Model", 1)]
    assert not any(tr("nbody.label_probe_alone_missed", label="@").split("@")[1] in line for line in log)
    one = model.coast_model()
    assert model.time == one.time and np.array_equal(model.bodies_state(), one.bodies_state())
    assert all(np.array_equal(np.concatenate(model.particle(k)), np.concatenate(one.particle(0))) for k in range(7))
    assert fast.encounters[0].t_pe == model.time
    assert fast.encounters[0].rp == float(np.linalg.norm(one.relative(1)[0]))
    assert fast.maneuvers[0].dv == pytest.approx(-kick, abs=2e-3)
    assert fast.maneuvers[0].dv == pytest.approx(full.maneuvers[0].dv, abs=1e-3)
    assert fast.encounters[0].rp == pytest.approx(RP, abs=1e3)
    assert fast.encounters[0].t_pe == pytest.approx(full.encounters[0].t_pe, abs=1e-5)
    assert cheap.far.time > 0.0                    # the iterations flew the cruise merged


def _heavy_flyby(system, factor):
    """``_flyby`` with Io and Europa ``factor`` times heavier: the cruise with them merged into the barycentre then
    ends kilometers away from the full model's flight, as on a real flight of several years (Cassini 1997 in Sol)."""
    from dataclasses import replace
    s = jupiter_system(system)
    bodies = [replace(b, mu=b.mu * factor) if b.name in ("Io", "Europa") else b for b in s.bodies]
    return _flyby(replace(s, bodies=bodies, fingerprint=f"{s.fingerprint}-heavy-{factor:g}"))


@pytest.mark.parametrize("factor, particles", [(100.0, [1, 1]), (1000.0, [1, 1, 7, 7, 7])])
def test_full_model_finish_newton_step_and_fallback(system, monkeypatch, factor, particles):
    """A cheap-model solution that misses in the full model. By 1.9 km (moons x 100): the probe alone takes one
    Newton step with the cheap model's Jacobian and hits. By 12 000 km (moons x 1000, outside the linear range): the
    step leaves 28 km, and the maneuver is finished with the ±δ particles from the cheap model's solution as before
    this path existed. Both flights end on the full model's own solution."""
    from hermes.i18n import tr
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import core
    from hermes.report.labels import maneuver_name
    s, model, cheap, start, aim = _heavy_flyby(system, factor)
    kick = np.array([0.5, -0.3, 0.2])
    base = sh.Snapshot(start.t, start.bodies, start.r, start.v + kick, start.m)
    udp = fake_udp(min_tcm_dv_ms=0.0)
    udp.names = ["jupiter", "jupiter"]

    def steps():
        name = {"key": "dsm", "n": 1, "leg": 1, "from": "jupiter", "to": "jupiter"}
        return [sh.Step("dsm", name, 0.0, "sun", np.zeros(3), 0.0, aim, 0)]

    log, flown = [], []
    real_evaluate = core.evaluate

    def evaluate(m, *args, **kwargs):
        out = real_evaluate(m, *args, **kwargs)
        if type(m).__name__ == "Model":
            flown.append((m.K, float(np.max(np.abs(out.res[0])))))
        return out

    full = sh.fly(model, base, steps(), udp)
    monkeypatch.setattr(core, "evaluate", evaluate)
    fast = sh.fly(model, base, steps(), udp, on_message=log.append, cheap=cheap)
    monkeypatch.undo()
    assert full.converged and fast.converged
    assert [K for K, _ in flown] == particles
    assert flown[0][1] > core.TOLERANCE and fast.maneuvers[0].miss == flown[-1][1] < core.TOLERANCE
    assert fast.maneuvers[0].dv == pytest.approx(full.maneuvers[0].dv, abs=1e-5)
    assert fast.encounters[0].t_pe == pytest.approx(full.encounters[0].t_pe, abs=1e-7)
    assert fast.encounters[0].rp == pytest.approx(full.encounters[0].rp, abs=20.0)
    # The log: the step of the probe alone under the full-model label, and the note only before the ±δ particles.
    label = tr("nbody.label_full_model", label=maneuver_name(steps()[0].name))
    note = tr("nbody.label_probe_alone_missed", label=label)
    assert log.count(f"{label}:") == (2 if len(particles) > 2 else 1) and (note in log) == (len(particles) > 2)


def test_evaluate_probe_alone(flyby):
    """``evaluate`` in the one-particle model flies the probe alone to the same miss as the probe among its ±δ
    particles (one row, no derivatives), and ``Model.take_state`` puts the full model where that flight ended."""
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import core
    s, model, cheap, start, aim = flyby
    dv = np.array([0.01, -0.02, 0.005])
    seven = sh.evaluate(model, start, dv, aim)
    t_seven, r_seven = model.time, model.relative(1)[0]
    one = model.coast_model()
    alone = sh.evaluate(one, start, dv, aim)
    assert seven.res.shape == (7, 3) and alone.res.shape == (1, 3) and seven.hit and alone.hit
    assert np.max(np.abs(seven.res[0])) > 2 * core.TOLERANCE           # a miss worth comparing
    # The B-plane miss agrees to round-off; the periapsis time only to about 1 ms (here x 6 km/s), the resolution
    # of ``hyperbola``'s time from the periapsis at the periapsis itself.
    assert alone.res[0][:2] == pytest.approx(seven.res[0][:2], abs=1e-2)
    assert alone.res[0][2] == pytest.approx(seven.res[0][2], abs=30.0)
    assert core.jacobian(seven.res) is not None and core.jacobian(alone.res) is None
    model.set_state(0.0, model.initial_bodies(), [(start.r, start.v)])
    model.take_state(one)
    assert model.time == one.time and model.time == pytest.approx(t_seven, abs=1e-9)
    assert np.array_equal(model.bodies_state(), one.bodies_state())
    for k in range(model.K):
        assert all(np.array_equal(a, b) for a, b in zip(model.particle(k), one.particle(0)))
    assert model.relative(1)[0] == pytest.approx(r_seven, abs=0.1)
    enc_full, enc_one = (core.make_encounter(m, aim, True, 0.0, True) for m in (model, one))
    assert (enc_full.t_pe, enc_full.rp, enc_full.vinf) == (enc_one.t_pe, enc_one.rp, enc_one.vinf)


def test_ephemeris_positions(flyby):
    """Interpolated body positions agree with the integrated ones within the error bound; the bound is tight for
    Jupiter and infinite for Io, which two-day steps do not follow."""
    s, model, cheap, start, aim = flyby
    eph = cheap.eph
    times = np.array([0.5, 3.3, 47.1, 101.9, 150.0])
    exact = eph.states_at(times, nbody.Model(s, n_particles=0)).reshape(len(times), -1, 6)[:, :, :3]
    err = np.linalg.norm(eph.positions(times) - exact, axis=2).max(axis=0)
    bound = eph.position_error()
    assert np.all(err <= bound + 1e-12)
    assert bound[1] * nbody.AU < 2e5 and np.isinf(bound[2])


class _TableCache:
    """A body cache with the samples of a library table (``LibraryCache.nodes``): the motion of the flyby system
    every 2 days from 0; reading ``state`` fails unless ``readable``."""

    def __init__(self, s, bodies, readable=False):
        self.system = s
        self.bodies = bodies
        self.readable = readable
        self.asked = []

    def nodes(self, t0, t1, on_message=None, stop=None, on_progress=None):
        self.asked.append((t0, t1))
        times = 2.0 * np.arange(math.floor(t0 / 2.0), math.ceil(t1 / 2.0) + 1)
        return times, nbody.Model(self.system, n_particles=0).bodies_at(0.0, self.bodies, times)

    def state(self, t, model=None, on_message=None, stop=None):
        assert self.readable and t == 0.0
        return self.bodies.copy()


def test_ephemeris_takes_the_table_nodes(flyby, monkeypatch):
    """With a cache offering nodes at its step the ephemeris takes them: no integration over the interval (not even
    the bodies-only model is built), its start snapped to the node at or before t0, and a state between the nodes
    integrated from the node before."""
    s, _, _, start, _ = flyby
    one = nbody.Model(s, n_particles=0)
    cache = _TableCache(s, start.bodies)

    def no_model(*args, **kwargs):
        raise AssertionError("model built")
    monkeypatch.setattr("hermes.nbody.model.model_for", no_model)
    eph = nbody.Ephemeris(cache, 3.3, 20.5)
    monkeypatch.undo()
    assert cache.asked == [(3.3, 20.5)]
    assert eph.t0 == 2.0 and eph.step == 2.0 and eph.t1 == 22.0 and len(eph.states) == 11
    assert eph.covers(3.3, 20.5) and eph.covers(2.0, 22.0) and not eph.covers(1.9, 10.0)
    times, states = cache.nodes(2.0, 22.0)
    np.testing.assert_array_equal(np.asarray(eph.states), states)
    np.testing.assert_array_equal(eph.state(6.0, one), states[2])
    np.testing.assert_allclose(eph.state(7.1, one), one.bodies_at(6.0, states[2], [7.1])[0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(eph.states_at([7.1, 7.5], one), one.bodies_at(6.0, states[2], [7.1, 7.5]))
    assert eph._day == DAY / one.T                     # model time units per day (``positions``)
    times = np.array([7.1, 13.9])
    exact = eph.states_at(times, one).reshape(len(times), -1, 6)[:, :, :3]
    err = np.linalg.norm(eph.positions(times) - exact, axis=2).max(axis=0)
    assert np.all(err <= eph.position_error() + 1e-12) and err[0] * nbody.AU < 1.0


def test_ephemeris_integrates_without_table_nodes(flyby):
    """A body state given (a resume from the game), another step and a cache without nodes (Hermes' port) or whose
    nodes are None (``ReducedCache`` of it) keep the integration from the state at t0."""
    s, _, _, start, _ = flyby
    one = nbody.Model(s, n_particles=0)
    direct = one.bodies_at(0.0, start.bodies, [1.0, 2.0, 6.0])
    given = _TableCache(s, start.bodies)
    other_step = _TableCache(s, start.bodies, readable=True)
    no_nodes = SimpleNamespace(system=s, state=_TableCache(s, start.bodies, readable=True).state)
    none = SimpleNamespace(system=s, state=no_nodes.state, nodes=lambda *args, **kwargs: None)
    for cache, kwargs in ((given, {"initial": start.bodies}), (other_step, {"step": 1.0}), (no_nodes, {}),
                          (none, {})):
        eph = nbody.Ephemeris(cache, 0.0, 6.0, **kwargs)
        assert eph.t0 == 0.0
        step = kwargs.get("step", 2.0)
        assert eph.step == step and eph.t1 == 6.0
        np.testing.assert_allclose(eph.states[round(2.0 / step)], direct[1], rtol=0, atol=1e-9)
        np.testing.assert_allclose(eph.states[-1], direct[2], rtol=0, atol=1e-9)
    assert given.asked == [] and other_step.asked == [(0.0, 6.0)]


def test_reduced_cache_nodes(flyby):
    """``ReducedCache.nodes``: the inner cache's nodes in the reduced model, None without them."""
    s, _, _, start, _ = flyby
    red = nbody.cruise_reduction(s)
    inner = _TableCache(s, start.bodies)
    times, states = nbody.ReducedCache(inner, red).nodes(3.3, 8.0)
    want_t, want = inner.nodes(3.3, 8.0)
    np.testing.assert_array_equal(times, want_t)
    assert states.shape == (len(want_t), 6 * len(red.system.bodies))
    for x, full in zip(states, want):
        np.testing.assert_array_equal(x, red.state(full))
    eph = nbody.Ephemeris(nbody.ReducedCache(inner, red), 3.3, 8.0)
    assert eph.t0 == 2.0 and len(eph.states[0]) == 6 * len(red.system.bodies)
    port = nbody.ReducedCache(SimpleNamespace(system=s, state=inner.state), red)
    assert port.nodes(3.3, 8.0) is None


def test_move_with_one_particle(flyby):
    """A free flight (``shooting.move``) runs in the one-particle model and lands where the full one does."""
    from hermes.nbody import shooting as sh
    s, model, cheap, start, aim = flyby
    one = sh.move(model, start, 80.0)
    assert model.coast_model().K == 1 and model.coast_model() is model.coast_model()
    model.set_state(start.t, start.bodies, [(start.r, start.v)])
    model.propagate(80.0)
    assert np.allclose(one.r, model.particle(0)[0], rtol=0, atol=1e-3)
    assert np.allclose(one.bodies, model.bodies_state(), rtol=0, atol=1e-15)
    assert cheap.coast_model() is cheap


def test_minor_moons(system):
    """Minor moons of the giant planets merge into them for the iterations; RSS has none, so its flights do not
    change."""
    assert nbody.minor_moons(system) == {} and nbody.minor_reduction(system) is None
    for names in (["earth", "jupiter", "saturn"], ["earth", "uranus", "neptune"]):
        red = nbody.mission_system(system, names)
        assert nbody.minor_reduction(red.system) is None
    s = jupiter_system(system, minor=True)
    red = nbody.minor_reduction(s)
    assert red.minor == ["Amalthea"] and red.merged == [] and len(red.system.bodies) == len(s.bodies) - 1
    jupiter = red.system.body("Jupiter")
    assert jupiter.mu == pytest.approx(s.body("Jupiter").mu + s.body("Amalthea").mu)
    assert jupiter.j2 == s.body("Jupiter").j2
    # With the whole system merged (Jupiter not in the sequence) Amalthea goes into the barycentre with the rest.
    whole = nbody.Reduction(s, keep=[])
    assert whole.merged == ["Jupiter"] and whole.minor == [] and len(whole.system.bodies) == 2


def test_minor_moons_near_planet(minor_flyby):
    """With a minor moon the stretches near the planet fly in the model without it - the periapsis stop too - and
    end in the full model close to its own flight; a flyby solved there and finished in the full model lands on
    the full model's solution."""
    from hermes.nbody import shooting as sh
    s, model, cheap, start, aim = minor_flyby
    assert cheap.near is not None and cheap.near.N == model.N - 1
    cheap.encounters = [start.t, aim.t]
    cheap.set_state(start.t, start.bodies, [(start.r, start.v)])
    assert cheap.propagate(aim.t + 5.0, periapsis_of=1)
    assert cheap.near.time == pytest.approx(cheap.time) and cheap.time == pytest.approx(aim.t, abs=1e-3)
    r_cheap = cheap.particle(0)[0]
    model.set_state(start.t, start.bodies, [(start.r, start.v)])
    assert model.propagate(aim.t + 5.0, periapsis_of=1)
    assert np.linalg.norm(r_cheap - model.particle(0)[0]) < 5e3
    assert cheap.body(4)[0] == pytest.approx(model.body(4)[0], abs=1.0)    # Amalthea back from the ephemeris

    kick = np.array([0.5, -0.3, 0.2])
    base = sh.Snapshot(start.t, start.bodies, start.r, start.v + kick, start.m)
    udp = fake_udp(min_tcm_dv_ms=0.0)
    udp.names = ["jupiter", "jupiter"]
    name = {"key": "dsm", "n": 1, "leg": 1, "from": "jupiter", "to": "jupiter"}
    full = sh.fly(model, base, [sh.Step("dsm", name, 0.0, "sun", np.zeros(3), 0.0, aim, 0)], udp)
    fast = sh.fly(model, base, [sh.Step("dsm", name, 0.0, "sun", np.zeros(3), 0.0, aim, 0)], udp, cheap=cheap)
    assert full.converged and fast.converged
    assert fast.maneuvers[0].dv == pytest.approx(full.maneuvers[0].dv, abs=1e-3)
    assert fast.encounters[0].t_pe == pytest.approx(full.encounters[0].t_pe, abs=1e-5)
