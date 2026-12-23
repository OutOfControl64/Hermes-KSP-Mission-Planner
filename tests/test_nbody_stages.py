"""The flight model in stages (stages.StageModel): far from the bodies the probe flies in a model without the
harmonics that Principia's damping has brought to zero there, and the flight is the full model's."""

import dataclasses

import numpy as np
import pytest

from hermes import nbody
from hermes.nbody import shooting as sh
from hermes.nbody import stages
from nbody_cases import planet_full, short_mission

T_END = 10.0               # [d] the probe passes Venus after about 4.6 days
V_INF = 5000.0             # [m/s]


def venus_system(system, lo=7.0e6):
    """Sun + Venus with its full field in the Principia physics, the probe expected down to ``lo`` [m] from Venus."""
    s = planet_full(system, "Venus")
    return dataclasses.replace(s, flight=nbody.FlightPhysics((("Venus", lo),), system.numerics.geopotential_tolerance))


def passing(s, offset=(1.5e7, 1.2e7)):
    """Probe 2 million km before Venus on a hyperbola that passes it at about 10 000 km (``offset`` [m] - where its
    asymptote passes the planet): (r, v), barycentric."""
    rb, vb = s.bodies[1].r0, s.bodies[1].v0
    return rb + np.array([-2.0e9, *offset]), vb + np.array([V_INF, 0.0, 0.0])


def particles(r, v, k):
    return [(r, v + np.array([0.0, 0.01 * i, 0.0])) for i in range(k)]


def spy(stage):
    """Records the model changes of ``stage``: [(from, to, clearance of the far model where the state is handed
    over)]."""
    changes, use = [], stage._use

    def logged(i):
        if i != stage.j:
            changes.append((stage.j, i, stage._clearance(0, stage.cur.ta.state)))
        use(i)

    stage._use = logged
    return changes


@pytest.fixture(scope="module")
def venus(system):
    s = venus_system(system)
    return s, nbody.model_for(s, 7), stages.flight_model(s, 7)


def test_far_flight(system):
    """The far system keeps of the harmonics on the probe only the J2 of the mission's giant planets; the radius of a
    body is the reach of what was left out. The old physics has no far system."""
    s = dataclasses.replace(system, flight=nbody.FlightPhysics(
        (("Earth", 6.6e6), ("Jupiter", 1.0e8), ("Venus", 7.0e6)), system.numerics.geopotential_tolerance))
    far, radii = nbody.far_flight(s)
    left = {far.bodies[i].name: [G.label for G in groups] for i, _, groups, _ in nbody.probe_groups(far)}
    assert left == {"Jupiter": ["J2"]}
    full = {s.bodies[i].name: (i, g, groups) for i, g, groups, _ in nbody.probe_groups(s)}
    assert set(radii) == {i for i, _, _ in full.values()}
    i, g, groups = full["Jupiter"]
    assert radii[i] == max(G.outer for G in groups if G.label != "J2") < 4e9      # degrees 3 and 4: 3.2 million km
    for name in ("Earth", "Venus", "Saturn", "Moon"):          # Saturn is not on the route: its J2 goes too
        i, g, groups = full[name]
        assert radii[i] == g.outer == max(G.outer for G in groups)
    assert nbody.far_flight(system) == (None, {})
    assert isinstance(nbody.flight_model(system, 1), nbody.Model)
    only_j2 = dataclasses.replace(system, flight=nbody.FlightPhysics((("Jupiter", 1.0e10),), s.flight.tolerance))
    assert [name for name, _ in only_j2.flight.probe_lo] == ["Jupiter"]
    far, radii = nbody.far_flight(only_j2)
    assert system.index("Jupiter") not in radii and system.index("Saturn") in radii


def test_same_flight_as_full_model(venus):
    """A flight past Venus: the far model up to the reach of its harmonics, the full one inside, the far one again -
    and the end state of the probe, of its +-δ particles and of the bodies is the full model's. The far model alone
    ends kilometers away."""
    s, full, stage = venus
    r, v = passing(s)
    parts = particles(r, v, 7)
    bodies = full.initial_bodies()
    full.set_state(0.0, bodies, parts)
    full.propagate(T_END)
    changes = spy(stage)
    track = []
    stage.set_state(0.0, bodies, parts)
    assert stage.j == 0
    assert stage.propagate(T_END, record=track) is False
    assert [c[:2] for c in changes] == [(0, 1), (1, 0)]
    assert changes[0][2] >= 0.0 and changes[1][2] >= stages.ENTER      # never the far model inside the radius
    assert stage.time == pytest.approx(T_END, abs=1e-12) and stage.j == 0
    for k in range(7):
        assert np.linalg.norm(stage.particle(k)[0] - full.particle(k)[0]) < 1e-3
        assert np.linalg.norm(stage.particle(k)[1] - full.particle(k)[1]) < 1e-9
    assert np.max(np.abs(stage.bodies_state() - full.bodies_state())) * nbody.AU < 1e-3
    assert all(a[0] < b[0] for a, b in zip(track, track[1:])) and track[-1][0] == pytest.approx(T_END)
    far = stage.models[0]
    far.set_state(0.0, bodies, parts)
    far.propagate(T_END)
    assert np.linalg.norm(far.particle(0)[0] - full.particle(0)[0]) > 1e3


def test_step_into_the_radius_is_undone(venus):
    """The far model's step that ends inside the radius is not kept: the full model flies on from the state before
    it, and the track holds no point of that step."""
    s, full, stage = venus
    r, v = passing(s)
    radius = stage.radii[0][1]
    t_in = (2.0e9 - radius) / V_INF / nbody.DAY            # about when the probe reaches the radius
    stage.set_state(0.0, full.initial_bodies(), [(r, v)])
    changes = spy(stage)
    track = []
    stage.propagate(t_in + 0.2, record=track)
    assert [c[:2] for c in changes] == [(0, 1)] and stage.j == 1
    assert all(a[0] < b[0] for a, b in zip(track, track[1:])) and track[-1][0] == pytest.approx(t_in + 0.2)
    assert np.linalg.norm(stage.relative(1)[0]) < 0.9 * radius          # flown on inside, by the full model
    # Back out the way it came: the same models in the other order, and the start state again.
    stage.propagate(0.0)
    assert [c[:2] for c in changes] == [(0, 1), (1, 0)] and stage.j == 0
    assert np.linalg.norm(stage.particle(0)[0] - r) < 1.0


def test_path_between_step_ends(venus):
    """A step whose ends are both beyond the radius but whose path passes inside counts as inside; the bend of the
    path (the change of the relative velocity) brings it closer."""
    s, full, stage = venus
    R = stage.radii[0][1] / nbody.AU

    def rel(x, y, vx=1.0, vy=0.0):
        d = np.zeros((1, 7, 3))
        w = np.zeros((1, 7, 3))
        d[0, :, 0], d[0, :, 1], w[0, :, 0], w[0, :, 1] = x, y, vx, vy
        return d, w

    assert stage._path_clearance(0, rel(-3 * R, 0.5 * R), rel(3 * R, 0.5 * R), 1.0) == pytest.approx(-0.5)
    assert stage._path_clearance(0, rel(-3 * R, 2 * R), rel(3 * R, 2 * R), 1.0) == pytest.approx(1.0)
    assert stage._path_clearance(0, rel(2 * R, 0.0), rel(3 * R, 0.0), 1.0) == pytest.approx(1.0)      # moving away
    bent = stage._path_clearance(0, rel(-3 * R, 2 * R), rel(3 * R, 2 * R, vy=4 * R), 1.0)
    assert bent == pytest.approx(1.0 - 4 / 8)


def test_periapsis_stop_and_state_interface(venus):
    """The periapsis stop works across the models, and the stage model answers as a Model: copies, the one-particle
    version, the state taken from it."""
    s, full, stage = venus
    r, v = passing(s)
    parts = particles(r, v, 7)
    bodies = full.initial_bodies()
    full.set_state(0.0, bodies, parts)
    assert full.propagate(T_END, periapsis_of=1) is True
    stage.set_state(0.0, bodies, parts)
    assert stage.propagate(T_END, periapsis_of=1) is True and stage.j == 1
    assert stage.time == pytest.approx(full.time, abs=1e-9)
    assert np.linalg.norm(stage.relative(1)[0] - full.relative(1)[0]) < 1e-3
    assert stage.system is s and stage.K == 7 and stage.N == 2
    one = stage.coast_model()
    assert isinstance(one, nbody.StageModel) and one.K == 1 and stage.coast_model() is one
    assert one.coast_model() is one
    one.set_state(0.0, bodies, [(r, v)])
    one.propagate(1.0)
    stage.take_state(one)
    assert stage.j == 0 and stage.time == pytest.approx(1.0)
    assert all(np.array_equal(stage.particle(k)[0], one.particle(0)[0]) for k in range(7))
    side = stage.side_model()
    assert side is stage.side_model() and side is not stage and side.models[0] is not stage.models[0]
    side.set_state(0.0, bodies, parts)
    assert stage.time == pytest.approx(1.0)                 # the copy has its own state
    inside = (s.bodies[1].r0 + np.array([1.0e8, 0.0, 0.0]), s.bodies[1].v0 + np.array([0.0, 3000.0, 0.0]))
    stage.set_state(0.0, bodies, [inside])
    assert stage.j == 1
    a = stage.probe_acceleration(bodies, inside[0], 0.0)
    assert a == pytest.approx(full.probe_acceleration(bodies, inside[0], 0.0), rel=1e-14)


def test_newton_through_the_stages(venus):
    """A flyby solved in the stage model: the same Δv, miss and derivatives as in the full model."""
    s, full, stage = venus
    r, v = passing(s)
    bodies = full.initial_bodies()
    dv = np.array([1.0, -3.0, 2.0])
    full.set_state(0.0, bodies, [(r, v + dv)])
    assert full.propagate(T_END, periapsis_of=1)
    rp, vp = full.relative(1)
    aim = sh.Aim("flyby", full.time, 1, "venus", s.bodies[1].mu, float(np.linalg.norm(rp)),
                 np.cross(rp, vp) / np.linalg.norm(np.cross(rp, vp)), s.bodies[1].pole, number=1)
    start = sh.Snapshot(0.0, bodies, r, v, 1000.0)
    a = sh.solve(full, start, np.zeros(3), aim)
    b = sh.solve(stage, start, np.zeros(3), aim)
    assert a.ok and b.ok and a.hit and b.hit
    assert a.dv == pytest.approx(dv, abs=0.01)
    assert b.dv == pytest.approx(a.dv, abs=1e-9)
    assert b.miss == pytest.approx(a.miss, abs=1e-3)
    assert b.jac == pytest.approx(a.jac, rel=1e-9)


def test_flight_setup_models(system):
    """The Principia physics flies the stage model, with the departure planet's harmonics down to the parking orbit
    in its full model; a system without FlightPhysics (the bodies alone) keeps one Model."""
    from hermes.nbody import run
    from hermes.nbody.shooting import build_steps

    msgs = []
    udp, traj = short_mission()
    s, _, _ = run.reduce_for_flight(system, None, udp.names, udp.config, msgs.append)
    steps, _, r_rel, _ = build_steps(udp, traj, s, udp.config.tcm_delay_days)
    r_park = float(np.linalg.norm(r_rel))
    s = nbody.principia_flight(udp, s, steps, msgs.append, extra={"Earth": nbody.NEAR_LO * r_park})
    setup = run.flight_setup(udp, s, None, None, msgs.append, None, None)
    assert isinstance(setup.model, nbody.StageModel)
    earth = next(groups for i, _, groups, _ in nbody.probe_groups(setup.model.system) if s.bodies[i].name == "Earth")
    assert max(G.degree for G in earth) == 10
    assert nbody.probe_groups(setup.model.models[0].system) == []        # no giant planet on the route
    assert setup.model.radii[0][s.index("Earth")] == pytest.approx(4.4666e9, rel=1e-3)
    assert len(setup.model.models) == 5 == len(setup.model.systems)    # far, Earth, Venus, Mercury, full
    assert "Wenus 270 280 km" in msgs[-2] and "Jowisz" in msgs[-2]
    assert "Ziemia, Wenus, Merkury" in msgs[-1]
    assert isinstance(run.flight_setup(udp, system, None, None, msgs.append, None, None).model, nbody.Model)


@pytest.fixture(scope="module")
def short(system):
    """The flight system of the short mission (Earth -> Venus -> Mercury -> Mercury) from its parking orbit, as
    ``run_nbody`` builds it: (system, parking orbit radius [m], escape impulse [m/s])."""
    from hermes.nbody import run
    from hermes.nbody.shooting import build_steps

    udp, traj = short_mission()
    s, _, _ = run.reduce_for_flight(system, None, udp.names, udp.config, lambda _: None)
    steps, _, r_rel, _ = build_steps(udp, traj, s, udp.config.tcm_delay_days)
    r_park = float(np.linalg.norm(r_rel))
    s = nbody.principia_flight(udp, s, steps, lambda _: None, extra={"Earth": nbody.NEAR_LO * r_park})
    return s, r_park, float(np.linalg.norm(steps[0].guess))


def level_of(stage, s, name):
    """Index of the near level of planet ``name`` in ``stage``: the one without the planet's radius."""
    i = s.index(name)
    return next(j for j, r in enumerate(stage.radii[:-1]) if j and i not in r)


def test_near_flights(short, system):
    """One near system per planet of the route, with that planet's full field and its moons'; its radii are the
    far radii without the planet's system. A planet whose near system would be the far one is left out, and the old
    physics has none."""
    s, _, _ = short
    far, far_radii = nbody.far_flight(s)
    near = nbody.near_flights(s)
    assert nbody.near_planets(s) == ["Earth", "Venus", "Mercury"]
    earth, moon = s.index("Earth"), s.index("Moon")
    assert len(near) == 3
    for (ns, radii), members in zip(near, ({earth, moon}, {s.index("Venus")}, {s.index("Mercury")})):
        assert radii == {i: r for i, r in far_radii.items() if i not in members}
        acting = {ns.bodies[i].name: groups for i, _, groups, _ in nbody.probe_groups(ns)}
        full = {s.bodies[i].name: groups for i, _, groups, _ in nbody.probe_groups(s)}
        assert set(acting) == {s.bodies[i].name for i in members}
        assert all(acting[n] == full[n] for n in acting)            # the full field of the planet and its moons
    assert far_radii[earth] == pytest.approx(4.4666e9, rel=1e-3) and far_radii[moon] < 1e9
    # Pluto in RSS has no harmonics: its near system would be the far one.
    pluto = dataclasses.replace(s, flight=s.flight.with_lo({"Pluto": 1.0e6}))
    assert nbody.near_planets(pluto) == ["Earth", "Venus", "Mercury"]
    assert nbody.near_flights(system) == []
    venus = venus_system(system)                                      # near Venus = the full system
    assert nbody.near_flights(venus) == [] and len(stages.flight_model(venus, 1).models) == 2


def steps_by_level(stage):
    """Counts the integrator steps each level of ``stage`` flies: {level: steps}, also of the levels built later."""
    counts = {}

    def count(j, m):
        def advance(t_end, periapsis_of=None, record=None, stop=None, watch=None):
            def counted(ta):
                counts[j] = counts.get(j, 0) + 1
                return watch(ta)
            return type(m).advance(m, t_end, periapsis_of, record, stop, counted)
        m.advance = advance

    for j, m in enumerate(stage.models):
        if m is not None:
            count(j, m)
    build = stage.level

    def level(i):
        new = stage.models[i] is None
        m = build(i)
        if new:
            count(i, m)
        return m

    stage.level = level
    return counts


def builds(monkeypatch):
    """Records the models the stage models take from ``model.model_for`` from now on: [(system, particles)]."""
    built, model_for = [], stages.model_for

    def counted(system, n_particles, **kw):
        built.append((system, n_particles))
        return model_for(system, n_particles, **kw)

    monkeypatch.setattr(stages, "model_for", counted)
    return built


def test_escape_flies_near_earth_level(short):
    """20 days of escape from the parking orbit: the stage model ends bit-identical to the full model alone, and
    the full level never flies (the near-Earth level inside Earth's radii, the far one beyond them) nor is built."""
    s, r_park, dv = short
    full = nbody.model_for(s, 7)
    stage = stages.flight_model(s, 7)
    assert [m is not None for m in stage.models] == [True, False, False, False, False]     # only the far level
    bodies = full.initial_bodies()
    earth = s.index("Earth")
    rb, vb = full.body_rv(bodies, earth)
    r = np.array([r_park, 0.0, 0.0])
    v = np.array([0.0, np.sqrt(s.bodies[earth].mu / r_park) + dv, 0.0])
    parts = [(rb + r, vb + v + np.array([0.01 * k, 0.0, 0.0])) for k in range(7)]
    full.set_state(0.0, bodies, parts)
    full.propagate(20.0)
    counts = steps_by_level(stage)
    changes = spy(stage)
    stage.set_state(0.0, bodies, parts)
    near_earth = level_of(stage, s, "Earth")
    assert stage.j == near_earth
    stage.propagate(20.0)
    assert np.array_equal(stage.cur.ta.state, full.ta.state) and stage.time == full.time
    assert [c[:2] for c in changes] == [(0, near_earth), (near_earth, 0)]          # set_state, then beyond Earth
    assert set(counts) == {near_earth, 0} and len(stage.models) - 1 not in counts
    assert [j for j, m in enumerate(stage.models) if m is not None] == [0, near_earth]


def test_levels_built_on_first_use(short, monkeypatch):
    """A level is built when it first flies, once: flown out of it and into it again, it is the same model. A copy
    keeps the levels not built unbuilt and builds its own; the one-particle version builds its far level only."""
    s, _, _ = short
    built = builds(monkeypatch)
    stage = stages.flight_model(s, 1)
    assert built == [(stage.systems[0], 1)]
    near_venus = level_of(stage, s, "Venus")
    venus = s.index("Venus")
    bodies = nbody.model_for(s, 1).initial_bodies()
    rb, vb = s.bodies[venus].r0, s.bodies[venus].v0
    r, v = rb + np.array([-2.0e9, 1.5e7, 1.2e7]), vb + np.array([V_INF, 0.0, 0.0])
    copy = stage.copy()                     # before any flight: the far level only
    assert copy.models[0] is not stage.models[0] and copy.models[1:] == [None] * 4
    stage.set_state(0.0, bodies, [(r, v)])
    stage.propagate(T_END)
    model = stage.models[near_venus]
    assert model is not None and built[1:] == [(stage.systems[near_venus], 1)]
    assert [j for j, m in enumerate(stage.models) if m is not None] == [0, near_venus]
    stage.propagate(0.0)                    # back past Venus: no new build
    assert stage.models[near_venus] is model and len(built) == 2 and stage.level(near_venus) is model
    flown = stage.copy()
    assert flown.j == stage.j and np.array_equal(flown.cur.ta.state, stage.cur.ta.state)
    assert flown.models[near_venus] is not model and [m is None for m in flown.models] == [
        m is None for m in stage.models]
    assert len(built) == 2                  # a copy builds nothing
    copy.set_state(0.0, bodies, [(r, v)])
    copy.propagate(T_END)
    assert copy.models[near_venus] is not model and stage.models[near_venus] is model
    seven = stages.flight_model(s, 7)
    one = seven.coast_model()
    assert one.K == 1 and one.models[0].K == 1 and one.models[1:] == [None] * 4
    assert seven.coast_model() is one


def test_probe_acceleration_and_bodies_without_full_level(short, monkeypatch):
    """``probe_acceleration`` and ``bodies_at`` give the full model's values to the bit without building its
    level."""
    s, r_park, _ = short
    full = nbody.model_for(s, 7)
    built = builds(monkeypatch)
    stage = stages.flight_model(s, 7)
    bodies = full.initial_bodies()
    earth = s.index("Earth")
    rb, _ = full.body_rv(bodies, earth)
    for r in (rb + np.array([r_park, 0.0, 0.0]), rb + np.array([1.0e10, 2.0e9, 0.0])):     # near Earth, far
        assert np.array_equal(stage.probe_acceleration(bodies, r, 0.5), full.probe_acceleration(bodies, r, 0.5))
    times = [0.5, 1.0, 3.0]
    assert np.array_equal(stage.bodies_at(0.0, bodies, times), full.bodies_at(0.0, bodies, times))
    assert stage.models[1:] == [None] * 4
    assert [k for _, k in built] == [7, 0]          # the far level, the bodies without particles


def test_switch_goes_to_the_planet_level(short):
    """From the far level, a step into Venus' radii goes straight to the near-Venus level (not through the
    near-Earth one, the next in the list), and back to the far level beyond them. A level whose step from a state
    was undone is not tried again from it: then the full level flies."""
    s, _, _ = short
    stage = stages.flight_model(s, 1)
    venus = s.index("Venus")
    near_venus = level_of(stage, s, "Venus")
    assert near_venus != 1                                            # Earth's level comes first
    bodies = nbody.model_for(s, 1).initial_bodies()
    rb, vb = s.bodies[venus].r0, s.bodies[venus].v0
    r, v = rb + np.array([-2.0e9, 1.5e7, 1.2e7]), vb + np.array([V_INF, 0.0, 0.0])
    changes = spy(stage)
    stage.set_state(0.0, bodies, [(r, v)])
    assert stage.j == 0
    stage.propagate(T_END)
    assert [c[:2] for c in changes] == [(0, near_venus), (near_venus, 0)]
    # A path into Venus' radii: the near-Venus level qualifies, unless it was tried already.
    radius = stage.radii[0][venus]
    before, after = stage.cur.ta.state.copy(), stage.cur.ta.state.copy()
    p = 6 * (stage.N + np.arange(stage.K))[:, None] + np.arange(3)
    at = 6 * venus + np.arange(3)
    before[p] = before[at] + np.array([3.0 * radius, 0.0, 0.0]) / nbody.AU
    after[p] = after[at] + np.array([0.5 * radius, 0.0, 0.0]) / nbody.AU
    assert stage._entry(0, before, after, 0.0, (0,)) == near_venus
    assert stage._entry(0, before, after, 0.0, (0, near_venus)) == len(stage.models) - 1


# Performance guard (as ``test_flight_principia.PROBE_DECOMPOSITION_MAX``): decomposition entries a probe particle
# adds in the near-Earth level of the short mission, with Earth's and the Moon's fields only: 3076 in 0.42.24 (8313
# in the full model). A larger count means more harmonic groups in the near level - check that they are needed.
NEAR_DECOMPOSITION_MAX = 3150


def test_near_decomposition_size(short):
    """The near-Earth level carries Earth's and the Moon's fields and nothing else (counted, not timed)."""
    from hermes.nbody import model

    s, _, _ = short
    def size(m):           # without the dummy variables of the tape stride (``model.taylor_integrator``): 2 each
        return len(m.ta.decomposition) - 2 * m.pad
    bodies = size(model.Model(s, n_particles=0))
    near, _ = nbody.near_flights(s)[0]
    probe = size(model.Model(near, n_particles=1)) - bodies
    print(f"near-Earth model: {probe} decomposition entries per probe particle")
    assert 0 < probe <= NEAR_DECOMPOSITION_MAX, f"{probe} decomposition entries per probe particle"
