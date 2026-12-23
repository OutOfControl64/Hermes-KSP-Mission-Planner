"""N-body model (hermes.nbody: model, physics, timescales): integration, events, geopotential, merged moon systems.

Tests marked ``slow`` (Solar System motion since 1950, full mission recomputation) take minutes:
``pytest -m slow``, in parallel ``pytest -m slow -n auto`` (pytest-xdist). They share the body-state table
through ``nbody_cache_dir`` (tests/conftest.py).
"""

import math

import numpy as np
import pytest

from nbody_cases import parking

from hermes.astro import frames
from hermes import nbody
from hermes.principia import config as principia_cfg


def test_time_scales():
    assert nbody.tt_minus_utc(8000.0) == pytest.approx(69.184)          # after 2017
    assert nbody.tt_minus_utc(-10227.0) == pytest.approx(42.184)        # 1972-01-01
    assert nbody.tt_minus_utc(-7305.0) == pytest.approx(51.184)         # 1980-01-01
    assert 32.184 < nbody.tt_minus_utc(-11000.0) < 42.184               # the 1960s
    for t in (-11000.0, -10227.0 + 1e-3, 0.0, 9000.0):
        assert nbody.tt_to_utc(nbody.utc_to_tt(t)) == pytest.approx(t, abs=1e-9)


def test_icrf_ecliptic_roundtrip():
    v = np.array([1.0, -2.0, 3.0])
    assert np.allclose(frames.icrf_to_ecliptic(frames.ecliptic_to_icrf(v)), v)
    assert np.allclose(frames.ecliptic_to_icrf([0, 0, 1]),
                       [0, -math.sin(frames.OBLIQUITY), math.cos(frames.OBLIQUITY)])


def _sun_only(system):
    sun = system.bodies[0]
    only = principia_cfg.PrincipiaBody("Sun", sun.mu, sun.axis_ra, sun.axis_dec, None, 0.0,
                                       np.zeros(3), np.zeros(3))
    return principia_cfg.PrincipiaSystem([only], system.epoch, system.source, "test")


def test_two_body_matches_kepler(system):
    import pykep as pk
    s = _sun_only(system)
    model = nbody.Model(s, n_particles=1)
    r0 = np.array([1.2e11, 0.3e11, 0.1e11])
    v0 = np.array([-5e3, 29e3, 2e3])
    model.set_state(0.0, model.initial_bodies(), [(r0, v0)])
    model.propagate(365.25)
    r, v = model.particle(0)
    rk, vk = pk.propagate_lagrangian([r0, v0], 365.25 * 86400, s.bodies[0].mu)
    assert np.linalg.norm(r - rk) < 1.0          # < 1 m after a year
    assert np.linalg.norm(v - vk) < 1e-6


def test_periapsis_event(system):
    """The event stops integration at the periapsis of a flyby past the selected planet."""
    import pykep as pk
    sun, venus = system.body("Sun"), system.body("Venus")
    r_v = np.array([1.08e11, 0.0, 0.0])
    v_v = np.array([0.0, math.sqrt(sun.mu / 1.08e11), 0.0])
    bodies = [principia_cfg.PrincipiaBody("Sun", sun.mu, 0, math.pi / 2, None, 0.0, np.zeros(3), np.zeros(3)),
              principia_cfg.PrincipiaBody("Venus", venus.mu, 0, math.pi / 2, None, 0.0, r_v, v_v)]
    s = principia_cfg.PrincipiaSystem(bodies, 0.0, system.source, "test")
    model = nbody.Model(s, n_particles=1)
    # Hyperbola relative to Venus with a periapsis of 8000 km, starting 2 days before periapsis.
    rp, vinf = 8.0e6, 4000.0
    v_pe = math.sqrt(vinf**2 + 2 * venus.mu / rp)
    r1, v1 = pk.propagate_lagrangian([[0, rp, 0], [-v_pe, 0, 0]], -2 * 86400, venus.mu)
    model.set_state(0.0, model.initial_bodies(), [(r_v + np.array(r1), v_v + np.array(v1))])
    assert model.propagate(5.0, periapsis_of=s.index("Venus"))
    r, v = model.relative(s.index("Venus"))
    assert abs(r @ v) / (np.linalg.norm(r) * np.linalg.norm(v)) < 1e-9
    # The Sun's tidal action over 2 days shifts the periapsis by about 1000 km.
    assert model.time == pytest.approx(2.0, abs=0.05)
    assert np.linalg.norm(r) == pytest.approx(rp, rel=0.2)
    # With no body selected there is no event.
    assert not model.propagate(6.0)


def test_body_states_match_propagate(system):
    """Body states on a time grid (one pass) equal the states after propagating to each time separately."""
    from nbody_cases import sun_planet
    s, _ = sun_planet(system, "Venus")
    model = nbody.Model(s, n_particles=0)

    class Cache:
        def state(self, t, model=None, on_message=None, stop=None):
            assert t == 10.0
            return model_initial

    model_initial = model.initial_bodies()
    times = np.array([10.0, 15.5, 40.0, 130.25])
    out = nbody.body_states(s, Cache(), times)
    assert out.shape == (4, 12)
    for t, row in zip(times, out):
        model.set_state(10.0, model_initial)
        model.propagate(t)
        assert np.allclose(row, model.bodies_state(), rtol=0, atol=1e-13)
    assert nbody.body_states(s, Cache(), times[:1]).shape == (1, 12)
    assert nbody.body_states(s, Cache(), []).shape == (0, 12)


def test_bodies_at_ignores_particles(system):
    """Model.bodies_at gives the body motion of the same equations without the probe particles (a particle on a
    low parking orbit does not slow it down) and leaves the model's own state unchanged."""
    from nbody_cases import sun_planet
    s, pla = sun_planet(system, "Earth")
    model = nbody.Model(s, n_particles=1)
    bodies0 = model.initial_bodies()
    r, v, _ = parking(s, pla)
    model.set_state(5.0, bodies0, [(r, v)])
    times = [5.5, 20.0, 60.0]
    out = model.bodies_at(5.0, bodies0, times)
    assert out.shape == (3, 12)
    assert model.time == pytest.approx(5.0) and np.allclose(model.particle(0)[0], r)
    ref = nbody.Model(s, n_particles=0)
    for t, row in zip(times, out):
        ref.set_state(5.0, bodies0)
        ref.propagate(t)
        assert np.allclose(row, ref.bodies_state(), rtol=0, atol=1e-13)
    assert np.allclose(model.bodies_at(5.0, bodies0, [5.0])[0], bodies0)


def test_model_copy_independent_and_identical(system):
    """Model.copy integrates bit for bit like the original (and like a freshly built model) and has its own state."""
    from nbody_cases import sun_planet
    s, pla = sun_planet(system, "Venus")
    model = nbody.Model(s, n_particles=3)
    bodies0 = model.initial_bodies()
    r, v, _ = parking(s, pla, alt=5.0e6)
    parts = [(r + [k * 1.0e3, 0, 0], v) for k in range(3)]
    model.set_state(0.0, bodies0, parts)
    twin = model.copy()
    assert twin.ta is not model.ta and twin.has_events == model.has_events
    model.propagate(3.0)
    assert twin.time == pytest.approx(0.0)          # the copy did not move with the original
    twin.propagate(3.0)
    fresh = nbody.Model(s, n_particles=3)
    fresh.set_state(0.0, bodies0, parts)
    fresh.propagate(3.0)
    assert np.array_equal(twin.ta.state, model.ta.state) and np.array_equal(fresh.ta.state, model.ta.state)



def test_model_for_copies_one_build(system, monkeypatch):
    """model_for builds one prototype per (equations, particles) and returns copies: each with its own state,
    integrating bit for bit like a freshly built Model; another body set or particle count is another prototype."""
    import dataclasses
    from nbody_cases import sun_planet
    from hermes.nbody import model as model_mod
    monkeypatch.setattr(model_mod, "_MODELS", type(model_mod._MODELS)())
    builds = []
    real = model_mod.Model.__init__

    def counted(self, system, n_particles=nbody.N_PARTICLES):
        builds.append((len(system.bodies), n_particles))
        real(self, system, n_particles)
    monkeypatch.setattr(model_mod.Model, "__init__", counted)

    s, pla = sun_planet(system, "Venus")
    a, b = nbody.model_for(s, 3), nbody.model_for(s, 3)
    assert len(builds) == 1 and a is not b and a.ta is not b.ta
    bodies0 = a.initial_bodies()
    r, v, _ = parking(s, pla, alt=5.0e6)
    parts = [(r + [k * 1.0e3, 0, 0], v) for k in range(3)]
    a.set_state(0.0, bodies0, parts)
    a.propagate(3.0)
    assert b.time == pytest.approx(0.0)              # the copies do not share a state
    fresh = nbody.Model(s, n_particles=3)
    fresh.set_state(0.0, bodies0, parts)
    fresh.propagate(3.0)
    assert np.array_equal(a.ta.state, fresh.ta.state)
    builds.clear()
    nbody.model_for(s, 1)
    heavier = dataclasses.replace(s, bodies=[s.bodies[0], dataclasses.replace(s.bodies[1], mu=2 * s.bodies[1].mu)])
    nbody.model_for(heavier, 3)                      # same names and files, other equations
    assert builds == [(2, 1), (2, 3)]


@pytest.mark.slow
def test_solar_system_vs_de440(system, nbody_cache_dir):
    """Body motion from the Principia 1950 file -> 2000 agrees with DE440 to within thousands of km.

    Principia (and this model) computes without GR, so Mercury drifts the most (perihelion
    precession). A reference-frame or unit error would give hundreds of thousands of km.
    """
    import pykep as pk
    cache = nbody.BodyCache(system, nbody_cache_dir)
    model = nbody.Model(system, n_particles=0)
    model.set_state(0.0, cache.state(0.0, model))
    limits = {"Sun": 500, "Mercury": 20000, "Venus": 8000, "Earth": 5000, "Moon": 5000}
    for name, limit in limits.items():
        r = model.body(system.index(name))[0]
        rd, _ = pk.udpla.de440s(name.upper(), ref_frame="J2000", obs="SSB").eph(-64.184 / 86400)
        assert np.linalg.norm(r - np.array(rd)) / 1e3 < limit, name
    # Cache: a second read without re-integrating gives the same state.
    again = nbody.BodyCache(system, nbody_cache_dir)
    assert len(again.times) == len(cache.times)
    assert np.allclose(again.state(0.0), model.bodies_state(), rtol=0, atol=1e-12)


def test_game_bodies_sync(system):
    """Body states from the game: relative positions and velocities as in the game, barycenter at zero, missing ones from the model."""
    from hermes.game import ksp_state
    from hermes.nbody.resume import game_bodies
    V = nbody.AU / math.sqrt(nbody.AU**3 / system.bodies[0].mu)
    model_st = np.concatenate([np.concatenate([b.r0 / nbody.AU, b.v0 / V]) for b in system.bodies])
    st = model_st.reshape(-1, 6)
    ie = system.index("Earth")
    rel = {b.name: (st[i, :3] * nbody.AU - st[ie, :3] * nbody.AU + [1e6, 0, 0],
                    st[i, 3:] * V - st[ie, 3:] * V + [0.0, 0.1, 0.0])
           for i, b in enumerate(system.bodies) if b.name not in ("Earth", "Vesta")}
    ms = ksp_state.MeasuredState(t=0.0, ut=0.0, ref="earth", r=np.zeros(3), v=np.zeros(3), bodies=rel)
    out, used = game_bodies(system, V, model_st, ms)
    assert used == len(system.bodies) - 2
    o = out.reshape(-1, 6)
    r = o[:, :3] * nbody.AU
    v = o[:, 3:] * V
    mu = np.array([b.mu for b in system.bodies])
    assert np.linalg.norm(mu @ r) / mu.sum() < 1e-3 and np.linalg.norm(mu @ v) / mu.sum() < 1e-9
    im, ix = system.index("Moon"), system.index("Vesta")
    assert np.allclose(r[im] - r[ie], rel["Moon"][0], atol=1e-3)
    assert np.allclose(v[im] - v[ie], rel["Moon"][1], atol=1e-9)
    # Vesta is not in the reading: relative to Earth as in the model.
    assert np.allclose(r[ix] - r[ie], (st[ix, :3] - st[ie, :3]) * nbody.AU, atol=1e-2)


def _potential_acceleration(body, d_body, h=2.0):
    """Independently: acceleration from the harmonic potential (without C20) by finite differences, in the
    body-fixed frame; normalized P̄nm by the standard recursion."""
    coef = {(n, m): (c, s) for n, m, c, s in body.geopotential if (n, m) != (2, 0)}
    nmax = max(n for n, _ in coef)
    mu, R = body.mu, body.reference_radius

    def pbar(x):
        u = math.sqrt(max(0.0, 1 - x * x))
        P = np.zeros((nmax + 1, nmax + 1))
        P[0, 0] = 1.0
        P[1, 1] = math.sqrt(3) * u
        for m in range(2, nmax + 1):
            P[m, m] = u * math.sqrt((2 * m + 1) / (2 * m)) * P[m - 1, m - 1]
        for m in range(nmax):
            P[m + 1, m] = math.sqrt(2 * m + 3) * x * P[m, m]
        for m in range(nmax + 1):
            for n in range(m + 2, nmax + 1):
                a = math.sqrt((4 * n * n - 1) / (n * n - m * m))
                b = math.sqrt(((n - 1) ** 2 - m * m) / (4 * (n - 1) ** 2 - 1))
                P[n, m] = a * (x * P[n - 1, m] - b * P[n - 2, m])
        return P

    def U(p):
        r = np.linalg.norm(p)
        P, lam = pbar(p[2] / r), math.atan2(p[1], p[0])
        return mu / r * sum((R / r) ** n * P[n, m] * (c * math.cos(m * lam) + s * math.sin(m * lam))
                            for (n, m), (c, s) in coef.items())
    return np.array([(U(d_body + h * e) - U(d_body - h * e)) / (2 * h) for e in np.eye(3)])


def test_geopotential_acceleration(system):
    """Earth's harmonics from the Principia file: loaded coefficients and rotation, acceleration from heyoka
    expressions agrees with the independent potential at any rotation angle."""
    import heyoka as hy
    earth = system.body("Earth")
    assert len(earth.geopotential) == 62 and max(n for n, *_ in earth.geopotential) == 10
    assert earth.geopotential[0][:2] == (2, 0) and earth.geopotential[0][2] == pytest.approx(-4.8416945732e-4)
    assert earth.angular_frequency == pytest.approx(math.radians(360.9856235) / 86400)
    assert earth.reference_angle == pytest.approx(math.radians(190.147))
    jup = system.body("Jupiter")                                    # "j" → C̄n0 = −J/√(2n+1)
    assert jup.geopotential[0][2] == pytest.approx(-jup.j2 / math.sqrt(5))
    q, y, p = earth.equator_axes()
    assert np.allclose(q, [0, 1, 0], atol=1e-12) and np.allclose(p, [0, 0, 1], atol=1e-12)
    x, yy, z, W = hy.make_vars("x", "y", "z", "W")
    f = hy.cfunc(nbody.geopotential_acceleration([x, yy, z], earth, earth.mu, earth.reference_radius, W),
                 [x, yy, z, W])
    rng = np.random.default_rng(3)
    for _ in range(10):
        d = rng.normal(size=3)
        d *= 6.7e6 / np.linalg.norm(d)
        ang = rng.uniform(0, 2 * math.pi)
        e1, e2 = math.cos(ang) * q + math.sin(ang) * y, -math.sin(ang) * q + math.cos(ang) * y
        rot = np.array([e1, e2, p])
        a_ref = rot.T @ _potential_acceleration(earth, rot @ d)
        a = f(np.array([*d, ang]))
        assert np.linalg.norm(a - a_ref) < 1e-7 * np.linalg.norm(a_ref) + 1e-12


def test_merged_moon_systems(system):
    """Moon systems of planets outside the sequence merged into barycenters: mass and barycenter preserved,
    probe flight many times faster (fewer steps), and its position after 30 days almost the same."""
    assert nbody.mission_system(system, ["earth", "venus"], merge=False) is None
    red = nbody.mission_system(system, ["earth", "venus", "mercury"])
    names = [b.name for b in red.system.bodies]
    assert "Moon" in names and "Phobos" not in names and "Io" not in names and "Tethys" not in names
    assert {"Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto"} <= set(red.merged)
    mu = lambda s: sum(b.mu for b in s.bodies)
    assert mu(red.system) == pytest.approx(mu(system), rel=1e-14)
    full0 = np.concatenate([np.concatenate([b.r0 / nbody.AU, b.v0]) for b in system.bodies])
    st = red.state(full0).reshape(-1, 6)
    jup = red.system.index("Jupiter")
    assert np.allclose(st[jup, :3] * nbody.AU, red.system.bodies[jup].r0, rtol=0, atol=1e-3)
    assert nbody.Reduction(system, ["Jupiter"]).system.index("Io")      # the sequence planet's system stays
    assert "Mars" not in nbody.mission_system(system, ["earth", "mars"]).merged

    def fly(sys_):
        m = nbody.Model(sys_, n_particles=1)
        e = system.body("Earth")
        m.set_state(system.epoch, m.initial_bodies(), [(e.r0 + np.array([2e9, 0, 0]),
                                                         e.v0 - 2.5e3 * e.v0 / np.linalg.norm(e.v0))])
        n = [0]
        m.ta.propagate_until(m.to_t(system.epoch + 30), callback=lambda ta: (n.__setitem__(0, n[0] + 1) or True))
        return m.particle(0)[0], n[0]

    (r_full, n_full), (r_red, n_red) = fly(system), fly(red.system)
    assert n_red * 20 < n_full
    assert np.linalg.norm(r_red - r_full) < 0.01          # [m]


def test_tape_padding():
    """Dummy variables for the costly tape strides measured on the Voyager 2 far model (8 B of stride each): onto 64 B
    past a page, 16 B past half a page, none on a clean stride."""
    from hermes.nbody.model import tape_padding
    assert tape_padding(11264) == 8                  # exactly 22 pages (923 us per step, 455 with 8 dummies)
    assert tape_padding(11265) == 7                  # 8 B past a page
    assert tape_padding(11775) == 9                  # 8 B before a page: past it to 64 B
    assert tape_padding(21498) == 14                 # 48 B before a page (far model, 15 particles)
    assert tape_padding(11272) == 0 and tape_padding(15552) == 0 and tape_padding(11328) == 0
    assert tape_padding(11520) == 2 and tape_padding(11519) == 3 and tape_padding(11521) == 1     # half a page
    assert tape_padding(11522) == 0 and tape_padding(11518) == 0
    assert max(tape_padding(n) for n in range(512)) == 15


def _forced(monkeypatch, build, pad):
    """``build()`` with exactly ``pad`` dummy variables in its integrator, whatever its tape stride (``tape_padding``
    asks for ``pad`` after the first build and for none after the second): each dummy adds one u-variable."""
    from hermes.nbody import model as model_mod
    asked = []

    def padding(n_uvars):
        asked.append(n_uvars)
        return pad if len(asked) == 1 else 0
    monkeypatch.setattr(model_mod, "tape_padding", padding)
    out = build()
    assert out.pad == pad and len(out.ta.state) == out.n_state + pad
    assert asked == ([asked[0]] if pad == 0 else [asked[0], asked[0] + pad])
    monkeypatch.undo()
    return out


def _real(m):
    """The state of the bodies and particles, its dummy variables checked to be 0."""
    assert not np.any(m.ta.state[m.n_state:])
    return m.ta.state[:m.n_state]


def test_padded_model_flies_the_same(system, monkeypatch):
    """A model with dummy variables in its state (``tape_padding``) flies bit for bit like one without them, also as
    a copy, after ``take_state`` in either direction and in ``bodies_at``; the dummies stay 0 and ``set_state`` puts
    them back to 0."""
    from hermes.nbody import model as model_mod
    from nbody_cases import sun_planet
    s, pla = sun_planet(system, "Venus")
    plain = _forced(monkeypatch, lambda: nbody.Model(s, n_particles=3), 0)
    padded = _forced(monkeypatch, lambda: nbody.Model(s, n_particles=3), 5)
    one_padded = _forced(monkeypatch, lambda: nbody.Model(s, n_particles=1), 3)
    one = _forced(monkeypatch, lambda: nbody.Model(s, n_particles=1), 0)
    bodies0 = plain.initial_bodies()
    r, v, _ = parking(s, pla, alt=5.0e6)
    parts = [(r + [k * 1.0e3, 0, 0], v) for k in range(3)]
    padded.ta.state[padded.n_state:] = 1.0
    for m in (plain, padded):
        m.set_state(0.0, bodies0, parts)
    twin = padded.copy()
    assert twin.pad == 5
    for m in (plain, padded, twin):
        m.propagate(3.0)
    assert np.array_equal(_real(padded), plain.ta.state) and np.array_equal(_real(twin), plain.ta.state)
    one_padded.set_state(0.0, bodies0, parts[:1])
    one.set_state(0.0, bodies0, parts[:1])
    for m in (one_padded, one):
        m.propagate(2.0)
    plain.take_state(one_padded)
    padded.take_state(one)
    assert np.array_equal(_real(padded), plain.ta.state) and padded.time == plain.time
    one.take_state(padded)
    one_padded.take_state(plain)
    assert np.array_equal(_real(one_padded), one.ta.state)
    for m in (plain, padded):
        m.propagate(4.0)
    assert np.array_equal(_real(padded), plain.ta.state)
    bodies = _forced(monkeypatch, lambda: nbody.Model(s, n_particles=0), 4)
    out = bodies.bodies_at(0.0, bodies0, [1.0, 2.5])
    assert out.shape == (2, 12) and np.array_equal(out, plain.bodies_at(0.0, bodies0, [1.0, 2.5]))
    built = nbody.Model(s, n_particles=3)                       # a model is built off the costly strides
    assert model_mod.tape_padding(len(built.ta.decomposition) - len(built.ta.state)) == 0


def test_padded_stage_levels_fly_the_same(system, monkeypatch):
    """A ``StageModel`` whose levels carry different numbers of dummy variables hands the state between them by its
    real part and flies bit for bit like the one without dummies."""
    import dataclasses
    from nbody_cases import planet_full
    from hermes.nbody import stages
    s = planet_full(system, "Venus")
    s = dataclasses.replace(s, flight=nbody.FlightPhysics((("Venus", 7.0e6),), system.numerics.geopotential_tolerance))
    far, radii = nbody.far_flight(s)
    full = _forced(monkeypatch, lambda: nbody.Model(s, n_particles=1), 0)
    systems = [(far, radii), (s, {})]                           # the levels prebuilt with the dummies wanted
    plain = stages.StageModel(systems, 1, [_forced(monkeypatch, lambda: nbody.Model(far, n_particles=1), 0), full])
    padded = stages.StageModel(systems, 1, [_forced(monkeypatch, lambda: nbody.Model(far, n_particles=1), 3),
                                            full.copy()])
    rb, vb = s.bodies[1].r0, s.bodies[1].v0                     # past Venus at about 10 000 km (test_nbody_stages)
    parts = [(rb + np.array([-2.0e9, 1.5e7, 1.2e7]), vb + np.array([5000.0, 0.0, 0.0]))]
    levels = []
    for stage in (plain, padded):
        stage.set_state(0.0, plain.initial_bodies(), parts)
        use = stage._use
        stage._use = lambda i, stage=stage, use=use: (levels.append((stage is padded, stage.j, i)), use(i))
        stage.propagate(10.0)
    assert [lv[1:] for lv in levels if not lv[0]] == [(0, 1), (1, 0)] == [lv[1:] for lv in levels if lv[0]]
    assert padded.j == plain.j == 0
    assert np.array_equal(_real(padded.cur), plain.cur.ta.state) and padded.time == plain.time
    assert not np.any(padded.models[1].ta.state[padded.models[1].n_state:])


def test_padded_burn_model_burns_the_same(system, monkeypatch):
    """A ``BurnModel`` with dummy variables after the mass burns and coasts bit for bit like one without them."""
    from hermes.nbody import burns as nb
    from nbody_cases import sun_planet
    s, earth = sun_planet(system, "Earth")
    plain = _forced(monkeypatch, lambda: nb.BurnModel(s), 0)
    padded = _forced(monkeypatch, lambda: nb.BurnModel(s), 6)
    bodies = np.concatenate([np.concatenate([b.r0 / nbody.AU, b.v0 / plain.V]) for b in s.bodies])
    r, v, _ = parking(s, earth)
    eng = nb.Engine(1e5, 450.0)
    padded.ta.state[padded.n_state:] = 1.0
    out = []
    for m in (plain, padded, padded.copy()):
        m.set_state(0.0, bodies, r, v, 2e4)
        m.burn(300.0, eng, (1.0, 0.0, 0.0), 1)
        m.coast(0.1, 1)
        out.append(m.state())
        assert np.array_equal(_real(m), plain.ta.state)
    assert out[0][2] < 2e4 - 1.0                                 # the mass, not a dummy, read after the burn
    for a in out[1:]:
        assert all(np.array_equal(x, y) for x, y in zip(a, out[0]))
