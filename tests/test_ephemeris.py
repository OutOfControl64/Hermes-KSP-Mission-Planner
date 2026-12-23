"""Body motion as in Principia: QT12 integrator, damped geopotential, BodyCache, agreement with the game."""

import dataclasses
import json
import math

import heyoka as hy
import numpy as np
import pytest

from reference import DATA

from hermes import nbody
from hermes.principia import config as principia_cfg, qt12
from hermes.principia import geopotential as pg

# --- QT12 -------------------------------------------------------------------------------------

def _kepler(t, e=0.3):
    """Exact motion along an ellipse with a = 1, μ = 1 (periapsis at t = 0)."""
    E = t
    for _ in range(50):
        E -= (E - e * math.sin(E) - t) / (1 - e * math.cos(E))
    dE = 1 / (1 - e * math.cos(E))
    q = np.array([math.cos(E) - e, math.sqrt(1 - e * e) * math.sin(E), 0.0])
    v = np.array([-math.sin(E) * dE, math.sqrt(1 - e * e) * math.cos(E) * dE, 0.0])
    return q, v


def _accel(t, q):
    return -q / np.linalg.norm(q) ** 3


def _run(n_per_orbit, orbits=4):
    h = 2 * math.pi / n_per_orbit
    it = qt12.Integrator(_accel, h, qt12.startup(_accel, *_kepler(0.0), h))
    while it.k < orbits * n_per_orbit:
        it.step()
    return it, h


def test_qt12_coefficients():
    assert qt12.ALPHA.sum() == 0.0
    assert np.allclose(qt12.ALPHA, qt12.ALPHA[::-1]) and np.allclose(qt12.BETA, qt12.BETA[::-1])
    # Consistency with the second derivative: Σ αⱼ (j − 6)²/2 = Σ βⱼ.
    j = np.arange(13)
    assert (qt12.ALPHA * (j - 6) ** 2).sum() / 2 == pytest.approx(qt12.BETA.sum() / qt12.BETA_DEN)
    assert qt12.CHO_NUM.sum() / qt12.CHO_DEN == pytest.approx(0.5)     # v ≈ Δq/h + a·h/2
    assert qt12.BM_A.sum() == pytest.approx(1.0) and qt12.BM_B.sum() == pytest.approx(1.0)


def test_qt12_kepler_order_and_energy():
    """Order 12 (error at h and h/2), energy conservation, Cohen-Hubbard-Oesterwinter velocity."""
    errors = []
    for n in (160, 320):
        it, h = _run(n)
        q, v, _ = it.newest()
        qe, ve = _kepler(it.k * h)
        errors.append(np.linalg.norm(q - qe))
        assert np.linalg.norm(v - ve) < 10 * errors[-1] + 1e-13
        assert 0.5 * v @ v - 1 / np.linalg.norm(q) == pytest.approx(-0.5, abs=10 * errors[-1] + 1e-14)
    order = math.log2(errors[0] / errors[1])
    assert 11.0 < order < 13.5, errors


def test_qt12_startup():
    h = 2 * math.pi / 200
    hist = qt12.startup(_accel, *_kepler(0.0), h)
    assert hist.k == qt12.ORDER - 1 and hist.qv.shape == (12, 3)
    for k in range(12):
        q, v, a = hist.row(k)
        qe, ve = _kepler(k * h)
        assert np.linalg.norm(q - qe) < 1e-12 and np.linalg.norm(v - ve) < 1e-12
        assert np.allclose(a, _accel(0, q))


def test_qt12_restart_bit_for_bit():
    """Integration resumed from a saved history gives bit-for-bit the same result as a single run."""
    h = 2 * math.pi / 200
    start = qt12.startup(_accel, *_kepler(0.0), h)
    one = qt12.Integrator(_accel, h, start)
    for _ in range(300):
        one.step()
    first = qt12.Integrator(_accel, h, start)
    for _ in range(137):
        first.step()
    second = qt12.Integrator(_accel, h, first.history().copy())
    for _ in range(300 - 137):
        second.step()
    a, b = one.history(), second.history()
    assert a.k == b.k
    for name in ("qv", "qe", "v", "a"):
        assert np.array_equal(getattr(a, name), getattr(b, name))


def _three_bodies(t, q):
    """Sun + 2 planets (μ = 1, 1e-3, 3e-4), point masses."""
    mu = (1.0, 1e-3, 3e-4)
    r = q.reshape(3, 3)
    a = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            if i != j:
                d = r[j] - r[i]
                a[i] += mu[j] * d / np.linalg.norm(d) ** 3
    return a.ravel()


def _reference_steps(accel, h, hist, n):
    """QT12 steps with plain Python floats, element by element, in Principia's order (the qt12 docstring):
    an independent oracle for ``Integrator.step``."""
    def two_diff(a, b):
        s = a - b
        v = s - a
        return s, (a - (s - v)) - (b + v)

    def quick(a, b):
        s = a + b
        return s, b - (s - a)

    def sub(lv, le, rv, re):
        s, se = two_diff(lv, rv)
        t, te = two_diff(le, re)
        v, ve = quick(s, se + t)
        return quick(v, te + ve)

    alpha, beta, cho = ([float(x) for x in c] for c in (qt12.ALPHA, qt12.BETA, qt12.CHO_NUM))
    rows = [[[float(x) for x in getattr(hist, n)[i]] for n in ("qv", "qe", "a")] for i in range(12)]
    dim = len(rows[0][0])
    out = []
    for step in range(n):
        new_v, new_e = [], []
        for d in range(dim):
            sv, se = -alpha[0] * rows[0][0][d], -alpha[0] * rows[0][1][d]
            for j in range(1, 7):
                for i in ((j,) if j == 6 else (j, 12 - j)):
                    if alpha[j] != 0.0:
                        sv, se = sub(sv, se, alpha[j] * rows[i][0][d], alpha[j] * rows[i][1][d])
            acc = beta[0] * rows[0][2][d]
            for j in range(1, 6):
                acc = acc + beta[j] * (rows[j][2][d] + rows[12 - j][2][d])
            acc = acc + beta[6] * rows[6][2][d]
            y = se + h * h * acc / qt12.BETA_DEN
            value = sv + y
            new_v.append(value)
            new_e.append((sv - value) + y)
        a = [float(x) for x in accel((hist.k + step + 1) * h, np.array(new_v))]
        prev = rows[-1]
        rows = rows[1:] + [[new_v, new_e, a]]
        v = []
        for d in range(dim):
            dv, de = sub(new_v[d], new_e[d], prev[0][d], prev[1][d])
            acc = 0.0
            for i in range(12):
                acc = acc + cho[i] * rows[11 - i][2][d]
            v.append((dv + de) / h + acc * h / qt12.CHO_DEN)
        out.append((new_v, new_e, v, a))
    return out


@pytest.mark.parametrize("fast", [True, False])
def test_qt12_step_matches_scalar_reference_bit_for_bit(fast):
    """Integrator.step (numba and Python) reproduces the documented Principia summation order exactly
    (no BLAS, no FMA)."""
    h = 2 * math.pi / 400
    q0 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.01, -1.6, 0.3, 0.0])
    v0 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1, -0.78, 0.02])
    hist = qt12.startup(_three_bodies, q0, v0, h)
    it = qt12.Integrator(_three_bodies, h, hist, fast=fast)
    assert (it._fast is not None) == fast
    reference = _reference_steps(_three_bodies, h, hist, 300)
    for qv, qe, v, a in reference:
        it.step()
        i = it._p + qt12.ORDER - 1
        for name, expected in (("qv", qv), ("qe", qe), ("v", v), ("a", a)):
            assert np.array_equal(it._buf[name][i], np.array(expected)), (it.k, name)


def test_qt12_numba_matches_python_on_solar_system(system):
    """qt12_fast gives bit for bit the Python step on the real body table forces, also after a restart."""
    assert qt12.QT12_FAST_ERROR is None
    engine = nbody.EphemerisEngine.get(system)
    q0 = np.concatenate([b.r0 for b in system.bodies])
    v0 = np.concatenate([b.v0 for b in system.bodies])
    h = system.numerics.step
    start = qt12.startup(engine, q0, v0, h)
    fast, slow = qt12.Integrator(engine, h, start), qt12.Integrator(engine, h, start, fast=False)
    for n in (1300, 700):
        for _ in range(n):
            fast.step()
            slow.step()
        a, b = fast.history(), slow.history()
        assert a.k == b.k
        for name in ("qv", "qe", "v", "a"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), name
        fast = qt12.Integrator(engine, h, a.copy())      # the second round restarts from a History


def test_hermite_exact_for_quintic():
    rng = np.random.default_rng(1)
    c = rng.normal(size=6)
    f = np.polynomial.Polynomial(c)
    h, t = 0.7, 0.31
    q, v = qt12.hermite(t, h, f(0), f.deriv()(0), f.deriv(2)(0), f(h), f.deriv()(h), f.deriv(2)(h))
    assert q == pytest.approx(f(t), abs=1e-13) and v == pytest.approx(f.deriv()(t), abs=1e-12)


# --- damped geopotential ----------------------------------------------------------------

def test_max_abs_legendre_matches_principia():
    """Values from the Principia table (numerics/max_abs_normalized_associated_legendre_function)."""
    for n, m, v in [(2, 0, 2.23606797749978970), (2, 2, 1.93649167310370844), (3, 1, 2.23109340409086812),
                    (4, 3, 2.03784985493288980), (5, 4, 2.10599145297410929), (6, 2, 2.52953122533811269)]:
        assert pg.max_abs_normalized_legendre(n, m) == pytest.approx(v, rel=1e-12)


def test_damping_thresholds(system):
    """Thresholds as in Principia, computed by hand for J2 alone: r = R·√(3·J2/ε)."""
    eps = 2.0 ** -24
    assert system.numerics.geopotential_tolerance == eps
    sun = pg.body_geopotential(system.body("Sun"), eps)
    r_sun = 696000e3 * math.sqrt(3 * system.body("Sun").j2 / eps)
    assert sun.groups[0].inner == pytest.approx(r_sun, rel=1e-9)
    assert 3.0 < sun.groups[0].inner / 696000e3 < 3.5          # the Sun's J2 fades out before Mercury
    earth = pg.body_geopotential(system.body("Earth"), eps)
    j2 = next(G for G in earth.groups if G.label == "J2")
    assert j2.inner == pytest.approx(system.body("Earth").reference_radius
                                     * math.sqrt(3 * system.body("Earth").j2 / eps), rel=1e-6)
    assert 1.4e9 < j2.inner < 1.6e9
    # Monotonicity: the threshold of degree n >= thresholds of higher degrees; sectoral between J2 and degree 3.
    inner = earth.degree_inner
    assert all(inner[n] >= inner[n + 1] for n in range(2, len(inner) - 1))
    assert inner[2] >= earth.sectoral_inner >= inner[3]


def test_sigma():
    ri = 5.0
    assert pg.sigma(ri, ri) == (1.0, 0.0)
    assert pg.sigma(3 * ri, ri) == (0.0, 0.0)
    for r in (ri * (1 + 1e-9), 3 * ri * (1 - 1e-9)):
        s, ds = pg.sigma(r, ri)
        assert abs(ds) < 1e-8
    assert pg.sigma(2 * ri, ri)[0] == pytest.approx(0.5)


def _cf_scalar(expr_list, point, pars_time=0.0):
    x, y, z = hy.make_vars("x", "y", "z")
    cf = hy.cfunc(expr_list, [x, y, z])
    return cf(np.asarray(point, dtype=float), time=pars_time)


def test_damped_acceleration_is_gradient(system):
    """Acceleration = gradient of the damped potential (finite differences), also inside the damping zone."""
    mars = system.body("Mars")
    g = pg.body_geopotential(mars)
    x, y, z = hy.make_vars("x", "y", "z")
    angle = 0.7
    acc = pg.acceleration([x, y, z], g, 1.0, angle)
    pot = pg.potential([x, y, z], g, 1.0, angle)
    cf = hy.cfunc(acc + [pot], [x, y, z])
    deg5 = next(G for G in g.groups if G.label == "n=5")
    for r in (2.0 * mars.reference_radius, 1.7 * deg5.inner, 2.5 * g.groups[1].inner):
        p = r * np.array([0.6, -0.48, 0.64])
        out = cf(p)
        h = r * 1e-5
        grad = [(cf(p + h * e)[3] - cf(p - h * e)[3]) / (2 * h) for e in np.eye(3)]
        assert np.allclose(out[:3], grad, rtol=1e-6, atol=1e-9 * np.linalg.norm(out[:3])), r


def test_undamped_matches_geopotential_acceleration(system):
    """Without damping (inside the thresholds) the same as the existing ``nbody.geopotential_acceleration``."""
    earth = system.body("Earth")
    g = pg.body_geopotential(earth, damping=False)
    x, y, z = hy.make_vars("x", "y", "z")
    a1 = pg.acceleration([x, y, z], g, 1.0, 1.3)
    a2 = nbody.geopotential_acceleration([x, y, z], earth, 1.0, earth.reference_radius, hy.expression(1.3),
                                        skip=((2, 1),))
    cf = hy.cfunc(a1 + a2, [x, y, z])
    out = cf(np.array([7.0e6, -2.0e6, 3.0e6]))
    assert np.allclose(out[:3], out[3:], rtol=1e-10, atol=0)


def test_ephemeris_plan(system):
    parents = principia_cfg.parents(system)
    names = {system.bodies[j].name: system.bodies[i].name for j, i in parents.items()}
    assert names["Tethys"] == "Saturn" and names["Miranda"] == "Uranus" and names["Moon"] == "Earth"
    plan = pg.plan(system, parents)
    pairs = {(system.bodies[t.i].name, system.bodies[t.j].name): t for t in plan.terms}
    # The Sun's J2 acts on nothing, Jupiter's J4 acts on Io, the Moon's field on Earth, Mars's field on Phobos.
    assert not any(i == "Sun" for i, _ in pairs)
    assert any(G.label == "n=4" for G in pairs[("Jupiter", "Io")].groups)
    assert ("Moon", "Earth") in pairs and ("Earth", "Moon") in pairs
    assert max(G.degree for G in pairs[("Mars", "Phobos")].groups) >= 6
    q = np.array([b.r0 for b in system.bodies])
    plan.check(q)
    q_bad = q.copy()
    q_bad[system.index("Mercury")] = q[0] + np.array([3e9, 0, 0])      # Mercury within range of the Sun's J2
    with pytest.raises(pg.GeopotentialRangeError, match="Mercury"):
        plan.check(q_bad, [b.name for b in system.bodies])



def test_ephemeris_plan_moons_of_one_planet(system):
    """Harmonics of a moon on the other moons of its planet (Sol gives Io a J2 that reaches Ganymede): at any distance,
    without a range to keep; RSS has no such pair. Principia's library on the Sol configuration agrees with this to
    millimetres over 100 days, 10-300 times better than without these terms."""
    parents = principia_cfg.parents(system)
    names = [b.name for b in system.bodies]

    def same_planet(t):
        return parents.get(t.i, 0) and parents.get(t.i, 0) == parents.get(t.j, 0)

    assert not any(same_planet(t) for t in pg.plan(system, parents).terms)
    io = system.body("Io")
    oblate = dataclasses.replace(io, reference_radius=1821.3e3, j2=1.876e-3)
    s = dataclasses.replace(system, bodies=[oblate if b is io else b for b in system.bodies])
    plan = pg.plan(s, principia_cfg.parents(s))
    pairs = {(names[t.i], names[t.j]): t for t in plan.terms if same_planet(t)}
    assert {j for i, j in pairs if i == "Io"} >= {"Europa", "Ganymede"}
    assert all(t.lo == 0.0 and t.hi == math.inf for t in pairs.values())
    guarded = set(zip(plan.guard_i.tolist(), plan.guard_j.tolist()))
    assert (s.index("Io"), s.index("Ganymede")) not in guarded       # any distance: nothing to check
    plan.check(np.array([b.r0 for b in s.bodies]), names)

def test_numerics_file():
    text = """principia_numerics_blueprint:NEEDS[RealSolarSystem] {
      ephemeris {
        fixed_step_size_integrator = QUINLAN_TREMAINE_1990_ORDER_12
        integration_step_size = 10 min
        fitting_tolerance = 1 mm
        geopotential_tolerance = 0x1.0p-24
      }
    }"""
    n = principia_cfg.parse_numerics(text)
    assert n.step == 600.0 and n.geopotential_tolerance == 2.0 ** -24 and n.fitting_tolerance == 1e-3
    assert n.integrator == "QUINLAN_TREMAINE_1990_ORDER_12" and n.found
    assert principia_cfg.number("0x1.8p1") == 3.0


def _sun_moon_system(system):
    """Small system: Sun, Earth with the Moon (Earth's J2 and the Moon's field act)."""
    names = ["Sun", "Earth", "Moon"]
    bodies = [system.body(n) for n in names]
    return dataclasses.replace(system, bodies=bodies, fingerprint="test-" + "-".join(names))


def test_body_cache_checkpoints_and_restart(system, tmp_path):
    """State from checkpoints and from disk = a single run; interpolation between steps is continuous."""
    s = _sun_moon_system(system)
    t1 = s.epoch + 3.3
    cache = nbody.BodyCache(s, tmp_path)
    cache.CHECKPOINT = 1.0
    cache.every = round(1.0 * 86400 / cache.h)
    st = cache.state(t1)
    assert len(cache.times) == 4                  # start + days 1, 2, 3
    again = nbody.BodyCache(s, tmp_path)
    again.every = cache.every
    assert np.array_equal(again.state(t1), st)
    # A single run without checkpoints.
    fresh = nbody.BodyCache(s, tmp_path / "inny")
    assert np.array_equal(fresh.state(t1), st)
    # Continuous interpolation at a step boundary: mean of the states just before and just after = state at the step.
    tk = s.epoch + 1000 * 600 / 86400
    a, b = cache.state(tk - 1e-8), cache.state(tk + 1e-8)
    assert np.abs((a + b) / 2 - cache.state(tk)).max() < 1e-14
    # Comparison with Taylor integration using the same physics (heyoka, tol 1e-15): difference of the order of mm.
    # AU and T units as in nbody.Model (Taylor error controlled relative to the largest state component).
    T = nbody.AU / cache.V
    plan = pg.plan(s, principia_cfg.parents(s))
    X = [[hy.expression(f"{c}_{i}") for c in "xyz"] for i in range(3)]
    acc = pg.accelerations(s, X, plan, L=nbody.AU, T=T, time=hy.time, t0=s.epoch)
    eqs = []
    for i in range(3):
        eqs += [(X[i][k], hy.expression(f"v{c}_{i}")) for k, c in enumerate("xyz")]
        eqs += [(hy.expression(f"v{c}_{i}"), acc[i][k]) for k, c in enumerate("xyz")]
    ta = hy.taylor_adaptive(eqs, np.concatenate([np.concatenate([b.r0 / nbody.AU, b.v0 / cache.V])
                                                 for b in s.bodies]), tol=1e-15)
    ta.propagate_until((t1 - s.epoch) * 86400 / T)
    ref = ta.state.reshape(-1, 6)
    got = st.reshape(-1, 6)
    assert np.abs(got[:, :3] - ref[:, :3]).max() * nbody.AU < 0.01          # [m]
    assert np.abs(got[:, 3:] - ref[:, 3:]).max() * cache.V < 1e-6          # [m/s]


# --- slow: agreement with the game --------------------------------------------------------------------

READINGS = DATA / "ksp_readings"
# Limits [km]: the model after the change (QT12 + damped geopotential) gave at most, on 24 readings from 1969:
# Moon and inner planets 0.002, Phobos 0.58, Saturn's moons up to 0.41, outer planets up to 0.44 km.
# The model before the change: Mercury 3.4 km, Moon 6.8 km, Io 17 400 km, Tethys 470 000 km.
READING_LIMITS_KM = {"Moon": 0.05, "Mercury": 0.05, "Venus": 0.05, "Earth": 0.05, "Mars": 0.05, "Phobos": 2.0,
                     "Deimos": 0.1, "Jupiter": 0.2, "Io": 0.2, "Europa": 0.2, "Ganymede": 0.2, "Callisto": 0.2,
                     "Saturn": 1.0, "Mimas": 1.0, "Enceladus": 1.0, "Tethys": 1.0, "Titan": 1.0,
                     "Uranus": 1.0, "Miranda": 1.0, "Neptune": 1.0, "Triton": 1.0}


@pytest.mark.slow
def test_bodies_match_game_readings(system, nbody_cache_dir):
    """Game readings (kRPC, 1969) reproduced with an error of the order of the axis calibration threshold.

    Comparison frame: barycentric ICRF, positions relative to the reading's reference body after the
    game -> ICRF axis calibration - like the non-rotating view tied to that body in Principia."""
    from hermes.game import ksp_state
    files = sorted(READINGS.glob("reading_*.json"))
    assert files
    cache = nbody.BodyCache(system, nbody_cache_dir)
    for path in files:
        d = json.loads(path.read_text(encoding="utf-8"))
        raw = dict(d["raw"])
        raw["bodies"] = {n: (b["game_r"], b["game_v"]) for n, b in d["bodies"].items()}
        st = cache.state(nbody.ut_to_tt(raw["ut"], system)).reshape(-1, 6)
        ms = ksp_state.calibrate(raw, system, dump_dir=None, states=(st[:, :3] * nbody.AU, st[:, 3:] * cache.V))
        dr = {c.name: c.dr / 1e3 for c in ms.checks}
        for name, limit in READING_LIMITS_KM.items():
            if name in dr:
                assert dr[name] < limit, (path.name, name, dr[name])
        assert ms.calib_deg * 3600 < 0.01
