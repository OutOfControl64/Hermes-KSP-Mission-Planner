"""Fast objective function (hermes.conic.fast, numba) against trajectory() and pykep."""

import pickle

import numpy as np
import pytest

from hermes.astro import bodies
from hermes.mission.config import MissionConfig, presets_dir
from hermes.conic.model import Mga1dsm


@pytest.mark.parametrize("preset", ["01_merkury_1969", "02_messenger_2004", "04_cassini_1997", "05_maven_2013"])
def test_fast_fitness_matches_trajectory(preset):
    import pygmo as pg
    udp = Mga1dsm(MissionConfig.load(presets_dir() / f"{preset}.json"))
    pop = pg.population(pg.problem(udp), 200, seed=3)
    for x in pop.get_x():
        total = udp.trajectory(x).total_dv
        # numba (conic.fast): Lambert agrees with pykep to ~1e-14, but the flyby periapsis bisection
        # with a burn (1e-7 rp accuracy) amplifies this at individual points to ~0.1 mm/s.
        assert udp.total_dv(x) == pytest.approx(total, rel=1e-9, abs=1e-3)


def test_fast_fitness_matches_trajectory_with_mid_leg_encounter():
    """Parker Solar Probe 2018 with a mid-leg encounter on leg 4 (tests/test_model.py::test_mid_leg_encounter_parker):
    the compiled objective, its 4-leg prefix of the growth stage and the flight-time scan all include the encounter
    cost, as trajectory() does. The looser tolerance than in test_fast_fitness_matches_trajectory is for this x, not
    for the encounter term (both paths give the same encounter cost from the same states): rounding at the 1e-12 level
    between numba and pykep is amplified over the 4-revolution leg 4 into the DSM of leg 5, 2.6 mm/s in the total with
    or without the encounter cost."""
    import json
    from reference import DATA
    from hermes.conic import growth
    from hermes.conic.model import conic_fast
    if conic_fast is None:
        pytest.skip("numba unavailable")
    udp = Mga1dsm(MissionConfig.load(DATA / "parker_2018_loose.json"))
    x = np.array(json.loads((DATA / "parker_2018_loose_reference.json").read_text())["x"])
    traj = udp.trajectory(x)
    assert traj.legs[3].encounter_dv > 1000.0
    assert udp.total_dv(x) == pytest.approx(traj.total_dv, rel=1e-6)
    # The prefix of 4 legs ending with a free flyby of Venus: the costs of legs 1-4 and the launch.
    n = 4
    args = growth.arguments(udp, conic_fast.arguments(udp), n)
    z = x[growth.indices(udp, n, False)]
    legs = traj.legs[:n]
    expected = (sum(leg.dsm_dv + leg.flyby_dv * (udp.FREE_WEIGHT if leg.flyby_free else 1.0) + leg.encounter_dv
                    for leg in legs) + udp.launch_costs(traj.vinf_launch)[1])
    assert conic_fast.total_dv(z, *args) == pytest.approx(expected, rel=1e-6)
    t = 6 + 4 * (n - 1) - 1
    cost, _ = conic_fast.scan_leg(z.copy(), np.array([t - 1], dtype=np.int64), np.array([[z[t - 1]]]), t,
                                  np.array([z[t]]), growth.NAN_COST, args)
    assert cost[0] == conic_fast.total_dv(z, *args)


def test_lambert_nan_input():
    """A NaN position or time of flight is not a solution (the objective then falls back to trajectory()), not an
    exception: in an island process it ended the whole optimization."""
    pytest.importorskip("numba")
    import pykep as pk
    from hermes.conic import fast as cf
    nan = float("nan")
    assert not cf.lambert((nan, 1e11, 0.0), (1e11, 0.0, 0.0), 1e7, pk.MU_SUN, 6)[2]
    assert not cf.lambert((1e11, 0.0, 0.0), (0.0, 1e11, 0.0), nan, pk.MU_SUN, 6)[2]


def test_conic_fast_kernels_match_pykep():
    """Lambert, free flight and flybys ported to numba give the same results as pykep, the ephemeris tables as
    EphemerisTable."""
    pytest.importorskip("numba")
    import pykep as pk
    from hermes.conic import fast as cf
    rng = np.random.default_rng(1)
    mu, au = pk.MU_SUN, pk.AU
    for _ in range(300):
        r1 = tuple(rng.normal(size=3) * au * rng.uniform(0.3, 5))
        r2 = tuple(rng.normal(size=3) * au * rng.uniform(0.3, 5))
        tof, revs = rng.uniform(5, 3000) * 86400, int(rng.integers(0, 5))
        lp = pk.lambert_problem(r1, r2, tof, mu, False, revs)
        v0, v1, ok = cf.lambert(r1, r2, tof, mu, revs)
        assert ok and len(v0) == len(lp.v0)
        assert np.allclose(v0, lp.v0, rtol=1e-12, atol=1e-6) and np.allclose(v1, lp.v1, rtol=1e-12, atol=1e-6)
        v, t = tuple(rng.normal(size=3) * rng.uniform(5e3, 60e3)), rng.uniform(-2000, 2000) * 86400
        r_ref, v_ref = pk.propagate_lagrangian([r1, v], t, mu)
        r, vv, ok = cf.propagate_lagrangian(r1, v, t, mu)
        assert ok and np.allclose(r, r_ref, rtol=1e-11) and np.allclose(vv, v_ref, rtol=1e-11)
        v_in, v_pla = tuple(rng.normal(size=3) * 1e4), tuple(rng.normal(size=3) * 3e4)
        rp, beta = rng.uniform(3e6, 1e8), rng.uniform(-6, 6)
        assert np.allclose(cf.fb_vout(v_in, v_pla, rp, beta, 4e14), pk.fb_vout(v_in, v_pla, rp, beta, 4e14),
                           rtol=1e-14, atol=1e-9)
        assert cf.fb_dv(v_in, v_pla, 4e14, rp) == pytest.approx(pk.fb_dv(v_in, v_pla, 4e14, rp), rel=1e-12)
    # Ephemeris tables: the Hermite interpolation of EphemerisTable, NaN (not ok) outside the table.
    for key in ("mercury", "earth", "jupiter", "neptune"):
        body = bodies.Body(key, "de440")
        body.tabulate(-1000.0, 2000.0)
        r_tab, v_tab = body.table._arrays
        tab_r, tab_v = r_tab[None], v_tab[None]
        tab_n, tab_t = np.array([len(r_tab)]), np.array([[body.table.t0, body.table.step, body.table.t_end]])
        for t in rng.uniform(-1000.0, 2000.0, 50):
            r, v, ok = cf._eph(0, t, tab_r, tab_v, tab_n, tab_t)
            r_ref, v_ref = body.table.eph_mjd(t)
            assert ok and np.allclose(r, r_ref, rtol=1e-14, atol=0) and np.allclose(v, v_ref, rtol=1e-14, atol=0)
        assert not cf._eph(0, body.table.t_end + 1.0, tab_r, tab_v, tab_n, tab_t)[2]


def test_conic_fast_used_and_falls_back():
    """The objective is computed with numba; a point numba cannot compute (instant outside the ephemeris
    table) falls back to trajectory()."""
    pytest.importorskip("numba")
    from hermes.conic import fast as cf
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "05_maven_2013.json"))     # DE440 - tables
    x = np.array(udp.get_bounds()[0])
    assert udp.total_dv(x) == pytest.approx(udp.trajectory(x).total_dv, rel=1e-9, abs=1e-3)
    assert udp._fast and np.isfinite(cf.total_dv(x, *udp._fast))
    outside = x.copy()
    outside[0] -= 30.0                                                         # before the start of the table
    assert np.isnan(cf.total_dv(outside, *udp._fast))
    assert udp.total_dv(outside) == udp.trajectory(outside).total_dv
    # The copy for an island process carries no numba arguments (built in place).
    assert pickle.loads(pickle.dumps(udp))._fast is None
