"""Conic model (hermes.conic.model): trajectory and objective function, DSM, flybys, resonances, arc centres."""

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest

from report_text import plan_text
from reference import DATA, REFERENCE, REFERENCE_DV, merkury_1969, set_dsm, powered_merkury

from hermes.astro import bodies
from hermes.mission import run_store
from hermes.mission.config import Leg, MissionConfig, presets_dir
from hermes.conic.model import Mga1dsm, hyperbolic_burn


def test_regression_merkury_1969():
    udp = Mga1dsm(merkury_1969())
    assert udp.fitness(REFERENCE["x"])[0] == pytest.approx(REFERENCE_DV, rel=1e-12)


def test_trajectory_consistent_with_fitness():
    udp = Mga1dsm(merkury_1969())
    traj = udp.trajectory(REFERENCE["x"])
    assert traj.total_dv == pytest.approx(traj.dsm_total + traj.arrival_dv)
    assert len(traj.legs) == 5
    assert [leg.origin for leg in traj.legs] == udp.names[:-1]


def test_hyperbolic_burn_analytic():
    mu, rp = 3.986004418e14, 6578e3
    # v∞ = 0 from a circular orbit: escape speed minus circular speed.
    assert hyperbolic_burn(0.0, mu, rp) == pytest.approx(np.sqrt(2 * mu / rp) - np.sqrt(mu / rp))
    # Entering a parabolic orbit (e -> 1) at v∞ = 0 costs nothing.
    assert hyperbolic_burn(0.0, mu, rp, e=1.0) == pytest.approx(0.0, abs=1e-9)


def _earth_mars(target_type, **extra):
    return MissionConfig(legs=[Leg("earth", [150, 300])], target="mars",
                         target_type=target_type, target_e=0.0, **extra)


def test_target_types():
    x = [11000.0, 0.3, 0.6, 3000.0, 0.5, 250.0]
    orbit = Mga1dsm(_earth_mars("orbit")).trajectory(x)
    rdv = Mga1dsm(_earth_mars("rendezvous")).trajectory(x)
    flyby = Mga1dsm(_earth_mars("flyby")).trajectory(x)
    limited = Mga1dsm(_earth_mars("flyby", flyby_vinf_max_kms=1.0)).trajectory(x)

    vinf = orbit.vinf_arrival
    mars = bodies.CATALOG["mars"]
    rp = mars.radius + 200e3
    assert orbit.arrival_dv == pytest.approx(hyperbolic_burn(vinf, mars.mu, rp))
    assert rdv.arrival_dv == pytest.approx(vinf)
    assert flyby.arrival_dv == 0.0
    assert limited.arrival_dv == pytest.approx(max(0.0, vinf - 1000.0))
    # Same trajectory, only the arrival cost differs.
    assert orbit.dsm_total == pytest.approx(flyby.dsm_total)


def test_departure_burn_toggle():
    x = [11000.0, 0.3, 0.6, 3000.0, 0.5, 250.0]
    without = Mga1dsm(_earth_mars("flyby")).trajectory(x)
    with_burn = Mga1dsm(_earth_mars("flyby", include_departure_burn=True)).trajectory(x)
    earth = bodies.CATALOG["earth"]
    expected = hyperbolic_burn(3000.0, earth.mu, earth.radius + 200e3)
    assert with_burn.departure_dv == pytest.approx(expected)
    assert with_burn.total_dv - without.total_dv == pytest.approx(expected)


def test_udp_pickle_de440():
    cfg = _earth_mars("orbit", ephemeris="de440")
    udp = Mga1dsm(cfg)
    x = [11000.0, 0.3, 0.6, 3000.0, 0.5, 250.0]
    before = udp.fitness(x)[0]
    clone = pickle.loads(pickle.dumps(udp))
    # An island process receives ephemeris tables, but not SPICE objects.
    assert all(b.table is not None and b._planet is None for b in clone._bodies)
    assert clone.fitness(x)[0] == pytest.approx(before, rel=1e-14)
    assert all(b._planet is None for b in clone._bodies)  # fitness did not need SPICE


def test_powered_flyby_matches_unpowered():
    import pykep as pk
    from hermes.conic.model import powered_flyby
    mu, radius = bodies.CATALOG["venus"].mu, bodies.CATALOG["venus"].radius
    v_pla = np.array([0.0, 35000.0, 0.0])
    v_in = v_pla + np.array([4000.0, 1500.0, -800.0])
    for rp in (1.1 * radius, 3.0 * radius, 12.0 * radius):
        v_out = np.array(pk.fb_vout(v_in, v_pla, rp, 0.7, mu))
        dv, rp_found = powered_flyby(v_in - v_pla, v_out - v_pla, mu, 1.05 * radius)
        # A flyby that gravity performs on its own requires no burn.
        assert dv == pytest.approx(0.0, abs=1e-3)
        assert rp_found == pytest.approx(rp, rel=1e-5)


def test_powered_flyby_needs_burn():
    from hermes.conic.model import powered_flyby
    mu, radius = bodies.CATALOG["venus"].mu, bodies.CATALOG["venus"].radius
    v_in = np.array([4000.0, 0.0, 0.0])
    v_out = np.array([0.0, 5000.0, 0.0])  # change of magnitude and a 90° turn
    dv, rp = powered_flyby(v_in, v_out, mu, 1.05 * radius)
    # A burn at periapsis (Oberth effect) is cheaper than the v∞ vector difference.
    assert 0 < dv < np.linalg.norm(v_out - v_in)
    assert rp >= 1.05 * radius


@pytest.mark.parametrize("dsm_legs", [[False] * 5, [False, True, False, True, False], [True, False, True, False, True]])
def test_no_dsm_legs_fast_matches_trajectory(dsm_legs):
    import pygmo as pg
    cfg = merkury_1969()
    set_dsm(cfg, dsm_legs)
    udp = Mga1dsm(cfg)
    for x in pg.population(pg.problem(udp), 150, seed=4).get_x():
        traj = udp.trajectory(x)
        assert udp.total_dv(x) == pytest.approx(traj.total_dv, rel=1e-9, abs=1e-3)   # numba, as above
        for leg, on in zip(traj.legs, dsm_legs):
            assert leg.dsm == on
            if not on:
                assert leg.dsm_dv == 0.0 and leg.t_dsm == leg.t_start
            else:
                assert leg.flyby_dv == 0.0


def test_no_dsm_first_leg_launch_excess():
    cfg = merkury_1969()
    set_dsm(cfg, [False, True, True, True, True])
    udp = Mga1dsm(cfg)
    import pygmo as pg
    for x in pg.population(pg.problem(udp), 100, seed=9).get_x():
        traj = udp.trajectory(x)
        earth = bodies.CATALOG["earth"]
        rp = earth.radius + 200e3
        expected = max(0.0, hyperbolic_burn(traj.vinf_launch, earth.mu, rp)
                       - hyperbolic_burn(cfg.vinf_launch_kms[1] * 1e3, earth.mu, rp))
        assert traj.launch_excess_dv == pytest.approx(expected)


def test_powered_fb_vout_matches_pykep_and_geometry():
    import math
    import pykep as pk
    from hermes.conic.model import powered_fb_vout
    v_in, v_pla, mu, rp = [30e3, 5e3, 1e3], [27e3, 9e3, -500.0], 3.24859e14, 6.4e6
    for beta in (0.0, 1.1, -2.5):
        v_out, dv = powered_fb_vout(v_in, v_pla, rp, beta, mu, 1.0)
        assert np.allclose(v_out, pk.fb_vout(v_in, v_pla, rp, beta, mu), rtol=0, atol=1e-6) and dv == 0.0
    rel_in = np.subtract(v_in, v_pla)
    vi = np.linalg.norm(rel_in)
    for ratio in (0.8, 1.3):
        v_out, dv = powered_fb_vout(v_in, v_pla, rp, 0.7, mu, ratio)
        rel_out = np.subtract(v_out, v_pla)
        vo = np.linalg.norm(rel_out)
        assert vo == pytest.approx(ratio * vi)
        turn = math.acos(rel_in @ rel_out / (vi * vo))
        expected = math.asin(1 / (1 + rp * vi**2 / mu)) + math.asin(1 / (1 + rp * vo**2 / mu))
        assert turn == pytest.approx(expected)
        assert dv == pytest.approx(abs(math.sqrt(vo**2 + 2 * mu / rp) - math.sqrt(vi**2 + 2 * mu / rp)))


def test_powered_flyby_with_dsm_model():
    import pygmo as pg
    from hermes.conic.flyby import flybys
    from hermes.report.plan import build_plan
    udp = Mga1dsm(powered_merkury())
    assert len(udp.get_bounds()[0]) == udp.base_dim + 4 and sorted(udp.ratio_index) == [1, 2, 3, 4]
    # Old result with k = 1: same trajectory and Δv as without the option.
    x = run_store.adapt_x(udp, REFERENCE["x"])
    assert x[udp.base_dim:] == [1.0] * 4
    assert udp.fitness(x)[0] == pytest.approx(REFERENCE_DV, rel=1e-9)
    # The fast path agrees with the full trajectory.
    for xr in pg.population(pg.problem(udp), 150, seed=5).get_x():
        traj = udp.trajectory(xr)
        assert udp.total_dv(xr) == pytest.approx(traj.total_dv, rel=1e-9, abs=1e-6)
        assert all(leg.flyby_powered and leg.dsm for leg in traj.legs[1:])
    # A powered flyby at a DSM shows in the report: burn at Pe, two budget entries.
    x[udp.ratio_index[1]] = 1.2
    traj = udp.trajectory(x)
    leg = traj.legs[1]
    fb = flybys(udp, traj)[0]
    assert leg.flyby_dv > 1 and fb.powered and fb.burn_dv == pytest.approx(leg.flyby_dv)
    assert fb.vinf_out == pytest.approx(1.2 * fb.vinf_in)
    plan = build_plan(udp, traj)
    labels = [b[0] for b in plan.budget]
    assert any(label.startswith("przelot Wenus z napędem") for label in labels)
    assert any(label.startswith("DSM 2") for label in labels)
    assert traj.total_dv == pytest.approx(udp.fitness(x)[0])


def test_free_flyby():
    """Free flyby on a leg without DSM: no burn, v∞ mismatch weighted in the objective."""
    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    base = merkury_1969()
    set_dsm(base, [True, True, False, True, True])
    powered = Mga1dsm(base)
    free_cfg = MissionConfig.from_dict(base.to_dict())
    free_cfg.legs[2].pe_burn = False
    free = Mga1dsm(free_cfg)
    x = ref["x"]
    tp, tf = powered.trajectory(x), free.trajectory(x)
    leg = tf.legs[2]
    assert leg.flyby_free and not leg.flyby_powered and tp.legs[2].flyby_powered
    assert leg.flyby_dv == pytest.approx(tp.legs[2].flyby_dv)          # same geometry
    assert tf.total_dv == pytest.approx(tp.total_dv + (Mga1dsm.FREE_WEIGHT - 1) * leg.flyby_dv)
    assert free.fitness(x)[0] == pytest.approx(tf.total_dv, rel=1e-9)  # the fast objective agrees


def test_resonance_legs():
    """Resonant k:n legs: flight time n × planet period ± days, arc with k probe revolutions, penalty if
    missing; the objective still agrees with trajectory()."""
    from hermes.conic.model import RESONANCE_PENALTY
    from hermes.conic.analysis import resonance
    from hermes.report.plan import build_plan

    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    cfg = MissionConfig.load(presets_dir() / "01_merkury_1969.json")
    plain = Mga1dsm(cfg).trajectory(ref["x"])
    for leg, res in zip(cfg.legs[2:], ([2, 3, 10.0], [4, 5, 10.0], [4, 5, 15.0])):
        leg.resonance = res
    assert cfg.validate() == []
    bounds = cfg.leg_tof_bounds()
    assert bounds[:2] == [leg.tof_days for leg in cfg.legs[:2]]
    assert bounds[2] == pytest.approx([3 * 87.969 - 10, 3 * 87.969 + 10])
    udp = Mga1dsm(cfg)
    lb, ub = udp.get_bounds()
    x = np.clip(ref["x"], lb, ub)
    traj = udp.trajectory(x)
    assert traj.total_dv == pytest.approx(plain.total_dv, abs=1e-6)       # same arc choice
    assert udp.fitness(x)[0] == pytest.approx(traj.total_dv, rel=1e-12)
    for i, (k, n) in ((2, (2, 3)), (3, (4, 5)), (4, (4, 5))):
        leg = traj.legs[i]
        assert leg.resonance == (k, n) and leg.resonance_ok
        assert round(resonance(udp, i, leg).craft) == k                 # revolutions computed from the periods
    text = plan_text(build_plan(udp, traj))
    assert "wymagany rezonans: 2:3" in text and "NIE SPEŁNIONY" not in text
    # Resonance impossible for this vector: a different arc or a penalty, still consistent with trajectory().
    cfg.legs[2].resonance = [5, 3, 10.0]
    udp = Mga1dsm(cfg)
    traj = udp.trajectory(x)
    assert udp.fitness(x)[0] == pytest.approx(traj.total_dv, rel=1e-12)
    assert traj.total_dv > plain.total_dv
    if not traj.legs[2].resonance_ok:
        assert traj.total_dv >= RESONANCE_PENALTY
        assert "NIE SPEŁNIONY" in plan_text(build_plan(udp, traj))
    # Validation: resonance only from a planet to itself, k, n ≥ 1, tolerance > 0.
    for leg in cfg.legs:
        leg.resonance = None
    cfg.legs[0].resonance = [1, 1, 5.0]
    assert any("tej samej planety" in e for e in cfg.validate())
    cfg.legs[0].resonance = None
    cfg.legs[2].resonance = [0, 3, 10.0]
    assert any("k ≥ 1" in e for e in cfg.validate())
    cfg.legs[2].resonance = [2, 1, 100.0]
    assert any("tolerancja" in e for e in cfg.validate())


def test_resonance_not_in_lowest_terms_rejected():
    """k:n with gcd(k, n) > 1 is the reduced resonance flown several times: the probe would meet the planet inside the
    leg (a mid-leg encounter), so validation refuses it; a reduced k:n is accepted."""
    from hermes.i18n import tr
    cfg = merkury_1969()
    cfg.max_revs = 6
    for k, n in ((4, 2), (6, 3)):
        cfg.legs[2].resonance = [k, n, 10.0]
        g = math.gcd(k, n)
        expected = tr("mission.leg_i_resonance_not_reduced", i=3, k=k, n=n, kr=k // g, nr=n // g, g=g,
                      body=bodies.body_name("mercury"))
        assert expected in cfg.validate()
    for k, n in ((3, 2), (2, 1)):
        cfg.legs[2].resonance = [k, n, 10.0]
        assert cfg.validate() == []


def _parker(stem):
    """Parker Solar Probe 2018 runs of 0.50.0 (DE440, arcs around the Sun) stored in tests/data: (udp, x)."""
    cfg = MissionConfig.load(DATA / f"{stem}.json")
    return Mga1dsm(cfg), json.loads((DATA / f"{stem}_reference.json").read_text())["x"]


def test_mid_leg_encounter_parker():
    """Parker Solar Probe 2018, loose leg times (run 2026-12-11_15-39-05, 224.4 m/s in 0.50.0): leg 4 Venus → Venus
    is 2:1 flown twice (449.39 d, 4 probe revolutions), and half-way the probe passes 4 420 km from the centre of
    Venus; the encounter costs the objective the deflection Venus would give there. The tight-times run
    (2026-12-10_12-46-35, leg 4 2:1 once) has no encounter and keeps its 142.5 m/s."""
    from hermes.i18n import tr
    from hermes.report.plan import build_plan
    udp, x = _parker("parker_2018_loose")
    traj = udp.trajectory(x)
    costs = [leg.encounter_dv for leg in traj.legs]
    assert costs[3] > 1000.0
    assert [c for i, c in enumerate(costs) if i != 3] == [0.0] * 6
    assert [i for i, leg in enumerate(traj.legs) if leg.encounter] == [3]
    leg = traj.legs[3]
    assert leg.encounter.body == "venus"
    assert leg.encounter.miss == pytest.approx(4420e3, abs=50e3)
    assert leg.encounter.t - leg.t_start == pytest.approx(224.70, abs=0.05)
    assert leg.encounter.speed == pytest.approx(22.3e3, abs=100.0)
    assert traj.total_dv - costs[3] == pytest.approx(224.4, abs=0.05)
    text = plan_text(build_plan(udp, traj))
    assert tr("report.mid_leg_encounter") in text and "4 420 km" in text
    assert f"{tr('report.mid_leg_encounters_budget')} {costs[3]:.1f}" in text

    udp, x = _parker("parker_2018_tight")
    traj = udp.trajectory(x)
    assert all(leg.encounter_dv == 0.0 and leg.encounter is None for leg in traj.legs)
    assert traj.total_dv == pytest.approx(142.5, abs=0.05)
    assert tr("report.mid_leg_encounter") not in plan_text(build_plan(udp, traj))


def test_encounter_cost_function():
    """The cost of a pass: the hyperbolic deflection less its value at the cut-off, zero at and beyond the cut-off,
    continuous there and decreasing with the miss distance. Venus at 22.3 km/s: 6.5 km/s at 4 420 km, about 31 m/s at
    one sphere of influence."""
    from hermes.astro.formulas import soi_radius
    from hermes.conic.encounter import ENCOUNTER_SOI, deflection, encounter_cost
    import pykep as pk
    mu = bodies.CATALOG["venus"].mu
    soi = soi_radius(0.723 * pk.AU, mu, pk.MU_SUN)
    cut, v = ENCOUNTER_SOI * soi, 22.3e3
    assert cut == pytest.approx(1.85e9, rel=0.01)
    assert encounter_cost(4420e3, v, mu, cut) == pytest.approx(6500.0, rel=0.01)
    assert encounter_cost(soi, v, mu, cut) == pytest.approx(31.0, rel=0.05)
    assert encounter_cost(cut, v, mu, cut) == 0.0
    assert encounter_cost(2.0 * cut, v, mu, cut) == 0.0
    assert 0.0 < encounter_cost(cut * (1 - 1e-6), v, mu, cut) < 1e-4          # continuous at the cut-off
    misses = np.geomspace(1e6, cut, 50)
    costs = [encounter_cost(b, v, mu, cut) for b in misses]
    assert all(a > b for a, b in zip(costs, costs[1:-1]))
    assert costs[0] == pytest.approx(deflection(1e6, v, mu) - deflection(cut, v, mu))


def test_resonance_degenerate_state():
    """Degenerate state (velocity along the radius - zero angular momentum, e.g. a flyby at the edge of the
    variable range): a NaN angle does not break the objective, the solution simply does not satisfy
    resonance."""
    from types import SimpleNamespace
    from hermes.conic.model import _swept, resonant_solutions
    r1, r2 = (1.0e11, 0.0, 0.0), (0.0, 1.0e11, 0.0)
    assert np.isnan(_swept(r1, r2, (0.0, 0.0, 0.0)))
    lp = SimpleNamespace(v0=[(3.0e4, 0.0, 0.0), (0.0, 3.0e4, 0.0)])     # first: radial motion
    # Solution 1 is an arc with one full turn: 1¼ revolutions → k = 1; radial (0) skipped.
    assert resonant_solutions(lp, r1, r2, 1) == [1]
    assert resonant_solutions(lp, r1, r2, 1, before=float("nan")) == []


def test_inner_only_is_sun():
    """Sequence without outer planets: every leg is computed around the Sun with μ☉."""
    import pykep as pk
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    assert set(udp.leg_centers) == {"sun"} and udp.leg_mu == [pk.MU_SUN] * len(udp.leg_centers)


@pytest.mark.parametrize("preset", ["06_voyager2_1977", "04_cassini_1997"])
def test_barycentric_center(preset):
    """Arcs around the barycenter on the legs to or from outer planets (Voyager 2: every leg, Cassini: from Jupiter
    on): the objective (numba and pykep) agrees with trajectory(), results are in the heliocentric frame, and each
    leg's model arc (around its center) brings the probe to the target planet."""
    import pygmo as pg
    import pykep as pk
    cfg = MissionConfig.load(presets_dir() / f"{preset}.json")
    assert not cfg.validate()
    udp = Mga1dsm(cfg)
    assert udp.leg_mu[-1] > pk.MU_SUN
    assert [mu == pk.MU_SUN for mu in udp.leg_mu] == [c == "sun" for c in udp.leg_centers]
    assert ("sun" in udp.leg_centers) == (preset == "04_cassini_1997")
    pop = pg.population(pg.problem(udp), 30, seed=5)
    for x in pop.get_x():
        traj = udp.trajectory(x)
        assert udp.total_dv(x) == pytest.approx(traj.total_dv, rel=1e-9, abs=1e-3)
        for i, leg in enumerate(traj.legs):
            r_pl, v_pl = udp.planets[i].eph_mjd(leg.t_start)      # heliocentric
            # The difference is only the table interpolation relative to the barycenter (meters, mm/s).
            assert np.allclose(leg.r_start, r_pl, rtol=0, atol=50.0)
            assert np.allclose(leg.v_planet_start, v_pl, rtol=0, atol=1e-3)
            if np.linalg.norm(leg.v_dsm_after) > 1e5:
                continue       # random x: Lambert arcs with thousands of km/s, ill-conditioned in both models
            if i > 0:
                # Leg junction (also the frame junction between a Sun and a barycentre leg): the same arrival v∞ in both frames.
                prev = traj.legs[i - 1]
                assert np.allclose(leg.v_in - leg.v_planet_start, prev.v_arrival - v_pl, rtol=0, atol=2e-3)
            r_end = udp.kepler_arc(leg.r_dsm, leg.v_dsm_after, leg.t_dsm,
                                   [(leg.t_end - leg.t_dsm) * pk.DAY2SEC], i)[0]
            r_target = udp.planets[i + 1].eph_mjd(leg.t_end)[0]
            assert np.linalg.norm(r_end - r_target) < 50.0 + 1e-9 * np.linalg.norm(r_target)
        # The same arc around the Sun with μ☉ misses the planet (a different model, not just an offset).
        leg = traj.legs[-1]
        miss = np.linalg.norm(np.array(pk.propagate_lagrangian(
            [leg.r_dsm, leg.v_dsm_after], (leg.t_end - leg.t_dsm) * pk.DAY2SEC, pk.MU_SUN)[0])
            - udp.planets[-1].eph_mjd(leg.t_end)[0])
        assert miss > 1e3
    assert udp._fast                                              # objective in numba, without pykep
    import pickle
    copy = pickle.loads(pickle.dumps(udp))
    assert copy.total_dv(pop.get_x()[0]) == pytest.approx(udp.total_dv(pop.get_x()[0]), rel=1e-12)
