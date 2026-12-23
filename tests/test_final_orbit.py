"""Target "sun_orbit" (orbit around the Sun after the last flyby): the burn at aphelion (astro.final_orbit), the conic
model and its numba objective, the report and the multiple-shooting "final" node."""

import math

import numpy as np
import pykep as pk
import pytest

from report_text import plan_text

from hermes.astro import frames
from hermes.astro.final_orbit import R_SUN, UNBOUND, apoapsis_burn, time_to_apsis
from hermes.mission.config import Leg, MissionConfig, presets_dir

POLE = frames.icrf_to_ecliptic(frames.pole_icrf("sun"))


def _random_orbits(n, seed=3):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        r = rng.normal(size=3)
        r *= rng.uniform(0.3, 1.0) * pk.AU / np.linalg.norm(r)
        v = rng.normal(size=3)
        v *= rng.uniform(5e3, 45e3) / np.linalg.norm(v)
        yield r, v, rng.uniform(5, 100) * R_SUN, (None if rng.random() < 0.3 else rng.uniform(0, 90))


def test_apoapsis_burn_reaches_targets():
    """After the burn at the next apoapsis the orbit has the target perihelion (when it was higher) and inclination
    (when it was lower), the same apoapsis, and needs no further burn; the apoapsis and time to it agree with Kepler
    propagation."""
    bound = 0
    for r, v, pe_max, i_min in _random_orbits(300):
        b = apoapsis_burn(r, v, pk.MU_SUN, pe_max, POLE, i_min)
        if not b.bound:
            assert b.dv == UNBOUND
            continue
        bound += 1
        r_ap, v_ap = (np.array(x) for x in pk.propagate_lagrangian([r, v], b.t_ap, pk.MU_SUN))
        assert np.allclose(r_ap, b.r_ap, rtol=1e-7) and np.allclose(v_ap, b.v_ap, rtol=1e-7, atol=1e-6)
        assert np.linalg.norm(b.dv_vec) == pytest.approx(b.dv, rel=1e-9, abs=1e-9)
        after = apoapsis_burn(r_ap, v_ap + b.dv_vec, pk.MU_SUN, pe_max, POLE, i_min)
        assert after.dv < 1e-6 * max(b.dv, 1.0)
        assert after.pe == pytest.approx(min(b.pe, pe_max), rel=1e-7)
        assert after.ap == pytest.approx(b.ap, rel=1e-7)
        assert after.inclination == pytest.approx(b.inclination_after, abs=1e-6)
        if i_min is not None:
            assert after.inclination >= i_min - 1e-6
        if b.turn > 0:
            assert after.inclination == pytest.approx(i_min, abs=1e-6)
        r_pe, _ = pk.propagate_lagrangian([r, v], time_to_apsis(r, v, pk.MU_SUN, apo=False), pk.MU_SUN)
        assert np.linalg.norm(r_pe) == pytest.approx(b.pe, rel=1e-7)
    assert bound > 100


def test_apoapsis_burn_free_when_reached():
    """An orbit that meets both targets costs nothing; a higher perihelion costs the speed difference at aphelion."""
    mu, ra, rp = pk.MU_SUN, 0.72 * pk.AU, 10 * R_SUN
    a = (ra + rp) / 2
    va = math.sqrt(mu * (2 / ra - 1 / a))
    r, v = np.array([ra, 0.0, 0.0]), np.array([0.0, va, 0.0])      # in the ecliptic: about 7.25° to the Sun's equator
    b = apoapsis_burn(r, v, mu, 12 * R_SUN, POLE, 5.0)
    assert b.dv == 0.0 and b.t_ap == pytest.approx(0.0, abs=1.0) and b.pe == pytest.approx(rp, rel=1e-9)
    lower = apoapsis_burn(r, v, mu, 5 * R_SUN, POLE)
    va_t = math.sqrt(2 * mu * 5 * R_SUN / (ra * (ra + 5 * R_SUN)))
    assert lower.dv == pytest.approx(va - va_t, rel=1e-9) and lower.turn == 0.0
    assert apoapsis_burn(r, 5 * v, mu, 5 * R_SUN, POLE).dv == UNBOUND


def test_apoapsis_burn_numba_matches():
    pytest.importorskip("numba")
    from hermes.conic import fast as cf
    for r, v, pe_max, i_min in _random_orbits(200, seed=5):
        expected = apoapsis_burn(r, v, pk.MU_SUN, pe_max, POLE, i_min).dv
        cos_i = 2.0 if i_min is None else math.cos(math.radians(i_min))
        assert cf.apoapsis_burn(tuple(r), tuple(v), pk.MU_SUN, pe_max, tuple(POLE), cos_i, UNBOUND) == \
            pytest.approx(expected, rel=1e-12, abs=1e-9)


def _venus_config(**extra):
    values = dict(legs=[Leg("earth", [80, 180])], target="venus", launch_window=["2018-07-15T00:00:00",
                  "2018-08-31T23:59:59"], vinf_launch_kms=[2.5, 4.5], target_type="sun_orbit",
                  target_perihelion_rsun=50.0, target_sun_inclination_deg=10.0, max_revs=1)
    values.update(extra)
    return MissionConfig(**values)


X_VENUS = [6797.0, 0.45, 0.48, 4300.0, 0.5, 84.0, 0.4, 1.2]


def test_sun_orbit_conic_model():
    """The last flyby has [beta, rp/R] at the end of x; the arrival cost is the burn at aphelion of the orbit after it,
    in Python and in the compiled objective."""
    from hermes.conic.model import Mga1dsm
    udp = Mga1dsm(_venus_config())
    lb, ub = udp.get_bounds()
    assert len(lb) == 8 and udp.final_index == 6 and (lb[6], ub[7]) == (-2 * np.pi, 10.0)
    traj = udp.trajectory(X_VENUS)
    venus = udp.planets[-1]
    assert traj.final_rp == pytest.approx(1.2 * venus.radius)
    vinf_out = np.linalg.norm(traj.v_final - traj.v_arrival_planet)
    assert vinf_out == pytest.approx(traj.vinf_arrival, rel=1e-12)       # unpowered
    burn = udp.final_orbit(traj)
    assert traj.arrival_dv == pytest.approx(burn.dv) and burn.dv > 0
    assert traj.total_dv == pytest.approx(traj.dsm_total + burn.dv)
    assert udp.total_dv(X_VENUS) == pytest.approx(traj.total_dv, rel=1e-9)
    rng = np.random.default_rng(2)
    for _ in range(100):
        x = np.asarray(lb) + rng.random(len(lb)) * (np.asarray(ub) - np.asarray(lb))
        assert udp.total_dv(x) == pytest.approx(udp.trajectory(x).total_dv, rel=1e-9, abs=1e-6)
    # Without targets the same trajectory costs only its DSM.
    free = Mga1dsm(_venus_config(target_perihelion_rsun=500.0, target_sun_inclination_deg=-1.0))
    assert free.trajectory(X_VENUS).arrival_dv == 0.0


def test_sun_orbit_config_validation():
    assert _venus_config().validate() == []
    cfg = _venus_config(target_perihelion_rsun=0.5, target_sun_inclination_deg=95.0)
    assert len(cfg.validate()) == 2
    assert _venus_config().target_sun_inclination == 10.0
    assert _venus_config(target_sun_inclination_deg=-1.0).target_sun_inclination is None
    assert _venus_config().target_perihelion == pytest.approx(50 * 695_700e3)


def test_sun_orbit_report():
    """Conic report: the last flyby as a flyby, the burn at aphelion as a maneuver, then the orbit around the Sun at
    its first perihelion with the targets reached."""
    from hermes.conic.model import Mga1dsm
    from hermes.report.plan import build_plan
    udp = Mga1dsm(_venus_config())
    traj = udp.trajectory(X_VENUS)
    plan = build_plan(udp, traj)
    kinds = [ev.kind for ev in plan.events]
    assert kinds[-3:] == ["flyby", "arrival", "arrival"]
    burn, final = plan.events[-2:]
    assert burn.dv == pytest.approx(traj.arrival_dv) and burn.burn_frames[0].frame == "helio"
    assert final.dv is None and final.t > burn.t
    text = plan_text(plan)
    assert "50.00 R☉" in text and text.count(": reached)") == 2
    assert any(row[3] == "arrival" and row[1] == pytest.approx(traj.arrival_dv) for row in plan.budget)


@pytest.mark.parametrize("name", ["10_parker_solar_probe_2018.json", "11_solar_orbiter_2020.json"])
def test_sun_orbit_presets(name):
    from hermes.conic.model import Mga1dsm
    cfg = MissionConfig.load(presets_dir() / name)
    assert cfg.target_type == "sun_orbit" and cfg.validate() == []
    udp = Mga1dsm(cfg)
    assert len(udp.get_bounds()[0]) == udp.final_index + 2


def test_final_node_cost_gradient():
    """The multiple-shooting "final" node charges the burn at aphelion of its osculating orbit around the Sun; the
    gradient of that term matches central differences of the node variables."""
    from types import SimpleNamespace
    from hermes.nbody import multishoot as ms
    cfg = SimpleNamespace(target_perihelion=50 * R_SUN, target_sun_inclination=10.0, target_type="sun_orbit")
    node = ms.Node("final", 0.0, 0, "sun", pk.MU_SUN, np.array([0.7 * pk.AU, 1e9, 2e9, -2e3, 30e3, 1e3]),
                   pole=frames.pole_icrf("sun"))
    node.layout()
    problem = ms.Problem.__new__(ms.Problem)
    problem.cfg = cfg
    cost, grad = problem._final_cost(node, node.state)
    assert cost > 0 and grad[0] == 0.0
    for k, h in zip(range(6), [1e4] * 3 + [1e-2] * 3):
        e = np.zeros(6)
        e[k] = h
        fd = (problem._final_cost(node, node.state + e)[0] - problem._final_cost(node, node.state - e)[0]) / (2 * h)
        assert grad[1 + k] == pytest.approx(fd, rel=1e-4, abs=1e-9)


def _venus_nbody():
    """The test mission (Earth → Venus, then an orbit around the Sun with a perihelion of at most 50 R☉ and an
    inclination of at least 10°) and its n-body recalculation (multiple shooting, impulses): the burn at aphelion
    after the flyby, the orbit at the first perihelion (track thinned to 242 points)."""
    import json
    from reference import DATA
    from hermes import nbody
    from hermes.conic.model import Mga1dsm
    udp = Mga1dsm(MissionConfig.load(DATA / "sun_orbit_venus.json"))
    traj = udp.trajectory(json.loads((DATA / "sun_orbit_venus_reference.json").read_text())["x"])
    res = nbody.NbodyResult.from_dict(json.loads((DATA / "sun_orbit_venus_nbody.json").read_text()))
    return udp, traj, res


def test_sun_orbit_nbody_report():
    """N-body report: the last flyby named as a flyby, the burn at aphelion as a maneuver of its own (not a capture
    at the arrival), the orbit at the first perihelion (to the second) with the targets reached; the result keeps
    the final orbit through saving."""
    import json
    from hermes import nbody
    from hermes.i18n import tr
    from hermes.report.nbody_plan import build_nbody_plan
    from hermes.report.nbody_scene import build_scene
    udp, traj, res = _venus_nbody()
    back = nbody.NbodyResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.final_orbit == res.final_orbit and back.final_orbit["perihelion"]
    plan = build_nbody_plan(udp, traj, res)
    titles = [ev.title for ev in plan.events]
    assert titles[-3:] == [tr("common.flyby_n_body", n=1, body="Wenus"), tr("label.aphelion_burn"),
                           tr("report.final_orbit_title")]
    burn = plan.events[-2]
    assert burn.dv == pytest.approx(next(m for m in res.maneuvers if m.kind == "arrival").dv_norm)
    assert plan.events[-3].dv is None                      # no capture burn at the last flyby
    text = plan_text(plan)
    assert "50.00 R☉" in text and text.count(": reached)") == 2
    assert tr("nbody_report.first_perihelion_date", date="2019-05-20 05:08:41 UTC") in text
    scene = build_scene(udp, traj, res)
    # The track goes on to the perihelion; the arrival point is still the last flyby.
    assert np.linalg.norm(scene.arrival) == pytest.approx(np.linalg.norm(traj.r_arrival_planet) / pk.AU, rel=1e-2)
    assert scene.arrival_flyby.helio_state is not None
