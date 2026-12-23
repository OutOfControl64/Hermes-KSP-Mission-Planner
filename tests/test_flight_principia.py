"""Probe flight in the Principia model (the only flight model since 0.43.0): choice of harmonics for the
probe, agreement with the former full field near a planet, time in the burn model, body motion as in
BodyCache, the distance guard, storage and report."""

import dataclasses
import json
import math

import numpy as np
import pytest

from report_text import plan_text
from reference import DATA
from nbody_cases import earth_full, parking

from hermes import nbody
from hermes.principia import geopotential as pg


def _with_flight(s, lo=(), **kw):
    return dataclasses.replace(s, flight=nbody.FlightPhysics(tuple(sorted(lo)), s.numerics.geopotential_tolerance,
                                                             **kw))


def test_probe_groups_selection(system):
    """Exactly the harmonic groups not damped out at the smallest distance act on the probe: in a parking
    orbit all of Earth's degrees, far from Venus only the farthest-reaching ones; not the Sun's J2."""
    s = _with_flight(system, [("Earth", 6578e3), ("Venus", 1e8)])
    got = {s.bodies[i].name: (groups, lo) for i, _, groups, lo in nbody.probe_groups(s)}
    assert "Sun" not in got                                      # default 0.1 AU, J2 fades out at about 0.05 AU
    earth, lo = got["Earth"]
    assert lo == 6578e3 and max(G.degree for G in earth) == 10
    assert {"J2", "C22"} <= {G.label for G in earth}
    for name in ("Venus", "Moon", "Jupiter"):
        i = s.index(name)
        g = pg.body_geopotential(s.bodies[i], s.flight.tolerance)
        lo = s.flight.lo(s, i)
        kept = {G.label for G in got.get(name, ([], 0))[0]}
        assert kept == {G.label for G in g.groups if G.outer > lo}, name
    assert "n=10" not in {G.label for G in got["Venus"][0]}
    assert s.flight.lo(s, s.index("Moon")) == pytest.approx(nbody.default_lo(s, s.index("Moon")))
    note = nbody.probe_note(nbody.probe_info(s))
    assert "Ziemia: J2, C22, stopnie 3–10" in note and "J2 Słońca na sondę nie działa" in note
    # with_min_lo does not raise the distance.
    s2 = nbody.with_min_lo(s, {"Earth": 1e9, "Venus": 5e6})
    assert s2.flight.lo(s2, s2.index("Earth")) == 6578e3 and s2.flight.lo(s2, s2.index("Venus")) == 5e6



def test_small_bodies_outside_sequence(system):
    """An asteroid outside the sequence (Vesta; in Sol also Pallas, Psyche, Ida, Eros, Ryugu) puts none of its
    harmonics on the probe, a moon or planet keeps half of its sphere of influence; the guard still catches an
    approach within the asteroid's reach, and in the sequence its distance is the one given."""
    s = _with_flight(system)
    vesta = s.index("Vesta")
    g = pg.body_geopotential(s.bodies[vesta], s.flight.tolerance)
    assert g is not None and s.flight.lo(s, vesta) == pytest.approx(g.outer)
    assert vesta not in {i for i, *_ in nbody.probe_groups(s)}
    moon = s.index("Moon")
    assert nbody.default_lo(s, moon) < pg.body_geopotential(s.bodies[moon], s.flight.tolerance).outer
    s2 = _with_flight(system, [("Vesta", 1e6)])
    assert vesta in {i for i, *_ in nbody.probe_groups(s2)}
    states = lambda times: np.tile(np.concatenate([np.concatenate([b.r0 / nbody.AU, b.v0]) for b in s.bodies]),
                                   (len(times), 1))
    near = (s.bodies[vesta].r0 - s.bodies[0].r0 + np.array([0.5 * g.outer, 0, 0])) / nbody.AU
    assert "Vesta" in nbody.probe_lo_violations(s, states, [(s.epoch, *near)])

def _probe_rhs(s, **kw):
    """Function: (state of all variables, time) -> particle acceleration (AU/T²)."""
    import heyoka as hy
    order, rhs, X, V = nbody.equations(s, 1, **kw)
    j = len(s.bodies)
    f = hy.cfunc([rhs[f"{c}_{j}"] for c in ("vx", "vy", "vz")], [hy.expression(n) for n in order])
    return order, f


def test_probe_field_matches_departure_field(system):
    """Near Earth (all degrees before the damping threshold) the probe in the Principia model feels the
    same field as the J2 term plus the full undamped geopotential (``nbody.geopotential_acceleration``, the field of
    the former "departure" mode), at any Earth rotation."""
    import heyoka as hy
    s = earth_full(system)
    T = math.sqrt(nbody.AU**3 / s.bodies[0].mu)
    new = _with_flight(s, [("Earth", 6500e3)])
    order_n, f_new = _probe_rhs(new, time=hy.time)
    order_o, rhs_o, X, _ = nbody.equations(s, 1)             # without FlightPhysics: point masses and J2
    j, earth = len(s.bodies), s.bodies[1]
    full = nbody.geopotential_acceleration([X[j][k] - X[1][k] for k in range(3)], earth, earth.mu / s.bodies[0].mu,
                                           earth.reference_radius / nbody.AU, pg.rotation_angle(earth, hy.time, T))
    f_old = hy.cfunc([rhs_o[f"{c}_{j}"] + full[k] for k, c in enumerate(("vx", "vy", "vz"))],
                     [hy.expression(n) for n in order_o])
    assert order_n == order_o
    rng = np.random.default_rng(5)
    rb = s.bodies[1].r0
    earth_mu = s.bodies[1].mu / s.bodies[0].mu
    for _ in range(6):
        d = rng.normal(size=3)
        d *= 7.0e6 / np.linalg.norm(d)
        state = {"x_0": 0.0, "y_0": 0.0, "z_0": 0.0}
        for k, c in enumerate("xyz"):
            state[f"{c}_1"] = rb[k] / nbody.AU
            state[f"{c}_2"] = (rb[k] + d[k]) / nbody.AU
        x = np.array([state.get(n, 0.0) for n in order_n])
        t = rng.uniform(-12000, 0) * nbody.DAY / T
        a_new, a_old = f_new(x, time=t), f_old(x, time=t)
        # The harmonics part (without the central attraction) - the comparison is relative to it.
        r = d / nbody.AU
        central = -earth_mu * r / np.linalg.norm(r) ** 3
        harm = np.linalg.norm(a_old - central)
        assert np.linalg.norm(a_new - a_old) < 1e-10 * harm


def test_burn_model_time_parameter(system):
    """The burn model counts time from the start of the burn; in the Principia model the bodies' rotation
    angles take the start instant from a parameter - free flight gives the same state as the n-body model
    (absolute time) in a parking orbit."""
    from hermes.nbody.burns import BurnModel
    s = earth_full(system)
    new = _with_flight(s, [("Earth", 6500e3)])
    m_new = nbody.Model(new, 1)
    bm = BurnModel(new)
    r, v, _ = parking(s, s.bodies[1], alt=250e3)
    t0 = -11000.3
    m_new.set_state(t0, m_new.initial_bodies(), [(r, v)])
    m_new.propagate(t0 + 0.2)
    out = m_new.particle(0)
    bm.set_state(t0, m_new.initial_bodies(), r, v, 1000.0)
    bm.coast(t0 + 0.2, ref=1)
    rb, vb = bm.state()[:2]
    assert np.linalg.norm(rb - out[0]) < 1e-2 and np.linalg.norm(vb - out[1]) < 1e-5


def test_flight_bodies_follow_ephemeris(system, tmp_path):
    """Bodies during probe flight (Principia model) move as in BodyCache (QT12, the same forces): after 30
    days the difference is meters, while the former model (planet's J2 only) drifts by kilometers on moons."""
    cache = nbody.BodyCache(system, tmp_path)
    t0 = system.epoch + 50.0
    t1 = t0 + 30.0
    b0, b1 = cache.state(t0), cache.state(t1)
    ref = b1.reshape(-1, 6)[:, :3] * nbody.AU
    err = {}
    for label, s in (("principia", _with_flight(system)), ("legacy", system)):
        m = nbody.Model(s, n_particles=0)
        m.set_state(t0, b0)
        m.propagate(t1)
        pos = m.bodies_state().reshape(-1, 6)[:, :3] * nbody.AU
        err[label] = {b.name: float(np.linalg.norm(pos[i] - ref[i])) for i, b in enumerate(system.bodies)}
    worst = max(err["principia"], key=err["principia"].get)
    assert err["principia"][worst] < 50.0, (worst, err["principia"][worst])
    assert err["principia"]["Moon"] < 1.0 and err["principia"]["Mercury"] < 1.0
    assert err["legacy"]["Io"] > 1000.0


def _still_states(s):
    """Stand-in body states: bodies motionless at their 1950 positions (Model units)."""
    st = np.concatenate([np.concatenate([b.r0 / nbody.AU, np.zeros(3)]) for b in s.bodies])
    return lambda times: np.tile(st, (len(times), 1))


def test_probe_lo_violations(system):
    """Guard: an approach closer than the harmonic selection assumed is reported only if a skipped group
    would act; the new lo is half the measured distance."""
    s = _with_flight(system)
    states = _still_states(s)
    moon, sun = s.body("Moon").r0, s.body("Sun").r0
    u = np.array([1.0, 0.0, 0.0])
    near = (moon - sun + 3.0e6 * u) / nbody.AU                    # 3000 km from the Moon's center
    far = (moon - sun + 2.0e8 * u) / nbody.AU
    track = np.array([[0.0, *far], [1.0, *near], [2.0, *far]])
    viol = nbody.probe_lo_violations(s, states, track)
    assert set(viol) == {"Moon"} and viol["Moon"] == pytest.approx(3.0e6, rel=1e-6)
    assert nbody.lowered_lo(viol) == {"Moon": pytest.approx(1.5e6)}
    assert nbody.probe_lo_violations(s, states, track[[0, 2]]) == {}
    s2 = nbody.with_min_lo(s, nbody.lowered_lo(viol))
    assert nbody.probe_lo_violations(s2, states, track) == {}
    # The flyby periapsis from the result counts the same as a track point.
    enc = nbody.Encounter(1, "moon", 0.0, 0.0, 2.0e6, 2.0e6, 1000.0, 0.0, np.zeros(3), np.zeros(3), True, 0.0, True)
    assert set(nbody.probe_lo_violations(s, states, [], [enc])) == {"Moon"}


def test_probe_lo_violations_coarse(system):
    """With coarse body positions (the mission ephemeris) the exact states are asked only for the track points that
    may be near a body, and the result is the same."""
    s = _with_flight(system)
    states = _still_states(s)
    moon, sun = s.body("Moon").r0, s.body("Sun").r0
    u = np.array([1.0, 0.0, 0.0])
    near = (moon - sun + 3.0e6 * u) / nbody.AU
    far = (moon - sun + 2.0e8 * u) / nbody.AU
    track = np.array([[0.0, *far], [1.0, *near], [2.0, *far]])
    asked = []

    def counted(times):
        asked.extend(times)
        return states(times)

    def positions(times):
        return states(times).reshape(len(times), -1, 6)[:, :, :3]

    coarse = (positions, np.zeros(len(s.bodies)))
    assert nbody.probe_lo_violations(s, counted, track, coarse=coarse) == nbody.probe_lo_violations(s, states, track)
    assert asked == [1.0]
    asked.clear()
    assert nbody.probe_lo_violations(s, counted, track[[0, 2]], coarse=coarse) == {} and asked == []


def test_flight_physics_from_steps(system):
    """Distances from the mission: departure planet from NEAR_RADIUS or, for a flight that starts on its parking
    orbit, from the orbit; flybys and the target - half the target periapsis, no less than the body radius."""
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.nbody.shooting import NEAR_RADIUS, build_steps

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    cfg = MissionConfig.load(presets_dir() / "01_merkury_1969.json")
    udp = Mga1dsm(cfg)
    traj = udp.trajectory(ref["x"])
    steps = build_steps(udp, traj, system, cfg.tcm_delay_days)[0]
    msgs = []
    s = nbody.principia_flight(udp, system, steps, msgs.append)
    assert s.flight is not None and "Lot sondy jak w Principii" in msgs[0]
    assert s.flight.lo(s, s.index("Earth")) == NEAR_RADIUS
    for st in steps:
        if st.aim is not None and st.aim.kind in ("flyby", "arrival"):
            i = s.index(nbody.principia_name(st.aim.key))
            assert s.flight.lo(s, i) <= max(nbody.LO_FLYBY * st.aim.rp, s.bodies[i].reference_radius) + 1e-6
    # From the parking orbit: Earth's full field in the flight model itself.
    parked = nbody.principia_flight(udp, system, steps, msgs.append, extra={"Earth": nbody.NEAR_LO * 6578e3})
    assert parked.flight.lo(parked, parked.index("Earth")) == system.body("Earth").reference_radius   # the floor
    assert "Ziemia: J2, C22, stopnie 3–10" in msgs[-1]


# Performance guard: decomposition entries of the flight model's integrator per probe particle (the harmonics acting
# on the probe make up almost all of a particle's cost). Full model: 6327 in 0.42.4 with Earth's field from 100 000
# km, 8313 since the stage model, with Earth's field down to the parking orbit (it flies near the planets only). Far
# model of the stage model, which flies the rest: 230. A larger count means more harmonic groups on the probe - check
# that they are needed before raising a limit.
PROBE_DECOMPOSITION_MAX = 8400
FAR_DECOMPOSITION_MAX = 250


def test_probe_decomposition_size(system):
    """Flight model of the short mission in the Principia physics: one probe particle adds at most
    PROBE_DECOMPOSITION_MAX entries to the heyoka decomposition, and at most FAR_DECOMPOSITION_MAX in the far model
    (counted, not timed, so the test is not flaky)."""
    from nbody_cases import short_mission
    from hermes.nbody import model, run
    from hermes.nbody.shooting import build_steps

    udp, traj = short_mission()
    s, _, merged = run.reduce_for_flight(system, None, udp.names, udp.config, lambda _: None)
    assert merged                                                 # the moon systems outside the sequence merged
    steps, _, r_rel, _ = build_steps(udp, traj, s, udp.config.tcm_delay_days)
    s = nbody.principia_flight(udp, s, steps, lambda _: None,
                               extra={"Earth": nbody.NEAR_LO * float(np.linalg.norm(r_rel))})
    def size(m):           # without the dummy variables of the tape stride (``model.taylor_integrator``): 2 each
        return len(m.ta.decomposition) - 2 * m.pad
    bodies = size(model.Model(s, n_particles=0))
    probe = size(model.Model(s, n_particles=1)) - bodies
    print(f"full model: {probe} decomposition entries per probe particle")
    assert 0 < probe <= PROBE_DECOMPOSITION_MAX, f"{probe} decomposition entries per probe particle"
    far = size(model.Model(nbody.far_flight(s)[0], n_particles=1)) - bodies
    print(f"far model: {far} decomposition entries per probe particle")
    assert 0 < far <= FAR_DECOMPOSITION_MAX, f"{far} decomposition entries per probe particle of the far model"


def test_principia_config_and_report(system, tmp_path):
    """The "principia" mode in the result and report (field description for the probe and the bodies); a mission file
    with the removed gravity-field setting loads without it; an old result still describes the old model."""
    from hermes.report import outputs
    from hermes.mission import nbody_store
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_nbody_plan
    from nbody_cases import fake_result

    cfg = MissionConfig.load(presets_dir() / "01_merkury_1969.json")
    assert not hasattr(cfg, "nbody_geopotential")
    for value in ("departure", "j2", "principia", "bogus"):           # saved before 0.43.0: dropped silently
        (tmp_path / "m.json").write_text(json.dumps({**cfg.to_dict(), "nbody_geopotential": value}), encoding="utf-8")
        assert MissionConfig.load(tmp_path / "m.json") == cfg

    res = fake_result()
    res.geopotential = "principia"
    res.flight_note = nbody.probe_info(_with_flight(system, [("Earth", 6578e3)]))
    back = nbody.NbodyResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.geopotential == "principia" and back.flight_note == res.flight_note
    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(cfg)
    traj = udp.trajectory(ref["x"])
    text = plan_text(build_nbody_plan(udp, traj, back))
    assert "na sondę geopotencjał ciał z tłumieniem jak w Principii" in text
    assert "na ciała te same siły co w ruchu od 1950" in text and "barycentrycznym ICRF" in text
    assert "dawny model" not in text
    outputs.save_nbody(tmp_path, udp, back)
    assert nbody_store.nbody_summary(tmp_path).geopotential == "principia"
    old = fake_result()
    assert "dawny model" in plan_text(build_nbody_plan(udp, traj, old))
