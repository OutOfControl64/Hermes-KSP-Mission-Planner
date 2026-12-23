"""State read from the game (hermes.game.ksp_state): kRPC calibration, manual entry."""

import json
import math

import numpy as np
import pytest

from hermes import nbody


def _improper_rotation(seed=3):
    """Rotation with reflection (left-handed system as in KSP / kRPC)."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q if np.linalg.det(q) < 0 else -q


def test_rotation_from_vectors():
    from hermes.game.ksp_state import StateError, rotation_from_vectors
    R0 = _improper_rotation()
    # Directions nearly in one plane (like the planets near the ecliptic): the reflection is still recognized.
    rng = np.random.default_rng(5)
    model = [np.array([math.cos(a), math.sin(a), 0.08 * rng.normal()]) * rng.uniform(1, 10)
             for a in rng.uniform(0, 2 * math.pi, 8)]
    game = [R0.T @ m for m in model]
    R, resid = rotation_from_vectors(game, model)
    assert np.allclose(R, R0, atol=1e-12) and resid < 1e-9
    model[2] = model[2] + np.array([0.0, 0.0, 0.01 * np.linalg.norm(model[2])])   # one body displaced
    assert rotation_from_vectors(game, model)[1] > 0.1
    with pytest.raises(StateError):
        rotation_from_vectors(game[:2], model[:2])


class _FakeBody:
    def __init__(self, name, r, v, radius=6371e3):
        self.name, self._r, self._v, self.equatorial_radius = name, r, v, radius
        self.non_rotating_reference_frame = "frame"

    def position(self, frame):
        return tuple(self._r)

    def velocity(self, frame):
        return tuple(self._v)


class _FakeConn:
    """Mock kRPC connection: a vessel around Earth, bodies in the game frame (left-handed)."""

    def __init__(self, bodies, vessel_rv, ut):
        from types import SimpleNamespace
        self.krpc = SimpleNamespace(paused=False)
        earth = bodies["Earth"]
        vessel = SimpleNamespace(orbit=SimpleNamespace(body=earth), mass=1234.5, met=3600.0, name="Mariner",
                                 position=lambda f: tuple(vessel_rv[0]), velocity=lambda f: tuple(vessel_rv[1]))
        self.space_center = SimpleNamespace(active_vessel=vessel, ut=ut, bodies=bodies)
        self.closed = False

    def close(self):
        self.closed = True


def test_read_krpc_calibration(system, monkeypatch, tmp_path):
    """Reading from the mock kRPC: game -> ICRF rotation from the directions to bodies, ephemeris mismatch, pause restored."""
    from hermes.game import ksp_state
    t_ut = 578_000_000.0
    # Body states of the "model" (instead of motion since 1950): the initial state from the Principia file.
    pos = np.array([b.r0 for b in system.bodies])
    vel = np.array([b.v0 for b in system.bodies])
    monkeypatch.setattr(ksp_state, "_model_states", lambda *a, **k: (pos, vel))
    R0 = _improper_rotation(7)
    ie, im = system.index("Earth"), system.index("Moon")
    bodies = {}
    iu, ix = system.index("Uranus"), system.index("Pluto")
    for i, b in enumerate(system.bodies):
        dr = pos[i] - pos[ie] + (np.array([0.0, 0.0, 500.0]) if i == im else 0.0)   # the Moon in the game 500 m off
        if i in (iu, ix):         # Uranus and Pluto elsewhere in the game (e.g. a different state in the save)
            dr = dr + 1e-4 * np.linalg.norm(dr) * np.array([0.0, 0.6, 0.8])
        bodies[b.name] = _FakeBody(b.name, R0.T @ dr, R0.T @ (vel[i] - vel[ie]))
    r = np.array([6.7e6, 1e5, 2e5])
    v = np.array([-100.0, 7700.0, 300.0])
    conn = _FakeConn(bodies, (R0.T @ r, R0.T @ v), t_ut)
    ms0 = ksp_state.read_krpc(system, conn=conn, dump_dir=False, fix_velocity=False)
    assert np.allclose(ms0.v, v, atol=1e-9) and not ms0.velocity_fixed
    assert ms0.rotations == []                             # server without transform_direction: no rotation
    # Earth's axes in the game: prime meridian rotated by +0.5° relative to Hermes, pole as in Hermes.
    earth = system.body("Earth")
    t_tt = nbody.ut_to_tt(t_ut, system)
    pole = earth.pole
    m = ksp_state.body_meridian(earth, t_tt)
    a = math.radians(0.5)
    m_game = math.cos(a) * m + math.sin(a) * np.cross(pole, m)
    axes = {"Earth": (R0.T @ m_game, R0.T @ pole)}
    conn.space_center.transform_direction = lambda d, f, to: tuple(axes[f][0 if d[0] else 1])
    for name, b in bodies.items():
        b.reference_frame = name if name in axes else None
    ms = ksp_state.read_krpc(system, conn=conn, dump_dir=tmp_path)
    rot = {c.name: c for c in ms.rotations}
    assert set(rot) == {"Earth"}
    assert rot["Earth"].angle == pytest.approx(0.5, abs=1e-6) and rot["Earth"].pole < 1e-3
    assert rot["Earth"].seconds == pytest.approx(a / earth.angular_frequency, rel=1e-6)
    assert "+0.5000°" in ksp_state.rotation_summary(ms)
    assert ksp_state.MeasuredState.from_dict(json.loads(json.dumps(ms.to_dict()))).rotations == ms.rotations
    assert conn.krpc.paused is False                       # pause restored
    dump = json.loads(next(tmp_path.glob("reading_*.json")).read_text(encoding="utf-8"))
    assert dump["raw"]["vessel"] == "Mariner" and "Neptune" in dump["bodies"] and len(dump["rotation"]) == 3
    assert ms.ref == "earth" and ms.source == "krpc" and ms.vessel == "Mariner" and ms.mass == 1234.5
    assert ms.t == pytest.approx(nbody.ut_to_tt(t_ut, system)) and ms.launch_ut == pytest.approx(t_ut - 3600.0)
    assert np.allclose(ms.r, r, atol=1e-6) and np.allclose(ms.v_raw, v, atol=1e-9)
    # kRPC velocity correction: half a physics step (Earth point-mass attraction · 0.01 s) and the scale near Earth.
    g = system.body("Earth").mu * r / np.linalg.norm(r) ** 3
    assert ms.velocity_fixed and np.allclose(ms.v, v + 0.01 * g - ksp_state.VELOCITY_SCALE["earth"] * v, atol=1e-9)
    assert np.linalg.norm(ms.v - v) * 1e3 == pytest.approx(np.linalg.norm(0.01 * g - 9.315e-7 * v) * 1e3)
    raw_ms = ms.with_velocity_fix(False)
    assert np.allclose(raw_ms.v, v, atol=1e-12) and not raw_ms.velocity_fixed
    assert np.allclose(raw_ms.with_velocity_fix(True).v, ms.v, atol=1e-12)
    assert "poprawka prędkości kRPC" in ksp_state.velocity_fix_summary(ms)
    assert "bez poprawki" in ksp_state.velocity_fix_summary(raw_ms)
    assert ksp_state.velocity_fix_summary(ksp_state.manual_state(system, t_ut, "earth", r=r, v=v)) is None
    back_fix = ksp_state.MeasuredState.from_dict(json.loads(json.dumps(ms.to_dict())))
    assert np.allclose(back_fix.v_fix, ms.v_fix) and back_fix.velocity_fixed
    # Around the Sun without the scale: just the half-step correction.
    isun = system.index("Sun")
    rs, vs = np.array([1.3e11, 0.0, 0.0]), np.array([0.0, 3.9e4, 0.0])
    assert np.allclose(ksp_state.velocity_fix(system, isun, rs, vs),
                       0.01 * system.bodies[isun].mu * rs / np.linalg.norm(rs) ** 3, atol=1e-15)
    assert ms.calib_deg < 1e-6
    checks = {c.name: c for c in ms.checks}
    assert checks["Moon"].dr == pytest.approx(500.0, abs=1.0) and not checks["Moon"].warn
    assert checks["Mars"].dr < 10.0 and "Earth" not in checks            # the Moon does not spoil the axes
    # Uranus rejected from the calibration (a few ″ from the rest), Pluto was not in it - both show in the comparison,
    # and the remaining axes are accurate.
    assert not checks["Uranus"].calib and checks["Uranus"].angle > 5.0
    assert checks["Neptune"].calib and checks["Neptune"].angle < 1e-4 and not checks["Pluto"].calib
    assert checks["Pluto"].angle > 5.0
    assert "pominięte: Uranus" in ksp_state.calibration_summary(ms) or "pominięte: Uran" in ksp_state.calibration_summary(ms)
    # Body states from the game (after calibration) to adopt in the correction; the Moon with the offset from the game.
    assert np.allclose(ms.bodies["Moon"][0], pos[im] - pos[ie] + [0.0, 0.0, 500.0], atol=1e-3)
    assert "Earth" not in ms.bodies and len(ms.bodies) == len(system.bodies) - 1
    back = ksp_state.MeasuredState.from_dict(json.loads(json.dumps(ms.to_dict())))
    assert np.allclose(back.bodies["Mars"][1], ms.bodies["Mars"][1])
    assert np.allclose(back.r, ms.r) and back.checks[0].name == ms.checks[0].name
    # Time flows during the reading (server without pause) - a readable error.
    conn.krpc = type("K", (), {"paused": property(lambda s: (_ for _ in ()).throw(RuntimeError()))})()
    sc = conn.space_center
    times = iter([t_ut, t_ut + 5.0])
    conn.space_center = type("SC", (), {"active_vessel": sc.active_vessel, "bodies": sc.bodies,
                                        "ut": property(lambda s: next(times))})()
    with pytest.raises(ksp_state.StateError):
        ksp_state.read_krpc_raw(conn, ["Moon"])


def test_krpc_propulsion():
    """Engines and RCS as Principia's burn editor: ignited engines with the limiter averaged over their nozzles, enabled
    RCS without the limiter summed over its nozzles, only the thrust along the vessel axis (y); Isp = ΣF / Σ(F/Isp)."""
    from types import SimpleNamespace as NS
    from hermes.game import ksp_state

    def nozzles(*dirs):
        return [NS(thrust_direction=lambda f, d=d: d) for d in dirs]

    engines = [NS(active=True, max_vacuum_thrust=1000.0, thrust_limit=0.5, vacuum_specific_impulse=300.0,
                  thrusters=nozzles((0.0, 1.0, 0.0), (0.6, 0.8, 0.0))),            # 500 N · (1 + 0.8) / 2 = 450 N
               NS(active=False, max_vacuum_thrust=9e5, thrust_limit=1.0, vacuum_specific_impulse=350.0,
                  thrusters=nozzles((0.0, 1.0, 0.0))),                             # not ignited
               NS(active=True, max_vacuum_thrust=200.0, thrust_limit=1.0, vacuum_specific_impulse=200.0,
                  thrusters=nozzles((0.0, 1.0, 0.0)))]
    rcs = [NS(enabled=True, max_vacuum_thrust=1.0, vacuum_specific_impulse=240.0,
              thrusters=nozzles((0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.5, 0.866))),
           NS(enabled=False, max_vacuum_thrust=50.0, vacuum_specific_impulse=240.0, thrusters=nozzles((0.0, 1.0, 0.0)))]
    vessel = NS(reference_frame="vessel", parts=NS(engines=engines, rcs=rcs))
    got = ksp_state.read_krpc_propulsion(vessel)
    assert got["thrust"] == pytest.approx(650.0) and got["isp"] == pytest.approx(650.0 / (450.0 / 300.0 + 1.0))
    assert got["rcs_thrust"] == pytest.approx(1.5) and got["rcs_isp"] == pytest.approx(240.0)
    assert ksp_state.read_krpc_propulsion(NS()) == {}                  # server without parts
    assert ksp_state.combined_thrust([(0.0, 300.0)]) == (None, None)
    ms = ksp_state.MeasuredState(t=0.0, ut=0.0, ref="earth", r=np.zeros(3), v=np.zeros(3), mass=500.0, **got)
    assert ms.vessel_config() == pytest.approx({"spacecraft_mass_kg": 500.0, "engine_thrust_n": 650.0,
                                                "engine_isp_s": got["isp"], "rcs_thrust_n": 1.5, "rcs_isp_s": 240.0})
    back = ksp_state.MeasuredState.from_dict(json.loads(json.dumps(ms.to_dict())))
    assert back.vessel_config() == ms.vessel_config()


def test_manual_state_elements(system):
    from hermes.game import ksp_state
    earth = system.body("Earth")
    basis = ksp_state.body_basis(system, "earth")
    r, v = ksp_state.state_from_elements(6.8e6, 0.01, 28.5, 40.0, 70.0, 100.0, earth.mu, basis)
    el = ksp_state.osculating(r, v, earth.mu, basis)
    assert (el.a, el.e, el.i, el.lan, el.argp, el.nu) == pytest.approx((6.8e6, 0.01, 28.5, 40.0, 70.0, 100.0))
    assert el.pe == pytest.approx(6.8e6 * 0.99) and el.period == pytest.approx(2 * math.pi * math.sqrt(6.8e6**3 / earth.mu))
    ut = ksp_state.parse_game_date("1969-02-24 01:02:03", system)
    ms = ksp_state.manual_state(system, ut, "earth", elements=(6.8e6, 0.01, 28.5, 40.0, 70.0, 100.0))
    assert np.allclose(ms.r, r) and ms.source == "manual" and ms.met is None
    from hermes.i18n.fmt import fmt_game_date
    assert fmt_game_date(ms.t).startswith("1969-02-24 01:02:03")
    with pytest.raises(ksp_state.StateError):
        ksp_state.parse_game_date("24.02.1969", system)
    with pytest.raises(ksp_state.StateError):
        ksp_state.manual_state(system, ut, "earth")
