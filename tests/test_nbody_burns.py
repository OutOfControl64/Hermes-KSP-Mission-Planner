"""Finite burns and RCS (hermes.nbody.burns)."""

import math

import numpy as np
import pytest

from nbody_cases import sun_planet, parking, mission_config

from hermes import nbody


def test_finite_burn_tsiolkovsky_and_impulse_limit(system):
    from hermes.nbody import burns as nb
    from hermes.nbody.shooting import gravity
    s, earth = sun_planet(system, "Earth")
    bm, m = nb.BurnModel(s), nbody.Model(s, 1)
    bodies = m.initial_bodies()
    r, v, _ = parking(s, earth)
    dv = 3200.0
    eng = nb.Engine(1e9, 450.0)                        # practically a burn
    fb = nb.FiniteBurn(bm, eng, 1)
    (r1, v1, m1, b1), dur = fb.run(0.0, bodies, r, v, 2e4, [dv, 0, 0], 0.5,
                                   fb.basis(bodies, r, v, lambda b, x: gravity(m, b, x)))
    assert m1 == pytest.approx(eng.mass_after(dv, 2e4), rel=1e-12)          # Tsiolkovsky
    assert dur == pytest.approx(eng.duration(dv, 2e4))
    # Burn at mid-maneuver, the same free flight.
    m.set_state(0.0, bodies, [(r, v)])
    m.propagate(dur / 2 / 86400)
    rr, vv = m.particle(0)
    vb = m.body(1)[1]
    m.set_state(m.time, m.bodies_state(), [(rr, vv + dv * (vv - vb) / np.linalg.norm(vv - vb))])
    m.propagate(0.5)
    assert np.linalg.norm(m.particle(0)[0] - r1) < 1e3
    assert np.linalg.norm(m.particle(0)[1] - v1) < 0.05


def test_burn_model_copy_independent_and_identical(system):
    """BurnModel.copy flies a burn bit for bit like the original and has its own state."""
    from hermes.nbody import burns as nb
    s, earth = sun_planet(system, "Earth")
    bm, m = nb.BurnModel(s), nbody.Model(s, 1)
    bodies = m.initial_bodies()
    r, v, _ = parking(s, earth)
    eng = nb.Engine(1e5, 450.0)
    bm.set_state(0.0, bodies, r, v, 2e4)
    twin = bm.copy()
    assert twin.ta is not bm.ta and twin.refs == bm.refs
    bm.burn(300.0, eng, (1.0, 0.0, 0.0), 1)
    assert twin.ta.time == 0.0                     # the copy did not move with the original
    twin.burn(300.0, eng, (1.0, 0.0, 0.0), 1)
    assert np.array_equal(twin.ta.state, bm.ta.state)
    fresh = nb.BurnModel(s)
    fresh.set_state(0.0, bodies, r, v, 2e4)
    fresh.burn(300.0, eng, (1.0, 0.0, 0.0), 1)
    assert np.array_equal(fresh.ta.state, bm.ta.state)


def test_finite_burn_gravity_loss(system):
    """At low thrust the same delta-v gives less energy than an impulsive burn (gravity losses)."""
    from hermes.nbody import burns as nb
    from hermes.nbody.shooting import gravity
    s, earth = sun_planet(system, "Earth")
    bm, m = nb.BurnModel(s), nbody.Model(s, 1)
    bodies = m.initial_bodies()
    r, v, rp = parking(s, earth)
    dv = 3200.0

    def c3(thrust, frenet=True):
        fb = nb.FiniteBurn(bm, nb.Engine(thrust, 450.0), 1, frenet)
        dur = fb.engine.duration(dv, 2e4)
        (r1, v1, _, b1), _ = fb.run(0.0, bodies, r, v, 2e4, [dv, 0, 0], dur / 86400,
                                    fb.basis(bodies, r, v, lambda b, x: gravity(m, b, x)))
        rr, vv = r1 - b1[6:9] * nbody.AU, v1 - b1[9:12] * bm.V
        return vv @ vv - 2 * earth.mu / np.linalg.norm(rr)

    impulse = (math.sqrt(earth.mu / rp) + dv) ** 2 - 2 * earth.mu / rp
    strong, weak = c3(1e7), c3(2e4)                     # TWR about 50 and 0.1
    assert strong == pytest.approx(impulse, rel=2e-3)
    assert weak < strong - 1e6                          # a loss of at least 1 km²/s² C3
    # A fixed inertial direction during a long burn gives even less (the trajectory turns, the thrust does not).
    assert c3(2e4, frenet=False) < weak


def _venus_tcm(system):
    """Probe 2 days before the periapsis of a hyperbola around Venus (rp 7000 km, v∞ 3 km/s) and a correction
    target of about 7 m/s: position relative to the Sun 1 day later. Returns (system, Venus, Model, state, target)."""
    import pykep as pk
    from hermes.nbody import shooting as sh

    s, venus = sun_planet(system, "Venus")
    model = nbody.Model(s, nbody.N_PARTICLES)
    rp, vinf = 7.0e6, 3000.0
    v_pe = math.sqrt(vinf**2 + 2 * venus.mu / rp)
    r1, v1 = pk.propagate_lagrangian([[0, rp, 0], [-v_pe, 0, 0]], -2 * 86400, venus.mu)
    rb, vb = s.bodies[1].r0, s.bodies[1].v0
    start = sh.Snapshot(0.0, model.initial_bodies(), rb + np.array(r1), vb + np.array(v1), 1000.0)
    aim = sh.Aim("position", 1.0, position=None)
    model.set_state(0.0, start.bodies, [(start.r, start.v + np.array([0, 5.0, 5.0]))])
    model.propagate(1.0)
    aim.position = model.particle(0)[0] - model.body(0)[0]
    return s, venus, model, start, aim


def test_finite_burn_shooting_and_capture(system):
    """Shooting with Frenet components hits the target; orbit insertion hits the semi-major axis."""
    from types import SimpleNamespace
    from hermes.nbody import burns as nb
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import arrival
    from hermes.nbody.shooting import core
    from hermes.nbody.shooting import finite

    s, venus, model, start, aim = _venus_tcm(system)
    bm = nb.BurnModel(s)
    burns = sh.BurnSettings(bm, nb.Engine(400.0, 320.0), nb.Engine(1e5, 450.0), 2e4, False)
    iv = 1
    step = sh.Step("tcm", {"key": "tcm_now"}, 0.02, "sun", np.array([0.0, 5.0, 5.0]), None, aim, 0)
    s0, ctx, comps0, _ = finite.finite_setup(model, burns, step, start, 0.02, step.guess, None)
    comps, miss, _, _, ok, _ = sh.solve(model, s0, comps0 * 0.8, aim, True, burn=ctx)
    assert ok and miss < 1000.0
    assert ctx.last[0] < 1000.0                         # mass decreased
    # Orbit insertion at periapsis (e = 0.5).
    model.set_state(0.0, start.bodies, [(start.r, start.v)])
    assert model.propagate(3.0, periapsis_of=iv)
    snap = core.snapshot(model)
    snap.m = 1000.0
    rp_act = float(np.linalg.norm(snap.r - model.body(iv)[0]))
    cfg = mission_config(target_type="orbit", target_e=0.5)
    pe_aim = sh.Aim("arrival", snap.t, iv, "venus", venus.mu, 0.0, None, np.array([0, 0, 1.0]))
    man = arrival.arrival_burn_finite(model, pe_aim, SimpleNamespace(config=cfg), burns, snap, None)
    r_end, v_end, _, b_end = bm.state()
    rr, vv = r_end - b_end[6:9] * nbody.AU, v_end - b_end[9:12] * bm.V
    a = -venus.mu / (vv @ vv - 2 * venus.mu / np.linalg.norm(rr))
    assert a == pytest.approx(rp_act / (1 - 0.5), rel=1e-4)
    assert man.finite and man.duration > 60 and man.dv_norm > man.dv_impulse   # gravity losses


def test_rcs_fits():
    from hermes.nbody import burns as nb
    from hermes.nbody import shooting as sh

    rcs = nb.Engine(4.0, 240.0)
    burns = sh.BurnSettings(None, nb.Engine(400.0, 320.0), nb.Engine(1e5, 450.0), 2e4, False, rcs=rcs,
                            rcs_kinds=frozenset({"tcm", "dsm", "escape"}))
    assert sh.rcs_fits(burns, "tcm", 500.0, 1000.0)             # limits 0 = no limit
    assert not sh.rcs_fits(burns, "pe_burn", 1.0, 1000.0)       # kind not in the list
    burns.rcs_max_dv = 10.0
    assert sh.rcs_fits(burns, "dsm", 10.0, 1000.0) and not sh.rcs_fits(burns, "dsm", 10.1, 1000.0)
    burns.rcs_max_dv, burns.rcs_max_burn = 0.0, rcs.duration(5.0, 1000.0)
    assert sh.rcs_fits(burns, "tcm", 4.99, 1000.0) and not sh.rcs_fits(burns, "tcm", 5.01, 1000.0)
    assert sh.rcs_fits(burns, "tcm", 5.01, 900.0)               # lighter probe - shorter burn
    burns.rcs_max_burn, burns.rcs_budget, burns.rcs_used = 0.0, 20.0, 15.0
    assert sh.rcs_fits(burns, "tcm", 5.0, 1000.0) and not sh.rcs_fits(burns, "tcm", 5.1, 1000.0)
    burns.rcs_used = 0.0
    assert sh.rcs_fits(burns, "escape", 1.0, 1000.0)
    burns.escape_by_stage = True                                # escape by the stage - never RCS
    assert not sh.rcs_fits(burns, "escape", 1.0, 1000.0)
    assert not sh.rcs_fits(sh.BurnSettings(None, rcs, rcs, 0.0, False), "tcm", 1.0, 1000.0)


def test_rcs_misfit_reason():
    """The exceeded RCS limit is named for the log; "" when RCS is not used for the maneuver at all."""
    from hermes.nbody import burns as nb
    from hermes.nbody import shooting as sh

    rcs = nb.Engine(198.0, 295.0)
    burns = sh.BurnSettings(None, nb.Engine(400.0, 320.0), nb.Engine(1e5, 450.0), 2e4, False, rcs=rcs,
                            rcs_kinds=frozenset({"tcm"}), rcs_max_dv=12.0, rcs_max_burn=30.0, rcs_budget=50.0)
    assert sh.rcs_misfit(burns, "tcm", 2.0, 1977.0) is None
    assert sh.rcs_misfit(burns, "pe_burn", 2.0, 1977.0) == ""
    assert "12 m/s" in sh.rcs_misfit(burns, "tcm", 12.5, 100.0)
    # Hermes One: TCM 3.95 m/s at 1977 kg takes about 39 s with 198 N
    assert sh.rcs_misfit(burns, "tcm", 3.95, 1977.0) == "praca RCS 39.4 s przy 1977 kg, powyżej limitu 30 s"
    burns.rcs_used = 48.0
    assert "48.0 + 2.5" in sh.rcs_misfit(burns, "tcm", 2.5, 100.0)


def test_finite_burn_rcs(system):
    """TCM of about 7 m/s: within the limit it goes to RCS (time from Tsiolkovsky for RCS), with a 1 m/s limit
    a repeat with the main engine; the used RCS budget is computed in flight."""
    from hermes.nbody import burns as nb
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import finite
    from hermes.report.nbody_events import engine_text

    s, _, model, start, aim = _venus_tcm(system)
    rcs = nb.Engine(4.0, 240.0)
    burns = sh.BurnSettings(nb.BurnModel(s), nb.Engine(400.0, 320.0), nb.Engine(1e5, 450.0), 2e4, False,
                            rcs=rcs, rcs_max_dv=10.0, rcs_kinds=frozenset({"tcm"}))
    step = sh.Step("tcm", {"key": "tcm_now"}, 0.02, "sun", np.zeros(3), None, aim, 0)
    s0, ctx, dv, miss, _, _, ok, _ = finite.finite_solve(model, burns, step, start, True, None, None, [])
    dv_norm = float(np.linalg.norm(dv))
    assert ok and miss < 1000.0 and ctx.engine_kind == "rcs" and 5.0 < dv_norm < 10.0
    assert ctx.last[1] == pytest.approx(rcs.duration(dv_norm, s0.m), rel=1e-9)
    man = finite.finite_maneuver(model, step, s0, ctx, dv, miss, ok, 0.0, False, None)
    assert man.engine == "rcs" and (man.thrust, man.isp) == (4.0, 240.0) and not man.stage
    assert engine_text(man) == "RCS (ciąg 4.0 N, Isp 240 s)" and "extra" not in man.components[0]
    burns.rcs_max_dv = 1.0
    s0, ctx, dv, miss, _, _, ok, _ = finite.finite_solve(model, burns, step, start, True, None, None, [])
    assert ok and miss < 1000.0 and ctx.engine_kind == "main"
    assert ctx.last[1] == pytest.approx(burns.engine.duration(float(np.linalg.norm(dv)), s0.m), rel=1e-9)


def test_finite_burn_time_resolution(system):
    """A short, strong burn far from J2000: delta-v changes by as much as the components were changed.

    Regression: the burn end time counted from J2000 (~-11 000 days) had a resolution of about 0.1 µs,
    which at ~10 000 m/s² gave mm/s of noise - more than the perturbations to the Newton derivatives.
    """
    from hermes.nbody import burns as nb
    from hermes.nbody.shooting import gravity
    s, earth = sun_planet(system, "Earth")
    bm, m = nb.BurnModel(s), nbody.Model(s, 1)
    bodies = m.initial_bodies()
    r, v, _ = parking(s, earth)
    fb = nb.FiniteBurn(bm, nb.Engine(7.0e7, 442.0), 1)
    basis = fb.basis(bodies, r, v, lambda b, x: gravity(m, b, x))
    t0 = -10950.0
    out = []
    for dv in (3500.0, 3500.01):
        (r1, v1, _, b1), _ = fb.run(t0, bodies, r, v, 12000.0, [dv, 0, 0], t0 + 1e-4, basis)
        out.append(v1 - b1[9:12] * bm.V)
    assert np.linalg.norm(out[1] - out[0]) == pytest.approx(0.01, abs=1e-4)


def test_escape_engine_independent_of_departure_burn(system):
    """Who performs the escape (stage / probe) does not depend on whether the escape burn is counted in delta-v."""
    from types import SimpleNamespace
    from hermes.mission.config import MissionConfig
    for include in (True, False):
        for engine, stage in (("stage", True), ("spacecraft", False)):
            cfg = MissionConfig(nbody_burns="finite", escape_engine=engine, escape_mass_kg=10204.0,
                                escape_thrust_n=70050.0, escape_isp_s=442.0)
            udp = SimpleNamespace(config=cfg, include_departure_burn=include)
            burns, _ = nbody.burn_settings(udp, system, lambda text: None)
            assert burns.escape_by_stage is stage and burns.stage_mass == 10204.0
            assert burns.escape_engine.thrust == 70050.0
    assert any("wykonawca" in e for e in MissionConfig(escape_engine="rakieta").validate())
