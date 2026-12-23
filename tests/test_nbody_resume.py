"""Recomputation from the state measured in the game (hermes.nbody.resume).

Tests marked ``slow`` (Solar System motion since 1950, full mission recomputation) take minutes:
``pytest -m slow``, in parallel ``pytest -m slow -n auto`` (pytest-xdist). They share the body-state table
through ``nbody_cache_dir`` (tests/conftest.py).
"""

import json
import math

import numpy as np
import pytest

from golden import check_json, check_nbody, check_nbody_flight
from report_text import plan_text
from reference import DATA
from nbody_cases import fake_resume_result, check_since_prev, short_mission

from hermes import nbody
from hermes.principia import config as principia_cfg
from hermes.i18n import tr


def _short(system, **changes):
    """Short mission with its n-body recomputation (the starting point of the correction from the game state), like ``_merkury``;
    ``changes`` - mission settings as in ``short_mission``."""
    from hermes.nbody import shooting as sh
    udp, traj = short_mission(**changes)
    prev = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_2x_nbody.json").read_text()))
    steps = sh.warm_steps(sh.build_steps(udp, traj, system, 5.0)[0], prev, 5.0)
    return udp, traj, prev, steps


def _merkury(system):
    from hermes.nbody import shooting as sh
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    prev = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_1969_nbody.json").read_text()))
    steps = sh.warm_steps(sh.build_steps(udp, traj, system, 5.0)[0], prev, 5.0)
    return udp, traj, prev, steps


def test_resume_phase_and_remaining_steps(system):
    """Flight phase and steps from the measured state: a TCM correction to the target of the last executed maneuver."""
    from hermes.game import ksp_state
    from hermes.nbody import resume as nr
    from hermes.nbody import shooting as sh
    udp, traj, prev, steps = _merkury(system)
    earth = system.body("Earth")
    fake_model = nbody.Model.__new__(nbody.Model)       # without an integrator: only the system and units
    fake_model.system, fake_model.V = system, nbody.AU / math.sqrt(nbody.AU**3 / system.bodies[0].mu)
    bodies = np.concatenate([np.concatenate([b.r0 / nbody.AU, b.v0 / fake_model.V]) for b in system.bodies])

    def measured(ref, r, v, t):
        return ksp_state.MeasuredState(t=t, ut=0.0, ref=ref, r=np.asarray(r, float), v=np.asarray(v, float))

    esc = steps[0]
    vc = math.sqrt(earth.mu / 6.6e6)
    assert nr.phase_of(system, udp, measured("earth", [6.6e6, 0, 0], [0, vc, 0], esc.t)) == "parking"
    assert nr.phase_of(system, udp, measured("earth", [6.6e6, 0, 0], [0, 1.5 * vc, 0], esc.t)) == "cruise"
    assert nr.phase_of(system, udp, measured("sun", [1.5e11, 0, 0], [0, 3e4, 0], esc.t)) == "cruise"
    with pytest.raises(nr.ResumeError):
        nr.phase_of(system, udp, measured("mercury", [3e6, 0, 0], [0, 2500.0, 0], esc.t))
    with pytest.raises(nr.ResumeError):
        nr.phase_of(system, udp, measured("moon", [2e6, 0, 0], [0, 1500.0, 0], esc.t))

    far = system.bodies[0].r0 + np.array([0.0, 0.0, 5e11])     # far from planets: correction relative to the Sun
    # Between escape and the first DSM: a TCM to the escape target (position before the DSM), leg 0.
    dsm1 = next(s for s in steps if s.kind == "dsm")
    t = 0.5 * (esc.t + dsm1.t)
    start = sh.Snapshot(t, bodies, far, np.zeros(3))
    with_tcm, plain = nr.remaining_steps(fake_model, udp, steps, start, "cruise", 2.0)
    tcm = with_tcm[0]
    assert tcm.kind == "tcm" and tcm.ref == "sun" and tcm.leg == 0 and tcm.t == pytest.approx(t + 2 / 24)
    assert tcm.aim.kind == esc.aim.kind and tcm.aim.t == esc.aim.t
    assert [s.name for s in with_tcm[1:]] == [s.name for s in plain] == [s.name for s in steps if s.t > t]
    # The TCM replans a flyby only as the step whose target it takes: from an n-body flight (``warm_steps``, the
    # steps here) no, from the conic plan yes.
    assert not tcm.replan
    from dataclasses import replace
    conic = [replace(s, replan=True) for s in steps]
    assert nr.remaining_steps(fake_model, udp, conic, start, "cruise", 2.0)[0][0].replan
    # Right before the DSM (the escape target less than an hour after the correction) - no extra correction.
    with_tcm, plain = nr.remaining_steps(fake_model, udp, steps, sh.Snapshot(dsm1.t - 0.01, bodies, far,
                                                                              np.zeros(3)), "cruise", 1.0)
    assert with_tcm[0] is not None and with_tcm[0].name == dsm1.name
    # Near Earth: the correction in the Earth frame.
    near = bodies[6 * system.index("Earth"):6 * system.index("Earth") + 3] * nbody.AU + np.array([1e8, 0, 0])
    assert nr.remaining_steps(fake_model, udp, steps, sh.Snapshot(t, bodies, near, np.zeros(3)), "cruise",
                              1.0)[0][0].ref == "earth"
    # Parking orbit: the escape where the measured probe's velocity points along the planned escape Δv (the
    # planned escape point), at the occurrence nearest to the planned time, at least ESCAPE_MARGIN after the
    # measurement - whatever the probe's phase on the measured orbit.
    ie = system.index("Earth")
    rb, vb = bodies[6 * ie:6 * ie + 3] * nbody.AU, bodies[6 * ie + 3:6 * ie + 6] * fake_model.V
    period = 2 * math.pi * math.sqrt(6.6e6**3 / earth.mu) / 86400
    g = np.asarray(esc.guess, float)
    g_plane = np.array([g[0], g[1], 0.0]) / np.hypot(g[0], g[1])
    for t0 in (esc.t + 0.05, esc.t - 0.3 * period, esc.t - 0.9 * period):
        park = sh.Snapshot(t0, bodies, rb + np.array([6.6e6, 0, 0]), vb + np.array([0, vc, 0]))
        with_tcm, _ = nr.remaining_steps(fake_model, udp, steps, park, "parking", 1.0)
        t_esc = with_tcm[0].t
        theta = 2 * math.pi * (t_esc - t0) / period
        assert np.array([-math.sin(theta), math.cos(theta), 0.0]) @ g_plane == pytest.approx(1.0, abs=1e-9)
        assert with_tcm[0].measured and not steps[0].measured
        t_min = park.t + nr.ESCAPE_MARGIN / 86400
        assert t_min <= t_esc < max(esc.t + 0.5 * period, t_min + period)


def test_dsm_tcm_candidate_and_choice(system):
    """A warm correction after a flyby with a DSM ahead (no target of a flown maneuver left) is also tried with a TCM to
    the plan's point of that DSM; not where remaining_steps adds its TCM, nor cold, nor right before the DSM. Of the
    two flights the one without the TCM is kept unless it missed or cost more than DSM_TCM_MARGIN over the other."""
    from hermes.nbody import resume as nr
    from hermes.nbody import shooting as sh
    udp, traj, prev, steps = _merkury(system)
    fake_model = nbody.Model.__new__(nbody.Model)
    fake_model.system, fake_model.V = system, nbody.AU / math.sqrt(nbody.AU**3 / system.bodies[0].mu)
    bodies = np.concatenate([np.concatenate([b.r0 / nbody.AU, b.v0 / fake_model.V]) for b in system.bodies])
    far = system.bodies[0].r0 + np.array([0.0, 0.0, 5e11])

    def candidate(t, plan=prev, phase="cruise"):
        start = sh.Snapshot(t, bodies, far, np.zeros(3))
        corrected = nr.remaining_steps(fake_model, udp, steps, start, phase, 1.0)[0]
        return corrected, nr.dsm_tcm_steps(fake_model, udp, corrected, start, phase, plan, 1.0)

    venus = next(e for e in prev.encounters if e.number == 1)
    dsm2 = next(m for m in prev.maneuvers if m.kind == "dsm" and m.leg == 1)
    t = venus.t_pe + 3.0
    corrected, steps2 = candidate(t)
    assert corrected[0].kind == "dsm" and corrected[0].leg == 1            # remaining_steps adds no TCM
    tcm = steps2[0]
    assert tcm.kind == "tcm" and tcm.name == {"key": "tcm_now", "target": {"kind": "dsm", "leg": 2}}
    assert tcm.t == pytest.approx(t + 1 / 24) and tcm.leg == 1 and tcm.ref == "sun" and not tcm.replan
    assert tcm.aim.kind == "position" and tcm.aim.t == (dsm2.t_start if dsm2.finite else dsm2.t)
    np.testing.assert_array_equal(tcm.aim.position, dsm2.r_rel)
    assert [s.name for s in steps2[1:]] == [s.name for s in corrected] and steps2[1] is not corrected[0]
    assert candidate(t, plan=None)[1] is None                                 # cold: targets not from a flight
    assert candidate(dsm2.t - 0.5)[1] is None                                 # the DSM within a day of the TCM
    esc, dsm1 = steps[0], next(s for s in steps if s.kind == "dsm")
    corrected, steps2 = candidate(0.5 * (esc.t + dsm1.t))                     # first leg: remaining_steps' TCM stays
    assert corrected[0].name["key"] == "tcm_now" and steps2 is None
    # The choice: (converged, Δv) without and with the TCM.
    m = nr.DSM_TCM_MARGIN
    assert not nr.keep_dsm_tcm((True, 10.0 + m), (True, 10.0))                # both hit, within the margin: without
    assert nr.keep_dsm_tcm((True, 10.1 + m), (True, 10.0))                    # without costs more: with
    assert nr.keep_dsm_tcm((False, 5.0), (True, 500.0))                       # without missed: with
    assert nr.keep_dsm_tcm((False, 5.0), (False, 500.0))                      # neither hit: with
    assert not nr.keep_dsm_tcm((True, 500.0), (False, 5.0))                   # with missed: without


def test_fly_caught_integration_error():
    """A correction's candidate flight that breaks down on an integration error (its trajectory passes through a
    body's center) counts as failed, like a FlightFailed: (None, the error), said in the log."""
    import heyoka as hy
    from hermes.nbody import resume as nr
    from hermes.nbody import shooting as sh
    said = []
    for error in (nbody.IntegrationError("non-finite", hy.taylor_outcome.err_nf_state), sh.FlightFailed("failed")):
        def fly(steps, error=error):
            raise error
        assert nr._fly_caught(fly, [], said.append) == (None, error) and said[-1] == str(error)
    assert nr._fly_caught(lambda steps: "flight", [], said.append) == ("flight", None)


def test_parking_check_warnings(system, monkeypatch):
    """Measured parking orbit against the planned one at the planned escape time: plane, height, eccentricity
    and an escape later than planned give warnings; the same orbit gives none."""
    from types import SimpleNamespace
    from hermes.nbody import resume as nr
    from hermes.nbody import shooting as sh
    monkeypatch.setattr(sh, "move", lambda model, snap, t, **kw: sh.Snapshot(t, snap.bodies, snap.r, snap.v, snap.m))
    fake_model = nbody.Model.__new__(nbody.Model)
    fake_model.system, fake_model.V = system, nbody.AU / math.sqrt(nbody.AU**3 / system.bodies[0].mu)
    bodies = np.concatenate([np.concatenate([b.r0 / nbody.AU, b.v0 / fake_model.V]) for b in system.bodies])
    ie = system.index("Earth")
    rb, vb = bodies[6 * ie:6 * ie + 3] * nbody.AU, bodies[6 * ie + 3:6 * ie + 6] * fake_model.V
    mu = system.body("Earth").mu
    r0 = 6.57e6
    vc = math.sqrt(mu / r0)
    plan = SimpleNamespace(ref="earth", t=-11000.0, r_rel=np.array([r0, 0, 0]), v_rel=np.array([0, vc, 0]))
    period = 2 * math.pi * math.sqrt(r0**3 / mu) / 86400

    def check(r, v, t_escape=plan.t):
        said = []
        start = sh.Snapshot(plan.t - 1.0, bodies, rb + np.asarray(r, float), vb + np.asarray(v, float), 1000.0)
        warnings = nr.check_parking(fake_model, start, plan, t_escape, said.append)
        assert len(said) == 2 + len(warnings)
        return warnings

    assert check([r0, 0, 0], [0, vc, 0], plan.t - 0.3 * period) == []
    tilt = math.radians(2.0)
    assert len(check([r0, 0, 0], [0, vc * math.cos(tilt), vc * math.sin(tilt)])) == 1           # plane
    r1 = r0 + 50e3
    assert len(check([r1, 0, 0], [0, math.sqrt(mu / r1), 0])) == 1                                # height
    assert len(check([r0, 0, 0], [0, 1.03 * vc, 0])) == 2                                          # height, e
    assert len(check([r0, 0, 0], [0, vc, 0], plan.t + 0.7 * period)) == 1                          # late


def test_cruise_and_cost_checks():
    """After the escape: the maneuvers whose time has passed are listed as done, a measurement during a finite
    burn and a probe far from the planned track give warnings; the remaining Δv much above the plan gives one."""
    from types import SimpleNamespace
    from hermes.nbody import resume as nr
    from hermes.nbody import shooting as sh
    au, day = nbody.AU, 86400.0
    times = np.linspace(0.0, 100.0, 201)                       # straight track at 20 km/s along x from 1 AU
    track = np.column_stack([times, (au + 2e4 * times * day) / au, np.zeros_like(times), np.zeros_like(times)])

    def man(kind, t, dv, key, t_start=None, duration=0.0):
        return SimpleNamespace(kind=kind, t=t, dv_norm=dv, name={"key": key, "body": "earth"},
                               finite=t_start is not None, t_start=t_start, duration=duration)

    prev = SimpleNamespace(track=track, maneuvers=[man("escape", 0.0, 3000.0, "escape"),
                                                   man("dsm", 50.0, 200.0, "escape", 49.999, 300.0),
                                                   man("arrival", 100.0, 0.0, "escape")])

    def cruise(t, offset):
        said = []
        r = np.array([au + 2e4 * t * day + offset, 0.0, 0.0])
        warnings = nr.check_cruise(prev, sh.Snapshot(t, None, r, np.zeros(3)), np.zeros(3), said.append)
        return said, warnings

    said, warnings = cruise(20.0, 0.0)
    assert warnings == [] and len(said) == 2                                     # deviation ~0
    assert "2000-01-01 00:00:00" in said[0] and "2000-02-19" not in said[0]      # only the escape done
    assert len(cruise(20.0, 5e7)[1]) == 1                                        # 50 000 km off the track
    assert len(cruise(50.0, 0.0)[1]) == 1                                        # within the DSM burn
    prev.maneuvers[0].finite, prev.maneuvers[0].t_start, prev.maneuvers[0].duration = True, 19.999, 300.0
    assert cruise(20.0, 0.0)[1] == []          # within the planned escape burn: flown at another time, no warning

    said = []
    result = SimpleNamespace(include_departure_burn=False, total_dv=250.0)
    assert nr.check_cost(prev, 20.0, result, said.append) is None and len(said) == 1
    result.total_dv = 450.0
    assert nr.check_cost(prev, 20.0, result, said.append) is not None


def test_solve_scales_guess_through_body(monkeypatch):
    """A guess whose trajectory passes through a body's center: solve starts from the first scaled Δv that flies
    past it instead of failing."""
    from types import SimpleNamespace
    from hermes.nbody import shooting as sh
    from hermes.nbody.shooting import core
    calls, said = [], []

    def fake_evaluate(model, base, dv, aim, stop, burn, control=None):
        calls.append(np.array(dv))
        bad = len(calls) <= 2                      # the guess and the first scaled try pass through the body
        return np.full((7, 3), np.inf if bad else 1.0), False, []

    monkeypatch.setattr(core, "_safe_evaluate", fake_evaluate)
    monkeypatch.setattr(core, "approach_distance", lambda model, aim: 1e9)
    monkeypatch.setattr(core, "_newton", lambda model, base, dv, aim, *a, **k: (dv, 0.0, True, [], True))
    aim = SimpleNamespace(kind="flyby", t=0.0, body=1, key="mercury", mu=1.0, rp=1.0, normal=None, pole=None)
    dv = sh.solve(None, None, np.array([100.0, 0.0, 0.0]), aim, True, None, said.append, "DSM 2")[0]
    assert dv[0] == pytest.approx(100.0 * sh.GUESS_SCALES[1]) and len(said) == 1


def test_resume_report_and_storage(system, tmp_path):
    from hermes.mission import nbody_store
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_plan_for
    from hermes.i18n.fmt import fmt_game_date
    from hermes.report.html_report import render_html

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    res = fake_resume_result(system)
    plan = build_plan_for(udp, traj, res)
    check_since_prev(plan, n_min=1)
    text = plan_text(plan)
    tcm = res.maneuvers[0]
    assert (f"TCM OD STANU Z GRY: {fmt_game_date(tcm.t, precise=True)},  "
            f"T+ 10 d 02:24:00.0") in text
    assert "UT " not in text and "(UT" not in text
    assert "1970-01-08 00:00:00.0 (czas gry)" in text                     # maneuver instant to 0.1 s
    assert f"Δv {tcm.dv_norm:.3f} m/s" in text
    comp = tcm.components[0]
    assert f"tangent {comp['tangent']:+.3f}   normal {comp['normal']:+.3f}   binormal {comp['binormal']:+.3f}" in text
    assert "(czas gry)" in text and "UTC" not in text.split("Konwencje")[0]
    assert "Od startu (MET): 10 d" in text
    assert "Księżyc: Hermes − gra: 25.000 km" in text and "⚠" in text      # Moon > 20 km
    assert "Ciała z gry" in text
    assert "Wenus: Hermes − gra: 0.030 km" in text and "Io: Hermes − gra: 0.001 km" in text
    assert "Sprawdzenie: bez korekty przelot 1 (Wenus) chybiony o 1 234.0 km." in text
    assert "równik Słońca" in text and "heliocentryczny nieobrotowy" in text and "Słońce-centred" not in text
    assert "Principia nie pokazuje położeń ciał" in text
    assert "Metoda: strzelanie odcinek po odcinku od stanu zmierzonego." in text
    assert "Ziemia: południk zerowy +0.2500° (+60.0 s obrotu), oś obrotu 1.5″" in text
    res_ms = fake_resume_result(system)
    res_ms.optimization, res_ms.dv_sequential = {"iterations": 7, "used": True}, 12.3
    assert ("wielokrotne strzelanie z optymalizacją Δv pozostałych manewrów od stałego stanu zmierzonego "
            "(7 iteracji)" in plan_text(build_plan_for(udp, traj, res_ms)))
    res_ms.optimization = {"iterations": 7, "used": False, "dv_end": 15.0}
    assert "nie dała mniejszego Δv (15.0 m/s)" in plan_text(build_plan_for(udp, traj, res_ms))
    html = render_html(plan)
    assert "data w grze" in html and "od startu (MET)" in html
    assert fmt_game_date(tcm.t, precise=True) in html and "(UT" not in html          # timeline
    # Finite burn: start in game time with tenths of a second, instead of UTC to the minute; without the maneuver
    # midpoint, duration in seconds, the start on the timeline.
    fin = fake_resume_result(system)
    m = fin.maneuvers[0]
    m.finite, m.duration, m.t_start = True, 120.0, m.t - 60.0 / 86400.0
    ftext = plan_text(build_plan_for(udp, traj, fin))
    start = fmt_game_date(m.t_start, precise=True)
    assert f"START {start}," in ftext and f"początek manewru: {start}" in ftext and "23:59 UTC" not in ftext
    assert "środek manewru" not in ftext and "czas trwania: 120.0 s" in ftext
    assert fmt_game_date(m.t_start, precise=True) in render_html(build_plan_for(udp, traj, fin))
    path = nbody_store.write_correction(tmp_path, res)
    assert path.name.startswith("correction_")
    again = nbody_store.write_correction(tmp_path, res)
    assert again != path and nbody_store.list_corrections(tmp_path) == sorted([path, again])
    back = nbody_store.load_correction(path)
    assert back.method == "resume" and back.resumed_from["uncorrected"]["miss"] == 1.234e6
    assert nbody_store.load_nbody(tmp_path) is None          # nbody.json not overwritten


@pytest.mark.slow
def test_short_resume(system, nbody_cache_dir):
    """Full mission from the game state right after escape with a 1 m/s error: a small TCM correction, targets hit,
    further maneuvers almost unchanged."""
    from hermes.game import ksp_state
    from hermes.nbody.resume import resume_nbody
    # The correction from a 1 m/s error is below the default smallest TCM (min_tcm_dv_ms): without the threshold
    # it is not skipped in favour of the DSM.
    udp, traj, prev, _ = _short(system, min_tcm_dv_ms=0.0)
    esc = next(m for m in prev.maneuvers if m.kind == "escape")
    rest_dv = sum(m.dv_norm for m in prev.maneuvers if m.kind not in ("escape", "arrival"))
    v_after = esc.v_rel + esc.dv                 # impulsive recomputation: the state right after the burn
    err = 1.0 * np.cross(esc.r_rel, v_after) / np.linalg.norm(np.cross(esc.r_rel, v_after))
    ms = ksp_state.MeasuredState(t=esc.t, ut=nbody.tt_to_ut(esc.t, system), ref="earth", r=esc.r_rel,
                                 v=v_after + err)
    res = resume_nbody(udp, traj, ms, prev, 1.0, principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir,
                       method="sequential")
    assert res.converged and res.method == "resume" and res.resumed_from["phase"] == "cruise"
    tcm = res.maneuvers[0]
    # A 1 m/s out-of-plane error at ~11 km/s rotates the asymptote by ~1/11000 rad: at v∞ ~4 km/s
    # that is about 0.35 m/s of correction.
    assert tcm.name == {"key": "tcm_now", "target": {"kind": "dsm", "leg": 1}} and tcm.ref == "earth" and 0.1 < tcm.dv_norm < 5.0
    later = sum(m.dv_norm for m in res.maneuvers[1:] if m.kind != "arrival")
    assert later == pytest.approx(rest_dv, abs=20.0)
    assert res.resumed_from["uncorrected"]["miss"] > 1e4
    check_nbody("short_resume_cruise", res)


@pytest.mark.slow
def test_short_resume_next_only(system, nbody_cache_dir):
    """Only the next manoeuvre from the game state right after escape: the TCM to the escape target (the position
    before the DSM), no other manoeuvres, and the report says that the following ones are not recomputed."""
    from hermes.game import ksp_state
    from hermes.report.nbody_plan import build_plan_for
    from hermes.nbody.resume import resume_nbody
    # The correction from a 1 m/s error is below the default smallest TCM (min_tcm_dv_ms): without the threshold
    # it is not skipped in favour of the DSM.
    udp, traj, prev, _ = _short(system, min_tcm_dv_ms=0.0)
    esc = next(m for m in prev.maneuvers if m.kind == "escape")
    v_after = esc.v_rel + esc.dv
    err = 1.0 * np.cross(esc.r_rel, v_after) / np.linalg.norm(np.cross(esc.r_rel, v_after))
    ms = ksp_state.MeasuredState(t=esc.t, ut=nbody.tt_to_ut(esc.t, system), ref="earth", r=esc.r_rel,
                                 v=v_after + err)
    said = []
    res = resume_nbody(udp, traj, ms, prev, 1.0, principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir,
                       method="multiple_shooting", next_only=True, on_message=said.append)
    assert res.converged and res.resumed_from["scope"] == "next"
    assert [m.name["key"] for m in res.maneuvers] == ["tcm_now"]          # its target: the position before the DSM
    assert 0.1 < res.maneuvers[0].dv_norm < 5.0
    assert not any("ultiple" in t or "wielokrotne" in t for t in said)      # no multiple shooting
    text = plan_text(build_plan_for(udp, traj, res))
    assert tr("nbody_report.only_next_manoeuvre_recomputed") in text


@pytest.mark.slow
def test_short_resume_multiple_shooting(system, nbody_cache_dir):
    """From the game state after escape (1 m/s error) with multiple shooting: targets hit, delta-v no
    larger than with leg-by-leg shooting, the first correction stays a correction from the current state."""
    from hermes.game import ksp_state
    from hermes.nbody.resume import resume_nbody
    # The correction from a 1 m/s error is below the default smallest TCM (min_tcm_dv_ms): without the threshold
    # it is not skipped in favour of the DSM.
    udp, traj, prev, _ = _short(system, min_tcm_dv_ms=0.0)
    esc = next(m for m in prev.maneuvers if m.kind == "escape")
    v_after = esc.v_rel + esc.dv
    err = 1.0 * np.cross(esc.r_rel, v_after) / np.linalg.norm(np.cross(esc.r_rel, v_after))
    ms = ksp_state.MeasuredState(t=esc.t, ut=nbody.tt_to_ut(esc.t, system), ref="earth", r=esc.r_rel,
                                 v=v_after + err)
    res = resume_nbody(udp, traj, ms, prev, 1.0, principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir,
                       method="multiple_shooting")
    assert res.converged and res.method == "resume" and res.optimization is not None
    assert res.total_dv <= res.dv_sequential + 1e-6
    assert res.maneuvers[0].kind == "tcm" and res.maneuvers[0].t > ms.t
    for e in res.encounters:
        assert e.miss < 1000.0
    back = nbody.NbodyResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.optimization == res.optimization
    check_nbody_flight("short_resume_multiple_shooting", res)


@pytest.mark.slow
def test_short_resume_parking(system, nbody_cache_dir):
    """Parking orbit measured after the planned escape instant: escape a full revolution later hits
    the first target with delta-v close to the plan (only the first leg - the rest as in the test above)."""
    from hermes.nbody import resume as nr
    from hermes.nbody import shooting as sh
    udp, traj, prev, steps = _short(system)
    esc = next(m for m in prev.maneuvers if m.kind == "escape")
    model = nbody.Model(system)
    bodies = nbody.BodyCache(system, nbody_cache_dir).state(esc.t)
    ie = system.index("Earth")
    rb, vb = bodies[6 * ie:6 * ie + 3] * nbody.AU, bodies[6 * ie + 3:6 * ie + 6] * model.V
    start = sh.Snapshot(esc.t, bodies, rb + esc.r_rel, vb + esc.v_rel, 1000.0)
    with_tcm, _ = nr.remaining_steps(model, udp, steps, start, "parking", 1.0)
    flight = sh.fly(model, start, with_tcm[:1], udp)
    man = flight.maneuvers[0]
    assert man.converged and man.miss < 1000.0 and man.kind == "escape"
    assert man.t > esc.t + 0.02                                  # a revolution later
    assert man.dv_norm == pytest.approx(esc.dv_norm, abs=30.0)
    check_json("nbody/short_resume_parking", flight.maneuvers, rel=1e-10)


def _merkury_case_a(system, cache_dir):
    """Merkury 1969 reference flown in the n-body model (the multiple-shooting golden result) and its states:
    (udp, traj, plan, state(t) - the probe on the plan at time t, flown back from the next stored maneuver or
    periapsis state, model)."""
    from golden import GOLDEN, nbody_from_golden
    from hermes.conic.model import Mga1dsm
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.nbody import shooting as sh
    from hermes.nbody.cache import body_cache
    from hermes.nbody.physics import principia_flight
    from hermes.nbody.run import flight_setup, reduce_for_flight
    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    plan = nbody_from_golden(json.loads((GOLDEN / "nbody" / "merkury_1969_multiple_shooting.json").read_text()))
    steps = sh.build_steps(udp, traj, system, udp.config.tcm_delay_days)[0]
    flight_system, cache, merged = reduce_for_flight(system, body_cache(system, cache_dir), udp.names, udp.config,
                                                     lambda text: None)
    flight_system = principia_flight(udp, flight_system, steps, lambda text: None)
    model = flight_setup(udp, flight_system, cache, merged, lambda text: None, None, None).model
    events = sorted([(m.t_start if m.finite else m.t, m.ref, m.r_rel, m.v_rel) for m in plan.maneuvers]
                    + [(e.t_pe, e.body, e.r_rel, e.v_rel) for e in plan.encounters], key=lambda e: e[0])

    def index(key):
        return 0 if key == "sun" else flight_system.index(nbody.principia_name(key))

    def state(t):
        t_ev, key, r, v = next(e for e in events if e[0] > t)
        bodies = cache.state(t_ev)
        rb, vb = model.body_rv(bodies, index(key))
        return sh.move(model, sh.Snapshot(t_ev, bodies, rb + np.asarray(r), vb + np.asarray(v), 0.0), t)

    return udp, traj, plan, state, model, index


@pytest.mark.slow
@pytest.mark.parametrize("b_plane_km, extra_max", [(10.0, 30.0), (0.0, 5.0)])
def test_merkury_resume_after_venus(system, nbody_cache_dir, b_plane_km, extra_max):
    """Merkury 1969 reference (DSM 2 362° before Mercury, it cannot steer the Mercury flyby), corrected 3 d after the
    Venus flyby flown with a B-plane error of 10 km (T axis) and without one: converged, little above the rest of the
    plan. Before the TCM to the DSM 2 point (0.51.2): +494 m/s with the 10 km error."""
    from hermes.game import ksp_state
    from hermes.nbody import shooting as sh
    from hermes.nbody.resume import resume_nbody
    udp, traj, plan, state, model, index = _merkury_case_a(system, nbody_cache_dir)
    venus = next(e for e in plan.encounters if e.number == 1)
    before = state(venus.t_pe - 3.0)
    rb, vb = model.body_rv(before.bodies, index("venus"))
    unit = (before.v - vb) / np.linalg.norm(before.v - vb)
    t_axis = np.cross(unit, [0.0, 0.0, 1.0])
    t_axis /= np.linalg.norm(t_axis)
    kicked = sh.Snapshot(before.t, before.bodies, before.r + b_plane_km * 1e3 * t_axis, before.v, before.m)
    s = sh.move(model, kicked, venus.t_pe + 3.0)
    sun_r, sun_v = model.body_rv(s.bodies, 0)
    ms = ksp_state.MeasuredState(t=s.t, ut=nbody.tt_to_ut(s.t, system), ref="sun", r=s.r - sun_r, v=s.v - sun_v)
    res = resume_nbody(udp, traj, ms, plan, 1.0, principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir,
                       method="sequential")
    rest = sum(m.dv_norm for m in plan.maneuvers if m.t > s.t and m.kind != "escape")
    extra = res.total_dv - rest
    assert res.converged and res.resumed_from["check"]["converged"]
    assert res.resumed_from["check"]["cost_extra"] == pytest.approx(extra)
    assert abs(extra) < extra_max, f"extra Δv {extra:.1f} m/s"
