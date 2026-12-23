"""N-body result and report (hermes.nbody.result, report)."""

import json
import re

import numpy as np
import pytest

from report_text import plan_text
from reference import DATA
from nbody_cases import fake_result, check_since_prev

from hermes import nbody


def test_result_roundtrip_and_report(tmp_path):
    from hermes.report import outputs
    from hermes.mission import nbody_store
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_nbody_plan

    res = fake_result()
    assert res.total_dv == pytest.approx(10.01)          # escape not counted
    back = nbody.NbodyResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.maneuvers[0].components == res.maneuvers[0].components
    assert np.allclose(back.encounters[0].r_rel, res.encounters[0].r_rel)

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    outputs.save_nbody(tmp_path, udp, res)
    loaded = nbody_store.load_nbody(tmp_path)
    assert loaded is not None and len(loaded.maneuvers) == 3
    plan = build_nbody_plan(udp, traj, loaded)
    check_since_prev(plan)
    text = plan_text(plan)
    # Every value has a reference frame and a Principia view.
    assert "Earth-centred inertial" in text or "Ziemia-centred inertial" in text
    assert "Wenus–Sun orbit" in text
    assert "heliocentryczny" in text
    assert "BEZ KOREKTY" not in text and "Bez korekty" not in text
    assert "KOREKTA TCM" not in text and "Pominięto 1 korektę TCM o zerowym impulsie" in text
    assert "Tak poleciałaby sonda" not in text
    # The same information as in the patched-conics model report: parking orbit, flyby geometry,
    # Sun orbits by points.
    # (The saved result is from before the RSS radii: its parking orbit is 207 km above the RSS Earth.)
    assert re.search(r"orbita parkingowa: \d+ km, v = ", text) and "LAN:" in text and "C3" in text
    assert "argument perycentrum ω" in text and "strona planety" in text and "skręt toru" in text
    assert "inklinacja do równika Słońca" in text
    assert "impuls ucieczki był czysto prograde" in text
    assert "kąt do prograde:" in text and "Angle to prograde" not in text


def test_report_summary_details_and_no_paths():
    """N-body report: the key facts (flight time, target, result, settings, computation time) under the budget,
    the rest of the description in a column on the right, no Principia folder."""
    from hermes.i18n import tr
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.html_report import default_collapsed, render_html, section_ids
    from hermes.report.palette import report_colors
    from hermes.report.nbody_plan import build_nbody_plan

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    res = fake_result()
    res.source = "/unique/KSP/GameData/Principia/real_solar_system"
    plan = build_nbody_plan(udp, traj, res)
    labels = [item[0] for item in plan.summary]      # no flight time: this result has no arrival
    assert labels[:2] == [tr("common.summary_target"), tr("nbody_report.summary_result")]
    assert labels[-1] == tr("nbody_report.summary_computation") and plan.summary[-1][1] == "1 s"
    assert plan.summary[0][2] == "key" and plan.summary[1][2] == "key"          # bold
    assert len(plan.details) == 3 and "Model" in plan.details[0]               # model, method, omitted TCM
    assert not any("unique" in text for text in plan.info + plan.details)
    assert section_ids(plan) >= {"details"} and default_collapsed(plan) == {"details"}
    html = render_html(plan)
    assert "unique" not in html and "unique" not in plan_text(plan)
    # Summary on the left, under the budget; the details in a column on the right, next to the budget,
    # collapsed by default (only the title, a link that expands them).
    assert html.index(tr("report.dv_budget")) < html.index(tr("report.about_computation"))
    assert html.index(tr("report.about_computation")) < html.index(tr("report.computation_details"))
    assert html.index(tr("report.computation_details")) < html.index(tr("report.timeline"))
    assert "<b>" in html.split(tr("report.computation_details"))[0].split(tr("report.about_computation"))[1]
    assert "toggle:details" in html and "▶" in html and plan.details[0] not in html
    expanded = render_html(plan, collapsed=set())
    assert "▼ " + tr("report.computation_details") in expanded and plan.details[0].split(":")[0] in expanded
    assert plan.details[1] in expanded.replace("&#x27;", "'")
    # Not all targets hit: the result in the warning colour.
    warning = f'<td style="color: {report_colors.burn};"><b>'
    assert warning not in html
    res.converged = False
    warn = build_nbody_plan(udp, traj, res)
    assert warn.summary[1][2] == "warn" and warning in render_html(warn)


def test_report_flyby_below_bounds():
    """A flyby periapsis below the surface or below the lowest flyby periapsis is flagged in the event headline."""
    from hermes.astro.bodies import CATALOG
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_nbody_plan

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    radius = CATALOG["venus"].radius
    texts = []
    for rp in (radius - 26.6e3, radius + 10e3, 1.5 * radius):
        res = fake_result()
        res.encounters[0].rp = rp
        texts.append(plan_text(build_nbody_plan(udp, traj, res)))
    assert "⚠ PE -26.6 km - pod powierzchnią" in texts[0]
    assert "⚠ PE 10.0 km - poniżej najniższego perycentrum przelotu" in texts[1]
    assert "⚠" not in texts[2]


def test_nbody_report_pe_burn_sun_orbits(tmp_path):
    """Pe burn in the n-body report: the orbit around the Sun after the flyby without the burn and after the burn."""
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_nbody_plan

    res = fake_result()
    e = res.encounters[0]
    res.maneuvers.insert(2, nbody.Maneuver(
        kind="pe_burn", name={"key": "pe_burn", "n": 1, "body": "venus"}, t=e.t_pe, ref="venus",
        dv=np.array([0.0, -300.0, 0.0]), r_rel=e.r_rel, v_rel=e.v_rel, mu_ref=3.2486e14, dv_pc=280.0, leg=1,
        miss=0.0, converged=True,
        components=[{"frame": "inertial:venus", "tangent": -300.0, "normal": 0.0, "binormal": 0.0}]))
    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    text = plan_text(build_nbody_plan(udp, udp.trajectory(ref["x"]), res))
    block = text[text.index("IMPULS W PE PRZELOTU 1"):]
    block = block[:block.index("\n\n[")] if "\n\n[" in block else block
    # Maneuver: the orbit after the burn; flyby: the orbit after the flyby alone (without the burn).
    assert "orbita wokół Słońca po impulsie w PE" in block and "bez impulsu" not in block
    assert block.count("inklinacja do równika Słońca") == 1
    fb_block = text[text.index("PRZELOT 1: WENUS"):]
    fb_block = fb_block[:fb_block.index("\n\n[")] if "\n\n[" in fb_block else fb_block
    assert "orbita wokół Słońca po przelocie (bez impulsu w PE)" in fb_block and "po impulsie" not in fb_block


def test_nbody_resonance_and_threads():
    """Resonance on the Mercury → Mercury legs in the scene and the n-body report; node count."""
    from hermes.nbody import multishoot as ms
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_nbody_plan
    from hermes.report.nbody_scene import build_scene
    from hermes.conic.analysis import resonance

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    res = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_1969_nbody.json").read_text()))
    scene = build_scene(udp, traj, res)
    for i, leg in enumerate(scene.legs):
        pc = resonance(udp, i, traj.legs[i])
        assert (leg.resonance is None) == (pc is None)
        if pc is not None:        # n-body close to the patched-conics model
            assert leg.resonance.ratio == pc.ratio
            assert leg.resonance.craft == pytest.approx(pc.craft, abs=0.05)
    text = plan_text(build_nbody_plan(udp, traj, res))
    assert text.count("orbita rezonansowa") == sum(leg.resonance is not None for leg in scene.legs) > 0
    # Mercury 1969 in the log: 19 nodes (6 bodies, 3 DSMs).
    assert ms.node_count(6, 3) == 19
    assert ms.default_workers(19) == min(18, __import__("os").cpu_count())


def test_resonance_of_unreached_leg():
    """A correction up to the next flyby ends at its PE: the following Mercury → Mercury leg has zero length and
    no resonance (0/0 used to raise and switch the GUI back to the conic model)."""
    import pykep as pk
    from hermes.astro import frames
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_scene import NbodyLeg, _resonance

    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    i = next(k for k in range(len(udp.names) - 1) if udp.names[k] == udp.names[k + 1])
    t = -10858.78
    leg = NbodyLeg(i, udp.names[i], udp.names[i], t, t, np.empty((0, 3)), times=np.empty(0))
    orbit = frames.helio_orbit(np.array([0.4 * pk.AU, 0.0, 0.0]), np.array([0.0, 50e3, 0.0]))
    assert _resonance(udp, i, leg, [(t, orbit)]) is None


def test_correction_scene_with_history():
    """A correction after escape starts at the measurement: the flown part comes from the recomputation it corrects,
    so the scene has the escape and all flybys; a parking-orbit correction or a plain result are unchanged."""
    from hermes.principia import config as principia_cfg
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_scene import build_scene, with_history
    from nbody_cases import cruise_correction

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    base = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_1969_nbody.json").read_text()))
    flybys = sorted(e.t_pe for e in base.encounters if e.number > 0)
    t0 = (flybys[0] + flybys[1]) / 2           # between the Venus and the first Mercury flyby
    corr = cruise_correction(base, t0, principia_cfg.load_system(principia_cfg.bundled_dir()))
    assert not any(m.kind == "escape" for m in corr.maneuvers)
    with pytest.raises(StopIteration):
        build_scene(udp, traj, corr)
    assert with_history(base, None) is base
    with pytest.raises(ValueError):
        with_history(corr, None)
    full = with_history(corr, base)
    assert [m.t for m in full.maneuvers] == [m.t for m in base.maneuvers]
    assert sorted(e.number for e in full.encounters) == sorted(e.number for e in base.encounters)
    assert len(full.track) == len(base.track) and full.resumed_from is corr.resumed_from
    scene, expected = build_scene(udp, traj, full), build_scene(udp, traj, base)
    assert len(scene.flybys) == len(expected.flybys) == len(udp.names) - 2
    assert [len(leg.points) for leg in scene.legs] == [len(leg.points) for leg in expected.legs]
    assert scene.departure.t_burn == expected.departure.t_burn


def test_finite_escape_departure():
    """A finite escape burn in the scene: the hyperbola is the one at the burn end (rebuilt from the state at its
    start), not the whole Δv applied at the start; a short burn gives the impulse, a long one turns the asymptote
    forward along the orbit, the burn point and time are its start."""
    import math
    from hermes.astro.formulas import G0, unit
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.nbody.timescales import tt_to_utc
    from hermes.report.nbody_scene import build_scene

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])

    def scene(thrust=None):
        res = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_1969_nbody.json").read_text()))
        esc = next(m for m in res.maneuvers if m.kind == "escape")
        dv = esc.dv_norm
        esc.dv = dv * unit(esc.v_rel)                        # prograde, as the fitted parking orbit gives
        esc.components = [{"frame": "inertial:earth", "tangent": dv, "normal": 0.0, "binormal": 0.0}]
        if thrust is not None:
            m0, ve = 5000.0, 320.0 * G0
            duration = m0 * ve / thrust * (1.0 - math.exp(-dv / ve))
            esc.finite, esc.t_start, esc.duration = True, esc.t - duration / 2 / 86400.0, duration
            esc.mass_before, esc.mass_after = m0, m0 * math.exp(-dv / ve)
            esc.thrust, esc.isp = thrust, 320.0
        return build_scene(udp, traj, res).departure, esc

    def angle(a, b):
        return math.degrees(math.acos(np.clip(a @ b, -1.0, 1.0)))

    imp, esc = scene()
    short, _ = scene(thrust=1e7)                             # a ~1 s burn
    assert angle(short.asymptote, imp.asymptote) < 0.05 and short.vinf == pytest.approx(imp.vinf, abs=0.5)
    assert short.rp_hyperbola == pytest.approx(imp.rp, rel=1e-4)

    long, esc = scene(thrust=20e3)                           # ~10 min
    assert esc.duration > 500
    turn = math.degrees(math.atan2(np.cross(imp.asymptote, long.asymptote) @ imp.normal,
                                   imp.asymptote @ long.asymptote))
    assert 10 < turn < 30 and abs(long.asymptote @ long.normal) < 1e-6
    assert long.vinf < imp.vinf - 5                          # gravity losses
    assert long.inclination == pytest.approx(imp.inclination) and long.u_burn == pytest.approx(imp.u_burn)
    assert long.periapsis @ imp.periapsis == pytest.approx(1.0)
    assert long.t_burn == pytest.approx(tt_to_utc(esc.t_start), abs=1e-9) and long.rp == pytest.approx(imp.rp)
    assert 0 < long.t_departure - imp.t_departure < 0.1      # slower: the lower v∞
    # The drawn hyperbola (from its own periapsis) leaves along the asymptote.
    p = long.hyperbola_periapsis
    s = math.cos(long.nu_inf) * p + math.sin(long.nu_inf) * np.cross(long.normal, p)
    assert angle(s, long.asymptote) < 0.01 and long.rp_hyperbola > long.rp
    assert long.v_periapsis == pytest.approx(math.sqrt(long.vinf**2 + 2 * long.mu / long.rp_hyperbola))


def test_finite_report():
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_nbody_plan

    res = fake_result()
    d = res.maneuvers[1]
    d.finite, d.t_start, d.duration, d.mass_before, d.mass_after, d.dv_impulse = (
        True, d.t - 0.01, 1728.0, 1000.0, 996.8, 9.5)
    d.components = [{"frame": "helio", "tangent": 10.0, "normal": 0.0, "binormal": 0.0}]
    d.engine, d.thrust, d.isp = "rcs", 4.0, 240.0
    res.burns = "finite"
    res.rcs = {"thrust": 4.0, "isp": 240.0, "max_dv": 10.0, "max_burn": 0.0, "budget": 30.0,
               "kinds": ["tcm", "dsm"]}
    back = nbody.NbodyResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.burns == "finite" and back.maneuvers[1].finite and back.maneuvers[1].duration == 1728.0
    assert back.maneuvers[1].engine == "rcs" and back.rcs == res.rcs
    old = res.to_dict()
    del old["rcs"]
    for m in old["maneuvers"]:
        del m["engine"]
    old = nbody.NbodyResult.from_dict(json.loads(json.dumps(old)))
    assert old.rcs is None and all(m.engine == "main" for m in old.maneuvers)
    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    text = plan_text(build_nbody_plan(udp, udp.trajectory(ref["x"]), back))
    assert "START" in text and re.search(r"czas trwania \d+\.\d s,", text)
    assert "środek manewru" not in text and "0 d 00 h 29 min" not in text
    assert "straty grawitacyjne +0.5" in text
    assert "Manewry skończone jak w planerze Principii" in text
    assert "silnikami RCS" in text and "RCS: 1 manewrów, użyte" in text and "z limitu 30 m/s" in text
    assert "z wybranym silnikiem RCS" in text


def test_correction_times_without_met():
    """Correction from a state without the MET (Talaria before 0.11): the times run from the escape burn of the plan
    it started from, under their own header; with the MET from launch (MET) as before."""
    import dataclasses
    from hermes.principia import config as principia_cfg
    from hermes.game.ksp_state import MeasuredState
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_resume_plan
    from nbody_cases import cruise_correction

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    base = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_1969_nbody.json").read_text()))
    flybys = sorted(e.t_pe for e in base.encounters if e.number > 0)
    corr = cruise_correction(base, (flybys[0] + flybys[1]) / 2, principia_cfg.load_system(principia_cfg.bundled_dir()))
    escape = next(m for m in base.maneuvers if m.kind == "escape")
    corr.resumed_from["escape_t"] = escape.t
    plan = build_resume_plan(udp, traj, corr)
    assert plan.since_start_label == "od impulsu ucieczki"
    first = next(ev for ev in plan.events if ev.dv is not None)
    assert first.since_start == pytest.approx(first.t - escape.t)
    ms = MeasuredState.from_dict(corr.resumed_from["state"])
    with_met = dataclasses.replace(corr, resumed_from={**corr.resumed_from,
                                                       "state": dataclasses.replace(ms, launch_ut=ms.ut - 86400.0 * 30)
                                                       .to_dict()})
    plan = build_resume_plan(udp, traj, with_met)
    assert plan.since_start_label == "od startu (MET)"
    first = next(ev for ev in plan.events if ev.dv is not None)
    assert first.since_start == pytest.approx(first.t - (ms.t - 30.0))

