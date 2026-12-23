"""Mission plan and report (hermes.report.plan, frames, html_report, plots)."""

import numpy as np
import pytest

from report_text import plan_text
from reference import REFERENCE, merkury_1969, set_dsm

from hermes.astro import bodies
from hermes.conic.model import Mga1dsm
from hermes.i18n.fmt import fmt_date
from hermes.mission.config import MissionConfig, presets_dir


def test_dsm_burn_frames():
    import math
    from hermes.report.plan import dsm_burn_frames
    from hermes.astro.frames import ksp_components, frenet_components
    udp = Mga1dsm(merkury_1969())
    traj = udp.trajectory(REFERENCE["x"])
    leg = traj.legs[0]
    dv = leg.v_dsm_after - leg.v_dsm_before
    # Heliocentric Frenet = KSP with opposite radial: normal = −radial, binormal = normal (r × v).
    import pykep as pk
    a = -pk.MU_SUN * leg.r_dsm / np.linalg.norm(leg.r_dsm) ** 3
    t, n, b = frenet_components(leg.v_dsm_before, a, dv)
    pro, nor, rad = ksp_components(leg.r_dsm, leg.v_dsm_before, dv)
    assert (t, n, b) == pytest.approx((pro, -rad, nor), abs=1e-6)
    # In every frame the components give the same burn magnitude.
    burn_frames, sky = dsm_burn_frames(udp, 0, leg)
    assert [bf.label for bf in burn_frames] == ["heliocentryczny", "Ziemia inertial", "Ziemia–Sun orbit",
                                                "Wenus inertial", "Wenus–Sun orbit"]
    assert burn_frames[0].tangent == pytest.approx(pro) and burn_frames[0].normal == pytest.approx(-rad)
    for bf in burn_frames:
        assert math.sqrt(bf.tangent**2 + bf.normal**2 + bf.binormal**2) == pytest.approx(leg.dsm_dv, rel=1e-9)
    assert sky.frame == "icrf"


def test_conic_report_summary():
    """Conic report: the key facts under the budget as in the n-body report (flight time and target in bold, then the
    model and the main settings), instead of the sentences under the key dates."""
    from hermes.i18n import tr
    from hermes.report.html_report import render_html
    from hermes.report.plan import build_plan
    cfg = merkury_1969()
    udp = Mga1dsm(cfg)
    traj = udp.trajectory(REFERENCE["x"])
    plan = build_plan(udp, traj)
    labels = [item[0] for item in plan.summary]
    assert labels == [tr("common.summary_flight"), tr("common.summary_target"), tr("form.ephemerides"),
                      tr("form.arc_centre"), tr("report.summary_escape"), tr("form.parking_orbit")]
    days = traj.t_arrival - traj.legs[0].t_start
    assert plan.summary[0][1] == tr("report.summary_flight_value", days=days, years=days / 365.25)
    assert [item[2] for item in plan.summary[:2]] == ["key", "key"] and all(len(i) == 2 for i in plan.summary[2:])
    assert plan.summary[3][1] == tr("common.sun")                                # no leg around the barycentre
    assert tr("report.kepler_arcs_around_center", center=tr("body.mixed_sun_inner_legs_barycentre")) not in plan.info
    assert plan.summary[4][1] == tr("report.summary_escape_launcher")           # the escape burn is not counted
    assert plan.summary[5][1] == tr("report.summary_parking_value", alt=cfg.departure_alt_km)
    assert plan.info                                                              # the sentences stay in plan.info
    html = render_html(plan)
    assert html.index(tr("report.dv_budget")) < html.index(tr("report.about_computation")) < html.index(
        tr("report.timeline"))
    assert plan.info[0] not in html                       # no sentences under the key dates any more
    assert "<b>" in html.split(tr("report.about_computation"))[1].split(tr("report.timeline"))[0]
    assert tr("report.computation_details") not in html   # the conic report has no computation details


def test_helio_orbit_known_planets():
    import pykep as pk
    from hermes.astro.frames import helio_orbit
    earth = helio_orbit(*bodies.Body("earth", "de440").eph_mjd(0.0))
    assert earth.pe / pk.AU == pytest.approx(0.983, abs=0.002)
    assert earth.ap / pk.AU == pytest.approx(1.017, abs=0.002)
    assert earth.i_ecliptic == pytest.approx(0.0, abs=0.01)
    assert earth.i_sun == pytest.approx(7.25, abs=0.05)
    mercury = helio_orbit(*bodies.Body("mercury", "de440").eph_mjd(0.0))
    assert mercury.i_ecliptic == pytest.approx(7.0, abs=0.01)
    assert mercury.i_sun == pytest.approx(3.38, abs=0.05)


def test_plan_summary_barycentre_legs():
    """Cassini: the legs to and from Jupiter are around the barycentre; the summary and the sentences name them."""
    from hermes.i18n import tr
    from hermes.report.plan import build_plan
    cfg = MissionConfig.load(presets_dir() / "04_cassini_1997.json")
    cfg.ephemeris = "de440"
    udp = Mga1dsm(cfg)
    lb, ub = (np.array(b) for b in udp.get_bounds())
    plan = build_plan(udp, udp.trajectory(lb + 0.5 * (ub - lb)))
    names = ", ".join(f"{bodies.body_name(a)} → {bodies.body_name(b)}" for a, b in (("earth", "jupiter"),
                                                                                        ("jupiter", "saturn")))
    legs = tr("report.summary_arcs_legs", legs=names)
    assert dict(item[:2] for item in plan.summary)[tr("form.arc_centre")] == \
        tr("body.mixed_sun_inner_legs_barycentre") + legs
    assert tr("report.kepler_arcs_around_center", center=tr("body.mixed_sun_inner_legs_barycentre")) in plan.info
    assert tr("report.legs_around_barycentre_legs", legs=names) in plan.info


def _plan_mixed():
    import pygmo as pg
    from hermes.report.plan import build_plan
    cfg = merkury_1969()
    set_dsm(cfg, [False, False, True, False, True])
    udp = Mga1dsm(cfg)
    nl = pg.nlopt("sbplx")
    nl.maxeval = 2000
    pop = pg.population(pg.problem(udp))
    pop.push_back(REFERENCE["x"])
    x = pg.algorithm(nl).evolve(pop).champion_x
    return udp, udp.trajectory(x), build_plan(udp, udp.trajectory(x))


def test_plan_times_and_dsm_numbering():
    udp, traj, plan = _plan_mixed()
    timed = [ev for ev in plan.events if ev.t is not None]
    assert timed[0].kind == "start" and timed[0].since_start == 0 and timed[0].since_point is None
    starts = [ev.since_start for ev in timed]
    assert starts == sorted(starts)
    assert sum(ev.since_point for ev in timed[1:]) == pytest.approx(timed[-1].since_start)
    dsms = [ev.title for ev in plan.events if ev.kind == "dsm"]
    assert dsms == ["DSM 1 (odcinek 3: Merkury → Merkury)", "DSM 2 (odcinek 5: Merkury → Merkury)"]
    assert [lbl for lbl, *_ in plan.budget if lbl.startswith("DSM")] == \
        ["DSM 1 (odcinek 3: Merkury → Merkury)", "DSM 2 (odcinek 5: Merkury → Merkury)"]
    numbers = [ev.maneuver_no for ev in plan.events if ev.maneuver_no]
    assert numbers == list(range(1, len(numbers) + 1))
    # After every point with a time there is an orbit around the Sun.
    for ev in timed:
        assert any(g.frame and "orbita wokół Słońca" in frames_name(g.frame) for g in ev.groups), ev.title


def frames_name(frame):
    from hermes.report.frame_text import frame_info
    return frame_info(frame)[0]


def test_report_no_decimal_hours_or_aux():
    import re
    from hermes.report.html_report import render_html
    udp, traj, plan = _plan_mixed()
    for text in (plan_text(plan), render_html(plan)):
        assert "pomocniczo" not in text
        assert not re.search(r"\d+\.\d h\b", text)
        assert "UT " not in text


def test_sun_orbit_frame_components():
    import pykep as pk
    from hermes.report.plan import dsm_burn_frames
    from hermes.astro.frames import frenet_components
    udp = Mga1dsm(merkury_1969())
    leg = udp.trajectory(REFERENCE["x"]).legs[2]  # Mercury -> Mercury
    burn_frames, _ = dsm_burn_frames(udp, 2, leg)
    assert [bf.label for bf in burn_frames] == ["heliocentryczny", "Merkury inertial", "Merkury–Sun orbit"]
    rot = burn_frames[2]
    # Manual conversion to a frame rotating with the Sun-Mercury line.
    rb, vb = (np.asarray(v) for v in udp.planets[2].eph_mjd(leg.t_dsm))
    r_rel, v_rel = leg.r_dsm - rb, leg.v_dsm_before - vb

    def g(mu, rr):
        return -mu * rr / np.linalg.norm(rr) ** 3

    a_rel = g(pk.MU_SUN, leg.r_dsm) - g(pk.MU_SUN, rb) + g(udp.planets[2].mu_self, r_rel)
    w = np.cross(rb, vb) / (rb @ rb)
    v_rot = v_rel - np.cross(w, r_rel)
    a_rot = a_rel - 2 * np.cross(w, v_rot) - np.cross(w, np.cross(w, r_rel))
    expected = frenet_components(v_rot, a_rot, leg.v_dsm_after - leg.v_dsm_before)
    assert (rot.tangent, rot.normal, rot.binormal) == pytest.approx(expected)
    assert np.sqrt(rot.tangent**2 + rot.normal**2 + rot.binormal**2) == pytest.approx(leg.dsm_dv, rel=1e-9)
    assert rot.tangent != pytest.approx(burn_frames[1].tangent)  # rotating the frame changes the components


def test_resonance_and_assist_times():
    from fractions import Fraction
    from hermes.conic.analysis import nearest_ratio, resonance
    from hermes.report.plan import build_plan
    from hermes.report.html_report import render_html
    assert nearest_ratio(2.99, 4.99) == Fraction(3, 5)
    assert nearest_ratio(1.0, 1.0) == Fraction(1, 1)
    udp = Mga1dsm(merkury_1969())
    traj = udp.trajectory(REFERENCE["x"])
    for i, leg in enumerate(traj.legs):
        res = resonance(udp, i, leg)
        if leg.origin != leg.target:
            assert res is None
            continue
        # Planet revolutions = TOF / Mercury's period (87.97 d); the probe returns to Mercury,
        # so the revolution counts differ by an almost integer ratio.
        assert res.planet == pytest.approx(leg.tof / 87.97, rel=2e-3)
        assert res.craft > 0 and res.ratio == nearest_ratio(res.craft, res.planet)
        assert abs(res.craft / res.planet - float(res.ratio)) < 0.1
    plan = build_plan(udp, traj)
    flybys = [ev for ev in plan.events if ev.kind == "flyby"]
    assert flybys[0].since_assist is None
    for prev, ev in zip(flybys, flybys[1:]):
        assert ev.since_assist[0] == pytest.approx(ev.t - prev.t)
        assert ev.since_assist[1] == prev.title.split(" (")[0]
    total = sum(ev.since_assist[0] for ev in flybys[1:])
    assert total == pytest.approx(flybys[-1].t - flybys[0].t)
    text = plan_text(plan)
    assert "od poprzedniej asysty" in render_html(plan) and "rezonans ≈" in text and "mln km" in text


def test_helio_orbit_text_km():
    from hermes.astro import frames
    from hermes.report.frame_text import helio_orbit_text
    o = frames.helio_orbit([pk_au(), 0, 0], [0, 29780.0, 0])
    ap, pe = helio_orbit_text(o)
    assert "AU" in pe and "mln km" in pe and "mln km" in helio_orbit_text(o, short=True)


def pk_au():
    import pykep as pk
    return pk.AU


def test_flyby_plot_labels():
    from hermes.conic.flyby import flybys
    from hermes.report.plots import flyby_figure
    udp = Mga1dsm(merkury_1969())
    traj = udp.trajectory(REFERENCE["x"])
    fb = flybys(udp, traj)[0]
    from hermes.conic.departure import departure
    assert fb.mission_day == pytest.approx(fb.t_pe - departure(udp, traj).t_burn)
    fig = flyby_figure(fb)
    texts = [t.get_text() for ax in fig.axes for t in ax.texts] + [t.get_text() for t in fig.texts]
    legend = [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]
    # Every equator crossing is in the drawing (in the field of view) or in the legend, with time from PE,
    # the node angle and the speed (as Principia's markers).
    nodes = [node for node in fb.node_crossings() if node.reached]
    assert nodes
    for node in nodes:
        short = node.short
        values = f"{node.angle:.1f}°, {node.speed / 1000:.2f} km/s"
        assert any(t.startswith(f"{short}  {values}\nPE ") for t in texts) or \
            any(t.startswith(short + ": PE ") and values in t and "poza rysunkiem" in t for t in legend)
    # PE label: the date to the second, not the mission day.
    assert any(fmt_date(fb.t_pe, seconds=True) in t and "km/s" in t for t in texts)
    assert any(t.startswith("i = ") and "równik" in t for t in legend)


def test_report_colours():
    """The report has its own colours: the window's in the dark theme; in the light one every text has a contrast of at
    least 4.5:1 on the report's background and panels."""
    from hermes.report import palette
    assert palette.DARK["report"] == {k: palette.DARK[k] for k in palette.REPORT_KEYS}
    light = palette.LIGHT["report"]
    assert set(light) == set(palette.REPORT_KEYS)

    def luminance(colour):
        c = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        return sum(w * (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4)
                   for w, x in zip((0.2126, 0.7152, 0.0722), c))
    for text in set(light) - {"bg", "panel", "orbit", "grid"}:
        for ground in ("bg", "panel"):
            assert (luminance(light[ground]) + 0.05) / (luminance(light[text]) + 0.05) >= 4.5, (text, ground)
