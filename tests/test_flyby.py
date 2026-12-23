"""Flyby geometry (hermes.conic.flyby)."""

import json
from pathlib import Path

import numpy as np
import pytest

from reference import REFERENCE, merkury_1969, set_dsm

from hermes.mission.config import MissionConfig, presets_dir
from hermes.conic.model import Mga1dsm


def _unit(v):
    return np.asarray(v) / np.linalg.norm(v)


@pytest.mark.parametrize("dsm_legs", [[True] * 5, [True, False, True, False, True]])
def test_flyby_geometry(dsm_legs):
    import math
    from hermes.conic.flyby import flybys
    import pygmo as pg
    cfg = merkury_1969()
    set_dsm(cfg, dsm_legs)
    udp = Mga1dsm(cfg)
    x = REFERENCE["x"]
    if not all(dsm_legs):  # the reference solution has DSM everywhere; refine locally
        nl = pg.nlopt("sbplx")
        nl.maxeval = 3000
        pop = pg.population(pg.problem(udp))
        pop.push_back(x)
        x = pg.algorithm(nl).evolve(pop).champion_x
    traj = udp.trajectory(x)
    fbs = flybys(udp, traj)
    assert [fb.body for fb in fbs] == udp.names[1:-1]
    for fb in fbs:
        far_in, far_out = fb.hyperbola_in(1e13)[0], fb.hyperbola_out(1e13)[-1]
        if not (fb.powered and fb.turn_dv > 0):  # extra turn outside SOI: asymptotes don't close
            assert np.degrees(np.arccos(np.clip(-_unit(far_in) @ fb.v_in_dir, -1, 1))) < 0.05
        assert np.degrees(np.arccos(np.clip(_unit(far_out) @ fb.v_out_dir, -1, 1))) < 0.05
        assert np.linalg.norm(fb.hyperbola_out(1e9)[0]) == pytest.approx(fb.rp)
        assert fb.time_from_pe(0.0) == 0.0
        # At the node crossing the point lies in the plane of the planet's equator (VCI) or of the planet's
        # orbit around the Sun (VSO); AN and DN always both, apart from a flyby track without time.
        for nodes, k in ((fb.node_crossings(), np.array([0.0, 0.0, 1.0])), (fb.orbit_nodes(), fb.orbit_normal)):
            assert [n.short for n in nodes] == ["AN", "DN"]
            for node in nodes:
                nu = node.nu
                assert node.reached == (abs(math.radians(nu)) < (fb.nu_inf_in if nu < 0 else fb.nu_inf_out))
                if not node.reached:
                    continue
                e = fb.e_in if nu < 0 else fb.e_out
                r = fb.rp * (1 + e) / (1 + e * math.cos(math.radians(nu)))
                q = np.cross(fb.normal, fb.periapsis)
                pos = r * (math.cos(math.radians(nu)) * fb.periapsis + math.sin(math.radians(nu)) * q)
                assert abs(pos @ k) < 1e-3 * r
                assert (node.t < 0) == (nu < 0)
        # The node angle in a non-rotating frame (apparent inclination in Principia) is the inclination
        # to the equator.
        for node in fb.node_crossings():
            assert node.angle == pytest.approx(fb.inclination, abs=1e-6)
        assert -90 <= fb.pe_latitude <= 90 and 0 <= fb.inclination <= 180


def test_flyby_position_at_nodes():
    from hermes.conic.flyby import flybys
    udp = Mga1dsm(merkury_1969())
    fb = flybys(udp, udp.trajectory(REFERENCE["x"]))[0]
    assert np.allclose(fb.position_at(0.0), fb.periapsis * fb.rp)
    for node in fb.node_crossings():
        if not node.reached:
            continue
        p = fb.position_at(node.nu)
        assert abs(p[2]) < 1e-6 * np.linalg.norm(p)          # the node lies on the planet's equator
        assert abs(p @ fb.normal) < 1e-6 * np.linalg.norm(p)  # and on the flyby track


def test_flyby_sun_orbit_without_burn():
    """Powered flyby: the orbit after the flyby alone (without the burn) computed from the arrival hyperbola -
    for an unpowered flyby geometry it equals the post-flyby orbit; the report shows both."""
    from dataclasses import replace
    from hermes.conic.flyby import flybys, make_flyby
    from hermes.report.encounter_text import flyby_parameters

    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    fb = flybys(udp, traj)[0]
    leg = traj.legs[fb.leg_index]
    assert fb.helio_free is None and not fb.powered
    # The same (unpowered) geometry marked as a powered flyby with zero burn.
    same = make_flyby(fb.number, fb.leg_index, fb.body, fb.radius, fb.mu, fb.t_pe, fb.rp, fb.vinf_in, fb.vinf_out,
                      fb.v_in_dir, fb.v_out_dir, fb.normal, fb.periapsis, fb.sun_dir, fb.body_velocity_dir,
                      leg.r_start, leg.v_out, True, 0.0, 0.0)
    for a in ("pe", "ap", "i_sun", "i_ecliptic"):
        assert getattr(same.helio_free, a) == pytest.approx(getattr(same.helio, a), rel=1e-6)
    lines = flyby_parameters(replace(same, helio_free=same.helio_free))
    assert any("PO PRZELOCIE (bez impulsu)" in x for x in lines) and any("PO IMPULSIE W PE" in x for x in lines)


@pytest.mark.parametrize("target_type", ["orbit", "flyby", "rendezvous"])
def test_arrival_conic(target_type):
    """Arrival from the conic model: v∞ of the last leg, PE altitude and target orbit from the settings,
    plane of the smallest inclination; nodes after PE on the target orbit (orbit insertion)."""
    import math
    from hermes.astro import frames
    from hermes.conic.flyby import arrival
    from hermes.report.encounter_text import flyby_parameters, flyby_summary, flyby_time_lines
    from hermes.report.scene3d import PATH_EXTENT, flyby_scene
    cfg = merkury_1969()
    cfg.target_type = target_type
    cfg.target_e = 0.3
    udp = Mga1dsm(cfg)
    traj = udp.trajectory(REFERENCE["x"])
    fb = arrival(udp, traj)
    if target_type == "rendezvous":
        assert fb is None
        return
    assert fb.arrival and fb.plane_assumed and fb.captured == (target_type == "orbit")
    assert fb.rp == pytest.approx(udp.target_rp) and fb.vinf_in == pytest.approx(traj.vinf_arrival, rel=1e-9)
    # Far on the arrival branch the probe moves along the arrival v∞ (planet equatorial frame).
    far = fb.hyperbola_in(fb.r_soi, 400)
    v_in = _unit(frames.to_body_frame(udp.names[-1], traj.legs[-1].v_arrival - traj.v_arrival_planet))
    assert _unit(far[1] - far[0]) @ v_in > 0.999
    # Smallest inclination containing the asymptote: |i| = |declination of v∞|.
    assert min(fb.inclination, 180 - fb.inclination) == pytest.approx(abs(math.degrees(math.asin(v_in[2]))), abs=1e-6)
    nodes = [n for n in fb.nodes() if n.reached]
    assert nodes and all(n.speed > 0 for n in nodes)
    if fb.captured:
        e, mu = fb.target_e, fb.mu
        after = [n for n in nodes if n.nu >= 0]
        a = fb.rp / (1 - e)
        for n in after:
            r = a * (1 - e * e) / (1 + e * math.cos(math.radians(n.nu)))
            assert n.speed == pytest.approx(math.sqrt(mu * (2 / r - 1 / a)))
            assert n.angle == pytest.approx(fb.inclination)
        assert any("PE =" in x for x in flyby_parameters(fb)) and any("Δv" in x for x in flyby_parameters(fb))
        assert len(flyby_time_lines(fb)) == 4          # no SOI exit after capture
    assert "T+" in flyby_time_lines(fb)[1]
    assert any("założona" in x for x in flyby_summary(fb))
    scene = flyby_scene(fb, path_extent=PATH_EXTENT)
    assert "AN/DN" in scene.groups() and "PE" in scene.groups()


def test_motion_axis_crosses_planet():
    """The planet's motion axis starts behind the planet, crosses it and ends ahead of it; the Sun arrow
    starts at the centre."""
    from hermes.conic.flyby import flybys
    from hermes.report.scene3d import Arrow, flyby_scene
    udp = Mga1dsm(merkury_1969())
    fb = flybys(udp, udp.trajectory(REFERENCE["x"]))[0]
    arrows = {tuple(np.round(_unit(a.vec), 6)): a for a in flyby_scene(fb).items if isinstance(a, Arrow)}
    motion = next(a for d, a in arrows.items() if np.dot(d, fb.body_velocity_dir) > 0.999999)
    sun = next(a for d, a in arrows.items() if np.dot(d, fb.sun_dir) > 0.999999)
    radius = fb.radius / 1e6
    assert motion.origin @ fb.body_velocity_dir < -radius
    assert (motion.origin + motion.vec) @ fb.body_velocity_dir > radius
    assert np.allclose(sun.origin, 0.0)


def test_inclined_normals():
    """Planes containing a direction with a given inclination to the equator: two mirror planes, each containing the
    direction; out of reach (below |declination| or above 180° minus it) one plane with the nearest inclination."""
    import math
    from hermes.astro.formulas import inclination_out_of_reach, inclined_normals
    s, pole = _unit([0.3, 0.2, 0.5]), np.array([0.0, 0.0, 1.0])
    dec = math.degrees(math.asin(s[2]))
    for i in (60.0, 90.0, 100.0):
        normals, reached = inclined_normals(s, pole, i)
        assert reached == i and len(normals) == 2 and not np.allclose(normals[0], normals[1])
        for n in normals:
            assert np.linalg.norm(n) == pytest.approx(1.0) and n @ s == pytest.approx(0.0, abs=1e-12)
            assert math.degrees(math.acos(n @ pole)) == pytest.approx(i)
    for i, nearest in ((0.0, dec), (20.0, dec), (179.0, 180.0 - dec)):
        normals, reached = inclined_normals(s, pole, i)
        assert len(normals) == 1 and reached == pytest.approx(nearest) and normals[0] @ s == pytest.approx(0.0, abs=1e-12)
        assert inclination_out_of_reach(i, reached) and not inclination_out_of_reach(None, reached)
    assert inclined_normals(pole, pole, 30.0)[1] == 90.0          # along the pole: only polar planes


def test_arrival_conic_target_inclination():
    """Target orbit inclination in the conic report: the arrival plane contains the asymptote and has the set
    inclination (the plane with PE further north of the two); out of reach the nearest one, with a warning."""
    from hermes.conic.flyby import arrival
    from hermes.report.encounter_text import flyby_summary
    cfg = merkury_1969()
    udp = Mga1dsm(cfg)
    traj = udp.trajectory(REFERENCE["x"])
    smallest = arrival(udp, traj)
    cfg.target_inclination_deg = 80.0
    fb = arrival(Mga1dsm(cfg), traj)
    assert fb.inclination == pytest.approx(80.0) and fb.target_inclination == 80.0
    assert fb.normal @ fb.v_in_dir == pytest.approx(0.0, abs=1e-12)
    lines = flyby_summary(fb)
    assert any("inklinacją 80.00° z ustawień" in x for x in lines) and not any("⚠" in x for x in lines)
    cfg.target_inclination_deg = 0.0
    fb = arrival(Mga1dsm(cfg), traj)
    assert fb.inclination == pytest.approx(smallest.inclination)
    assert any("⚠ inklinacja 0.00° nieosiągalna" in x for x in flyby_summary(fb))
    cfg.target_type = "flyby"
    assert arrival(Mga1dsm(cfg), traj).target_inclination is None
