"""3D scene contents (hermes.report.scene3d, plots): markers, time, extras."""

import pytest

from hermes.mission.config import MissionConfig, list_presets


def test_scene_markers_not_clipped():
    import json
    from pathlib import Path
    from matplotlib.figure import Figure
    from hermes.conic.model import Mga1dsm
    from hermes.report.palette import colors
    from hermes.report.plots import draw_scene
    import matplotlib.colors as mcolors
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    traj = udp.trajectory(ref["x"])
    ax = Figure().add_subplot(projection="3d")
    groups = draw_scene(ax, udp, traj)
    artists = [a for g in groups["legs"] for a in g] + groups["orbits"]
    # Elements are not clipped to the axes box: when zoomed in they fill the whole plot.
    assert not any(getattr(a, "_axlim_clip", False) for a in artists)
    dsm = [a for a in artists if hasattr(a, "get_facecolor") and len(a.get_facecolor())
           and mcolors.to_hex(a.get_facecolor()[0]) == colors.marker]
    assert len(dsm) == sum(leg.dsm for leg in traj.legs)


def test_scene_time_and_extras():
    """Window scene: all planets and the probe in motion, event labels, lines truncated to time t."""
    import json
    from pathlib import Path
    import numpy as np
    from hermes.report import scene3d
    from hermes.conic.model import Mga1dsm
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    traj = udp.trajectory(ref["x"])
    scene = scene3d.trajectory_scene(udp, traj, extras=True)
    movers = [it for it in scene.items if isinstance(it, scene3d.Mover)]
    assert {m.name for m in movers} >= {"Merkury", "Wenus", "Ziemia", "Mars", "Jowisz", "Saturn", "Uran", "Neptun",
                                        "sonda"}
    t0, t1 = scene.t_range
    assert t0 == traj.legs[0].t_start and t1 == traj.legs[-1].t_end
    events = [it for it in scene.items if str(getattr(it, "group", "")).startswith(scene3d.EVENTS_GROUP + ":")]
    assert events[0].text.startswith("start: Ziemia") and events[-1].text.startswith("przylot: Merkury")
    assert events[0].group == scene3d.event_group("start") and events[-1].group == scene3d.event_group("arrival")
    assert any(e.text.startswith("DSM 1") and e.group == scene3d.event_group("dsm") for e in events)
    # At launch the probe is at Earth, and at the end at the target.
    craft = next(m for m in movers if m.name == "sonda")
    assert np.linalg.norm(craft.at(t0) - traj.legs[0].r_start / 1.495978707e11) < 1e-3
    # A line truncated to the instant: ends with an interpolated point; it does not exist before the
    # start of the leg.
    pts = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    times = np.array([0.0, 10.0, 20.0])
    assert scene3d.cut_line(pts, times, -1) is None
    assert scene3d.cut_line(pts, times, 15.0)[-1] == pytest.approx([1.5, 0, 0])
    mid = scene3d.scene_at(scene, (t0 + t1) / 2)
    assert not any(isinstance(it, scene3d.Mover) for it in mid.items)
    ids = {id(e) for e in events}
    assert len([it for it in mid.items if id(it) in ids]) < len(events)
    # PNG files: without extras (only the sequence's planets, no moving bodies).
    plain = scene3d.trajectory_scene(udp, traj)
    assert plain.t_range is None and not any(isinstance(it, scene3d.Mover) for it in plain.items)


def test_minor_bodies_and_path_after_target_flyby():
    """Window 3D view: Pluto, Ceres and Vesta in the "minor" group; a flyby target gets the path after the flyby,
    one revolution or up to 5% beyond Pluto's aphelion; other targets do not."""
    import numpy as np
    import pykep as pk
    from hermes.report import scene3d
    from hermes.mission.config import presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.scene3d import Line, Mover, trajectory_scene

    udp = Mga1dsm(MissionConfig.load(presets_dir() / "06_voyager2_1977.json"))
    lo, hi = (np.asarray(b) for b in udp.get_bounds())
    traj = udp.trajectory(lo + 0.5 * (hi - lo))
    scene = trajectory_scene(udp, traj, extras=True)
    movers = {it.name for it in scene.items if isinstance(it, Mover) and it.group == "minor"}
    assert {"Pluton", "Ceres", "Westa"} <= movers or {"Pluto", "Ceres", "Vesta"} <= movers
    after = [it for it in scene.items if isinstance(it, Line) and it.group == "after"]
    assert len(after) == 1 and after[0].style == ":"
    pts = after[0].points
    arrival = traj.r_arrival_planet / pk.AU
    assert np.linalg.norm(pts[0] - arrival) < 1e-6 * np.linalg.norm(arrival)
    assert np.max(np.linalg.norm(pts, axis=1)) <= scene3d.PATH_LIMIT_AU * 1.05
    # Drawn and animated with the time slider: point times from the arrival on; the probe and the planets
    # move on to the end of the path.
    t1 = traj.legs[-1].t_end
    assert after[0].times[0] == pytest.approx(t1) and scene.t_after == pytest.approx(after[0].times[-1])
    assert scene.t_range[1] == pytest.approx(t1) and scene.t_after > t1
    assert scene.probe.at(scene.t_after) == pytest.approx(pts[-1])
    assert scene.probe.at((t1 + scene.t_after) / 2) == pytest.approx(
        [np.interp((t1 + scene.t_after) / 2, after[0].times, pts[:, k]) for k in range(3)])
    planets = [it for it in scene.items if isinstance(it, Mover) and it is not scene.probe]
    assert all(m.times[-1] == pytest.approx(scene.t_after) for m in planets)
    # Not drawn in the files (no extras) nor for a target orbit.
    assert "after" not in trajectory_scene(udp, traj).groups()
    merkury = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    lo, hi = (np.asarray(b) for b in merkury.get_bounds())
    assert "after" not in trajectory_scene(merkury, merkury.trajectory(lo + 0.5 * (hi - lo)), extras=True).groups()


def test_minor_bodies_of_the_game(monkeypatch):
    """The "minor" group draws the asteroids of the game's Principia configuration (a planet pack such as Sol has
    Pallas, Psyche, ...), not only those of the bundled RSS files; those the game does not have are left out."""
    import dataclasses
    import numpy as np
    from hermes.game import install
    from hermes.principia import config as principia_cfg
    from hermes.report import scene3d
    from hermes.conic.model import Mga1dsm

    rss = principia_cfg.load_system(principia_cfg.bundled_dir())
    vesta = rss.body("Vesta")
    pallas = dataclasses.replace(vesta, name="Pallas", r0=vesta.r0 * 1.05, v0=vesta.v0 / np.sqrt(1.05))
    pack = dataclasses.replace(rss, bodies=[*rss.bodies, pallas])
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    lo, hi = (np.asarray(b) for b in udp.get_bounds())
    traj = udp.trajectory(lo + 0.5 * (hi - lo))

    def minor(system):
        monkeypatch.setitem(principia_cfg._SYSTEMS, str(install.ksp_dir()), system)
        scene = scene3d.trajectory_scene(udp, traj, extras=True)
        return {it.name for it in scene.items if isinstance(it, scene3d.Mover) and it.group == "minor"}

    from hermes.astro.bodies import body_name
    assert body_name("pallas") in minor(pack) and body_name("vesta") in minor(pack)
    assert body_name("pallas") not in minor(rss) and body_name("ceres") in minor(rss)


def _event_symbols(scene):
    """[(symbols at the leg's first point, at its last point, its X symbols)] of the legs."""
    import numpy as np
    from hermes.report.scene3d import Line, Marker
    out = []
    for group in sorted(g for g in scene.groups() if g.startswith("leg")):
        items = [it for it in scene.items if getattr(it, "group", None) == group]
        lines = [it for it in items if isinstance(it, Line)]
        ends = [lines[0].points[0], lines[-1].points[-1]]
        marks = [it for it in items if isinstance(it, Marker)]
        at = [[m.symbol for m in marks if np.linalg.norm(m.pos - end) < 1e-3] for end in ends]
        out.append((at[0], at[1], [m.symbol for m in marks if m.symbol == "X"]))
    return out


@pytest.mark.parametrize("name, legs", [
    # Two flybys: Venus unpowered, Mercury powered (no DSM on the last leg; the n-body flight has a TCM there).
    ("merkury_2x_bez_dsm", [("^", "o"), ("o", "^"), ("^", "^")]),
    # The last flyby of a "sun_orbit" target has no burn at its PE: the burn at aphelion is later.
    ("sun_orbit_venus", [("^", "o")]),
])
def test_event_symbols(name, legs):
    """One symbol per PE in both models: a triangle with a burn (escape, powered flyby, orbit insertion), a circle
    without one; the flyby views draw the same symbol; X only for DSM / TCM."""
    import json
    from pathlib import Path
    from hermes import nbody
    from hermes.conic.departure import departure
    from hermes.conic.flyby import arrival, flybys
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_scene import build_scene
    from hermes.report.scene3d import Marker, departure_scene, flyby_scene, trajectory_scene
    data = Path(__file__).parent / "data"
    udp = Mga1dsm(MissionConfig.load(data / f"{name}.json"))
    traj = udp.trajectory(json.loads((data / f"{name}_reference.json").read_text())["x"])
    nb = build_scene(udp, traj, nbody.NbodyResult.from_dict(json.loads((data / f"{name}_nbody.json").read_text())))
    expected = [([a], [b]) for a, b in legs]
    conic, flown = _event_symbols(trajectory_scene(udp, traj)), _event_symbols(trajectory_scene(udp, traj, nb=nb))
    assert [leg[:2] for leg in conic] == expected and [leg[:2] for leg in flown] == expected
    assert [len(leg[2]) for leg in conic] == [int(leg.dsm) for leg in traj.legs]
    assert [len(leg[2]) for leg in flown] == [sum(m[3] in ("dsm", "tcm") for m in leg.maneuvers) for leg in nb.legs]

    def pe_symbol(scene):
        return [it.symbol for it in scene.items if isinstance(it, Marker) and it.symbol != "D"]
    for dep, fbs in ((departure(udp, traj), [*flybys(udp, traj), arrival(udp, traj)]),
                     (nb.departure, [*nb.flybys, nb.arrival_flyby])):
        assert pe_symbol(departure_scene(dep)) == ["^"]
        assert [pe_symbol(flyby_scene(fb)) for fb in fbs] == [[b] for _, b in legs]


def test_nbody_path_ending_early():
    """An n-body path that does not reach the target (no encounter there) has no PE marker at its end."""
    import dataclasses
    import json
    from pathlib import Path
    from hermes import nbody
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_scene import build_scene
    from hermes.report.scene3d import trajectory_scene
    data = Path(__file__).parent / "data"
    udp = Mga1dsm(MissionConfig.load(data / "sun_orbit_venus.json"))
    traj = udp.trajectory(json.loads((data / "sun_orbit_venus_reference.json").read_text())["x"])
    res = nbody.NbodyResult.from_dict(json.loads((data / "sun_orbit_venus_nbody.json").read_text()))
    nb = build_scene(udp, traj, dataclasses.replace(res, encounters=[]))
    ((start, end, _),) = _event_symbols(trajectory_scene(udp, traj, nb=nb))
    assert start == ["^"] and end == []


def test_nbody_leg_dashed_before_dsm():
    """N-body leg: dashed up to the first DSM (as in the conic model), solid after it; no DSM - one solid line."""
    import numpy as np
    from hermes.report.nbody_scene import NbodyLeg
    from hermes.report.scene3d import _nb_leg_lines
    times = np.linspace(0.0, 100.0, 11)
    pts = np.column_stack([times, np.zeros(11), np.zeros(11)])
    leg = NbodyLeg(1, "earth", "mars", 0.0, 100.0, pts, times=times,
                   maneuvers=[("TCM", pts[2], 1.0, "tcm"), ("DSM", pts[4], 50.0, "dsm")],
                   maneuver_times=[20.0, 45.0])
    before, after = _nb_leg_lines(leg, "#fff", "leg1")
    assert before.style == "--" and after.style == "-" and before.label and not after.label
    assert before.times[-1] == after.times[0] == 45.0
    assert before.points[-1] == pytest.approx([45.0, 0, 0]) and after.points[0] == pytest.approx([45.0, 0, 0])
    assert len(before.points) + len(after.points) == len(pts) + 2
    leg.maneuvers, leg.maneuver_times = leg.maneuvers[:1], leg.maneuver_times[:1]
    (line,) = _nb_leg_lines(leg, "#fff", "leg1")
    assert line.style == "-" and np.array_equal(line.points, pts) and np.array_equal(line.times, times)


def _max_turn_deg(points):
    """Largest turning angle between consecutive segments of a polyline [°]."""
    import numpy as np
    d = np.diff(np.asarray(points, float), axis=0)
    d = d / np.linalg.norm(d, axis=1)[:, None]
    return float(np.degrees(np.arccos(np.clip(np.sum(d[:-1] * d[1:], axis=1), -1.0, 1.0))).max())


def _eccentric_orbit():
    """Heliocentric state at aphelion [m, m/s] of an orbit 0.05 x 1 AU (e = 0.905, like Parker Solar Probe after
    its last Venus flyby) and its period [days]."""
    import numpy as np
    import pykep as pk
    ra, rp = 1.0 * pk.AU, 0.05 * pk.AU
    a = (ra + rp) / 2
    v = np.sqrt(pk.MU_SUN * (2 / ra - 1 / a))
    return (np.array([-ra, 0.0, 0.0]), np.array([0.0, -v, 0.0])), 2 * np.pi * np.sqrt(a**3 / pk.MU_SUN) / pk.DAY2SEC


def test_eccentric_multi_revolution_legs_smooth():
    """Conic legs on a highly eccentric orbit over several revolutions (dashed coast before the DSM, solid arc
    after it): the drawn lines turn by at most ~2° between consecutive segments also at the perihelion, where
    points evenly spaced in time are farthest apart; the point times stay ascending (time slider)."""
    from types import SimpleNamespace
    import numpy as np
    import pykep as pk
    from hermes.conic.model import Mga1dsm
    from hermes.report.scene3d import Line, trajectory_scene
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    (r0, v0), days = _eccentric_orbit()
    t0, t_dsm, t_end = 0.0, 4.25 * days, 7.25 * days
    r1, v1 = (np.array(x) for x in pk.propagate_lagrangian([r0, v0], t_dsm * pk.DAY2SEC, pk.MU_SUN))
    r2 = np.array(pk.propagate_lagrangian([r1, v1], (t_end - t_dsm) * pk.DAY2SEC, pk.MU_SUN)[0])
    leg = SimpleNamespace(origin="venus", target="venus", t_start=t0, t_dsm=t_dsm, t_end=t_end, revs=2,
                          r_start=r0, v_out=v0, r_dsm=r1, v_dsm_after=v1, dsm=False, flyby_powered=False,
                          flyby_dv=0.0)
    scene = trajectory_scene(udp, SimpleNamespace(legs=[leg], r_arrival_planet=r2), leg_ids=[0])
    coast, lam = (it for it in scene.items if isinstance(it, Line) and it.group == "leg0")
    assert coast.style == "--" and lam.style == "-"
    for line in (coast, lam):
        assert _max_turn_deg(line.points) < 2.05
        assert np.all(np.diff(line.times) > 0) and len(line.times) == len(line.points)
    assert coast.times[-1] == pytest.approx(t_dsm) and lam.times[0] == pytest.approx(t_dsm)
    assert lam.points[-1] == pytest.approx(r2 / pk.AU)
    assert len(coast.points) + len(lam.points) < 3000        # points added at the perihelia only


def test_eccentric_nbody_track_smooth():
    """N-body leg whose saved track is coarse at the perihelia (points evenly spaced in time): the drawn line
    goes through the track points and turns by at most ~2° between consecutive segments."""
    import numpy as np
    import pykep as pk
    from hermes.report.nbody_scene import NbodyLeg
    from hermes.report.scene3d import _nb_leg_lines
    (r0, v0), days = _eccentric_orbit()
    times = np.linspace(0.0, 3 * days, 150)
    pts = np.array([pk.propagate_lagrangian([r0, v0], t * pk.DAY2SEC, pk.MU_SUN)[0] for t in times]) / pk.AU
    (line,) = _nb_leg_lines(NbodyLeg(1, "venus", "venus", 0.0, times[-1], pts, times=times), "#fff", "leg1")
    assert _max_turn_deg(pts) > 20.0                                    # the track itself is angular
    assert _max_turn_deg(line.points) < 2.05
    assert np.all(np.diff(line.times) > 0)
    kept = np.searchsorted(line.times, times)
    assert np.array_equal(line.times[kept], times) and np.allclose(line.points[kept], pts)
