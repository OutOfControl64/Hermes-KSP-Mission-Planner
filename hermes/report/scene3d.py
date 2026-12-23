"""3D scenes independent of the rendering method: lists of simple elements (lines, markers, labels, sphere).

The same scenes are drawn by the application window (OpenGL, ``hermes.gui.gl3d``) and by PNG files
(matplotlib, ``plots.render_mpl``), so geometry, colors and labels live in one place.

Groups (``group``) are sets of elements the window can hide: trajectory legs (``leg0``…),
planet orbits (``orbits``) and label groups in the escape and flybys (keys as in the
"Labels on the figure" fields).
"""

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
import pykep as pk

from hermes.astro import frames
from hermes.astro.osculating import inverse_axis, period, semi_major_axis
from hermes.astro.bodies import ASTEROIDS, body_name
from hermes.astro.formulas import DRAW_TURN_DEG, refine_curve
from hermes.i18n.fmt import fmt_date, fmt_span
from hermes.report.palette import colors
from hermes.i18n import tr

# Event symbols (``Marker.symbol``), the same in every view, legend and picture: a PE at a body without a burn, a burn
# at a PE (escape, powered flyby, orbit insertion), a burn away from a PE (DSM, TCM) and the equator nodes (AN / DN).
PE_SYMBOL, PE_BURN_SYMBOL, BURN_SYMBOL, NODE_SYMBOL = "o", "^", "X", "D"


def departure_colors():
    """Colours of the parts of the scenes around a body."""
    return {"body": colors.body, "parking": colors.flyby, "hyperbola": colors.accent, "burn": colors.burn,
            "asymptote": colors.arrival, "sun": colors.sun, "motion": colors.muted, "node": colors.node}


def flyby_colors():
    return {"in": colors.accent, "out": colors.flyby, "pe": colors.burn}


def leg_color(i):
    return colors.legs[i % len(colors.legs)]


# --- scene elements -------------------------------------------------------------

@dataclass
class Line:
    points: np.ndarray            # (N, 3)
    color: str
    width: float = 1.0            # width as in matplotlib [pt]
    style: str = "-"              # "-", "--" (dashed), ":" (dotted)
    label: str | None = None      # legend entry
    group: str | None = None
    times: np.ndarray | None = None   # point times [MJD2000]: the time slider draws the line up to that time


@dataclass
class Marker:
    pos: np.ndarray               # (3,)
    color: str
    size: float = 35.0            # marker area as in matplotlib scatter [pt²]
    symbol: str = "o"             # "o", "^", "X", "D" (events: PE_SYMBOL...)
    edge: str | None = None
    edge_width: float | None = None
    depthshade: bool = True       # matplotlib only: darkening with distance
    label: str | None = None
    group: str | None = None
    time: float | None = None     # visible from this time on (time slider) [MJD2000]


@dataclass
class Text:
    pos: np.ndarray
    text: str
    color: str
    bold: bool = False
    below: bool = False           # under the point instead of over it
    group: str | None = None
    time: float | None = None     # visible from this time on (time slider) [MJD2000]


@dataclass
class Arrow:
    origin: np.ndarray
    vec: np.ndarray
    color: str
    width: float = 1.2
    head: float = 0.1             # head length as a fraction of the arrow length
    style: str = "-"
    label: str | None = None
    group: str | None = None


@dataclass
class Sphere:
    radius: float
    color: str
    alpha: float = 0.35


@dataclass
class Mover:
    """Moving body (planet, probe): position at the time-slider time, interpolated from an array."""
    name: str
    times: np.ndarray             # [MJD2000], ascending
    positions: np.ndarray         # (N, 3)
    color: str
    size: float = 40.0
    group: str | None = None

    def at(self, t):
        return np.array([np.interp(t, self.times, self.positions[:, k]) for k in range(3)])


@dataclass
class LegendEntry:
    """Legend entry without an element in the figure (e.g. inclination, a node outside the drawing area)."""
    label: str
    color: str
    symbol: str | None = None


@dataclass
class Scene:
    items: list = field(default_factory=list)
    lim: float = 1.0              # half the side of the view box (scene units)
    unit: str = "AU"
    t_range: tuple | None = None  # time-slider range [MJD2000] (scene with moving bodies)
    t_after: float | None = None  # end of the path after the target flyby ("after" group) [MJD2000]
    probe: Mover | None = None    # the probe among the moving bodies (view center that follows it)

    def add(self, *items):
        self.items.extend(items)

    def groups(self):
        return list(dict.fromkeys(it.group for it in self.items if getattr(it, "group", None)))

    def extent(self, group):
        """Largest distance from the system center among the group's lines and markers (0 if empty)."""
        r = [float(np.max(np.linalg.norm(np.reshape(it.points if isinstance(it, Line) else it.pos, (-1, 3)), axis=1)))
             for it in self.items if getattr(it, "group", None) == group and isinstance(it, (Line, Marker))]
        return max(r, default=0.0)

    def legend(self):
        """[(caption, color, symbol or None for lines)] in drawing order."""
        out = []
        for it in self.items:
            if isinstance(it, LegendEntry):
                out.append((it.label, it.color, it.symbol))
            elif getattr(it, "label", None):
                out.append((it.label, it.color, it.symbol if isinstance(it, Marker) else None))
        return out


def cut_line(points, times, t):
    """Part of the line up to time t, ending with a point interpolated at time t.
    None - the line starts later; without ``times`` the whole line."""
    if times is None or t is None:
        return points
    k = int(np.searchsorted(times, t, side="right"))
    if k == 0:
        return None
    if k >= len(times):
        return points
    t0, t1 = times[k - 1], times[k]
    f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
    return np.vstack([points[:k], points[k - 1] + f * (points[k] - points[k - 1])])


def visible_at(item, t):
    """Whether an element with an appearance time (``time``) is already visible at time t (None: always)."""
    when = getattr(item, "time", None)
    return t is None or when is None or when <= t + 1e-9


def scene_at(scene, t):
    """Scene at time t: lines cut, later markers and labels omitted, moving bodies as a marker
    with a name, the probe's below it (at a planet the planet's name is over the same point). t None: the whole
    trajectory, bodies at the final time."""
    out = Scene(lim=scene.lim, unit=scene.unit, t_range=scene.t_range)
    for it in scene.items:
        if isinstance(it, Line):
            pts = cut_line(it.points, it.times, t)
            if pts is not None and len(pts) >= 2:
                out.add(dataclasses.replace(it, points=pts, times=None))
        elif isinstance(it, Mover):
            pos = it.at(it.times[-1] if t is None else t)
            out.add(Marker(pos, it.color, it.size, edge=colors.bg, group=it.group),
                    Text(pos, " " + it.name, it.color, below=it is scene.probe, group=it.group))
        elif visible_at(it, t):
            out.add(it)
    return out


# --- trajectory in the heliocentric frame ----------------------------------------

def leg_label(i, leg):
    return f"{i + 1}. {body_name(leg.origin)} → {body_name(leg.target)}  ({fmt_date(leg.t_start)[:10]})"


def nb_leg_label(leg):
    return f"{leg.index + 1}. {body_name(leg.origin)} → {body_name(leg.target)}  ({fmt_date(leg.t_start)[:10]})"


def _smooth_track(times, points):
    """(times, points) of a piece of the N-body track for drawing: the saved track points are spaced evenly in
    their index, so near a close periapsis they are far apart in angle; points are added there on a cubic spline in
    time through the track points (refine_curve)."""
    from scipy.interpolate import CubicSpline
    times, index = np.unique(times, return_index=True)
    points = np.asarray(points, dtype=float)[index]
    if len(times) < 3:
        return times, points
    return refine_curve(CubicSpline(times, points), times)


def _nb_leg_lines(leg, color, group):
    """Lines of an N-body leg: dashed up to the leg's first DSM, solid after it (as the coast and the
    Lambert arc of the conic model); one solid line without a DSM or without point times. Each line is smoothed
    on its own (_smooth_track): the impulsive DSM stays a corner."""
    t_dsm = next((t for (_, _, _, kind), t in zip(leg.maneuvers, leg.maneuver_times)
                  if kind == "dsm" and t is not None), None)
    times = leg.times
    if times is None or len(times) < 2:
        return [Line(leg.points, color, 1.8, label=nb_leg_label(leg), group=group, times=times)]
    if t_dsm is None or not times[0] < t_dsm < times[-1]:
        t, pts = _smooth_track(times, leg.points)
        return [Line(pts, color, 1.8, label=nb_leg_label(leg), group=group, times=t)]
    k = int(np.searchsorted(times, t_dsm, side="right"))
    split = cut_line(leg.points, times, t_dsm)[-1]
    t_a, before = _smooth_track(np.append(times[:k], t_dsm), np.vstack([leg.points[:k], split]))
    t_b, after = _smooth_track(np.insert(times[k:], 0, t_dsm), np.vstack([split, leg.points[k:]]))
    return [Line(before, color, 1.8, "--", label=nb_leg_label(leg), group=group, times=t_a),
            Line(after, color, 1.8, group=group, times=t_b)]


def _kepler_arc(udp, r0, v0, t0, days, leg=0):
    """(days, points) of the Keplerian arc of the model's leg ``leg`` (around the Sun or the barycenter) in the
    heliocentric frame [AU]: ``days`` [days from t0] refined where the arc turns sharply (refine_curve)."""
    return refine_curve(lambda d: udp.kepler_arc(r0, v0, t0, d * pk.DAY2SEC, leg) / pk.AU, days)


def _conic_leg_arcs(udp, traj, i):
    """((times, points) of the coast to the DSM, (times, points) of the Lambert arc after it) of the conic leg ``i``:
    times [MJD2000], points in the heliocentric ecliptic J2000 frame [AU]."""
    leg = traj.legs[i]
    coast_days, coast = _kepler_arc(udp, leg.r_start, leg.v_out, leg.t_start,
                                    np.linspace(0.0, leg.t_dsm - leg.t_start, 120), i)
    lam_days, lam = _kepler_arc(udp, leg.r_dsm, leg.v_dsm_after, leg.t_dsm,
                                np.linspace(0.0, leg.t_end - leg.t_dsm, 150 * (1 + leg.revs)), i)
    return (leg.t_start + coast_days, coast), (leg.t_dsm + lam_days, lam)


def conic_plan_line(udp, traj, color, group):
    """The whole conic plan as one dashed line (heliocentric ecliptic J2000 frame, AU), drawn over an n-body scene
    for comparison."""
    pieces = [arc for i in range(len(traj.legs)) for arc in _conic_leg_arcs(udp, traj, i)]
    return Line(np.vstack([pts for _, pts in pieces]), color, 1.2, "--", group=group,
                times=np.concatenate([t for t, _ in pieces]))


EVENTS_GROUP = "events"   # prefix of the event label groups (departure, flybys, DSM, TCM, arrival)
EVENT_KINDS = ("start", "flyby", "dsm", "tcm", "arrival")   # label buttons in the window view, in this order


def event_group(kind):
    """Group of the event labels of one kind (EVENT_KINDS)."""
    return f"{EVENTS_GROUP}:{kind}"


def _planet_orbits(scene, udp, t, names=True):
    for name in dict.fromkeys(udp.names):
        pts = udp.planets[udp.names.index(name)].orbit_points(t, max_turn_deg=DRAW_TURN_DEG) / pk.AU
        scene.add(Line(pts, colors.orbit, 1.0, group="orbits"))
        if names:
            scene.add(Text(pts[0], " " + body_name(name), colors.muted, group="orbits"))


def _event(scene, kind, name, pos, t):
    scene.add(Text(np.asarray(pos, float), f"{name}\n{fmt_date(t)}", colors.text, group=event_group(kind), time=t))


def _kepler_points(state, days):
    """Positions [m] in Kepler motion around the Sun from state (r, v) after ``days`` days."""
    r, v = state
    return np.array([pk.propagate_lagrangian([r, v], d * pk.DAY2SEC, pk.MU_SUN)[0] for d in days])


# Dwarf planets and asteroids: the "minor" group (switched on and off in the 3D view). Ceres and the asteroids outside
# the mission are drawn from their state in the game's Principia configuration (``_game_system``: RSS has Vesta, Sol
# also Pallas, Psyche, Ida, Eros, Ryugu and Arrokoth); those the game does not have are not drawn.
MINOR = ("pluto", "ceres", *ASTEROIDS)
PRINCIPIA_ONLY = ("ceres", *ASTEROIDS)
# The path after a target flyby ends 5% beyond Pluto's aphelion (missions leaving the Solar System), or at 1.5
# times the flyby distance when that is farther.
PATH_LIMIT_AU = 1.05 * 49.3


def _principia_state(key, t):
    """Heliocentric state (r, v) [m, m/s], J2000 ecliptic, of a body from the game's Principia configuration at t
    [MJD2000]: the initial state moved to t by Kepler motion around the Sun (for drawing only). KeyError: the game
    does not have the body."""
    from hermes.nbody.constants import principia_name
    system = _game_system()
    body, sun = system.body(principia_name(key)), system.body("Sun")
    r = frames.icrf_to_ecliptic(body.r0 - sun.r0)
    v = frames.icrf_to_ecliptic(body.v0 - sun.v0)
    r, v = pk.propagate_lagrangian([r, v], (t - system.epoch) * pk.DAY2SEC, pk.MU_SUN)
    return np.asarray(r, float), np.asarray(v, float)


def _game_system():
    """Principia configuration of the game (``principia.config.game_system``: RSS files or a planet pack such as Sol);
    the bundled RSS copy when the KSP folder has no usable one."""
    from hermes.principia import config as principia_cfg
    return principia_cfg.game_system() or principia_cfg.load_system(principia_cfg.bundled_dir())


def _drawn_state(key, t0):
    """(state at t0, orbital period [days]) of a body that is not in the mission, for drawing; None if unknown."""
    from hermes.astro.bodies import Body
    if key in PRINCIPIA_ONLY:
        try:
            state = _principia_state(key, t0)
        except (KeyError, ValueError, OSError):
            return None
        return state, period(semi_major_axis(*state, pk.MU_SUN), pk.MU_SUN) / 86400.0
    try:
        body = Body(key, "de440")
        return tuple(np.asarray(x, float) for x in body.eph_mjd(t0)), body.period(t0)
    except (ValueError, RuntimeError, OSError):
        return None                             # absent from DE440


def _path_after(state, t_start, color):
    """Path after the target flyby at t_start [MJD2000]: one revolution around the Sun, or until PATH_LIMIT_AU
    (leaving the Solar System). Kepler motion around the Sun, J2000 ecliptic [AU], with point times (drawn
    and animated with the time slider like the legs)."""
    r, v = (np.asarray(x, float) for x in state)
    limit = max(PATH_LIMIT_AU * pk.AU, 1.5 * np.linalg.norm(r))
    if inverse_axis(r, v, pk.MU_SUN) > 0:
        span = period(semi_major_axis(r, v, pk.MU_SUN), pk.MU_SUN) / 86400.0
    else:
        span = 365.25
        while span < 1e6 and np.linalg.norm(_kepler_points((r, v), [span])[0]) < limit:
            span *= 2
    days, pts = refine_curve(lambda d: _kepler_points((r, v), d), np.linspace(0.0, span, 600))
    beyond = np.nonzero(np.linalg.norm(pts, axis=1) > limit)[0]
    if len(beyond):
        pts, days = pts[:beyond[0] + 1], days[:beyond[0] + 1]
    return Line(pts / pk.AU, color, 1.4, ":", label=tr("plot.after_target_flyby"), group="after",
                times=t_start + days)


def _extras(scene, udp, t0, t1, craft, probe_name=None, after=None):
    """The remaining planets (orbits), dwarf planets and asteroids ("minor" group), all of them and the probe as
    moving bodies (time slider). craft - [(times, points)] of the path legs; probe_name - probe label (None:
    "probe"); after - heliocentric state after the target flyby at t1 (the "after" path) or None. The moving
    bodies go on to the end of the "after" path (scene.t_after), the slider shows that part only with the path."""
    from hermes.astro.bodies import CATALOG
    bodies = {name: udp.planets[udp.names.index(name)] for name in dict.fromkeys(udp.names)}
    craft = list(craft)
    if after is not None:
        path = _path_after(after, t1, leg_color(len(udp.names) - 1))
        scene.add(path)
        craft.append((path.times, path.points))
        scene.t_after = float(path.times[-1])
    for key in dict.fromkeys([*CATALOG, *PRINCIPIA_ONLY]):
        if key in bodies:
            continue
        drawn = _drawn_state(key, t0)
        if drawn is None:
            continue
        state, period = drawn
        # Orbit and positions from Kepler motion starting at the state at departure time: a full revolution
        # of an outer planet can go beyond the range of the DE440 file (1850-2149).
        _, orbit = refine_curve(lambda d, s=state: _kepler_points(s, d), np.linspace(0.0, period, 200))
        scene.add(Line(orbit / pk.AU, colors.orbit, 0.8, ":" if key in MINOR else "-",
                       group="minor" if key in MINOR else "orbits"))
        bodies[key] = state
    times = np.linspace(t0, t1, int(min(max(t1 - t0, 200), 4000)))   # daily (at most 4000 points)
    if scene.t_after is not None and scene.t_after > t1:
        later = np.linspace(t1, scene.t_after, int(min(max(scene.t_after - t1, 200), 3000)))[1:]
    else:
        later = np.empty(0)
    for key, body in bodies.items():
        if isinstance(body, tuple):
            pos = _kepler_points(body, np.concatenate([times, later]) - t0)
        else:
            pos = np.array([body.eph_mjd(t)[0] for t in times])
            if len(later):   # beyond the mission: Kepler motion from the state at t1 (ephemeris time range)
                state = tuple(np.asarray(x, float) for x in body.eph_mjd(t1))
                pos = np.vstack([pos, _kepler_points(state, later - t1)])
        group = "minor" if key in MINOR and key not in udp.names else "orbits"
        scene.add(Mover(body_name(key), np.concatenate([times, later]), pos / pk.AU,
                        colors.planets.get(key, colors.muted), group=group))
    parts = [(np.asarray(t, float), np.asarray(p, float)) for t, p in craft if t is not None and len(t)]
    if parts:
        t = np.concatenate([a for a, _ in parts])
        p = np.concatenate([b for _, b in parts])
        order = np.argsort(t, kind="stable")
        scene.probe = Mover(probe_name or tr("common.probe"), t[order], p[order], colors.craft, 30)
        scene.add(scene.probe)
    scene.t_range = (t0, t1)


def _pe_marker(pos, burn, color, group, t):
    """PE at a body in the heliocentric scene, in the leg's color; burn - whether there is a burn at this PE. In the
    conic model the point is the encounter with the body."""
    return Marker(pos, color, 110 if burn else 60, PE_BURN_SYMBOL if burn else PE_SYMBOL, edge=colors.text, group=group,
                  time=t)


def _conic_pe_burn(udp, traj, k):
    """Whether the conic plan has a burn at the PE of body k of the sequence: always the escape (k = 0; also when the
    launcher provides it), a powered flyby as in the Flybys tab, at the target orbit insertion or velocity matching."""
    from hermes.conic.flyby import powered
    if k == 0:
        return True
    if k < len(traj.legs):
        return powered(traj.legs[k])
    return udp.target_type in ("orbit", "rendezvous")


def _nbody_pe_burns(nb):
    """{body number in the sequence: whether there is a burn at its PE} for the bodies the n-body path reaches (a path
    ending earlier, e.g. a correction up to the next flyby, has no PE at the others)."""
    out = {0: True, **{fb.leg_index: fb.powered for fb in nb.flybys}}
    if nb.arrival_encounter is not None:
        out[len(nb.legs)] = nb.arrival_burn
    return out


def trajectory_scene(udp, traj, leg_ids=None, nb=None, extras=False, probe_name=None):
    """Planet orbits and selected legs (heliocentric ecliptic J2000 frame, AU).
    Groups: ``leg{i}`` for legs and ``orbits`` for planet orbits.

    nb - N-body scene (report.nbody_scene.NbodyScene): the legs are fragments of the N-body path instead of
    arcs of the conic model.
    extras - window view: all planets, planets and probe in motion (time slider) and event labels
    (groups event_group(kind)); PNG files draw the scene without them. probe_name - probe label in the extras."""
    if leg_ids is None:
        leg_ids = range(len(nb.legs) if nb is not None else len(traj.legs))
    scene = Scene()
    scene.add(Marker(np.zeros(3), colors.sun, 90, edge=colors.sun_edge))
    craft = []
    if nb is not None:
        _planet_orbits(scene, udp, nb.legs[0].t_start, names=not extras)
        radii = [1e-3]
        pe_burns = _nbody_pe_burns(nb)
        for i in leg_ids:
            leg, c, g = nb.legs[i], leg_color(i), f"leg{i}"
            times = leg.maneuver_times or [None] * len(leg.maneuvers)
            if len(leg.points):
                t_end = leg.times[-1] if leg.times is not None and len(leg.times) else leg.t_end
                lines = _nb_leg_lines(leg, c, g)
                scene.add(*lines)
                if i in pe_burns:
                    t_pe = next((t for m, t in zip(leg.maneuvers, times) if m[3] == "pe_burn" and t is not None),
                                leg.t_start)
                    scene.add(_pe_marker(leg.points[0], pe_burns[i], c, g, t_pe))
                if i + 1 in pe_burns:
                    scene.add(_pe_marker(leg.points[-1], pe_burns[i + 1], c, g, t_end))
                radii.append(float(np.max(np.linalg.norm(leg.points, axis=1))))
                craft += [(line.times, line.points) for line in lines]
                if extras:
                    if leg.index == 0:
                        _event(scene, "start", tr("common.launch_body_2", body=body_name(leg.origin)), leg.points[0], leg.t_start)
                    else:
                        _event(scene, "flyby", tr("common.flyby_n_body_pe", n=leg.index, body=body_name(leg.origin)),
                               leg.points[0], leg.t_start)
            for (label, pos, _, kind), t in zip(leg.maneuvers, times):
                if pos is None or kind == "pe_burn":      # (the burn at the leg's first point, drawn above)
                    continue
                scene.add(Marker(pos, colors.marker, 130, BURN_SYMBOL, edge=c, edge_width=1.5, depthshade=False,
                                 group=g, time=t))
                if extras and t is not None:
                    _event(scene, "tcm" if kind == "tcm" else "dsm", label, pos, t)
        scene.lim = 1.05 * max(radii)
        if extras:
            if nb.arrival is not None:
                _event(scene, "arrival", tr("common.arrival_body_2", body=body_name(udp.names[-1])), nb.arrival,
                       nb.legs[-1].t_end)
            after = (nb.arrival_flyby.helio_state if udp.target_type in ("flyby", "sun_orbit") and nb.arrival_flyby
                     else None)
            _extras(scene, udp, nb.legs[0].t_start, nb.legs[-1].t_end, craft, probe_name, after)
        return scene

    _planet_orbits(scene, udp, traj.legs[0].t_start, names=not extras)
    dsm_no = 0
    for i in leg_ids:
        leg, c, g = traj.legs[i], leg_color(i), f"leg{i}"
        (coast_t, coast), (lam_t, lam) = _conic_leg_arcs(udp, traj, i)
        scene.add(Line(coast, c, 1.8, "--", label=leg_label(i, leg), group=g, times=coast_t),
                  Line(lam, c, 1.8, group=g, times=lam_t))
        craft += [(coast_t, coast), (lam_t, lam)]
        if leg.dsm:
            scene.add(Marker(leg.r_dsm / pk.AU, colors.marker, 130, BURN_SYMBOL, edge=c, edge_width=1.5,
                             depthshade=False, group=g, time=leg.t_dsm))
        scene.add(_pe_marker(leg.r_start / pk.AU, _conic_pe_burn(udp, traj, i), c, g, leg.t_start),
                  _pe_marker(lam[-1], _conic_pe_burn(udp, traj, i + 1), c, g, leg.t_end))
    if extras:
        legs = traj.legs
        _event(scene, "start", tr("common.launch_body_2", body=body_name(udp.names[0])), legs[0].r_start / pk.AU, legs[0].t_start)
        for i, leg in enumerate(legs):
            if i > 0:
                _event(scene, "flyby", tr("common.flyby_n_body_pe", n=i, body=body_name(leg.origin)),
                       leg.r_start / pk.AU, leg.t_start)
            if leg.dsm:
                dsm_no += 1
                _event(scene, "dsm", f"DSM {dsm_no}", leg.r_dsm / pk.AU, leg.t_dsm)
        _event(scene, "arrival", tr("common.arrival_body_2", body=body_name(udp.names[-1])), traj.r_arrival_planet / pk.AU,
               legs[-1].t_end)
        after = None
        if udp.target_type in ("flyby", "sun_orbit"):
            from hermes.conic.flyby import arrival
            # Unpowered flyby in the assumed plane (conic model); the last flyby of "sun_orbit" in its own plane.
            after = arrival(udp, traj).helio_state
        _extras(scene, udp, legs[0].t_start, legs[-1].t_end, craft, probe_name, after)
    radii = [np.linalg.norm(leg.r_start) for leg in traj.legs] + [np.linalg.norm(traj.r_arrival_planet)]
    scene.lim = 1.05 * max(radii) / pk.AU
    return scene


# --- escape and flybys in the planet's equatorial frame ----------------------------------

def _pe_offset(seconds):
    """Time relative to Pe for a label in the figure: "Pe − 0 d 00 h 42 min 07 s"."""
    return f"PE {'−' if seconds < 0 else '+'} {fmt_span(seconds)}"


def _equator(body):
    return tr("plot.earth_s_equator") if body == "earth" else tr("plot.equator_body", body=body_name(body))


def _body(scene, radius):
    """Planet in its equatorial frame: sphere, equator (dotted) and the N pole axis."""
    t = np.linspace(0, 2 * np.pi, 120)
    scene.add(Sphere(radius, colors.body),
              Line(np.column_stack([radius * np.cos(t), radius * np.sin(t), 0 * t]), colors.muted, 0.8, ":"),
              Line(np.array([[0, 0, -1.6 * radius], [0, 0, 1.6 * radius]]), colors.muted, 0.8),
              Text(np.array([0, 0, 1.75 * radius]), "N", colors.muted, group="common.n_pole"))


def departure_scene(dep):
    """Escape scene in the frame attached to the departure body (units: 1000 km)."""
    c = departure_colors()
    unit_m = 1e6
    r_max = 4 * dep.rp / unit_m
    scene = Scene(lim=r_max, unit="1000 km")
    _body(scene, dep.radius / unit_m)

    # Parking orbit, hyperbola and the burn point.
    scene.add(Line(dep.parking_orbit() / unit_m, c["parking"], 1.6,
                   label=tr("plot.parking_orbit_alt_km_i",
                            alt=(dep.rp - dep.radius) / 1000, i=dep.inclination, equator=_equator(dep.body))),
              Line(dep.hyperbola(r_max * unit_m) / unit_m, c["hyperbola"], 2.2,
                   label=tr("plot.escape_hyperbola_e_e", e=dep.e)))
    burn = dep.periapsis * dep.rp / unit_m
    scene.add(Marker(burn, c["burn"], 200, PE_BURN_SYMBOL, depthshade=False,
                     label=tr("plot.burn_dv_m_s_prograde", dv=dep.burn_dv)))
    # Burn time right at the burn point: it is the mission start time in the game.
    scene.add(Text(burn + dep.periapsis * 0.18 * r_max,
                   tr("plot.burn_alt_km_v_km", alt=(dep.rp - dep.radius) / 1000,
                      v=dep.v_periapsis / 1000, date=fmt_date(dep.t_burn, seconds=True)),
                   c["burn"], bold=True, group="common.burn"))
    _, prograde = dep.orbit_basis()
    scene.add(Arrow(burn, prograde * 0.3 * r_max, c["burn"], 2, 0.25))

    # Nodes of the parking orbit relative to the body's equator, with inclination as in KSP (AN +i, DN −i).
    rp = dep.rp / unit_m
    for sign, name in [(1, "AN"), (-1, "DN")]:
        point = sign * dep.ascending_node * rp
        scene.add(Marker(point, c["node"], 70, NODE_SYMBOL, depthshade=False),
                  Text(point * 1.12, f"{name} {'+' if sign > 0 else '−'}{dep.inclination:.1f}°", c["node"],
                       bold=True, group="AN/DN"))

    # Angle to prograde: from the burn point to the body's direction of motion (projected onto the orbit
    # plane), in the probe's direction of travel.
    q = dep.prograde_in_plane
    p, w = dep.periapsis, np.cross(dep.normal, dep.periapsis)
    scene.add(Line(np.array([np.zeros(3), q * 1.9 * rp]), c["motion"], 1.2, "--"),
              Text(q * 2.0 * rp, f"prograde: {body_name(dep.body)}", c["motion"],
                   group="common.angle_prograde"))
    ang = np.radians(dep.angle_to_prograde)
    t = np.linspace(0.0, ang, 90)
    scene.add(Line(1.6 * rp * (np.outer(np.cos(t), p) + np.outer(np.sin(t), w)), c["burn"], 1.4,
                   label=tr("plot.angle_prograde_angle_deg_from", angle=dep.angle_to_prograde,
                            body=body_name(dep.body))))
    mid = 1.75 * rp * (math.cos(ang / 2) * p + math.sin(ang / 2) * w)
    scene.add(Text(mid, f"{dep.angle_to_prograde:.1f}°", c["burn"], bold=True,
                   group="common.angle_prograde"))

    # Directions: asymptote (v∞), the Sun, the body's motion around the Sun.
    scene.add(Arrow(np.zeros(3), dep.asymptote * r_max, c["asymptote"], 1.5, 0.06, "--",
                    label=tr("plot.departure_asymptote_vinf_direction")))
    _motion_arrows(scene, dep.radius / unit_m, r_max,
                   [(dep.sun_dir, c["sun"], tr("plot.sun"), False),
                    (dep.body_velocity_dir, c["motion"], tr("plot.motion_body", body=body_name(dep.body)), True)])
    return scene


def _motion_arrows(scene, radius, r_max, directions):
    """Arrows of the directions to the Sun and of the planet's motion. The motion axis passes through
    the planet: it starts behind it, crosses it and ends ahead of it."""
    for vec, col, text, through in directions:
        start = -vec * max(1.5 * radius, 0.35 * r_max) if through else np.zeros(3)
        tip = vec * 0.7 * r_max
        scene.add(Arrow(start, tip - start, col, 1.2, 0.08),
                  Text(tip * 1.08, text, col, group="common.directions"))


# Flyby and arrival paths are drawn out to the view radius at the smallest zoom of the window
# (gl3d.ZOOM_MIN = 0.25), so zooming out does not cut them off; PNG files keep the plot radius.
PATH_EXTENT = 4.0


def flyby_scene(fb, path_extent=1.0):
    """Flyby (or arrival at the target: fb.arrival) in the planet's equatorial frame (units: 1000 km).
    path_extent - path length in plot radii (the window: PATH_EXTENT), at most to the sphere of influence."""
    c = flyby_colors()
    node_color = colors.node
    unit_m = 1e6
    r_max = max(3 * fb.rp, 4 * fb.radius) / unit_m
    r_path = min(r_max * path_extent * unit_m, fb.r_soi) if path_extent > 1 else r_max * unit_m
    n = 200 if path_extent <= 1 else 600
    scene = Scene(lim=r_max, unit="1000 km")
    _body(scene, fb.radius / unit_m)

    scene.add(Line(fb.hyperbola_in(r_path, n) / unit_m, c["in"], 2.2,
                   label=tr("plot.arrival_vinf_v_km_s", v=fb.vinf_in / 1000)))
    if fb.captured:
        scene.add(Line(fb.target_orbit() / unit_m, c["out"], 2.2,
                       label=tr("plot.target_orbit_e", e=fb.target_e)))
    else:
        scene.add(Line(fb.hyperbola_out(r_path, n) / unit_m, c["out"], 2.2,
                       label=tr("plot.departure_vinf_v_km_s", v=fb.vinf_out / 1000)))
    # Inclination of the flyby plane (same for arrival and departure) - an empty legend entry.
    scene.add(LegendEntry(tr("plot.i_i_deg_equator_iau", i=fb.inclination, equator=_equator(fb.body)), colors.muted))
    pe = fb.periapsis * fb.rp / unit_m
    pe_text = f"PE {(fb.rp - fb.radius) / 1000:,.0f} km, {fb.v_pe_in / 1000:.2f} km/s"
    burn = fb.capture_dv if fb.captured else fb.burn_dv if fb.powered else 0.0
    marker_label = tr("plot.pe_alt_km_burn_dv", alt=(fb.rp - fb.radius) / 1000, dv=burn) if burn else pe_text
    scene.add(Marker(pe, c["pe"], 200 if burn else 90, PE_BURN_SYMBOL if burn else PE_SYMBOL, depthshade=False,
                     label=marker_label),
              Text(pe + fb.periapsis * 0.15 * r_max, f"{pe_text}\n{fmt_date(fb.t_pe, seconds=True)}",
                   c["pe"], bold=True, group="PE"))
    # Crossings of the planet's equator (AN / DN) as Principia's markers: time relative to PE, node
    # angle and speed - those on the drawn path.
    for node in fb.nodes():
        if not node.reached:
            continue
        name, nu, t = node.short, node.nu, node.t
        point = (fb.position_at(nu) if not (fb.captured and nu >= 0) else _ellipse_point(fb, nu)) / unit_m
        values = f"{node.angle:.1f}°, {node.speed / 1000:.2f} km/s"
        if np.linalg.norm(point) * unit_m > r_path * 1.001:
            scene.add(LegendEntry(tr("plot.node_offset_outside_plot", node=name, offset=f"{_pe_offset(t)}, {values}"),
                                  node_color, NODE_SYMBOL))
            continue
        text = f"{name}  {values}\n{_pe_offset(t)}"
        # Label shifted along the path, outward from PE - a node near PE does not cover its caption.
        along = np.cross(fb.normal, point)
        along = along / np.linalg.norm(along) * (1 if t >= 0 else -1)
        scene.add(Marker(point, node_color, 70, NODE_SYMBOL, depthshade=False),
                  Text(point + along * 0.2 * r_max, text, node_color, bold=True, group="AN/DN"))
    if burn:
        # Burn direction at PE: along the velocity (prograde) or opposite (capture: retrograde).
        sign = -1 if fb.captured else (1 if fb.v_pe_out >= fb.v_pe_in else -1)
        scene.add(Arrow(pe, np.cross(fb.normal, fb.periapsis) * sign * 0.3 * r_max, c["pe"], 2, 0.25))

    _motion_arrows(scene, fb.radius / unit_m, r_max,
                   [(fb.sun_dir, colors.sun, tr("plot.sun"), False),
                    (fb.body_velocity_dir, colors.muted, tr("plot.motion_body", body=body_name(fb.body)), True)])
    return scene


def _ellipse_point(fb, nu_deg):
    """Point of the target orbit (arrival with capture) at true anomaly nu [°], planet frame [m]."""
    nu, e = math.radians(nu_deg), fb.target_e
    r = fb.rp * (1 + e) / (1 + e * math.cos(nu))
    return r * (math.cos(nu) * fb.periapsis + math.sin(nu) * np.cross(fb.normal, fb.periapsis))
