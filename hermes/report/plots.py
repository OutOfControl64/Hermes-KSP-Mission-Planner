"""Trajectory visualizations for PNG files (matplotlib, in the colours of the current theme).

The 3D scenes (geometry, colors, labels) live in ``scene3d``; here matplotlib draws them, while the
application window draws the same scenes with OpenGL (``hermes.gui.gl3d``).

PNG files are drawn on ``matplotlib.figure.Figure`` objects without pyplot,
so they can also be created outside the main thread of the GUI application.
"""

from dataclasses import dataclass

import numpy as np

import pykep as pk

from hermes.astro import frames
from hermes.astro.bodies import body_name
from hermes.i18n.fmt import fmt_date
from hermes.i18n import language, tr
from hermes.report.palette import colors
from hermes.report.scene3d import (
    Arrow, LegendEntry, Line, Marker, Mover, Sphere, Text, departure_scene, flyby_scene, leg_color,
    leg_label, nb_leg_label, trajectory_scene)

# Dashed lines with shorter dashes and gaps than matplotlib's default "--" (3.7, 1.6 line widths).
_LINE_STYLES = {"--": (0, (2.2, 1.2))}


def render_mpl(ax, scene, label_size=10):
    """Draws a scene (scene3d.Scene) on a matplotlib 3D axis. Returns {group: [artists]}."""
    ax.set_facecolor(colors.bg)
    groups = {}
    for it in scene.items:
        if isinstance(it, Line):
            artists = ax.plot(*np.asarray(it.points).T, color=it.color, lw=it.width,
                              ls=_LINE_STYLES.get(it.style, it.style), label=it.label)
        elif isinstance(it, Marker):
            kw = dict(color=it.color, s=it.size, marker=it.symbol, depthshade=it.depthshade,
                      label=it.label)
            if it.edge:
                kw["edgecolor"] = it.edge
            if it.edge_width:
                kw["linewidths"] = it.edge_width
            artists = [ax.scatter(*it.pos, **kw)]
        elif isinstance(it, Text):
            # Bold labels (times, nodes) above the lines that could cross them.
            kw = dict(fontweight="bold", zorder=11) if it.bold else {}
            if it.below:
                kw["va"] = "top"
            artists = [ax.text(*it.pos, it.text, color=it.color, fontsize=label_size, **kw)]
        elif isinstance(it, Arrow):
            artists = [ax.quiver(*it.origin, *it.vec, color=it.color, lw=it.width, ls=it.style,
                                 arrow_length_ratio=it.head, label=it.label)]
        elif isinstance(it, Sphere):
            phi, th = np.mgrid[0:np.pi:24j, 0:2 * np.pi:48j]
            r = it.radius
            artists = [ax.plot_surface(r * np.sin(phi) * np.cos(th), r * np.sin(phi) * np.sin(th), r * np.cos(phi),
                                       color=it.color, alpha=it.alpha, linewidth=0, shade=True)]
        elif isinstance(it, Mover):
            pos = it.at(it.times[-1])   # moving body: at the final time (the time slider exists only in the window)
            artists = [ax.scatter(*pos, color=it.color, s=it.size, edgecolor=colors.bg),
                       ax.text(*pos, " " + it.name, color=it.color, fontsize=label_size)]
        elif isinstance(it, LegendEntry):
            artists = ax.plot([], [], [], color=it.color, lw=0, marker=it.symbol, label=it.label)
        else:
            raise TypeError(it)
        if getattr(it, "group", None):
            groups.setdefault(it.group, []).extend(artists)
    lim = scene.lim
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_zlim(-lim, lim)
    ax.set_axis_off()  # no grid, axes or box walls
    return groups


def draw_scene(ax, udp, traj, leg_ids=None, label_size=9, nb=None):
    """Draws planet orbits and selected legs. Returns groups of artists for toggling.

    nb - N-body scene (report.nbody_scene.NbodyScene): the legs are fragments of the N-body path instead of
    arcs of the conic model."""
    scene = trajectory_scene(udp, traj, leg_ids, nb)
    if leg_ids is None:
        leg_ids = range(len(nb.legs) if nb is not None else len(traj.legs))
    groups = render_mpl(ax, scene, label_size)
    # Equal axis scale, otherwise matplotlib stretches the z axis and inclinations look distorted.
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    return {"legs": [groups.get(f"leg{i}", []) for i in leg_ids], "orbits": groups.get("orbits", [])}


def helio_orbit_lines(udp, traj, nb=None):
    """[(text, color)] list of orbits around the Sun after each point (PNG plot).
    nb: N-body scene - orbits after the points from the N-body recomputation."""
    from hermes.report.plan import helio_orbit_points
    lines = [(tr("plot.orbit_around_sun_after_each"), colors.text)]
    points = nb.orbit_points if nb is not None else helio_orbit_points(udp, traj)
    for name, leg_index, o, *_ in points:
        ap = tr("plot.au_au_mkm_million_km", au=o.ap / pk.AU, mkm=o.ap / 1e9) if o.ap else "—"
        pe = tr("plot.au_au_mkm_million_km", au=o.pe / pk.AU, mkm=o.pe / 1e9)
        period = f"{o.period / 86400:6.1f} d" if o.period else "     —  "
        lines.append((f"{name:<22} pe {pe}   ap {ap}   T {period}   i {o.i_sun:5.2f}° / {o.i_ecliptic:5.2f}°",
                      leg_color(leg_index)))
    return lines


@dataclass
class EventPoint:
    """Trajectory event in the side panel of the 3D view: its moment and the orbit after it."""
    name: str
    leg_index: int
    t: float                        # [MJD2000 UTC], the same moment as the event label in the scene
    orbit: object = None            # heliocentric orbit after the point (frames.HelioOrbit)
    body: str = ""                  # flyby / arrival at a planet: its key (then altitude and inclination)
    altitude: float | None = None   # periapsis altitude above the planet (departure: parking orbit) [m]
    inclination: float | None = None   # to the planet's equator [°]


def _departure_point(dep):
    """Escape burn from the parking orbit: its altitude and inclination to the departure body's equator."""
    return EventPoint(tr("view.event_departure_body", body=body_name(dep.body)), 0, dep.t_burn, body=dep.body,
                      altitude=dep.rp - dep.radius, inclination=dep.inclination)


def event_points(udp, traj, nb=None):
    """Events in time order: departure, flybys, DSM/TCM and arrival. At a planet (departure: parking
    orbit, flybys, the n-body arrival) PE altitude and inclination relative to the planet's equator;
    around the Sun (manoeuvres, arrival of the conic model) the orbit after the point.
    The first point is the escape burn (the T+ reference)."""
    if nb is not None:
        out = [_departure_point(nb.departure)]
        for name, leg_index, o, t in nb.orbit_points[1:]:
            fb = next((f for f in nb.flybys if f.leg_index == leg_index and f.t_pe == t), None)
            if fb is not None:
                out.append(EventPoint(name, leg_index, t, body=fb.body, altitude=fb.rp - fb.radius,
                                      inclination=fb.inclination))
            else:
                out.append(EventPoint(name, leg_index, t, o))
        enc = nb.arrival_encounter
        if enc is not None:
            from hermes.astro.bodies import radius as body_radius
            # The path ends at the target periapsis, so the leg end is the arrival moment.
            name = (tr("common.flyby_n_body_2", n=len(udp.names) - 1, body=body_name(enc.body))
                    if udp.target_type == "sun_orbit" else tr("common.arrival_body", body=body_name(enc.body)))
            out.append(EventPoint(name, len(nb.legs) - 1,
                                  nb.legs[-1].t_end, body=enc.body, altitude=enc.rp - body_radius(enc.body),
                                  inclination=enc.inclination))
        return out
    from hermes.conic.departure import departure
    from hermes.conic.flyby import flybys
    legs = traj.legs
    fbs = flybys(udp, traj)
    out = [_departure_point(departure(udp, traj))]
    dsm_no = 0
    for i, leg in enumerate(legs):
        if i > 0:
            fb = fbs[i - 1]
            out.append(EventPoint(tr("report.flyby_n_body", n=i, body=body_name(leg.origin)), i, leg.t_start,
                                  body=fb.body, altitude=fb.rp - fb.radius, inclination=fb.inclination))
        if leg.dsm:
            dsm_no += 1
            out.append(EventPoint(f"DSM {dsm_no}", i, leg.t_dsm, frames.helio_orbit(leg.r_dsm, leg.v_dsm_after)))
    if udp.target_type == "sun_orbit":
        # The last flyby, with the orbit around the Sun after it (the target).
        out.append(EventPoint(tr("report.flyby_n_body", n=len(legs), body=body_name(udp.names[-1])), len(legs) - 1,
                              legs[-1].t_end, frames.helio_orbit(traj.r_arrival_planet, traj.v_final)))
    else:
        out.append(EventPoint(tr("common.arrival_body", body=body_name(udp.names[-1])), len(legs) - 1, legs[-1].t_end,
                              frames.helio_orbit(traj.r_arrival_planet, legs[-1].v_arrival)))
    return out


def draw_helio_orbits(fig, udp, traj, x=0.01, y=0.02, fontsize=9):
    """Box "orbit around the Sun after the point" (pe, ap, inclinations), lines in the leg colors.
    The same values as in the report (plan.helio_orbit_points)."""
    from matplotlib.patches import FancyBboxPatch
    lines = helio_orbit_lines(udp, traj)
    step = fontsize * 1.55 / (fig.get_figheight() * 72)
    top = y + step * (len(lines) - 1)
    # Box width from the longest line (monospaced font: about 0.6 of the character height).
    width = max(len(t) for t, _ in lines) * fontsize * 0.6 / (fig.get_figwidth() * 72) + 0.01
    fig.patches.append(FancyBboxPatch(
        (x - 0.004, y - 0.012), width, top - y + step + 0.012, boxstyle="round,pad=0.004",
        transform=fig.transFigure, facecolor=colors.panel, edgecolor=colors.orbit, alpha=0.92, zorder=0))
    for k, (text, color) in enumerate(lines):
        fig.text(x, top - k * step, text, color=color, fontsize=fontsize, family="monospace", va="bottom")


def title(udp, traj, legend=True, nb=None):
    mode = tr("plot.escape_burn") if udp.include_departure_burn else tr("plot.without_escape_burn")
    if nb is not None:
        lines = [f"{udp.config.name}:  {nb.route}",
                 tr("plot.n_body_principia_launch_date",
                    date=fmt_date(nb.departure.t_burn)[:10], dv=nb.total_dv / 1000, mode=mode)]
        if legend:
            lines.append(tr("plot.nbody_symbols"))
        return "\n".join(lines)
    lines = [f"{udp.config.name}:  {' → '.join(body_name(n) for n in udp.names)}",
             tr("plot.launch_date_dv_dv_km", date=fmt_date(traj.legs[0].t_start)[:10],
                dv=traj.total_dv / 1000, mode=mode)]
    if legend:
        lines.append(tr("plot.conic_symbols"))
    return "\n".join(lines)


def _figure(size):
    from matplotlib.figure import Figure
    return Figure(figsize=size, facecolor=colors.bg)


def overview_figure(udp, traj):
    """The whole trajectory in three views."""
    fig = _figure((15, 11.5))
    # The bottom strip is left for the box of orbits around the Sun, so it does not cover the trajectory.
    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1], bottom=0.27, top=0.9, left=0.01, right=0.99)
    views = [(gs[:, 0], (90, -90), tr("plot.top_view_ecliptic")),
             (gs[0, 1], (0, -90), tr("plot.side_view_along_y_axis")),
             (gs[1, 1], (0, 0), tr("plot.side_view_along_x_axis"))]
    for spec, (elev, azim), view_title in views:
        ax = fig.add_subplot(spec, projection="3d")
        draw_scene(ax, udp, traj)
        ax.view_init(elev, azim)
        ax.set_title(view_title, color=colors.text)
    fig.axes[0].legend(loc="upper left", fontsize=9, facecolor=colors.panel, edgecolor=colors.orbit,
                       labelcolor=colors.text)
    fig.suptitle(title(udp, traj), fontsize=11, color=colors.text)
    draw_helio_orbits(fig, udp, traj, x=0.02, y=0.02)
    return fig


_MATH_ESCAPES = {" ": r"\ ", "-": r"\text{-}", ":": r"\text{:}", ",": r"\text{,}", "%": r"\%",
                 "_": r"\_", "#": r"\#", "&": r"\&", "$": r"\$", "{": r"\{", "}": r"\}", "^": r"\^{}"}


def bold(text):
    """Bold fragment in plain matplotlib text (mathtext \\mathbf)."""
    return r"$\mathbf{" + "".join(_MATH_ESCAPES.get(c, c) for c in str(text)) + "}$"


LEG_FONT = 9.5          # leg panel labels
Z_STRETCH = 3           # z-axis stretch of the "z axis" button (orbit inclinations of a few degrees)
LEG_PANEL_HEIGHT = 5.8  # height of a panel row [inches] - the label has several lines


def _leg_title(ax, header, lines, color):
    """Leg panel label: bold header and description, each piece of information on its own line."""
    ax.set_title("\n".join([bold(header), *lines]), fontsize=LEG_FONT, color=color, linespacing=1.45)


def _orbit_line(name, o, mln_km=True, b=bold):
    """Orbit around the Sun: pe / ap [AU] (million km) and the period [d] in bold, inclination to the Sun's equator /
    the ecliptic."""
    def dist(x):
        return b(f"{x / pk.AU:.3f}") + (f" ({x / 1e9:.0f})" if mln_km else "")
    ap = dist(o.ap) if o.ap else "—"
    period = b(f"{o.period / 86400:.1f} d") if o.period else "—"
    return f"{name}: pe {dist(o.pe)}  ap {ap}  T {period}  i {o.i_sun:.1f}° / {o.i_ecliptic:.1f}°"


def ms(dv, b=bold):
    return b(f"{dv:.0f} m/s")


def _resonance_line(res, body, b=bold):
    return tr("plot.resonance_ratio_probe_craft_body",
              ratio=b(f'{res.ratio.numerator}:{res.ratio.denominator}'), craft=res.craft, body=body_name(body),
              planet=res.planet)


def leg_panels(udp, traj, nb=None, b=bold):
    """Leg panel descriptions: [(header, [lines], color)] - the same in legs.png and in the Legs tab.
    b - bolding of a fragment (mathtext in matplotlib, <b> in the application window)."""
    panels = []
    if nb is not None:
        for k, leg in enumerate(nb.legs):
            lines = [tr("plot.flight_days", days=b(f'{leg.t_end - leg.t_start:.0f} d'))]
            lines += [f"{label}: {b(f'{dv:.1f} m/s')}"
                      for label, _, dv, _ in leg.maneuvers] or [tr("plot.no_manoeuvres")]
            if leg.resonance:
                lines.append(_resonance_line(leg.resonance, leg.origin, b))
            lines += [_orbit_line(_after(name), o, mln_km=False, b=b) for name, i, o, _ in nb.orbit_points if i == k]
            panels.append((nb_leg_label(leg), lines, leg_color(k)))
        return panels
    from hermes.conic.analysis import resonance
    for k, leg in enumerate(traj.legs):
        maneuver = (tr("plot.dsm_dsm_powered_flyby_flyby", dsm=ms(leg.dsm_dv, b), flyby=ms(leg.flyby_dv, b))
                    if leg.dsm and leg.flyby_powered else
                    f"DSM {ms(leg.dsm_dv, b)}" if leg.dsm else
                    tr("plot.no_dsm_free_flyby_mismatch", dv=ms(leg.flyby_dv, b))
                    if k > 0 and leg.flyby_free else
                    tr("plot.no_dsm_powered_flyby_dv", dv=ms(leg.flyby_dv, b)) if k > 0 else tr("plot.no_dsm"))
        lines = [tr("plot.tof_tof_revolutions_revs", tof=b(f'{leg.tof:.0f} d'), revs=b(leg.revs)), maneuver]
        res = resonance(udp, k, leg)
        if res:
            lines.append(_resonance_line(res, leg.origin, b))
        lines.append(_orbit_line(tr("plot.before_dsm") if leg.dsm else tr("plot.orbit"),
                                 frames.helio_orbit(leg.r_start, leg.v_out), b=b))
        if leg.dsm:
            lines.append(_orbit_line(tr("plot.after_dsm"), frames.helio_orbit(leg.r_dsm, leg.v_dsm_after), b=b))
        panels.append((leg_label(k, leg), lines, leg_color(k)))
    return panels


def legs_header(udp, traj, nb=None):
    """Header of the legs figure: title and a description of the frame the orbits are in."""
    if nb is not None:
        return title(udp, traj, nb=nb) + "\n" + tr("plot.orbits_around_sun_after_each")
    return title(udp, traj) + "\n" + tr("plot.orbits_around_sun_before_after")


def legs_figure(udp, traj, fig=None, nb=None):
    """Each leg on its own panel (top view) plus the whole; nb - legs of the N-body path. A figure of its own (saved
    with a result) has a header; above the window's ``fig`` the Legs tab shows its own."""
    panels = leg_panels(udp, traj, nb)
    n = len(panels) + 1
    cols = 3
    rows = int(np.ceil(n / cols))
    if fig is None:
        fig = _figure((5 * cols, LEG_PANEL_HEIGHT * rows))
        fig.suptitle(legs_header(udp, traj, nb), fontsize=11, color=colors.text)
    for k in range(n):
        ax = fig.add_subplot(rows, cols, k + 1, projection="3d")
        if k < len(panels):
            draw_scene(ax, udp, traj, leg_ids=[k], nb=nb)
            _leg_title(ax, *panels[k])
        else:
            draw_scene(ax, udp, traj, nb=nb)
            ax.set_title(bold(tr("common.whole_trajectory")), fontsize=LEG_FONT + 1, color=colors.text)
        ax.view_init(90, -90)
    _legs_layout(fig)
    return fig


def _legs_layout(fig):
    """Layout recomputed on every draw (the window changes size) and leaving room for the figure header,
    which with tight_layout overlapped the multi-line labels of the first row of panels."""
    fig.set_layout_engine("constrained", h_pad=0.15, hspace=0.04)


def _after(point):
    """"after launch (Earth)" - label of the orbit after a point (point name without the parenthesis)."""
    name = point.split(" (")[0]
    if language() == "pl":
        # Point names are in the nominative; in Polish "po" requires the locative.
        name = name.replace("start", "starcie").replace("przelot", "przelocie")   # i18n: ok
    return tr("plot.after_point", point=name)


def plot_overview(udp, traj, path):
    overview_figure(udp, traj).savefig(path, dpi=150, facecolor=colors.bg)


def plot_legs(udp, traj, path):
    legs_figure(udp, traj).savefig(path, dpi=130, facecolor=colors.bg)


# --- escape from the parking orbit -------------------------------------------------

def tag_label(ax, group, artist):
    """Remembers a label in a group the window can hide (ax.hermes_labels: {group: [artists]})."""
    groups = getattr(ax, "hermes_labels", None)
    if groups is None:
        groups = ax.hermes_labels = {}
    groups.setdefault(group, []).append(artist)
    return artist


def _tag_groups(ax, groups):
    for group, artists in groups.items():
        for artist in artists:
            tag_label(ax, group, artist)


def draw_departure(ax, dep, label_size=10):
    """Escape scene in the frame attached to the departure body (units: 1000 km).
    Returns the radius of the visible area."""
    scene = departure_scene(dep)
    _tag_groups(ax, render_mpl(ax, scene, label_size))
    ax.set_box_aspect((1, 1, 1), zoom=1.2)
    return scene.lim


def face_on_view(dep):
    """(elev, azim) for looking perpendicular to the parking orbit plane, from the north."""
    h = dep.normal
    return float(np.degrees(np.arcsin(np.clip(h[2], -1, 1)))), float(np.degrees(np.arctan2(h[1], h[0])))


def _source(obj):
    """Short title suffix: where the data come from (empty for the conic model)."""
    return tr("plot.n_body") if getattr(obj, "source", "") else ""


def departure_title(dep):
    return tr("plot.escape_body_burn_mission_day", body=body_name(dep.body), i=dep.inclination,
              date=fmt_date(dep.t_burn, seconds=True),
              source=_source(dep), dv=dep.burn_dv, vinf=dep.vinf, c3=(dep.vinf / 1000) ** 2,
              frame=tr(dep.frame).split(' (')[0])


def draw_departure_parameters(fig, dep, x=0.01, y=0.02, fontsize=9):
    """Box with the parameters of the parking orbit and the escape hyperbola on the plot."""
    from hermes.report.encounter_text import departure_parameters
    return fig.text(x, y, "\n".join(departure_parameters(dep)), color=colors.text, fontsize=fontsize, va="bottom",
                    family="monospace",
                    bbox=dict(boxstyle="round,pad=0.6", facecolor=colors.panel, edgecolor=colors.orbit, alpha=0.92))


def departure_figure(udp, traj):
    """Escape scene with the burn time, parameters and hints, for a PNG file."""
    from hermes.conic.departure import departure
    from hermes.report.encounter_text import departure_burn_time_lines, departure_summary

    dep = departure(udp, traj)
    fig = _figure((16, 10))
    ax = fig.add_axes([0.0, 0.0, 0.62, 0.9], projection="3d")
    draw_departure(ax, dep)
    ax.view_init(*face_on_view(dep))
    ax.legend(loc="upper left", fontsize=9, facecolor=colors.panel, edgecolor=colors.orbit, labelcolor=colors.text)
    draw_departure_parameters(fig, dep)
    fig.text(0.63, 0.86, "\n".join(departure_burn_time_lines(dep)), color=colors.burn,
             fontsize=12, fontweight="bold", va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.6", facecolor=colors.panel, edgecolor=colors.burn))
    fig.text(0.63, 0.72, "\n".join(departure_summary(dep)), color=colors.text, fontsize=10, va="top",
             family="monospace")
    fig.suptitle(departure_title(dep), fontsize=12, color=colors.text)
    return fig


def plot_departure(udp, traj, path):
    departure_figure(udp, traj).savefig(path, dpi=130, facecolor=colors.bg)


# --- flybys past planets -------------------------------------------------------

def draw_flyby(ax, fb, label_size=10):
    """Flyby in the planet's equatorial frame (units: 1000 km). Returns the view radius."""
    scene = flyby_scene(fb)
    _tag_groups(ax, render_mpl(ax, scene, label_size))
    ax.set_box_aspect((1, 1, 1), zoom=1.2)
    return scene.lim


def flyby_title(fb):
    from hermes.report.frame_text import frame_name
    kind = tr("common.powered") if fb.powered else tr("common.unpowered")
    day = f"PE {fmt_date(fb.t_pe, seconds=True)}"
    return tr("plot.flyby_n_body_kind_day",
              n=fb.number, body=body_name(fb.body), kind=kind, day=day, i=fb.inclination, source=_source(fb),
              frame=frame_name('body'))


def arrival_title(fb):
    from hermes.report.frame_text import frame_name
    kind = tr("common.orbit_insertion") if fb.captured else tr("flyby.final_flyby")
    return tr("plot.arrival_body_kind_date", body=body_name(fb.body), kind=kind,
              date=f"PE {fmt_date(fb.t_pe, seconds=True)}", i=fb.inclination, source=_source(fb),
              frame=frame_name('body'))


def draw_flyby_parameters(fig, fb, x=0.01, y=0.02, fontsize=9):
    from hermes.report.encounter_text import flyby_parameters
    return fig.text(x, y, "\n".join(flyby_parameters(fb)), color=colors.text, fontsize=fontsize, va="bottom",
                    family="monospace",
                    bbox=dict(boxstyle="round,pad=0.6", facecolor=colors.panel, edgecolor=colors.orbit, alpha=0.92))


def flyby_figure(fb):
    """Flyby with the Pe time, parameters and description, for a PNG file."""
    from hermes.report.encounter_text import flyby_summary, flyby_time_lines

    fig = _figure((16, 10))
    ax = fig.add_axes([0.0, 0.0, 0.62, 0.9], projection="3d")
    draw_flyby(ax, fb)
    ax.view_init(*face_on_view(fb))
    ax.legend(loc="upper left", fontsize=9, facecolor=colors.panel, edgecolor=colors.orbit, labelcolor=colors.text)
    draw_flyby_parameters(fig, fb)
    fig.text(0.63, 0.86, "\n".join(flyby_time_lines(fb)), color=colors.burn, fontsize=11,
             fontweight="bold", va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.6", facecolor=colors.panel, edgecolor=colors.burn))
    fig.text(0.63, 0.68, "\n".join(flyby_summary(fb)), color=colors.text, fontsize=10, va="top", family="monospace")
    fig.suptitle(flyby_title(fb), fontsize=12, color=colors.text)
    return fig


def plot_flybys(udp, traj, run_dir):
    """Saves flyby_<n>_<body>.png for each flyby; returns the list of paths."""
    from hermes.conic.flyby import flybys
    paths = []
    for fb in flybys(udp, traj):
        path = run_dir / f"flyby_{fb.number}_{fb.body}.png"
        flyby_figure(fb).savefig(path, dpi=130, facecolor=colors.bg)
        paths.append(path)
    return paths
