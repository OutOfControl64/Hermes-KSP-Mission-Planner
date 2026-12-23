"""3D trajectory tab: visible elements, time slider and playback."""

from html import escape

import numpy as np
import pykep as pk
from PySide6.QtCore import QEvent, QSize, QTimer, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QSplitter,
                               QStackedWidget, QVBoxLayout, QWidget)

from hermes.report.palette import colors
from hermes.astro.bodies import body_name
from hermes.i18n.fmt import fmt_date, fmt_met
from hermes.astro.frames import icrf_to_ecliptic
from hermes.nbody.timescales import tt_to_utc
from hermes.report.plots import Z_STRETCH, event_points, leg_color, leg_label, title
from hermes.report.scene3d import (BURN_SYMBOL, EVENTS_GROUP, EVENT_KINDS, PE_BURN_SYMBOL, PE_SYMBOL, Line, Mover,
                                   conic_plan_line, event_group, nb_leg_label, trajectory_scene)
from hermes.gui import gl3d, theme
from hermes.gui.theme import SidePanel
from hermes.gui.settings import settings
from hermes.gui.views.common import MOUSE_HINT, ColumnScroll, ViewControls, ViewSide, remember_split
from hermes.i18n import N_, tr


class TrajectoryView(QWidget):
    """Rotatable 3D view with leg visibility toggles, sliders and view center selection."""

    # The other model's path drawn for comparison (the overlay check box): its group in the scene by the shown model.
    OVERLAY_GROUP = {"conic": "nbody", "nbody": "conic"}
    SLIDER_STEPS = 2000
    TICK_MS = 40
    SPEEDS = [10, 30, 50, 100, 300]   # playback speed [days per second]
    # Legend on the 3D view, by the shown model: labels of the legend_icons, colored as in the scene. What has the
    # color of its leg is shown in the colors of the first two legs.
    CONIC_LEGEND = (N_("view.legend_trajectory"), N_("view.legend_pe"), N_("view.legend_pe_burn"),
                    N_("view.legend_dsm"))
    NBODY_LEGEND = (N_("view.legend_trajectory"), N_("view.legend_pe"), N_("view.legend_pe_burn"),
                    N_("view.legend_nbody_burns"))

    @staticmethod
    def legend_icons():
        legs = (leg_color(0), leg_color(1))
        return (("- --", legs), (PE_SYMBOL, legs, colors.text), (PE_BURN_SYMBOL, legs, colors.text),
                (BURN_SYMBOL, colors.marker, legs[0]))

    def __init__(self):
        super().__init__()
        self.plot = gl3d.make_scene_view()
        self._t_range = None      # time slider range [MJD2000]
        self._t_mission = None    # mission range [MJD2000]; the slider goes on to scene.t_after with the "after" path
        self._t_launch = None     # escape burn [MJD2000 UTC], the T+ reference
        self._focus = []          # [(name, position [AU] or None - the probe at the slider time)]
        # Choice of visible elements remembered separately for the patched-conics and n-body views
        # ({model: {element key: visible}}), so it comes back after switching the model and loading a result.
        self._visible = {"conic": {}, "nbody": {}}
        self._model = "conic"
        self._keys = []
        self._checks = []

        # Next to the scene, or taken out of this view by TrajectoryPage. Its content reaches the panel's edges: the
        # controls with their own padding, the scrolled notes and events with their scroll bar at the edge.
        side = self.side = ViewSide()
        column = QVBoxLayout(side)
        column.setContentsMargins(1, 0, 0, 0)       # 1: the panel's left border
        column.setSpacing(0)
        self.side_layout = QVBoxLayout()
        self.side_layout.setContentsMargins(6, 6, 6, 6)
        self.side_layout.setSpacing(6)
        column.addLayout(self.side_layout)
        # "Visible elements" with All / None in its title row.
        head = QHBoxLayout()
        header = QLabel(tr("common.visible_elements"))
        header.setStyleSheet(f"font-size: 12pt; font-weight: bold; color: {colors.text};")
        head.addWidget(header, 1)
        self.btn_all = theme.compact(QPushButton(tr("common.all")))
        self.btn_none = theme.compact(QPushButton(tr("common.none")))
        head.addWidget(self.btn_all)
        head.addWidget(self.btn_none)
        self.side_layout.addLayout(head)
        self.checks_box = QVBoxLayout()
        self.side_layout.addLayout(self.checks_box)
        # The other model's path for comparison: the n-body flight over the conic plan, the conic plan over the n-body
        # flight; hidden when there is none (a plan without a recalculation). Not switched by All / None.
        self.overlay = QCheckBox()
        self.overlay.setObjectName("overlay")
        self.overlay.toggled.connect(self._apply)
        self.overlay.hide()
        self.side_layout.addWidget(self.overlay)

        views = QHBoxLayout()
        self.btn_top = QPushButton(tr("common.top"))
        self.btn_side = QPushButton(tr("common.side"))
        self.btn_z = QPushButton(tr("common.z_axis_1"))
        self.btn_z.setCheckable(True)
        self.btn_z.setToolTip(tr("view.scale_z_axis_perpendicular_j2000", k=Z_STRETCH))
        for b in (self.btn_top, self.btn_side, self.btn_z):
            views.addWidget(b)
        self.side_layout.addLayout(views)
        focus_row = QHBoxLayout()
        focus_label = QLabel(tr("view.view_centre"))
        focus_label.setFixedWidth(95)
        self.focus = QComboBox()
        self.focus.currentIndexChanged.connect(self._focus_changed)
        focus_row.addWidget(focus_label)
        focus_row.addWidget(self.focus, 1)
        self.side_layout.addLayout(focus_row)
        self.controls = ViewControls(self.side_layout, self.plot)
        # Below the sliders, scrolled together: the mouse help, then the events with the orbits around the Sun (long
        # missions have many); the button next to each event moves the animation to its moment.
        notes = SidePanel()
        notes_layout = QVBoxLayout(notes)
        notes_layout.setContentsMargins(6, 0, 6, 6)
        notes_layout.setSpacing(8)
        self.mouse_help = self._note(tr(MOUSE_HINT))
        notes_layout.addWidget(self.mouse_help)
        self.events_box = QVBoxLayout()
        self.events_box.setSpacing(5)
        notes_layout.addSpacing(4)
        notes_layout.addLayout(self.events_box)
        notes_layout.addStretch(1)
        column.addWidget(ColumnScroll(notes), 1)

        self.btn_all.clicked.connect(lambda: self._set_all(True))
        self.btn_none.clicked.connect(lambda: self._set_all(False))
        self.btn_top.clicked.connect(lambda: self.controls.set_view(90, -90))
        self.btn_side.clicked.connect(lambda: self.controls.set_view(0, -90))
        self.btn_z.clicked.connect(self._toggle_z)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(0)
        left.addWidget(self.plot, 1)
        left.addWidget(self._build_time_bar())
        layout.addLayout(left, 1)
        layout.addWidget(side)
        self.clear(tr("view.no_trajectory_run_optimization_or"))

    def take_over(self, other):
        """The visible elements, the event labels and the playback speed chosen in ``other``, the same view of the
        window this one replaces; before a trajectory is shown."""
        self._visible = {model: dict(keys) for model, keys in other._visible.items()}
        for kind, b in self.label_buttons.items():
            b.setChecked(other.label_buttons[kind].isChecked())
        self.speed.setCurrentIndex(other.speed.currentIndex())

    @staticmethod
    def _note(text):
        """Grey help text of the side panel, word-wrapped."""
        label = theme.hint(QLabel(text))
        label.setWordWrap(True)
        label.setStyleSheet("font-size: 11pt;")
        return label

    def _show_legend(self, model):
        """Legend on the scene, the lines and symbols of the shown model: the trajectory (dashed up to the DSM: the
        conic plan's coast, or an n-body leg up to its first DSM, scene3d._nb_leg_lines; solid elsewhere), PE, the
        burns and what the event list's inclinations are to; its tooltip states the reference frame."""
        keys = self.NBODY_LEGEND if model == "nbody" else self.CONIC_LEGEND
        entries = [(icon, tr(key)) for icon, key in zip(self.legend_icons(), keys)]
        self.plot.symbols.show_entries([*entries, ("i", tr("view.legend_i"))], tr("view.overview_frame"))

    def _build_time_bar(self):
        """Time slider with a play button: trajectory drawn up to the selected moment,
        planets and probe at that moment."""
        bar = self.time_bar = SidePanel()
        col = QVBoxLayout(bar)
        col.setContentsMargins(6, 4, 6, 6)
        row = self._bar_row = QHBoxLayout()
        row.setSpacing(4)
        self.btn_play = QPushButton("▶")
        self.btn_play.setFixedWidth(40)
        self.btn_play.setToolTip(tr("view.play_flight_from_current_moment"))
        self.btn_play.clicked.connect(self._toggle_play)
        self.time_label = QLabel("")
        self.time_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        theme.mono(self.time_label).setStyleSheet(f"color: {colors.text}; font-size: 10pt;")
        self.speed_label = QLabel(tr("view.speed"))
        self.speed = QComboBox()
        for days in self.SPEEDS:
            self.speed.addItem(tr("view.days_d_s", days=days), days)
        self.speed.setCurrentIndex(self.SPEEDS.index(30))
        self.speed.setToolTip(tr("view.playback_speed_days_flight_per"))
        row.addWidget(self.btn_play)
        row.addWidget(self.time_label, 1)
        # (the event labels between the clock and the speed when the line has room for them, _fit_event_labels)
        row.addWidget(self.speed_label)
        row.addWidget(self.speed)
        col.addLayout(row)
        self._labels_line = QHBoxLayout()       # ... otherwise on their own line under it
        col.addLayout(self._labels_line)
        self._labels_line.addWidget(self._build_event_labels(), 0, Qt.AlignLeft)
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, self.SLIDER_STEPS)
        self.time_slider.valueChanged.connect(self._time_changed)
        col.addWidget(self.time_slider)
        self._timer = QTimer(self)
        self._timer.setInterval(self.TICK_MS)
        self._timer.timeout.connect(self._tick)
        bar.installEventFilter(self)
        return bar

    def _build_event_labels(self):
        """Event labels by kind in one line of compact buttons; the buttons of kinds absent from the trajectory are
        hidden."""
        group = self.event_labels = QWidget()
        # Not counted in the bar's minimum width: a bar too narrow for it moves it to its own line (_fit_event_labels).
        group.setMinimumWidth(1)
        line = QHBoxLayout(group)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(4)
        tip = tr("view.name_date_utc_every_event")
        name = QLabel(tr("view.event_labels"))
        name.setToolTip(tip)
        line.addWidget(name)
        line.addSpacing(2)
        self.btn_labels_all = theme.compact(QPushButton(tr("common.all")))
        self.btn_labels_all.setToolTip(tr("view.show_all_event_labels_second"))
        self.btn_labels_all.clicked.connect(self._toggle_all_labels)
        line.addWidget(self.btn_labels_all)
        self.label_buttons = {}
        for kind, text in zip(EVENT_KINDS, (tr("common.launch"), tr("common.flybys"), "DSM", "TCM", tr("common.arrival"))):
            b = theme.compact(QPushButton(text))
            b.setCheckable(True)
            b.setToolTip(tip)
            b.toggled.connect(self._apply)
            line.addWidget(b)
            self.label_buttons[kind] = b
        return group

    def _one_line_width(self):
        """Width of the playback bar with the event labels between the clock and the speed (the clock as wide as
        its longest text, so that the line does not change while the time runs)."""
        clock = max(self.time_label.sizeHint().width(),
                    self.time_label.fontMetrics().horizontalAdvance("0000-00-00 00:00 UTC  T+ 0000 d 00:00:00"))
        parts = (self.btn_play.minimumWidth(), clock, self.event_labels.sizeHint().width(),
                 self.speed_label.sizeHint().width(), self.speed.sizeHint().width())
        margins = self.time_bar.layout().contentsMargins()
        return sum(parts) + 4 * self._bar_row.spacing() + margins.left() + margins.right()

    def _fit_event_labels(self):
        """The event labels between the clock and the speed when the bar has room for them, otherwise on their own
        line under the clock: the window's minimum width does not grow because of them."""
        group, row = self.event_labels, self._bar_row
        inline = self.time_bar.width() >= self._one_line_width()
        if inline == self.event_labels_inline:
            return
        if inline:
            self._labels_line.removeWidget(group)
            row.setStretchFactor(self.time_label, 0)
            row.insertWidget(row.indexOf(self.speed_label), group, 1, Qt.AlignHCenter)   # centred in the free room
        else:
            row.removeWidget(group)
            row.setStretchFactor(self.time_label, 1)
            self._labels_line.addWidget(group, 0, Qt.AlignLeft)

    def _show_playback(self, on):
        for w in (self.btn_play, self.speed_label, self.speed, self.event_labels):
            w.setVisible(on)

    @property
    def event_labels_inline(self):
        """Whether the event labels are in the line of the clock and the speed."""
        return self._bar_row.indexOf(self.event_labels) >= 0

    def eventFilter(self, obj, event):
        if obj is self.time_bar and event.type() == QEvent.Resize:
            self._fit_event_labels()
        return super().eventFilter(obj, event)

    def _slider_time(self):
        t0, t1 = self._t_range
        return t0 + (t1 - t0) * self.time_slider.value() / self.SLIDER_STEPS

    def _time_changed(self):
        if self._t_range is None or self.plot.scene is None:
            return
        self._show_time(self._slider_time())

    def jump_to(self, t):
        """Moves the animation to the moment t [MJD2000 UTC]: the slider as close as its steps allow,
        the scene at exactly that moment."""
        if self._t_range is None or self.plot.scene is None:
            return
        self._stop_play()
        t0, t1 = self._t_range
        t = min(max(t, t0), t1)
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(round((t - t0) / (t1 - t0) * self.SLIDER_STEPS) if t1 > t0 else 0)
        self.time_slider.blockSignals(False)
        self._show_time(t)

    def _show_time(self, t):
        self.plot.set_time(t)
        if self._following:
            self.plot.set_center(self.center)
        # Date as in the other tabs (UTC) and time since mission start like the mission clock in KSP.
        self.time_label.setText(f"{fmt_date(t)}  {fmt_met((t - self._t_launch) * 86400.0)}")

    def _toggle_play(self):
        if self._timer.isActive():
            self._stop_play()
            return
        if self.time_slider.value() >= self.SLIDER_STEPS:
            self.time_slider.setValue(0)
        # From the shown moment (after a jump to an event it lies between the slider steps).
        self._play_t = self.plot.time if self.plot.time is not None else self._slider_time()
        self.btn_play.setText("⏸")
        self._timer.start()

    def _stop_play(self):
        self._timer.stop()
        self.btn_play.setText("▶")

    def _tick(self):
        t0, t1 = self._t_range
        self._play_t = min(t1, self._play_t + self.speed.currentData() * self.TICK_MS / 1000.0)
        # The scene is drawn at the exact playback time: one slider step spans days, so at a low speed
        # driving the scene from the (rounded) slider value would move it in jumps every few ticks.
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(round((self._play_t - t0) / (t1 - t0) * self.SLIDER_STEPS))
        self.time_slider.blockSignals(False)
        self._show_time(self._play_t)
        if self._play_t >= t1:
            self._stop_play()

    def clear(self, text):
        self._stop_play()
        self._t_range = self._t_mission = None
        self.time_label.setText("")
        # Nothing to play: the playback controls hidden, so the empty view does not widen the window's minimum.
        self._show_playback(False)
        self._set_focus_items([])
        self._show_events([])
        self._rebuild_checks([])
        self.overlay.hide()
        self.plot.clear(text)

    def show_trajectory(self, udp, traj, nbody=None, scene=None, probe_name=""):
        """nbody - n-body recomputation result (NbodyResult): its path is drawn on top of the patched-conics model.
        scene - n-body scene (report.nbody_scene.NbodyScene): the whole view from the n-body recomputation.
        probe_name - probe label (empty: "probe")."""
        self._stop_play()
        plot_scene = trajectory_scene(udp, traj, nb=scene, extras=True, probe_name=probe_name)
        has_track = scene is None and nbody is not None and len(nbody.track)
        if has_track:
            pts = np.array([icrf_to_ecliptic(p) for p in nbody.track[:, 1:]])
            times = np.array([tt_to_utc(t) for t in nbody.track[:, 0]])
            plot_scene.add(Line(pts, colors.nbody_track, 0.9, group="nbody", times=times))
        elif scene is not None:
            plot_scene.add(conic_plan_line(udp, traj, colors.muted, "conic"))
        self.plot.show_scene(plot_scene, title(udp, traj, legend=False, nb=scene))
        self.plot.set_focus_label(None, "")
        self.plot.set_z_stretch(1.0)
        self._show_z_state()
        points = self.focus_points(udp, traj, scene)
        if plot_scene.probe is not None:
            points.insert(1, (self._probe_focus_name(plot_scene.probe.name), None))
        self._set_focus_items(points)
        self.plot.set_center(self.center)
        self.controls.reset_zoom()
        self.controls.set_view(90, -90)
        # Events with orbits in the side panel: on the plot they would obscure the trajectory.
        points = event_points(udp, traj, nb=scene)
        # T+ from the escape burn, as in the event list (the conic path starts later, at the SOI exit).
        self._t_launch = points[0].t
        self._show_events(points, self.events_tip(scene is not None, udp.target_type))
        if scene is not None:
            items = [(f"leg{leg.index}", nb_leg_label(leg), leg_color(leg.index)) for leg in scene.legs]
        else:
            items = [(f"leg{i}", leg_label(i, leg), leg_color(i)) for i, leg in enumerate(traj.legs)]
        kinds = {g.split(":", 1)[1] for g in plot_scene.groups() if g.startswith(EVENTS_GROUP + ":")}
        for kind, b in self.label_buttons.items():
            b.setVisible(kind in kinds)
        self._fit_event_labels()
        groups = set(plot_scene.groups())
        if "after" in groups:
            items.append(("after", tr("plot.after_target_flyby"), leg_color(len(udp.names) - 1)))
        items.append(("orbits", tr("common.planet_orbits"), colors.muted))
        tips = {}
        if "minor" in groups:
            minor = [it.name for it in plot_scene.items if isinstance(it, Mover) and it.group == "minor"]
            items.append(("minor", tr("view.minor_bodies_n", n=len(minor)), colors.muted))
            tips["minor"] = tr("view.minor_bodies_tip", bodies=", ".join(minor))
        self._model = "nbody" if scene is not None else "conic"
        self._show_legend(self._model)
        self._show_playback(True)
        self._t_mission = plot_scene.t_range
        self._t_range = None
        self._rebuild_checks(items, tips)
        self._show_overlay(scene is not None or has_track)
        self._apply()
        # Time slider at the end: the whole trajectory, planets at the arrival time (or at the end of the path
        # after the target flyby, when it is shown).
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(self.SLIDER_STEPS)
        self.time_slider.blockSignals(False)
        self._time_changed()

    def _update_time_range(self):
        """Slider range: the mission, extended to the end of the path after the target flyby when that path
        is shown. The shown moment stays (limited to the new range)."""
        if self._t_mission is None or self.plot.scene is None:
            return
        t0, t1 = self._t_mission
        t_after = self.plot.scene.t_after
        if t_after is not None and t_after > t1 and self.plot.is_group_visible("after"):
            t1 = t_after
        if self._t_range == (t0, t1):
            return
        t = self.plot.time if self._t_range is not None else None
        self._t_range = (t0, t1)
        if t is not None:
            self.jump_to(t)

    @staticmethod
    def event_text(p, t_launch):
        """Event description in the side panel (HTML): name with date and T+ from the escape burn
        (t_launch), then PE relative to the planet (km) or the orbit after it around the Sun
        (AU and million km). A line may break only before the date, T+ and i (a narrow panel)."""
        def nb(text):
            return escape(text).replace(" ", "&nbsp;")
        met = fmt_met((p.t - t_launch) * 86400.0)
        lines = [f"<b>{nb(p.name)}</b>&nbsp; {nb(fmt_date(p.t)[:10])}&nbsp; {nb(met)}"]
        if p.altitude is not None:
            lines.append(nb(tr("view.event_flyby_pe", alt=p.altitude / 1000, i=p.inclination)))
        elif p.orbit is not None:
            o = p.orbit
            lines.append(nb(tr("view.event_pe", pe=o.pe / pk.AU, mkm=o.pe / 1e9)))
            ap = tr("view.event_ap", ap=o.ap / pk.AU, mkm=o.ap / 1e9) if o.ap else tr("view.event_ap_open")
            lines.append(f"{nb(ap)}&nbsp;&nbsp; {nb(f'i = {o.i_sun:.2f}°')}")
        return "<br>".join(lines)

    @staticmethod
    def events_tip(nbody, target_type):
        """Tooltip of the event list's title: the Principia views of its values. In the conic model the arrival's
        orbit is the one on reaching the target (plots.event_points); a sun_orbit target has no arrival entry."""
        keys = ["view.events_planet_tip", "view.events_sun_tip"]
        if not nbody and target_type != "sun_orbit":
            keys.append("view.events_arrival_tip")
        return "\n".join(tr(key) for key in keys)

    def _show_events(self, points, tip=""):
        """The event list under the side panel's notes: a title with the tooltip ``tip`` (events_tip) and every event
        with a button that moves the animation to its moment."""
        while self.events_box.count():
            item = self.events_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                while item.layout().count():
                    w = item.layout().takeAt(0).widget()
                    if w:
                        w.deleteLater()
        if not points:
            return
        header = QLabel(f"<b>{escape(tr('view.events_title'))}</b>")
        header.setTextFormat(Qt.RichText)
        header.setWordWrap(True)
        header.setStyleSheet(f"color: {colors.text}; font-size: 9pt;")
        header.setToolTip(tip)
        self.events_box.addWidget(header)
        for p in points:
            row = QHBoxLayout()
            text = QLabel(self.event_text(p, points[0].t))
            text.setTextFormat(Qt.RichText)
            text.setWordWrap(True)
            text.setTextInteractionFlags(Qt.TextSelectableByMouse)
            theme.mono(text).setStyleSheet(f"color: {leg_color(p.leg_index)}; font-size: 9pt;")
            button = QPushButton("▶")
            button.setFixedSize(34, 24)
            button.setStyleSheet("padding: 0px; font-size: 9pt;")
            button.setToolTip(tr("view.move_animation_to_event", date=fmt_date(p.t)))
            button.clicked.connect(lambda _=False, t=p.t: self.jump_to(t))
            row.addWidget(text, 1)
            row.addWidget(button, 0, Qt.AlignTop)
            self.events_box.addLayout(row)

    def _rebuild_checks(self, items, tips=None):
        while self.checks_box.count():
            w = self.checks_box.takeAt(0).widget()
            if w:
                w.deleteLater()
        self._checks = []
        self._keys = [key for key, _, _ in items]
        remembered = self._visible[self._model]
        for key, text, col in items:
            cb = QCheckBox(text)
            cb.setToolTip((tips or {}).get(key, ""))
            cb.setChecked(remembered.get(key, True))
            cb.setStyleSheet(f"color: {col}; font-size: 11pt; padding: 3px;")
            cb.toggled.connect(self._apply)
            self.checks_box.addWidget(cb)
            self._checks.append(cb)
        for b in (self.btn_all, self.btn_none, self.btn_top, self.btn_side, self.btn_z, self.focus,
                  *self.label_buttons.values(), self.btn_labels_all, self.btn_play, self.speed, self.time_slider,
                  *self.controls.widgets()):
            b.setEnabled(bool(items))

    def _show_overlay(self, available):
        """The overlay check box of the shown model, checked as last time in that model (unchecked at first)."""
        nbody = self._model == "nbody"
        self.overlay.blockSignals(True)
        self.overlay.setText(tr("view.overlay_conic") if nbody else tr("view.overlay_nbody"))
        self.overlay.setToolTip(tr("view.overlay_conic_tip") if nbody else tr("view.overlay_nbody_tip"))
        self.overlay.setStyleSheet(f"QCheckBox#overlay {{ color: {colors.text if nbody else colors.nbody_track}; }}")
        self.overlay.setChecked(available and self._visible[self._model].get("overlay", False))
        self.overlay.setVisible(available)
        self.overlay.blockSignals(False)

    def _apply(self):
        if self.plot.scene is None:
            return
        for key, cb in zip(self._keys, self._checks):
            self.plot.set_group_visible(key, cb.isChecked())
        self.plot.set_group_visible(self.OVERLAY_GROUP[self._model], self.overlay.isChecked())
        for kind, b in self.label_buttons.items():
            self.plot.set_group_visible(event_group(kind), b.isChecked())
        self._visible[self._model].update((key, cb.isChecked()) for key, cb in zip(self._keys, self._checks))
        if not self.overlay.isHidden():
            self._visible[self._model]["overlay"] = self.overlay.isChecked()
        self._update_time_range()

    def _toggle_all_labels(self):
        """All event labels on; when all are already on - all off."""
        shown = [b for b in self.label_buttons.values() if not b.isHidden()]
        state = not all(b.isChecked() for b in shown)
        for b in shown:
            b.blockSignals(True)
            b.setChecked(state)
            b.blockSignals(False)
        self._apply()

    def _set_all(self, state):
        for cb in self._checks:
            cb.blockSignals(True)
            cb.setChecked(state)
            cb.blockSignals(False)
        self._apply()

    @staticmethod
    def focus_points(udp, traj, scene=None):
        """Points the view can be rotated around: [(name, position [AU])]."""
        import pykep as pk
        if scene is not None:
            points = [(tr("common.sun"), np.zeros(3))]
            for leg in scene.legs:
                if len(leg.points):
                    name = (tr("common.launch_body_2", body=body_name(leg.origin)) if leg.index == 0
                            else tr("common.flyby_n_body_pe", n=leg.index, body=body_name(leg.origin)))
                    points.append((name, leg.points[0]))
                for label, pos, _, kind in leg.maneuvers:
                    if pos is not None and kind != "pe_burn":
                        points.append((label, pos))
            if scene.arrival is not None:
                points.append((tr("common.arrival_body_2", body=body_name(udp.names[-1])), scene.arrival))
            return [(name, np.asarray(p, dtype=float)) for name, p in points]
        legs = traj.legs
        points = [(tr("common.sun"), np.zeros(3)), (tr("common.launch_body_2", body=body_name(udp.names[0])), legs[0].r_start / pk.AU)]
        dsm_no = 0
        for i, leg in enumerate(legs):
            if i > 0:
                points.append((tr("common.flyby_n_body_pe", n=i, body=body_name(leg.origin)), leg.r_start / pk.AU))
            if leg.dsm:
                dsm_no += 1
                points.append((f"DSM {dsm_no}", leg.r_dsm / pk.AU))
        points.append((tr("common.arrival_body_2", body=body_name(udp.names[-1])), traj.r_arrival_planet / pk.AU))
        return [(name, np.asarray(p, dtype=float)) for name, p in points]

    def _set_focus_items(self, points):
        self._focus = points
        self.focus.blockSignals(True)
        self.focus.clear()
        for name, _ in points:
            self.focus.addItem(name)
        self.focus.blockSignals(False)

    @staticmethod
    def _probe_focus_name(name):
        if name == tr("common.probe"):
            return tr("view.probe_follows_time")
        return tr("view.probe_name_follows_time", name=name)

    @property
    def _following(self):
        """Whether the view center is the probe (moves with the time slider)."""
        k = self.focus.currentIndex()
        return 0 <= k < len(self._focus) and self._focus[k][1] is None

    @property
    def center(self):
        k = self.focus.currentIndex()
        if self._following:
            probe, t = self.plot.scene.probe, self.plot.time
            return probe.at(probe.times[-1] if t is None else t)
        return self._focus[k][1] if 0 <= k < len(self._focus) else np.zeros(3)

    def set_probe_name(self, name):
        """Probe label changed in the form: renames the probe in the view without rebuilding the scene."""
        scene = self.plot.scene
        if scene is None or getattr(scene, "probe", None) is None:
            return
        scene.probe.name = name.strip() or tr("common.probe")
        k = next((k for k, (_, p) in enumerate(self._focus) if p is None), None)
        if k is not None:
            self._focus[k] = (self._probe_focus_name(scene.probe.name), None)
            self.focus.setItemText(k, self._focus[k][0])
        self.plot.set_time(self.plot.time)

    def _focus_changed(self, index):
        if self.plot.scene is None:
            return
        name, c = self._focus[index] if 0 <= index < len(self._focus) else ("", np.zeros(3))
        if c is None:           # the probe: its own label is enough, the center follows it
            self.plot.set_focus_label(None, "")
            self.plot.set_center(self.center)
            return
        self.plot.set_focus_label(c if index > 0 else None, name)
        # Only the center is shifted: zoom and angles stay as the user set them.
        self.plot.set_center(c)

    def _toggle_z(self):
        if self.plot.scene is None:
            return
        # Orbit inclinations are a few degrees; stretching the z axis shows them more clearly.
        self.plot.set_z_stretch(1.0 if self.plot.z_stretch > 1 else Z_STRETCH)
        self._show_z_state()

    def _show_z_state(self):
        """The button shows the current z-axis scale and is pressed when the axis is stretched."""
        stretched = self.plot.z_stretch > 1
        self.btn_z.setChecked(stretched)
        self.btn_z.setText(tr("common.z_axis_k", k=Z_STRETCH) if stretched else tr("common.z_axis_1"))


class TrajectoryPage(QWidget):
    """The Trajectory tab: the sub-tabs with the views (``tabs``) and next to them the shown view's side panel (its
    ``side``), from the top of the page to its bottom (inside the sub-tab it would start under the sub-tab bar); a view
    without one (Legs) has the full width. The boundary can be dragged (a double click: the default width): one panel
    width for all views, remembered in the settings."""

    SPLIT_KEY = "trajectory/side_split"

    def __init__(self, tabs):
        super().__init__()
        self.tabs = tabs
        self.sides = QStackedWidget()
        for i in range(tabs.count()):
            side = getattr(tabs.widget(i), "side", None)
            if side is not None:
                self.sides.addWidget(side)
                for w in (side, *side.findChildren(QWidget)):
                    w.ensurePolished()      # the fonts of the panels not shown yet: their minimum width counts too
        tabs.tabBar().setUsesScrollButtons(False)       # least width of the views, also without a run: the whole bar
        split = self.split = QSplitter(Qt.Horizontal)
        split.setObjectName("sideSplit")
        split.addWidget(tabs)
        split.addWidget(self.sides)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 1)        # a wider window: more room for the view, the panel keeps its width
        split.setStretchFactor(1, 0)
        remember_split(split, self.SPLIT_KEY, [1000, ViewSide.WIDTH])
        split.handle(1).installEventFilter(self)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(split)
        tabs.currentChanged.connect(self._view_changed)
        self._view_changed()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.MouseButtonDblClick and watched is self.split.handle(1):
            if event.button() == Qt.LeftButton:
                self.reset_side_width()
            return True          # to the handle it would be another press: the start of a drag
        return super().eventFilter(watched, event)

    def reset_side_width(self):
        """The side panel in its default width, remembered as a dragged one is."""
        room = self.split.width() - self.split.handleWidth()
        self.split.setSizes([room - ViewSide.WIDTH, ViewSide.WIDTH])
        settings().setValue(self.SPLIT_KEY, self.split.saveState())

    def _view_changed(self, _index=None):
        side = getattr(self.tabs.currentWidget(), "side", None)
        if side is not None:
            self.sides.setCurrentWidget(side)
        self.sides.setVisible(side is not None)

    def minimumSizeHint(self):
        """Room for the views and the side panels at their minimum, also while a view without a panel is shown: choosing
        another view does not widen the window."""
        tabs, sides = self.tabs.minimumSizeHint(), self.sides.minimumSizeHint()
        return QSize(tabs.width() + self.split.handleWidth() + sides.width(), max(tabs.height(), sides.height()))
