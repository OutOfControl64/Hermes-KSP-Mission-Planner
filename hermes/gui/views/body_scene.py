"""Departure, Flybys and Arrival tabs: the scene around one body with the event's time and parameters."""

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from hermes.report.palette import colors
from hermes.conic import departure, flyby
from hermes.report import encounter_text
from hermes.astro.bodies import body_name
from hermes.i18n.fmt import fmt_date
from hermes.report.plots import arrival_title, departure_title, face_on_view, flyby_title
from hermes.report.scene3d import PATH_EXTENT, departure_scene, flyby_scene
from hermes.gui import gl3d, theme
from hermes.gui.views.common import MOUSE_HINT, ColumnScroll, ViewControls, ViewSide
from hermes.i18n import N_, tr


class BodySceneView(QWidget):
    """Scene at a planet (escape, flyby): rotatable 3D view, time frame,
    description with the reference frame, parameters on the plot, view sliders."""

    # Label groups on the figure that can be hidden (keys as in scene3d and gl3d).
    LABELS = ["AN/DN", "common.directions", "common.n_pole", "view.legend", "view.parameters"]
    FACE_TOOLTIP = N_("view.view_perpendicular_orbit_plane")

    def __init__(self):
        super().__init__()
        self.plot = gl3d.make_scene_view()
        self.obj = None          # Departure or Flyby

        # Next to the scene, or taken out of this view by TrajectoryPage.
        side = self.side = ViewSide()
        column = QVBoxLayout(side)
        column.setContentsMargins(1, 0, 0, 0)       # 1: the panel's left border
        content = theme.SidePanel()
        self.side_layout = QVBoxLayout(content)
        self.side_layout.setContentsMargins(6, 6, 6, 6)
        self.side_layout.setSpacing(6)
        column.addWidget(ColumnScroll(content))     # the texts take more lines in a narrow panel
        self._add_top_widgets(self.side_layout)

        # Time of the most important event (impulse / periapsis): the most prominent element.
        self.time_box = QLabel("")
        self.time_box.setWordWrap(True)
        self.time_box.setTextInteractionFlags(Qt.TextSelectableByMouse)
        theme.mono(self.time_box).setStyleSheet(
            f"color: {colors.burn}; font-size: 12pt; font-weight: bold; padding: 8px;"
            f"border: 2px solid {colors.burn}; border-radius: 6px; background: {colors.time_bg};")
        self.side_layout.addWidget(self.time_box)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        theme.mono(self.info).setStyleSheet(f"color: {colors.text};")
        self.side_layout.addWidget(self.info)

        # View: preset buttons and the axis and zoom sliders.
        views = QHBoxLayout()
        self.btn_face = QPushButton(tr("view.face"))
        self.btn_face.setToolTip(tr(self.FACE_TOOLTIP))
        self.btn_pole = QPushButton(tr("view.from_pole"))
        self.btn_equator = QPushButton(tr("view.from_equator"))
        for b in (self.btn_face, self.btn_pole, self.btn_equator):
            views.addWidget(b)
        self.side_layout.addLayout(views)
        self.controls = ViewControls(self.side_layout, self.plot)
        self.sliders = self.controls.sliders

        # Labels on the figure: unchecked ones are hidden (the choice persists when the result / flyby changes).
        self.side_layout.addWidget(QLabel(tr("view.labels_plot")))
        grid = QGridLayout()
        self.label_checks = {}
        for k, name in enumerate(self.LABELS):
            box = QCheckBox(tr(name))
            box.setChecked(True)
            box.toggled.connect(self._apply_labels)
            grid.addWidget(box, k // 3, k % 3)
            self.label_checks[name] = box
        self.side_layout.addLayout(grid)
        hint = QLabel(tr(MOUSE_HINT))
        theme.hint(hint).setWordWrap(True)
        self.side_layout.addWidget(hint)
        self.side_layout.addStretch(1)

        self.btn_face.clicked.connect(lambda: self._set_view(*self._face_on()))
        self.btn_pole.clicked.connect(lambda: self._set_view(90, -90))
        self.btn_equator.clicked.connect(lambda: self._set_view(0, -90))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot, 1)
        layout.addWidget(side)
        self.clear(tr("common.no_trajectory"))

    def _add_top_widgets(self, layout):
        """Slot for extra controls above the time frame (e.g. flyby selection)."""

    def _controls(self):
        return ([self.btn_face, self.btn_pole, self.btn_equator] + self.controls.widgets()
                + list(self.label_checks.values()))

    def _apply_labels(self):
        """Shows / hides label groups according to the checkboxes."""
        for name, box in self.label_checks.items():
            self.plot.set_group_visible(name, box.isChecked())

    def take_over(self, other):
        """The labels hidden in ``other``, the same view of the window this one replaces."""
        for name, box in self.label_checks.items():
            box.setChecked(other.label_checks[name].isChecked())

    def _face_on(self):
        return face_on_view(self.obj)

    def clear(self, text):
        self.obj = None
        self.info.setText("")
        self.time_box.setText("")
        self.time_box.setVisible(False)
        for w in self._controls():
            w.setEnabled(False)
        self.plot.clear(text)

    def _show(self, obj, build, title, parameters, time_lines, summary):
        """build(obj) - the scene (scene3d), parameters(obj) - lines of the parameter box on the figure."""
        self.obj = obj
        self.plot.show_scene(build(obj), title(obj), legend=True, parameters="\n".join(parameters(obj)))
        self.time_box.setText("\n".join(time_lines(obj)))
        self.time_box.setVisible(True)
        self.info.setText("\n".join(summary(obj)))
        for w in self._controls():
            w.setEnabled(True)
        self.plot.set_center(np.zeros(3))
        self.controls.reset_zoom()
        self._set_view(*self._face_on())
        self._apply_labels()

    def _set_view(self, elev, azim):
        self.controls.set_view(elev, azim)


class DepartureView(BodySceneView):
    """Escape from the parking orbit relative to the departure body."""

    LABELS = ["common.burn", "common.angle_prograde", "AN/DN", "common.directions", "common.n_pole", "view.legend", "view.parameters"]
    FACE_TOOLTIP = N_("view.view_perpendicular_parking_orbit_plane")

    @property
    def burn_box(self):
        return self.time_box

    def show_trajectory(self, udp, traj, scene=None):
        dep = scene.departure if scene is not None else departure.departure(udp, traj)
        self._show(dep, departure_scene, departure_title, encounter_text.departure_parameters,
                   encounter_text.departure_burn_time_lines, encounter_text.departure_summary)


class FlybyView(BodySceneView):
    """Flybys past planets (gravity assists) in the planet's equatorial frame."""

    LABELS = ["PE", "AN/DN", "common.directions", "common.n_pole", "view.legend", "view.parameters"]
    FACE_TOOLTIP = N_("view.view_perpendicular_flyby_plane")

    def _add_top_widgets(self, layout):
        self.selector = QComboBox()
        self.selector.currentIndexChanged.connect(self._select)
        layout.addWidget(self.selector)
        self._flybys = []

    def clear(self, text):
        if hasattr(self, "selector"):
            self.selector.blockSignals(True)
            self.selector.clear()
            self.selector.setEnabled(False)
            self.selector.blockSignals(False)
            self._flybys = []
        super().clear(text)

    def show_trajectory(self, udp, traj, scene=None):
        self._flybys = scene.flybys if scene is not None else flyby.flybys(udp, traj)
        self.selector.blockSignals(True)
        self.selector.clear()
        for fb in self._flybys:
            kind = tr("common.powered") if fb.powered else tr("common.unpowered")
            self.selector.addItem(tr("view.flyby_n_body_date_kind", n=fb.number, body=body_name(fb.body),
                                     date=fmt_date(fb.t_pe)[:10], kind=kind))
        self.selector.setEnabled(bool(self._flybys))
        self.selector.blockSignals(False)
        if not self._flybys:
            super().clear(tr("view.trajectory_has_no_planetary_flybys"))
            self.selector.setEnabled(False)
            return
        self._select(0)

    def _select(self, index):
        if 0 <= index < len(self._flybys):
            self._show(self._flybys[index], _long_path_scene, flyby_title, encounter_text.flyby_parameters,
                       encounter_text.flyby_time_lines, encounter_text.flyby_summary)


def _long_path_scene(fb):
    """Flyby / arrival scene with the path drawn out to the smallest zoom of the window."""
    return flyby_scene(fb, path_extent=PATH_EXTENT)


class ArrivalView(BodySceneView):
    """Arrival at the target in the planet's equatorial frame: arrival hyperbola, PE and the target orbit
    (conic model: PE altitude and target orbit from the mission settings, plane assumed)."""

    LABELS = ["PE", "AN/DN", "common.directions", "common.n_pole", "view.legend", "view.parameters"]
    FACE_TOOLTIP = N_("view.view_perpendicular_arrival_plane")

    def show_trajectory(self, udp, traj, scene=None):
        fb = scene.arrival_flyby if scene is not None else flyby.arrival(udp, traj)
        if fb is None:
            self.clear(tr("view.arrival_no_hyperbola"))
            return
        self._show(fb, _long_path_scene, arrival_title, encounter_text.flyby_parameters,
                   encounter_text.flyby_time_lines, encounter_text.flyby_summary)
