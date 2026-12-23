"""Shared pieces of the result tabs: delay field, view controls, log, figure canvas, opening files."""

import math
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import QSize, QUrl, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QScrollArea, QSlider, QSpinBox,
                               QWidget)

from hermes.report.palette import colors
from hermes.gui import gl3d, theme
from hermes.gui.settings import settings
from hermes.i18n import N_, tr


class ViewSide(theme.SidePanel):
    """Side panel of a trajectory view (the ``viewSide`` selector of the theme: a line on its left). TrajectoryPage
    puts the panels of all views next to the sub-tabs, in one width the user changes."""

    WIDTH = 430         # [px] default
    MIN_WIDTH = 320     # [px] or what the content needs, when that is more: the sliders still have room

    def __init__(self):
        super().__init__()
        self.setObjectName("viewSide")

    def sizeHint(self):
        return QSize(self.WIDTH, super().sizeHint().height())

    def minimumSizeHint(self):
        return super().minimumSizeHint().expandedTo(QSize(self.MIN_WIDTH, 0))


class ColumnScroll(QScrollArea):
    """Content scrolled vertically only and never cut on the right: as wide at least as the content needs next to the
    scroll bar."""

    def __init__(self, content):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidget(content)

    def minimumSizeHint(self):
        width = self.widget().minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
        return QSize(width, super().minimumSizeHint().height())


class DelayEdit(QWidget):
    """Delay in days, hours and minutes; value() / setValue() in hours."""

    MIN_HOURS = 1.0 / 60.0
    MAX_HOURS = 1000.0 * 24.0

    def __init__(self, hours=1.0, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        self.days, self.hours, self.minutes = QSpinBox(), QSpinBox(), QSpinBox()
        for w, top, suffix in ((self.days, 999, " d"), (self.hours, 23, " h"), (self.minutes, 59, " min")):
            w.setRange(0, top)
            w.setSuffix(suffix)
            row.addWidget(w)
        self.setValue(hours)

    def setToolTip(self, text):
        super().setToolTip(text)
        for w in (self.days, self.hours, self.minutes):
            w.setToolTip(text)

    def setValue(self, hours):
        minutes = round(min(max(float(hours), self.MIN_HOURS), self.MAX_HOURS) * 60.0)
        d, rest = divmod(minutes, 1440)
        h, m = divmod(rest, 60)
        self.days.setValue(d)
        self.hours.setValue(h)
        self.minutes.setValue(m)

    def value(self):
        """Delay in hours (at least 1 min)."""
        total = self.days.value() * 1440 + self.hours.value() * 60 + self.minutes.value()
        return max(total, 1) / 60.0


def log_view():
    """Computation log: monospaced font (iteration columns aligned)."""
    log = QPlainTextEdit()
    log.setReadOnly(True)
    theme.mono(log)
    return log


def remember_split(split, key, sizes):
    """Window splitter (QSplitter) remembered in settings under ``key``; ``sizes`` - the default."""
    state = settings().value(key)
    if state is None or not split.restoreState(state):
        split.setSizes(sizes)
    split.splitterMoved.connect(lambda *_: settings().setValue(key, split.saveState()))


def open_path(parent, path, missing):
    """Opens a file or folder in the system's default program; ``missing`` - message if it does not exist."""
    if path is None or not Path(path).exists():
        QMessageBox.information(parent, "Hermes", missing)
        return
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def figure_canvas(fig):
    canvas = FigureCanvasQTAgg(fig)
    canvas.setStyleSheet(f"background: {colors.bg};")
    return canvas


def plot_placeholder(fig, text):
    fig.clear()
    fig.text(0.5, 0.5, text, ha="center", va="center", color=colors.muted, fontsize=13)


MOUSE_HINT = N_("view.left_mouse_button_rotate_right_pan_wheel_zoom")


class ViewControls:
    """Elevation / Azimuth / Zoom sliders of the 3D view (gl3d), synchronized with the mouse.

    Zoom on a logarithmic scale: slider value v → 10^(v/100), from ×0.25 to ×2000."""

    ZOOM_MIN, ZOOM_MAX = gl3d.ZOOM_MIN, gl3d.ZOOM_MAX

    def __init__(self, layout, view):
        self.view = view
        self.sliders = {}
        zoom_lo, zoom_hi = (round(100 * math.log10(z)) for z in (self.ZOOM_MIN, self.ZOOM_MAX))
        for key, label, lo, hi, init in [("elev", tr("view.elevation"), -90, 90, 90), ("azim", tr("view.azimuth"), -180, 180, -90),
                                         ("zoom", tr("view.zoom"), zoom_lo, zoom_hi, 0)]:
            row = QHBoxLayout()
            name = QLabel(label)
            name.setFixedWidth(95)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(lo, hi)
            slider.setValue(init)
            value = QLabel("")
            value.setFixedWidth(60)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(name)
            row.addWidget(slider, 1)
            row.addWidget(value)
            layout.addLayout(row)
            slider.valueChanged.connect(self.changed)
            self.sliders[key] = (slider, value)
        # After rotating with the mouse and zooming with the wheel, the sliders show the new view.
        view.camera_changed.connect(self.sync)

    def widgets(self):
        return [s for s, _ in self.sliders.values()]

    @property
    def zoom(self):
        return 10 ** (self.sliders["zoom"][0].value() / 100)

    def _set_quietly(self, key, value):
        slider = self.sliders[key][0]
        slider.blockSignals(True)
        slider.setValue(round(value))
        slider.blockSignals(False)

    def reset_zoom(self):
        """×1 without refreshing the view (the next set_view refreshes it)."""
        self._set_quietly("zoom", 0)

    def set_zoom(self, zoom):
        zoom = min(max(zoom, self.ZOOM_MIN), self.ZOOM_MAX)
        self._set_quietly("zoom", 100 * math.log10(zoom))
        self.changed()

    def set_view(self, elev, azim):
        """Sets the angle sliders and refreshes the view."""
        self._set_quietly("elev", elev)
        self._set_quietly("azim", (azim + 180) % 360 - 180)
        self.changed()

    def _show_values(self, elev, azim, zoom):
        self.sliders["elev"][1].setText(f"{elev:.0f}°")
        self.sliders["azim"][1].setText(f"{azim:.0f}°")
        self.sliders["zoom"][1].setText(f"×{zoom:.3g}".replace(".", ","))

    def changed(self):
        elev = self.sliders["elev"][0].value()
        azim = self.sliders["azim"][0].value()
        zoom = self.zoom
        self._show_values(elev, azim, zoom)
        if self.view.scene is not None:
            self.view.set_camera(elev, azim, zoom)

    def sync(self):
        """Sliders set from the view camera (after rotating / zooming with the mouse)."""
        elev, azim, zoom = self.view.camera()
        azim = (azim + 180) % 360 - 180
        self._set_quietly("elev", elev)
        self._set_quietly("azim", azim)
        self._set_quietly("zoom", 100 * math.log10(zoom))
        self._show_values(elev, azim, zoom)
