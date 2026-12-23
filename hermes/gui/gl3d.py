"""3D views in the application window: OpenGL (pyqtgraph.opengl) or, as a fallback, matplotlib.

Scenes (``hermes.report.scene3d.Scene``) are drawn by the graphics card: lines, the planet sphere and
orbits are OpenGL elements, while labels, markers and arrow heads are drawn by QPainter on top of every
frame (always legible, never covered by lines). Rotation and zoom only recompute the camera, not the
scene, so the view stays smooth even with thousands of trajectory points.

Mouse: left button rotates, right (or middle) button pans the view sideways, the wheel zooms.

When OpenGL is not available (e.g. a remote desktop without a driver, tests without a display, the
variable ``HERMES_NO_GL=1``), ``make_scene_view`` returns a matplotlib view with the same interface.
"""

import math
import os
import sys

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QRectF, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPolygonF, QSurfaceFormat)
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from hermes.report.palette import colors
from hermes.report.scene3d import (Arrow, LegendEntry, Line, Marker, Mover, Sphere, Text, cut_line, scene_at,
                                    visible_at)

LEGEND_GROUP = "view.legend"
PARAMS_GROUP = "view.parameters"
ZOOM_MIN, ZOOM_MAX = 0.25, 2000.0

_gl_status = None   # (available, description)


def configure():
    """Before creating QApplication: OpenGL context ≥ 2.1 with edge anti-aliasing (4 samples). The contexts of all
    windows share their resources: pyqtgraph compiles its shader programs once, in the first context that draws, and
    uses them also in the window that replaces the first one (``MainWindow._exchange``). Not with ``HERMES_NO_GL``: that
    attribute makes QApplication itself create a context, and the variable keeps the process away from the driver."""
    if not os.environ.get("HERMES_NO_GL"):
        QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    fmt = QSurfaceFormat.defaultFormat()
    fmt.setVersion(2, 1)
    fmt.setSamples(4)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)


def gl_status():
    """(whether to draw with OpenGL, description for the log). Checked once, after QApplication is created."""
    global _gl_status
    if _gl_status is None:
        _gl_status = _check_gl()
    return _gl_status


def _check_gl():
    from PySide6.QtGui import QGuiApplication, QOpenGLContext
    if os.environ.get("HERMES_NO_GL"):
        return False, "HERMES_NO_GL"
    platform = QGuiApplication.platformName() if QGuiApplication.instance() else ""
    if platform in ("", "offscreen", "minimal", "vnc", "linuxfb"):
        return False, f"Qt platform: {platform or '-'}"
    if sys.platform.startswith("linux") and "PYOPENGL_PLATFORM" not in os.environ:
        # PyOpenGL must use the same interface as Qt (EGL under Wayland, GLX under X11).
        os.environ["PYOPENGL_PLATFORM"] = "egl" if platform.startswith("wayland") else "glx"
    try:
        import pyqtgraph.opengl  # noqa: F401
    except Exception as e:   # the package or the OpenGL library is missing
        return False, f"pyqtgraph.opengl: {e}"
    ctx = QOpenGLContext()
    if not ctx.create():
        return False, "OpenGL: no context"
    version = ctx.format().version()
    if not ctx.isOpenGLES() and version < (2, 1):
        return False, f"OpenGL {version[0]}.{version[1]} < 2.1"
    return True, f"OpenGL {version[0]}.{version[1]}"


def use_gl():
    return gl_status()[0]


def make_scene_view(parent=None):
    return GLSceneView(parent) if use_gl() else MplSceneView(parent)


def _blend():
    """Color blending that keeps the buffer opaque (destination alpha = 1); a plain glBlendFunc left
    alpha < 1 in the buffer, and semi-transparent elements came out washed out after window compositing."""
    from OpenGL import GL
    return (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)


def _rgba(color, alpha=1.0):
    c = QColor(color)
    return (c.redF(), c.greenF(), c.blueF(), alpha)


def legend_html(entries, font_pt=9):
    """Scene legend as HTML (symbol in the element's color and a caption)."""
    from html import escape
    symbols = {None: "━━", "o": "●", "X": "✖", "^": "▲", "D": "◆"}
    rows = []
    for label, col, symbol in entries:
        mark = symbols.get(symbol, "●")
        rows.append(f"<tr><td style='color:{col}; padding-right:6px'>{mark}</td>"
                    f"<td style='color:{colors.text}'>{escape(label)}</td></tr>")
    return f"<table style='font-size:{font_pt}pt'>{''.join(rows)}</table>"


def _overlay_label(parent, monospace=False):
    label = QLabel(parent)
    label.setTextFormat(Qt.RichText)
    label.setAttribute(Qt.WA_TransparentForMouseEvents)
    family = "font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 8.5pt;" if monospace else ""
    label.setStyleSheet(f"QLabel {{ background: {colors.label_bg}; color: {colors.text};"
                        f" border: 1px solid {colors.orbit}; border-radius: 5px; padding: 6px; {family} }}")
    label.hide()
    return label


class LegendIcon(QWidget):
    """Sample of a scene element: a line ("- --": solid in the left half, dashed in the right one) or a marker (a
    symbol of ``_symbol_path``), drawn as in the scene (``GLSceneView.paint_overlay``). ``color`` - the line or the
    marker's fill, ``edge`` - its outline. Several colors: the sample is divided between them (an element drawn in the
    color of its leg)."""

    def __init__(self, kind, color, edge=None):
        super().__init__()
        self.kind, self.color, self.edge = kind, color, edge
        self.setFixedSize(30, 18)

    def _brush(self, left, right):
        """The color, or the colors side by side in equal parts between x = left and right."""
        if isinstance(self.color, str):
            return QBrush(QColor(self.color))
        gradient, n = QLinearGradient(left, 0, right, 0), len(self.color)
        for k, c in enumerate(self.color):
            gradient.setColorAt(k / n + (1e-4 if k else 0.0), QColor(c))
            gradient.setColorAt((k + 1) / n, QColor(c))
        return QBrush(gradient)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        middle = QPointF(self.width() / 2, self.height() / 2)
        if self.kind == "- --":
            pen = QPen(self._brush(1, self.width() - 1), 2.0)
            pen.setCapStyle(Qt.FlatCap)
            painter.setPen(pen)
            painter.drawLine(QPointF(1, middle.y()), QPointF(middle.x(), middle.y()))
            pen.setDashPattern([2.0, 1.5])       # [line widths]: two dashes, spaced as far from the solid half
            painter.setPen(pen)
            painter.drawLine(QPointF(middle.x() + 3, middle.y()), QPointF(self.width() - 1, middle.y()))
            return
        painter.translate(middle)
        painter.setPen(QPen(QColor(self.edge or colors.bg), 1.2))
        painter.setBrush(self._brush(-5.5, 5.5))
        painter.drawPath(_symbol_path(self.kind, 5.5))


class SymbolLegend(QFrame):
    """What the lines and symbols of the scene mean: a small half-transparent box in the top left corner of ``surface``
    (the widget the scene is drawn on). It is transparent for the mouse, so rotating, panning and zooming work under
    it; its tooltip (``tip``) is shown by the surface's tooltip event over the box."""

    MARGIN = 8       # [px] from the surface's edges

    def __init__(self, surface):
        super().__init__(surface)
        self.setObjectName("symbolLegend")
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setStyleSheet(f"QFrame#symbolLegend {{ background: {colors.label_bg}; border: 1px solid {colors.orbit};"
                           f" border-radius: 5px; }}"
                           f" QFrame#symbolLegend QWidget {{ background: transparent; color: {colors.text}; }}")
        self.tip = ""
        self.labels = []
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(8, 5, 10, 5)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(1)
        surface.installEventFilter(self)
        self.hide()

    def show_entries(self, entries, tip=""):
        """``entries``: [(LegendIcon arguments, or a text in place of the icon, label)], one per line."""
        self.hide()      # rows added to a visible box would be shown (and counted in its size) only later
        while self._grid.count():
            self._grid.takeAt(0).widget().deleteLater()
        self.tip = tip
        self.labels = []
        for row, (icon, text) in enumerate(entries):
            self.labels.append(QLabel(text))
            mark = QLabel(icon) if isinstance(icon, str) else LegendIcon(*icon)
            self._grid.addWidget(mark, row, 0, Qt.AlignCenter)
            self._grid.addWidget(self.labels[-1], row, 1)
        self.move(self.MARGIN, self.MARGIN)
        self.show()
        self._grid.activate()
        self.adjustSize()
        self.raise_()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.ToolTip and self.isVisible() and self.tip and self.geometry().contains(event.pos()):
            QToolTip.showText(event.globalPos(), self.tip, watched, self.geometry())
            return True
        return super().eventFilter(watched, event)


class _SceneViewBase(QWidget):
    """Common interface of the 3D views: title above the figure, scene, camera, groups that can be hidden.

    Camera: elevation and azimuth as in matplotlib (``view_init``), zoom relative to the whole scene
    (×1: the ±scene.lim box around the center is visible), rotation center in scene units."""

    camera_changed = Signal()
    SMOOTH_ZOOM = False     # wheel zoom animated over a few frames instead of jumping by a whole step
    ZOOM_TICK_MS = 15
    ZOOM_EASE = 0.3         # fraction of the remaining zoom (on a log scale) covered in one frame
    SLIDER_ZOOM_TOL = 0.012  # half a zoom slider step (10^(1/100)) on a log scale

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = None
        self._zoom_target = None        # zoom the wheel animation is heading to (None: no animation)
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setInterval(self.ZOOM_TICK_MS)
        self._zoom_timer.timeout.connect(self._zoom_step)
        self.wheel_needs_ctrl = False   # True: the wheel without Ctrl scrolls the page (e.g. panels in the Legs tab)
        self._elev, self._azim, self._zoom = 90.0, -90.0, 1.0
        self._center = np.zeros(3)
        self._z = 1.0
        self._t = None                  # time-slider time [MJD2000]; None - the whole trajectory
        self._hidden = set()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.title = QLabel("")
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setWordWrap(True)
        self.title.setStyleSheet(f"background: {colors.bg}; color: {colors.text}; font-size: 10.5pt; padding: 6px;")
        self.title.hide()
        layout.addWidget(self.title)

    # --- common ---
    def set_title(self, text):
        self.title.setText(text)
        self.title.setVisible(bool(text))

    def camera(self):
        """(elevation, azimuth, zoom)."""
        return self._elev, self._azim, self._zoom

    @property
    def center(self):
        return self._center

    @property
    def z_stretch(self):
        return self._z

    @property
    def time(self):
        return self._t

    def is_group_visible(self, group):
        return group not in self._hidden

    def set_group_visible(self, group, visible):
        (self._hidden.discard if visible else self._hidden.add)(group)
        self._apply_visibility()

    def set_view(self, elev, azim):
        self._elev, self._azim = float(elev), float(azim)
        self._update_camera()

    def set_zoom(self, zoom):
        self._stop_zoom()
        self._zoom = min(max(float(zoom), ZOOM_MIN), ZOOM_MAX)
        self._update_camera()

    def set_camera(self, elev, azim, zoom):
        self._elev, self._azim = float(elev), float(azim)
        if self._zoom_target is None or abs(math.log(zoom / self._zoom)) > self.SLIDER_ZOOM_TOL:
            # Zoom set from outside (slider, reset) ends the wheel animation; the sliders repeating the
            # current zoom (rounded to a slider step) during the animation, e.g. on an angle change, do not.
            self._stop_zoom()
            self._zoom = min(max(float(zoom), ZOOM_MIN), ZOOM_MAX)
        self._update_camera()

    def _wheel(self, steps):
        if not self.SMOOTH_ZOOM:
            self.set_zoom(self._zoom * 1.15 ** steps)
            self.camera_changed.emit()
            return
        # Successive wheel steps add up to the target, so fast scrolling is not slowed down by the animation.
        base = self._zoom if self._zoom_target is None else self._zoom_target
        self._zoom_target = min(max(base * 1.15 ** steps, ZOOM_MIN), ZOOM_MAX)
        if not self._zoom_timer.isActive():
            self._zoom_timer.start()
        self._zoom_step()

    def _zoom_step(self):
        if self._zoom_target is None:
            self._zoom_timer.stop()
            return
        remaining = math.log(self._zoom_target / self._zoom)
        if abs(remaining) < 1e-3:
            self._zoom = self._zoom_target
            self._stop_zoom()
        else:
            self._zoom *= math.exp(self.ZOOM_EASE * remaining)
        self._update_camera()
        self.camera_changed.emit()

    def _stop_zoom(self):
        self._zoom_target = None
        self._zoom_timer.stop()

    def finish_zoom(self):
        """Jumps to the end of the wheel zoom animation (tests)."""
        if self._zoom_target is not None:
            self._zoom = self._zoom_target
            self._stop_zoom()
            self._update_camera()
            self.camera_changed.emit()

    def set_center(self, point):
        self._center = np.asarray(point, dtype=float)
        self._update_camera()

    def set_z_stretch(self, k):
        self._z = float(k)
        self._apply_z()
        self._update_camera()


# --- OpenGL -----------------------------------------------------------------------

def _dashes(points, on, off):
    """Dashed line as pairs of points (GL "lines" mode): dashes of length ``on`` every ``on + off``. A dash follows
    the line's points inside it (a straight chord from its start to its end would cut the corners of a tight
    turn)."""
    points = np.asarray(points, dtype=float)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.empty((0, 3))
    starts = np.arange(0.0, s[-1], on + off)
    ends = np.minimum(starts + on, s[-1])
    u = np.unique(np.concatenate([s, starts, ends]))          # dash ends and the line's points between them
    mid = 0.5 * (u[:-1] + u[1:])
    inside = np.searchsorted(starts, mid, side="right") - 1
    keep = mid < ends[inside]                                  # pieces within a dash
    pts = np.column_stack([np.interp(u, s, points[:, k]) for k in range(3)])
    out = np.empty((2 * int(keep.sum()), 3))
    out[0::2] = pts[:-1][keep]
    out[1::2] = pts[1:][keep]
    return out


def _cross(r, w=0.28):
    """X sign (a rotated cross) with arms of width 2·w·r."""
    a, b = r, w * r
    plus = [(-b, a), (b, a), (b, b), (a, b), (a, -b), (b, -b), (b, -a), (-b, -a), (-b, -b), (-a, -b), (-a, b),
            (-b, b)]
    c = math.sqrt(0.5)
    return QPolygonF([QPointF(c * (x - y), c * (x + y)) for x, y in plus])


def _symbol_path(symbol, r):
    path = QPainterPath()
    if symbol == "o":
        path.addEllipse(QPointF(0, 0), r, r)
    elif symbol == "X":
        path.addPolygon(_cross(1.2 * r))
    elif symbol == "^":
        path.addPolygon(QPolygonF([QPointF(0, -1.2 * r), QPointF(1.1 * r, 0.75 * r), QPointF(-1.1 * r, 0.75 * r)]))
    elif symbol == "D":
        path.addPolygon(QPolygonF([QPointF(0, -r), QPointF(0.8 * r, 0), QPointF(0, r), QPointF(-0.8 * r, 0)]))
    path.closeSubpath()
    return path


LABEL_ROWS = 4          # rows of the probe's label under its point and over it (place_label)
LABEL_MARGIN = (12.0, 4.0)   # [px] (x, y) from the other labels at which the probe's label returns to a nearer row


def _label_places(x, y, size):
    """Rectangles for a label of the point (x, y), the best first: right and left under it, right and left over it, then
    the same a row farther each time."""
    w, h = size.width(), size.height()
    return [QRectF(x + 6 if right else x - 6 - w, top, w, h)
            for row in range(LABEL_ROWS)
            for top in (y + 6 + row * h, y - 3 - (row + 1) * h)
            for right in (True, False)]


def place_label(x, y, size, others, current=0):
    """(place, rectangle) of a label of the size ``size`` at the point (x, y) that does not cover the rectangles
    ``others``; place - its number in _label_places, ``current`` - the one in the previous frame. The label does not
    jump between two places from frame to frame: it stays where it is as long as it is free there, and returns to a
    nearer row only when a place there is free with LABEL_MARGIN around it (a label of the same point, over it, is
    farther from the first place than that). No free place: it stays."""
    places = _label_places(x, y, size)

    def free(k, margin=(0.0, 0.0)):
        dx, dy = margin
        rect = places[k].adjusted(-dx, -dy, dx, dy)
        return not any(rect.intersects(other) for other in others)

    stays = free(current)
    better = range(current - current % 4 if stays else len(places))       # 4 places in a row
    place = next((k for k in better if free(k, LABEL_MARGIN)), None)
    if place is None:
        place = current if stays else next((k for k in better if free(k)), current)
    return place, places[place]


class GLSceneView(_SceneViewBase):
    """3D scene drawn with OpenGL."""

    FOV = 40          # horizontal field of view [°]; small, so perspective does not distort the orbits
    SMOOTH_ZOOM = True
    LINE_SCALE = 0.8  # OpenGL line width relative to matplotlib width (thinner, smoothed)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.gl = _gl_types()[0](self)
        self.layout().addWidget(self.gl, 1)
        self.legend = _overlay_label(self.gl)
        self.params = _overlay_label(self.gl, monospace=True)
        self.placeholder = QLabel(self.gl)
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setStyleSheet(f"color: {colors.muted}; font-size: 13pt; background: transparent;")
        self.placeholder.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._items = []          # [(GL item, group)]
        self._overlay, self._lines, self._time_hidden = [], [], set()   # QPainter overlay, lines with times
        self._focus_label = None
        self._probe_place = 0       # place of the probe's label in the last frame (place_label)
        self.gl.resized.connect(self._place_overlays)
        self.symbols = SymbolLegend(self.gl)     # shown by the views that need it (symbols.show_entries)

    # --- scene ---
    def clear(self, text=""):
        self.scene = None
        for item, _ in self._items:
            self.gl.removeItem(item)
        self._items, self._lines, self._overlay, self._focus_label = [], [], [], None
        self._probe_place = 0
        self._time_hidden = set()
        self.legend.hide()
        self.params.hide()
        self.symbols.hide()
        self.set_title("")
        self.placeholder.setText(text)
        self.placeholder.show()
        self._place_overlays()
        self.gl.update()

    def show_scene(self, scene, title="", legend=False, parameters=None):
        import pyqtgraph.opengl as gl
        self.clear()
        self.placeholder.hide()
        self.scene = scene
        self._t = None
        self.set_title(title)
        self._dash = scene.lim * 0.018
        for it in scene.items:
            if isinstance(it, Line):
                item = self._add_line(gl, it.points, it.color, it.width, it.style, it.group)
                if item is not None and it.times is not None:
                    self._lines.append((item, it))
            elif isinstance(it, Arrow):
                origin, tip = np.asarray(it.origin, float), np.asarray(it.origin, float) + np.asarray(it.vec, float)
                self._add_line(gl, np.array([origin, tip]), it.color, it.width, it.style, it.group)
                self._overlay.append(it)
            elif isinstance(it, Sphere):
                self._add_sphere(gl, it)
            elif isinstance(it, (Marker, Text, Mover)):
                self._overlay.append(it)
            elif not isinstance(it, LegendEntry):
                raise TypeError(it)
        if legend:
            self.legend.setText(legend_html(scene.legend()))
            self.legend.adjustSize()
        if parameters:
            from html import escape
            self.params.setText("<pre style='margin:0'>" + escape(parameters) + "</pre>")
            self.params.adjustSize()
        self._legend_on, self._params_on = bool(legend), bool(parameters)
        self._apply_z()
        self._apply_visibility()
        self._place_overlays()
        self._update_camera()

    def set_time(self, t):
        """Trajectory drawn up to time t, planets and probe at time t (None: the whole trajectory)."""
        self._t = t
        self._time_hidden = set()
        for item, line in self._lines:
            pts = cut_line(line.points, line.times, t)
            if pts is None or len(pts) < 2:
                self._time_hidden.add(id(item))
                continue
            pos, mode = self._line_pos(pts, line.style)
            if len(pos) < 2:
                self._time_hidden.add(id(item))
                continue
            item.setData(pos=pos, mode=mode)
        self._apply_visibility()

    def _line_pos(self, points, style):
        points = np.asarray(points, dtype=float)
        if style == "-":
            return points, "line_strip"
        on, off = (0.55 * self._dash, 0.35 * self._dash) if style == "--" else (0.3 * self._dash, 0.6 * self._dash)
        return _dashes(points, on, off), "lines"

    def _add_line(self, gl, points, color, width, style, group):
        pos, mode = self._line_pos(points, style)
        if len(pos) < 2:
            return None
        from OpenGL import GL
        # Smoothed lines with the LEQUAL depth test: with LESS the overlapping ends of adjacent
        # segments rejected each other and the line looked dotted.
        item = gl.GLLinePlotItem(pos=pos, color=_rgba(color), width=max(1.0, width * self.LINE_SCALE),
                                 antialias=True, mode=mode,
                                 glOptions={GL.GL_DEPTH_TEST: True, GL.GL_BLEND: True, GL.GL_CULL_FACE: False,
                                            "glBlendFuncSeparate": _blend(),
                                            "glDepthFunc": (GL.GL_LEQUAL,)})
        self._add(item, group)
        return item

    LIGHT = np.array([0.5, -0.6, 0.62]) / np.linalg.norm([0.5, -0.6, 0.62])   # sphere lighting (constant)

    def _add_sphere(self, gl, sphere):
        from OpenGL import GL
        md = gl.MeshData.sphere(rows=32, cols=64, radius=sphere.radius)
        # Shading in vertex colors: pyqtgraph shaders ignore the mesh color.
        normals = md.vertexes() / sphere.radius
        light = 0.35 + 0.65 * np.clip(normals @ self.LIGHT, 0.0, 1.0)
        base = np.array(_rgba(sphere.color)[:3])
        md.setVertexColors(np.c_[np.clip(base[None] * light[:, None] * 1.25, 0, 1),
                                 np.full(len(normals), min(1.0, sphere.alpha * 1.6))])
        item = _gl_types()[1](meshdata=md, shader=None, smooth=True,
                              glOptions={GL.GL_DEPTH_TEST: True, GL.GL_BLEND: True, GL.GL_CULL_FACE: False,
                                         "glBlendFuncSeparate": _blend(), "glDepthMask": (GL.GL_FALSE,)})
        item.setDepthValue(10)   # after the lines: lines behind the planet show through it
        self._add(item, None)

    def _add(self, item, group):
        self.gl.addItem(item)
        self._items.append((item, group))

    # --- camera and visibility ---
    def _update_camera(self):
        o = self.gl.opts
        from PySide6.QtGui import QVector3D
        c = self._center
        o["center"] = QVector3D(float(c[0]), float(c[1]), float(c[2] * self._z))
        o["elevation"], o["azimuth"], o["fov"] = self._elev, self._azim, self.FOV
        self.gl.update()

    def fit_distance(self):
        """Camera distance at which, at ×1, ±lim around the center fits in the shorter side of the window
        (horizontal field of view FOV)."""
        lim = self.scene.lim if self.scene is not None else 1.0
        w, h = max(self.gl.width(), 1), max(self.gl.height(), 1)
        return lim / (math.tan(math.radians(self.FOV) / 2) * min(1.0, h / w))

    def _apply_visibility(self):
        for item, group in self._items:
            item.setVisible(group not in self._hidden and id(item) not in self._time_hidden)
        self.legend.setVisible(getattr(self, "_legend_on", False) and LEGEND_GROUP not in self._hidden)
        self.params.setVisible(getattr(self, "_params_on", False) and PARAMS_GROUP not in self._hidden)
        self.gl.update()

    def _apply_z(self):
        for item, _ in self._items:
            item.resetTransform()
            if self._z != 1.0:
                item.scale(1.0, 1.0, self._z)

    def set_focus_label(self, pos, text):
        """Bold label of the chosen view center (None: no label)."""
        self._focus_label = None if pos is None else Text(np.asarray(pos, float), "  " + text, colors.text, bold=True)
        self.gl.update()

    def _place_overlays(self):
        w, h = self.gl.width(), self.gl.height()
        self.placeholder.setGeometry(0, 0, w, h)
        self.legend.move(8, 8)
        self.params.move(8, max(8, h - self.params.height() - 8))

    # --- mouse (events from the GL widget) ---
    def _orbit(self, dx, dy):
        self._azim = (self._azim - dx * 0.5 + 180) % 360 - 180
        self._elev = min(max(self._elev + dy * 0.5, -90.0), 90.0)
        self._update_camera()
        self.camera_changed.emit()

    def _pan(self, dx, dy):
        # Shift in the screen plane by as much as the mouse moved.
        scale = 2 * self.gl.opts["distance"] * math.tan(math.radians(self.FOV) / 2) / max(self.gl.width(), 1)
        e, a = math.radians(self._elev), math.radians(self._azim)
        right = np.array([-math.sin(a), math.cos(a), 0.0])
        up = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
        move = scale * (-dx * right + dy * up)
        self._center = self._center + move * np.array([1.0, 1.0, 1.0 / self._z])
        self._update_camera()
        self.camera_changed.emit()

    # --- QPainter overlay ---
    def _project(self, points):
        """Screen positions [pixels] and a mask of points in front of the camera."""
        w, h = self.gl.width(), self.gl.height()
        m = self.gl.projectionMatrix((0, 0, w, h), (0, 0, w, h)) * self.gl.viewMatrix()
        M = np.array(m.data(), dtype=float).reshape(4, 4).T
        p = np.asarray(points, dtype=float).reshape(-1, 3) * np.array([1.0, 1.0, self._z])
        clip = np.c_[p, np.ones(len(p))] @ M.T
        wc = clip[:, 3]
        ok = wc > 1e-12
        wc = np.where(ok, wc, 1.0)
        x = (clip[:, 0] / wc + 1) * 0.5 * w
        y = (1 - clip[:, 1] / wc) * 0.5 * h
        return np.c_[x, y], ok

    def _overlay_now(self):
        """[(kind, position, item)] to draw at the current slider time."""
        t, out = self._t, []
        for it in self._overlay:
            if it.group in self._hidden:
                continue
            if isinstance(it, Mover):
                out.append(("mover", it.at(it.times[-1] if t is None else t), it))
            elif not visible_at(it, t):
                continue
            elif isinstance(it, Arrow):
                out.append(("arrow", np.asarray(it.origin, float) + np.asarray(it.vec, float), it))
            else:
                out.append(("marker" if isinstance(it, Marker) else "text", np.asarray(it.pos, float), it))
        if self._focus_label is not None:
            out.append(("text", self._focus_label.pos, self._focus_label))
        return out

    def paint_overlay(self, painter):
        draw = self._overlay_now()
        if not draw:
            return
        painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        font = QFont(self.font())
        font.setPointSizeF(9.5)
        bold = QFont(font)
        bold.setBold(True)
        anchors, ok = self._project([pos for _, pos, _ in draw])
        labels = []             # rectangles of the drawn labels

        def text_at(x, y, text, color, is_bold):
            f = bold if is_bold else font
            painter.setFont(f)
            painter.setPen(QColor(color))
            lines = text.split("\n")
            metrics = QFontMetricsF(f)
            step = metrics.lineSpacing()
            for n, line in enumerate(lines):
                painter.drawText(QPointF(x + 3, y - 3 + (n - len(lines) + 1) * step), line)
            top = y - 3 - (len(lines) - 1) * step - metrics.ascent()
            labels.append(QRectF(x + 3, top, max(metrics.horizontalAdvance(line) for line in lines),
                                 y - 3 + metrics.descent() - top))

        def probe_label(x, y, name, color):
            """Where it covers no other label (at a planet it is under the planet's name)."""
            metrics = QFontMetricsF(font)
            size = QSizeF(metrics.horizontalAdvance(name), metrics.height())
            self._probe_place, rect = place_label(x, y, size, labels, self._probe_place)
            painter.setFont(font)
            painter.setPen(QColor(color))
            painter.drawText(QPointF(rect.left(), rect.top() + metrics.ascent()), name)

        def symbol_at(x, y, symbol, color, size, edge):
            painter.save()
            painter.translate(x, y)
            painter.setPen(QPen(QColor(edge or colors.bg), 1.2))
            painter.setBrush(QColor(color))
            painter.drawPath(_symbol_path(symbol, 0.55 * math.sqrt(size)))
            painter.restore()

        probe = None
        for kind in ("arrow", "marker", "mover", "text"):     # labels on top of the markers
            for (k_, pos, it), (x, y), visible in zip(draw, anchors, ok):
                if k_ != kind or not visible:
                    continue
                if kind == "arrow":
                    base = self._project([pos - np.asarray(it.vec, float) * it.head])[0][0]
                    self._paint_head(painter, QPointF(x, y), QPointF(*base), it.color)
                elif kind == "marker":
                    symbol_at(x, y, it.symbol, it.color, it.size, it.edge)
                elif kind == "mover":
                    symbol_at(x, y, "o", it.color, it.size, colors.bg)
                    if it is self.scene.probe:
                        probe = (x, y, it.name, it.color)
                    else:
                        text_at(x + 3, y, it.name, it.color, False)
                else:
                    text_at(x, y, it.text, it.color, it.bold)
        if probe is not None:
            probe_label(*probe)       # last: around the other labels

    @staticmethod
    def _paint_head(painter, tip, base, color):
        d = tip - base
        length = math.hypot(d.x(), d.y())
        if length < 1e-6:
            return
        length_px = min(max(length, 7.0), 14.0)
        ux, uy = d.x() / length, d.y() / length
        b = QPointF(tip.x() - ux * length_px, tip.y() - uy * length_px)
        n = QPointF(-uy * length_px * 0.45, ux * length_px * 0.45)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(color))
        painter.drawPolygon(QPolygonF([tip, b + n, b - n]))


def _gl_classes():
    import pyqtgraph.opengl as gl

    class GLWidget(gl.GLViewWidget):
        resized = Signal()

        def __init__(self, owner):
            super().__init__()
            self.owner = owner
            self.setBackgroundColor(QColor(colors.bg))
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self._last = None

        def paintGL(self):
            self.opts["distance"] = self.owner.fit_distance() / self.owner._zoom
            super().paintGL()
            painter = QPainter(self)
            try:
                self.owner.paint_overlay(painter)
            finally:
                painter.end()

        def resizeEvent(self, ev):
            super().resizeEvent(ev)
            self.resized.emit()

        def mousePressEvent(self, ev):
            self._last = ev.position()

        def mouseMoveEvent(self, ev):
            pos = ev.position()
            if self._last is None:
                self._last = pos
            d = pos - self._last
            self._last = pos
            if ev.buttons() & Qt.LeftButton:
                self.owner._orbit(d.x(), d.y())
            elif ev.buttons() & (Qt.RightButton | Qt.MiddleButton):
                self.owner._pan(d.x(), d.y())

        def mouseReleaseEvent(self, ev):
            self._last = None

        def wheelEvent(self, ev):
            if self.owner.wheel_needs_ctrl and not ev.modifiers() & Qt.ControlModifier:
                ev.ignore()   # scroll the page with the panels
                return
            delta = ev.angleDelta().y() or ev.angleDelta().x()
            self.owner._wheel(delta / 120)

        def contextMenuEvent(self, ev):
            ev.accept()   # the right button pans the view, no menu

    class TranslucentMesh(gl.GLMeshItem):
        """Semi-transparent sphere without depth writes; after drawing it restores depth writing (otherwise
        the next frame would not clear the depth buffer)."""

        def paint(self):
            from OpenGL import GL
            try:
                super().paint()
            finally:
                GL.glDepthMask(GL.GL_TRUE)

    return GLWidget, TranslucentMesh


_GL_TYPES = None


def _gl_types():
    """(widget class, semi-transparent mesh class) - pyqtgraph.opengl is imported only at the first
    OpenGL view (after checking that OpenGL works)."""
    global _GL_TYPES
    if _GL_TYPES is None:
        _GL_TYPES = _gl_classes()
    return _GL_TYPES


# --- matplotlib (fallback) ---------------------------------------------------------

class MplSceneView(_SceneViewBase):
    """The same scene drawn with matplotlib (slower, without OpenGL)."""

    SCENE_ZOOM = 1.6   # as before: the scene enlarged within the axes box

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.fig = Figure(facecolor=colors.bg)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setStyleSheet(f"background: {colors.bg};")
        self.layout().addWidget(self.canvas, 1)
        self.symbols = SymbolLegend(self.canvas)
        self.ax = None
        self._groups = {}
        self._focus_artist = None
        self._focus = None
        self._shown = (False, None)
        self.canvas.mpl_connect("button_release_event", lambda _: self._sync())
        self.canvas.mpl_connect("scroll_event", self._scroll)

    def clear(self, text=""):
        self.scene, self.ax, self._groups, self._focus_artist, self._focus = None, None, {}, None, None
        self.set_title("")
        self.symbols.hide()
        self.fig.clear()
        self.fig.text(0.5, 0.5, text, ha="center", va="center", color=colors.muted, fontsize=13)
        self.canvas.draw_idle()

    def show_scene(self, scene, title="", legend=False, parameters=None):
        self.scene = scene
        self._t = None
        self._shown = (legend, parameters)
        self.set_title(title)
        self._render()

    def set_time(self, t):
        # Without OpenGL: redraw the whole figure (slower, but the same result).
        self._t = t
        self._render()

    def _render(self):
        from hermes.report.plots import render_mpl
        scene, (legend, parameters) = self.scene, self._shown
        self.fig.clear()
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d")
        self._groups = render_mpl(self.ax, scene_at(scene, self._t), label_size=11)
        self.ax.set_box_aspect((1, 1, 1), zoom=self.SCENE_ZOOM)
        self._focus_artist = None
        if self._focus is not None:
            pos, text = self._focus
            self._focus_artist = self.ax.text(*pos, f"  {text}", color=colors.text, fontsize=11, fontweight="bold",
                                              zorder=20)
        if legend:
            self._groups[LEGEND_GROUP] = [self.ax.legend(loc="upper left", fontsize=9, facecolor=colors.panel,
                                                         edgecolor=colors.orbit, labelcolor=colors.text)]
        if parameters:
            self._groups[PARAMS_GROUP] = [self.fig.text(
                0.01, 0.02, parameters, color=colors.text, fontsize=9, va="bottom", family="monospace",
                bbox=dict(boxstyle="round,pad=0.6", facecolor=colors.panel, edgecolor=colors.orbit, alpha=0.92))]
        self._apply_visibility()
        self._update_camera()

    def set_focus_label(self, pos, text):
        if self._focus_artist is not None:
            self._focus_artist.remove()
            self._focus_artist = None
        self._focus = None if pos is None else (np.asarray(pos, float), text)
        if self._focus is not None and self.ax is not None:
            self._focus_artist = self.ax.text(*pos, f"  {text}", color=colors.text, fontsize=11, fontweight="bold",
                                              zorder=20)
        self.canvas.draw_idle()

    def _update_camera(self):
        if self.ax is None:
            return
        self.ax.view_init(self._elev, self._azim)
        c, lim = self._center, self.scene.lim / self._zoom
        self.ax.set_xlim(c[0] - lim, c[0] + lim)
        self.ax.set_ylim(c[1] - lim, c[1] + lim)
        self.ax.set_zlim(c[2] - lim / self._z, c[2] + lim / self._z)
        self.canvas.draw_idle()

    def _apply_visibility(self):
        for group, artists in self._groups.items():
            for artist in artists:
                artist.set_visible(group not in self._hidden)
        self.canvas.draw_idle()

    def _apply_z(self):
        pass   # z-axis stretch via the axis limits (_update_camera)

    def _sync(self):
        if self.ax is None:
            return
        self._elev, self._azim = float(self.ax.elev), float((self.ax.azim + 180) % 360 - 180)
        self.camera_changed.emit()

    def _scroll(self, event):
        if self.ax is None or (self.wheel_needs_ctrl and event.key != "control"):
            return
        self._wheel(1 if event.button == "up" else -1)
