"""Legs tab: one 3D panel per leg."""

from html import escape

from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from hermes.report.palette import colors
from hermes.report.plots import leg_panels, legs_figure, title
from hermes.report.scene3d import trajectory_scene
from hermes.gui import gl3d, theme
from hermes.gui.views.common import figure_canvas, plot_placeholder
from hermes.i18n import tr


class LegsView(QScrollArea):
    """Each leg on its own panel (like legs.png): top-down view, rotatable like the 3D trajectory."""

    PANEL_HEIGHT = 420

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.gl = gl3d.use_gl()
        if not self.gl:   # without OpenGL: a single matplotlib figure like the panels of legs.png, under the header
            self.fig = Figure(facecolor=colors.bg)
            self.canvas = figure_canvas(self.fig)
            page = QWidget()
            page.setStyleSheet(f"background: {colors.bg};")
            self._page = QVBoxLayout(page)
            self._page.addWidget(self.canvas)
            self.setWidget(page)
            self.head = None
        self.panels = []   # 3D panel views (OpenGL)
        self.clear(tr("common.no_trajectory"))

    def clear(self, text):
        if not self.gl:
            self._drop_head()
            plot_placeholder(self.fig, text)
            self.canvas.setMinimumHeight(300)
            self.canvas.draw_idle()
            return
        self.panels = []
        label = QLabel(text)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet(f"color: {colors.muted}; font-size: 13pt; background: {colors.bg};")
        self.setWidget(label)

    def show_trajectory(self, udp, traj, scene=None):
        if not self.gl:
            self.fig.clear()
            rows = (len(traj.legs) + 1 + 2) // 3
            self.canvas.setMinimumHeight(500 * rows)
            legs_figure(udp, traj, fig=self.fig, nb=scene)
            self._drop_head()
            self.head = self._build_head(udp, traj, scene)
            self._page.insertWidget(0, self.head)
            self.canvas.draw_idle()
            return

        def b(text):
            return f"<b>{escape(str(text))}</b>"

        page = QWidget()
        page.setStyleSheet(f"background: {colors.bg};")
        outer = QVBoxLayout(page)
        outer.addWidget(self._build_head(udp, traj, scene))
        grid = QGridLayout()
        outer.addLayout(grid)
        panels = leg_panels(udp, traj, scene, b=b)
        self.panels = []
        for k in range(len(panels) + 1):
            box = QWidget()
            col = QVBoxLayout(box)
            col.setContentsMargins(2, 2, 2, 2)
            if k < len(panels):
                head, lines, color = panels[k]
                text = f"<b>{escape(head)}</b><br>" + "<br>".join(lines)
                plot_scene = trajectory_scene(udp, traj, leg_ids=[k], nb=scene)
            else:
                text, color = b(tr("common.whole_trajectory")), colors.text
                plot_scene = trajectory_scene(udp, traj, nb=scene)
            label = QLabel(f"<div style='color:{color}'>{text}</div>")
            label.setTextFormat(Qt.RichText)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            label.setStyleSheet("font-size: 9pt;")
            col.addWidget(label)
            view = gl3d.make_scene_view()
            view.wheel_needs_ctrl = True   # the wheel scrolls the page; Ctrl + wheel zooms the panel
            view.setMinimumHeight(self.PANEL_HEIGHT)
            view.show_scene(plot_scene)
            # The leg panel is zoomed to that leg (at the scale of the whole mission, short legs are small).
            extent = plot_scene.extent(f"leg{k}") if k < len(panels) else 0.0
            view.set_camera(90, -90, max(1.0, plot_scene.lim / (1.1 * extent)) if extent > 0 else 1.0)
            col.addWidget(view, 1)
            grid.addWidget(box, k // 3, k % 3)
            self.panels.append(view)
        hint = QLabel(tr("view.left_mouse_button_rotate_right"))
        theme.hint(hint)
        outer.addWidget(hint)
        self.setWidget(page)

    def _build_head(self, udp, traj, scene):
        """The header above the panels: the mission and date / Δv lines, and the legend box in the top left corner
        with what the orbit values of the panels are (plots._orbit_line: the n-body ones have no million km). The
        header is centred in the width right of the box."""
        head = QWidget()
        row = QHBoxLayout(head)
        self.legend = gl3d.SymbolLegend(head)
        self.legend.show_entries([("pe, ap", tr("view.legs_legend_au" if scene is not None else
                                                "view.legs_legend_au_mkm")),
                                  ("i", tr("view.legs_legend_i"))], tr("view.events_sun_tip"))
        header = QLabel(escape(title(udp, traj, legend=False, nb=scene)).replace("\n", "<br>"))
        header.setTextFormat(Qt.RichText)
        header.setAlignment(Qt.AlignCenter)
        header.setWordWrap(True)
        header.setStyleSheet(f"color: {colors.text}; font-size: 10.5pt; padding: 4px;")
        row.setContentsMargins(self.legend.width() + self.legend.MARGIN, 0, 0, 0)
        row.addWidget(header)
        head.setMinimumHeight(self.legend.height() + 2 * self.legend.MARGIN)
        return head

    def _drop_head(self):
        """Without OpenGL: removes the header of the previous trajectory."""
        if self.head is not None:
            self.head.hide()
            self.head.deleteLater()
            self.head = None
