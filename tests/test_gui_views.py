"""Window views (hermes.gui.views, gl3d): 3D scenes, sliders, legs, progress."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from hermes.mission.config import MissionConfig, list_presets


@pytest.fixture(params=["mpl", "gl"])
def backend(request, app, monkeypatch):
    """3D views on both backends: matplotlib (fallback) and OpenGL. Without a display (offscreen) OpenGL does
    not draw, but the camera, groups and label projection work the same."""
    from hermes.gui import gl3d
    monkeypatch.setattr(gl3d, "_gl_status", (request.param == "gl", "test"))
    return request.param


def test_departure_view_sliders(backend):
    import math
    from hermes.conic.model import Mga1dsm
    from hermes.gui import gl3d
    from hermes.gui.views import DepartureView
    import json
    from pathlib import Path
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    view = DepartureView()
    assert isinstance(view.plot, gl3d.GLSceneView if backend == "gl" else gl3d.MplSceneView)
    view.show_trajectory(udp, udp.trajectory(ref["x"]))
    assert "IMPULS UCIECZKI" in view.burn_box.text() and view.burn_box.isVisible() is not None

    elev, azim, zoom = (view.sliders[k][0] for k in ("elev", "azim", "zoom"))
    elev.setValue(30)
    azim.setValue(45)
    assert view.plot.camera()[:2] == (30, 45)
    zoom.setValue(30)  # log scale: 10^0.3 ≈ 2× closer
    assert view.plot.camera()[2] == pytest.approx(10 ** 0.3)
    assert view.sliders["zoom"][1].text() == "×2"
    if backend == "mpl":
        assert view.plot.ax.elev == 30 and view.plot.ax.azim == 45
        assert view.plot.ax.get_xlim()[1] == pytest.approx(view.plot.scene.lim / 10 ** 0.3)
    view.btn_pole.click()  # the button also sets the sliders
    assert elev.value() == 90 and azim.value() == -90
    # Mouse-wheel zoom: the slider follows the camera.
    view.plot.set_zoom(4.0)
    view.plot.camera_changed.emit()
    assert zoom.value() == round(100 * math.log10(4.0))
    # Hiding labels: an unchecked group disappears and stays hidden after redrawing.
    assert {"common.burn", "common.angle_prograde", "AN/DN", "common.directions", "common.n_pole"} <= set(view.plot.scene.groups())
    view.label_checks["common.burn"].setChecked(False)
    view.label_checks["view.legend"].setChecked(False)
    assert not view.plot.is_group_visible("common.burn") and not view.plot.is_group_visible("view.legend")
    assert view.plot.is_group_visible("AN/DN")
    if backend == "mpl":
        groups = view.plot._groups
        assert not any(a.get_visible() for a in groups["common.burn"] + groups["view.legend"])
        assert all(a.get_visible() for a in groups["AN/DN"])
    else:
        assert view.plot.legend.isHidden() and not view.plot.params.isHidden()
    view.show_trajectory(udp, udp.trajectory(ref["x"]))
    assert not view.plot.is_group_visible("common.burn")
    view.label_checks["common.burn"].setChecked(True)
    assert view.plot.is_group_visible("common.burn")


def test_gl_dashes_follow_line():
    """A dash over a corner of the line follows it through the corner instead of cutting it with a chord (a
    dashed trajectory drawn with sharp polygon corners at a close perihelion)."""
    import numpy as np
    from hermes.gui.gl3d import _dashes
    pts = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0]])
    pairs = _dashes(pts, 0.5, 0.25)            # dashes [0, 0.5], [0.75, 1.25], [1.5, 2]
    assert len(pairs) == 8
    assert pairs[2:6] == pytest.approx(np.array([[0.75, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0.25, 0]]))
    assert pairs[-1] == pytest.approx([1.0, 1.0, 0])


def test_gl_projection_and_mouse(backend):
    """Label projection (QPainter overlay) and mouse handling in the OpenGL view."""
    if backend != "gl":
        pytest.skip("tylko OpenGL")
    import numpy as np
    from hermes.report.scene3d import Line, Scene, Text
    from hermes.gui import gl3d
    view = gl3d.GLSceneView()
    view.resize(400, 300)
    view.gl.resize(400, 300)
    scene = Scene(lim=2.0)
    scene.add(Line(np.array([[-1.0, 0, 0], [1.0, 0, 0]]), "#ffffff"), Text(np.array([1.0, 0, 0]), "x", "#ffffff"))
    view.show_scene(scene)
    view.set_camera(90, -90, 1.0)
    view.set_center(np.array([1.0, 0.5, 0.0]))
    view.gl.opts["distance"] = view.fit_distance()
    (xy, ok) = view._project([[1.0, 0.5, 0.0], [1.0, 1.0, 0.0], [2.0, 0.5, 0.0]])
    assert ok.all()
    assert xy[0] == pytest.approx([200, 150], abs=1e-6)      # view center at the window center
    assert xy[1][1] < 150 and xy[1][0] == pytest.approx(200)  # +y up the screen (top view)
    assert xy[2][0] > 200                                     # +x to the right
    # ±lim fits within the shorter side of the window at ×1.
    top = view._project([[1.0, 0.5 + scene.lim, 0.0]])[0][0]
    assert top[1] == pytest.approx(0.0, abs=1e-6)
    view._orbit(20, 0)                                        # left button: rotation (azimuth)
    assert view.camera()[1] == pytest.approx(-100)
    view.set_camera(90, -90, 1.0)
    view.gl.opts["distance"] = view.fit_distance()
    view._pan(-40, 0)                                         # right button: pan to the right
    assert view.center[0] > 1.0 and view.center[1] == pytest.approx(0.5)
    view.set_z_stretch(5.0)
    assert view.center[2] == 0.0 and view.gl.opts["center"].z() == 0.0


def test_legs_view_panels(backend):
    import json
    from pathlib import Path
    from hermes.conic.model import Mga1dsm
    from hermes.gui.views import LegsView
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    traj = udp.trajectory(ref["x"])
    view = LegsView()
    view.show_trajectory(udp, traj)
    if backend == "gl":
        assert len(view.panels) == len(traj.legs) + 1
        assert all(p.scene is not None and p.wheel_needs_ctrl for p in view.panels)
        assert view.panels[0].scene.groups() == ["orbits", "leg0"]
        for k, panel in enumerate(view.panels[:-1]):   # panel zoomed to its leg, no less than ×1
            expected = max(1.0, panel.scene.lim / (1.1 * panel.scene.extent(f"leg{k}")))
            assert panel.camera()[2] == pytest.approx(min(expected, 2000))
        assert view.panels[-1].camera()[2] == 1
    else:
        assert len(view.fig.axes) == len(traj.legs) + 1
    view.clear("x")
    assert view.panels == []


def test_trajectory_view_sliders_and_focus(backend):
    import json
    from pathlib import Path
    import numpy as np
    import pykep as pk
    from hermes.conic.model import Mga1dsm
    from hermes.gui.views import TrajectoryView
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    traj = udp.trajectory(ref["x"])
    view = TrajectoryView()
    view.show_trajectory(udp, traj)
    plot = view.plot
    elev, azim, zoom = (view.controls.sliders[k][0] for k in ("elev", "azim", "zoom"))
    elev.setValue(20)
    azim.setValue(-30)
    assert plot.camera()[:2] == (20, -30)
    zoom.setValue(zoom.maximum())
    assert view.controls.zoom == pytest.approx(2000, rel=0.01) and plot.camera()[2] == pytest.approx(2000, rel=0.01)
    if backend == "mpl":
        assert plot.ax.elev == 20 and plot.ax.azim == -30
        assert plot.ax.get_xlim()[1] == pytest.approx(plot.scene.lim / view.controls.zoom)

    names = [view.focus.itemText(k) for k in range(view.focus.count())]
    assert names[0] == "Słońce" and names[1] == "sonda (podąża w czasie)" and names[2] == "start: Ziemia"
    k = names.index("przelot 1: Wenus (PE)")
    zoom.setValue(170)  # ~×50
    zoom_before = zoom.value()
    view.focus.setCurrentIndex(k)
    center = traj.legs[1].r_start / pk.AU
    assert zoom.value() == zoom_before and elev.value() == 20  # changing the center does not change the zoom
    assert plot.center == pytest.approx(center)
    if backend == "mpl":
        assert np.mean(plot.ax.get_xlim()) == pytest.approx(center[0])
        assert np.mean(plot.ax.get_ylim()) == pytest.approx(center[1])
        assert np.mean(plot.ax.get_zlim()) == pytest.approx(center[2])
    view.btn_top.click()
    assert elev.value() == 90 and plot.center == pytest.approx(center)
    assert view.btn_z.text() == "Oś z: ×1" and not view.btn_z.isChecked()
    view.btn_z.click()                      # stretching the z axis does not shift the center
    assert plot.z_stretch == 3.0 and plot.center == pytest.approx(center)
    assert view.btn_z.text() == "Oś z: ×3" and view.btn_z.isChecked()      # the button shows the current scale
    view.btn_z.click()
    assert plot.z_stretch == 1.0 and view.btn_z.text() == "Oś z: ×1" and not view.btn_z.isChecked()
    view.focus.setCurrentIndex(0)
    assert zoom.value() == zoom_before and plot.center == pytest.approx(np.zeros(3))
    # Leg toggles hide scene groups.
    view._checks[view._keys.index("leg0")].setChecked(False)
    assert not plot.is_group_visible("leg0") and plot.is_group_visible("orbits")


def test_progress_line_change():
    """Optimization log: one line per finished phase with the change in the best Δv since the phase began, the
    phase's and the total computation time; none while a phase runs."""
    from hermes.conic.optimize import Progress
    from hermes.report.labels import progress_line
    search = Progress("search", 42.0, 9000.0, 12, 12, phase_finished=True, phase_elapsed=42.0)
    assert progress_line(search) == ("search: 12/12 starts, best Δv 9.000 km/s   search time 42 s"
                                     "   total time 42 s")
    hops = Progress("hops", 185.0, 8750.0, 30, 48, phase_finished=True, stopped=True, prev_best_dv=9000.0,
                    phase_elapsed=143.0)
    assert progress_line(hops) == ("hops: 30/48, best Δv 8.750 km/s (-0.250 vs the search)   hop time 2 min 23 s"
                                   "   total time 3 min 05 s")
    end = Progress("end", 200.0, 8700.0, 4, 4, phase_finished=True, prev_best_dv=8750.0, phase_elapsed=15.0)
    assert progress_line(end) == ("after polishing: Δv 8.700 km/s (-0.050 vs before polishing)   polishing time 15 s"
                                  "   total time 3 min 20 s")
    assert progress_line(Progress("hops", 100.0, 8800.0, 3, 48, prev_best_dv=9000.0)) is None


def test_progress_view_phases(app):
    """The patched-conics page: X axis in computation units completed (cumulated over the phases), the random
    population's Δv (not found yet) not drawn, the first found point kept, a mark where the hop stage and polishing
    begin, status by phase (with the time)."""
    from hermes.conic.optimize import Progress
    from hermes.gui.views import ProgressView
    view = ProgressView()
    view.reset()
    view.add(Progress("search", 0.5, 1e7, 0, 6, found=False))
    assert view.conic.times == [] and view.status.text().startswith("Search:  starts 0/6,")
    view.add(Progress("search", 1.0, 9000.0, 1, 6))
    view.add(Progress("search", 2.0, 8000.0, 6, 6, phase_finished=True, phase_elapsed=2.0))
    view.add(Progress("hops", 3.0, 7900.0, 8, 8, phase_finished=True, prev_best_dv=8000.0, phase_elapsed=1.0))
    view.add(Progress("polishing", 3.5, 7900.0, 1, 2, prev_best_dv=7900.0))
    assert view.status.text() == "Polishing:  candidates 1/2,  best Δv 7.900 km/s,  4 s"
    view.add(Progress("end", 4.0, 7800.0, 2, 2, phase_finished=True, prev_best_dv=7900.0, phase_elapsed=1.0))
    assert view.conic.times == [1, 6, 14, 15, 16]
    assert list(view.conic.line.get_xdata()) == view.conic.times     # the first point stays
    assert view.conic.marks == [6, 14]
    assert [t.get_text() for t in view.conic.ax.texts] == ["hops", "polishing"]
    assert view.conic.ax.get_xlim() == (0, 16)
    assert view.conic.ax.get_xlabel().startswith("computation units")
    assert view.conic.line.get_ydata()[0] == 9000.0           # Δv plotted in m/s
    assert view.status.text() == "Finished:  best Δv 7.800 km/s,  4 s"
    assert len(view.log.toPlainText().splitlines()) == 3
    view.reset()
    assert view.conic.marks == [] and len(view.conic.ax.texts) == 0


def test_progress_view_cumulative_units(app):
    """X = units completed in earlier phases + done: repeated reports add no point, a stopped phase counts what it
    completed, X never goes back; a new optimization (reset, or a search report after a later phase) starts at 0."""
    from hermes.conic.optimize import Progress
    from hermes.gui.views import ProgressView
    view = ProgressView()
    reports = [
        Progress("search", 1.0, 9000.0, 1, 4),
        Progress("search", 1.5, 9000.0, 1, 4),               # a timed report without a new result
        Progress("search", 2.0, 8500.0, 4, 4, phase_finished=True, next_phase="growth"),
        Progress("growth", 3.0, 8500.0, 0, 3),
        Progress("growth", 4.0, 8500.0, 2, 3),
        Progress("growth", 5.0, 8200.0, 3, 3, phase_finished=True, prev_best_dv=8500.0),
        Progress("hops", 6.0, 8100.0, 5, 16, prev_best_dv=8200.0),
        Progress("hops", 7.0, 8000.0, 9, 16, phase_finished=True, stopped=True, prev_best_dv=8200.0),
        Progress("polishing", 8.0, 7900.0, 1, 4, prev_best_dv=8000.0),
        Progress("end", 9.0, 7900.0, 1, 4, phase_finished=True, stopped=True, prev_best_dv=8000.0),
    ]
    for p in reports:
        view.add(p)
    assert view.conic.times == [1, 4, 6, 7, 12, 16, 17]
    assert view.conic.values == [9000.0, 8500.0, 8500.0, 8200.0, 8100.0, 8000.0, 7900.0]
    assert all(b >= a for a, b in zip(view.conic.times, view.conic.times[1:]))
    assert view.conic.marks == [4, 7, 16]                   # growth, hops, polishing (after the stopped hop stage)
    assert [t.get_text() for t in view.conic.ax.texts] == ["leg-by-leg build", "hops", "polishing"]
    assert [round(v) for v in view.conic.ax.get_xticks() if v == round(v)] == list(view.conic.ax.get_xticks())
    view.add(Progress("search", 1.0, 9900.0, 2, 4))         # a new optimization without reset: X from 0
    assert view.conic.times[-1] == 2
    view.reset()
    view.add(Progress("polishing", 1.0, 7000.0, 1, 2))      # after reset: polishing alone (stopped search)
    assert view.conic.times == [1]


def test_progress_view_restores_units_and_old_runs(app, tmp_path):
    """A run saved with unit points restores its chart and marks; a run saved when the chart was drawn against time
    shows a note instead of the chart, its status and its log."""
    import json
    from hermes.i18n import tr
    from hermes.mission import run_store
    from hermes.gui.views import ProgressView
    new, old = tmp_path / "new", tmp_path / "old"
    new.mkdir()
    old.mkdir()
    run_store.save_progress(new, "conic_units", [(1, 9000.0, 2.0), (6, 8000.0, 5.0), (8, 7900.0, 9.5)])
    run_store.save_progress(new, "conic_unit_phases", [(6, run_store.CONIC_PHASE_HOPS)])
    (old / run_store.PROGRESS_FILE).write_text(json.dumps(
        {"format": 2, "conic": [[1.5, 9000.0], [40.0, 8000.0]], "conic_phases": [[20.0, 1]]}), encoding="utf-8")
    (old / run_store.OPTIMIZE_LOG).write_text("10:00:00  === optimization ===\n10:00:40  done\n", encoding="utf-8")
    view = ProgressView()
    view.restore(new)
    assert view.conic.times == [1, 6, 8] and view.conic.marks == [6]
    assert view.conic.plot.currentWidget() is view.conic.canvas
    assert view.status.text() == tr("view.saved_optimisation_run_best_dv", dv=7.9, s=9.5)
    view.restore(old)
    assert view.conic.times == [] and view.conic.marks == []
    assert view.conic.plot.currentWidget() is view.conic.note
    assert view.conic.note.text() == tr("view.no_unit_progress_chart")
    assert view.status.text() == tr("view.saved_optimisation_run_best_dv", dv=8.0, s=40.0)
    assert "done" in view.log.toPlainText()
    view.restore(new)
    assert view.conic.plot.currentWidget() is view.conic.canvas


def test_progress_log_splitter(app):
    """The log in the Progress tab has a draggable boundary with the plot, as in the n-body tab."""
    from PySide6.QtWidgets import QSplitter
    from hermes.gui.views import ProgressView
    view = ProgressView()
    for page in (view.conic, view.nbody):
        assert isinstance(page.split, QSplitter) and page.split.indexOf(page.log) == 1
        assert page.log.maximumHeight() > 10000


def test_nbody_progress_axis_starts_at_first_iteration(app):
    """N-body progress plot: the axis starts at iteration 1 (the starting point, 0, is not drawn with the
    others); only the starting point is not cut off. The patched-conics plot starts at 0 units."""
    from hermes.gui.views import ProgressView
    view = ProgressView()
    ax = view.nbody.ax
    assert ax.get_xlim() == (1, 5)
    view.add_nbody(0, 9000.0)
    assert ax.get_xlim() == (0, 5)               # the starting point alone is visible
    view.add_nbody(1, 5000.0)
    view.add_nbody(2, 4000.0)
    assert ax.get_xlim() == (1, 5) and list(ax.lines[0].get_xdata()) == [1, 2]
    view.add_nbody(7, 3900.0)
    assert ax.get_xlim() == (1, 7)
    view.reset_nbody()
    assert view.nbody.ax.get_xlim() == (1, 5) and view.conic.ax.get_xlim() == (0, 1)


def test_progress_conic_y_axis_clips_short_lived_top(app):
    """Conic page: a value that was the best for under 2 % of the charted units may run off the top of the Y axis;
    the n-body page keeps matplotlib's autoscaled limits."""
    from hermes.gui.views import ProgressView
    pts = [(26.0, 10199), (26.1, 3722), (26.4, 3263), (31.5, 3231), (60.0, 2640), (129.0, 2324)]
    view = ProgressView()
    view.conic.points(pts)
    low, high = view.conic.ax.get_ylim()
    assert 3263 <= high < 3500 and low < 2324
    assert len(view.conic.line.get_xdata()) == 6 and max(view.conic.line.get_ydata()) == 10199
    view.reset()
    view.conic.point(1.0, 5000.0)                      # one value: autoscaled, contains it
    low, high = view.conic.ax.get_ylim()
    assert low <= 5000 <= high
    view.conic.points([(2.0, 5000.0), (3.0, 5000.0)])  # equal values
    low, high = view.conic.ax.get_ylim()
    assert low <= 5000 <= high
    for i, (_x, y) in enumerate(pts):
        view.nbody.point(i + 1, y)                     # the first one is the dropped starting point
    assert view.nbody.ax.get_ylim()[1] > max(view.nbody.line.get_ydata())


def test_trajectory_time_slider_and_labels(backend):
    import json
    from pathlib import Path
    from hermes.conic.model import Mga1dsm
    from hermes.report.scene3d import event_group
    from hermes.gui.views import TrajectoryView
    from hermes.i18n import tr
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    traj = udp.trajectory(ref["x"])
    view = TrajectoryView()
    view.show_trajectory(udp, traj)
    t0, t1 = traj.legs[0].t_start, traj.legs[-1].t_end
    assert view.time_slider.value() == view.SLIDER_STEPS and view.plot.time == pytest.approx(t1)
    assert "T+" in view.time_label.text() and view.speed.currentData() == 30      # the default speed
    view.time_slider.setValue(view.SLIDER_STEPS // 2)
    assert view.plot.time == pytest.approx((t0 + t1) / 2)
    # Playback: from the end of the slider back to the start, each step advances time by rate × step.
    view.time_slider.setValue(view.SLIDER_STEPS)
    view.btn_play.click()
    assert view.time_slider.value() == 0 and view._timer.isActive()
    view._tick()
    assert view.plot.time == pytest.approx(t0 + view.speed.currentData() * view.TICK_MS / 1000, abs=(t1 - t0) / 1000)
    view.btn_play.click()
    assert not view._timer.isActive()
    # Slow playback is smooth: the scene time advances by exactly rate × step every tick, even when
    # that is far less than one slider step (the slider only follows).
    view.speed.setCurrentIndex(0)
    step = view.speed.currentData() * view.TICK_MS / 1000
    assert step < (t1 - t0) / view.SLIDER_STEPS
    view.jump_to(t0 + 100.0)
    view.btn_play.click()
    for k in range(1, 6):
        view._tick()
        assert view.plot.time == pytest.approx(t0 + 100.0 + k * step)
    view.btn_play.click()
    # Event labels: hidden by default, the checkbox shows them.
    # Event labels by kind: hidden by default, each button shows its own kind; the patched-conics plan
    # has no TCM, so its button is hidden; "All" shows all, a second click hides them.
    buttons = view.label_buttons
    assert view.label_buttons["tcm"].isHidden() and not buttons["dsm"].isHidden()
    # They live in the playback bar (between the clock and the speed when the bar has room, else on their own line);
    # All / None of the visible elements are in the side panel's title row.
    assert all(view.time_bar.isAncestorOf(b) for b in (*buttons.values(), view.btn_labels_all))
    for extra, inline in ((10, True), (-10, False), (10, True)):
        view.time_bar.resize(view._one_line_width() + extra, view.time_bar.height())
        view._fit_event_labels()           # (the view is not shown: no resize events)
        assert view.event_labels_inline == inline
    title_row = view.side_layout.itemAt(0).layout()
    assert title_row.indexOf(view.btn_all) > 0 and title_row.indexOf(view.btn_none) > 0
    view.btn_none.click()
    assert not any(cb.isChecked() for cb in view._checks) and not view.plot.is_group_visible("leg0")
    view.btn_all.click()
    assert all(cb.isChecked() for cb in view._checks) and view.plot.is_group_visible("leg0")
    assert [view.speed.itemData(k) for k in range(view.speed.count())] == [10, 30, 50, 100, 300]
    assert view.speed.itemText(1) == tr("view.days_d_s", days=30)       # (the first speed chosen above)
    assert not any(view.plot.is_group_visible(event_group(k)) for k in buttons)
    buttons["dsm"].setChecked(True)
    assert view.plot.is_group_visible(event_group("dsm")) and not view.plot.is_group_visible(event_group("start"))
    view.btn_labels_all.click()
    assert all(view.plot.is_group_visible(event_group(k)) for k in ("start", "flyby", "dsm", "arrival"))
    view.btn_labels_all.click()
    assert not any(view.plot.is_group_visible(event_group(k)) for k in buttons)
    view.btn_labels_all.click()
    if backend == "gl":
        view.time_slider.setValue(0)       # before the start: legs not drawn yet
        hidden = view.plot._time_hidden
        assert hidden and all(id(item) in hidden for item, line in view.plot._lines if line.times[0] > t0 + 1)
    view.clear("x")
    assert not view.time_slider.isEnabled()


def test_trajectory_events_panel(backend):
    """Side panel: every event with its date and T+; departure and flybys in km relative to the planet,
    orbits around the Sun in AU and million km without the ecliptic; the button moves the animation."""
    import json
    from pathlib import Path
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QPushButton
    from hermes.conic.departure import departure
    from hermes.i18n.fmt import fmt_date
    from hermes.conic.model import Mga1dsm
    from hermes.report.plots import event_points
    from hermes.gui.views import TrajectoryView
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    traj = udp.trajectory(ref["x"])
    points = event_points(udp, traj)
    assert [p.t for p in points] == sorted(p.t for p in points)
    dep = departure(udp, traj)
    start = points[0]
    assert start.t == dep.t_burn and start.body == "earth" and start.orbit is None
    assert start.altitude == pytest.approx(dep.rp - dep.radius) and start.inclination == dep.inclination
    assert points[-1].t == traj.legs[-1].t_end
    flyby = next(p for p in points[1:] if p.altitude is not None)
    assert flyby.orbit is None and flyby.body == udp.names[1] and 0 <= flyby.inclination <= 180
    view = TrajectoryView()
    view.show_trajectory(udp, traj)
    flyby_text = view.event_text(flyby, start.t)
    assert fmt_date(flyby.t)[:10] in flyby_text and "&nbsp;km" in flyby_text and "AU" not in flyby_text
    assert "T+" in flyby_text and "PE" in flyby_text and "i&nbsp;=&nbsp;" in flyby_text
    dsm_text = view.event_text(next(p for p in points if p.name.startswith("DSM")), start.t)
    assert "AU" in dsm_text and "mln&nbsp;km" in dsm_text and dsm_text.count("°") == 1
    buttons = [w for w in view.findChildren(QPushButton) if w.text() == "▶" and w is not view.btn_play]
    assert len(buttons) == len(points)
    view.time_slider.setValue(view.SLIDER_STEPS)
    buttons[points.index(flyby)].click()
    assert view.plot.time == pytest.approx(flyby.t)
    t0, t1 = view._t_range
    assert view.time_slider.value() == pytest.approx((flyby.t - t0) / (t1 - t0) * view.SLIDER_STEPS, abs=1)
    buttons[0].click()      # the escape burn precedes the conic path: the slider start
    assert view.time_slider.value() == 0 and view.plot.time == pytest.approx(t0)
    # The list's title has no notes; its tooltip states the Principia views and, in the conic model, that the
    # arrival's orbit is the one on reaching the target (plots.event_points).
    from hermes.i18n import tr
    title_label = view.events_box.itemAt(0).widget()
    assert title_label.text() == f"<b>{tr('view.events_title')}</b>"
    tip = title_label.toolTip()
    assert tr("view.events_planet_tip") in tip and tr("view.events_sun_tip") in tip
    assert tr("view.events_arrival_tip") in tip
    legend = view.plot.symbols             # on the scene; its tooltip states the frame
    assert [label.text() for label in legend.labels] == [tr(key) for key in (*view.CONIC_LEGEND, "view.legend_i")]
    assert not legend.isHidden() and legend.tip.startswith(tr("view.overview_frame"))
    assert legend.testAttribute(Qt.WA_TransparentForMouseEvents)
    assert tr("view.events_arrival_tip") not in view.events_tip(True, "orbit")
    assert tr("view.events_arrival_tip") not in view.events_tip(False, "sun_orbit")
    view.clear("x")
    assert view.events_box.count() == 0 and legend.isHidden()


def test_trajectory_probe_name_and_follow(backend):
    """The probe label from the mission settings; the probe as the view center follows it in time."""
    import json
    from pathlib import Path
    from hermes.conic.model import Mga1dsm
    from hermes.gui.views import TrajectoryView
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    traj = udp.trajectory(ref["x"])
    view = TrajectoryView()
    view.show_trajectory(udp, traj, probe_name="Mariner 10")
    probe = view.plot.scene.probe
    assert probe.name == "Mariner 10" and view.focus.itemText(1) == "sonda: Mariner 10 (podąża w czasie)"
    view.focus.setCurrentIndex(1)
    for step in (view.SLIDER_STEPS // 4, view.SLIDER_STEPS // 2):
        view.time_slider.setValue(step)
        assert view.plot.center == pytest.approx(probe.at(view.plot.time))
    assert view.plot.center != pytest.approx(probe.at(probe.times[0]))
    # Wheel zoom while following: in OpenGL animated over a few frames, the slider follows the zoom.
    zoom0, target = view.plot.camera()[2], view.plot.camera()[2] * 1.15 ** 3
    view.plot._wheel(3)
    if backend == "gl":
        assert zoom0 < view.plot.camera()[2] < target
        view.plot._wheel(1)                 # the next step adds up with the one not yet finished
        target *= 1.15
        view.plot.finish_zoom()
    assert view.plot.camera()[2] == pytest.approx(target)
    assert view.controls.zoom == pytest.approx(target, rel=0.012)
    view.time_slider.setValue(view.SLIDER_STEPS // 3)
    assert view.plot.camera()[2] == pytest.approx(target)
    assert view.plot.center == pytest.approx(probe.at(view.plot.time))
    view.set_probe_name("Mercury Explorer")
    assert probe.name == "Mercury Explorer" and view.focus.itemText(1) == "sonda: Mercury Explorer (podąża w czasie)"
    view.set_probe_name("")
    assert probe.name == "sonda" and view.focus.itemText(1) == "sonda (podąża w czasie)"
    view.focus.setCurrentIndex(0)           # a fixed point again: the slider no longer moves the center
    view.time_slider.setValue(view.SLIDER_STEPS // 4)
    assert view.plot.center == pytest.approx([0, 0, 0])


def test_probe_label_beside_planet_labels(app):
    """The probe's label covers no planet's label wherever the probe is around the planet; at the planet it is in its
    first place; a planet passing by moves it once there and once back at most, without jumps between frames."""
    from PySide6.QtCore import QRectF, QSizeF
    from hermes.gui.gl3d import place_label
    size = QSizeF(40, 15)

    def planet(x, y):
        """Label of a planet at (x, y), as GLSceneView.paint_overlay draws it."""
        return QRectF(x + 6, y - 15, 45, 15)

    for dx in range(-70, 71, 5):
        for dy in range(-40, 41, 5):
            others = [planet(dx, dy), planet(dx + 20, dy + 12)]
            for current in range(8):
                place, rect = place_label(0, 0, size, others, current)
                assert not any(rect.intersects(other) for other in others)
                assert place_label(0, 0, size, others, place)[0] == place       # the same frame again: it stays
    assert place_label(0, 0, size, [planet(0, 0)])[0] == 0
    # From a farther row the label comes back to the planet's own when nothing else is there.
    assert place_label(0, 0, size, [planet(0, 0)], 6)[0] == 0
    for move in (lambda s: (s, 0), lambda s: (0, s), lambda s: (s, s)):
        place, places = 0, []
        for step in range(-300, 301):
            place, _ = place_label(0, 0, size, [planet(0, 0), planet(*move(step / 4))], place)
            places.append(place)
        assert sum(a != b for a, b in zip(places, places[1:])) <= 2
    # No free place: it stays where it was.
    assert place_label(0, 0, size, [QRectF(-500, -500, 1000, 1000)], 2)[0] == 2


def test_trajectory_slider_extends_with_path_after_flyby(backend):
    """Path after the target flyby: switched on, the time slider goes on to its end; switched off, back to the
    arrival (the shown moment limited to it)."""
    import numpy as np
    from hermes.mission.config import presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.gui.views import TrajectoryView
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "06_voyager2_1977.json"))
    lo, hi = (np.asarray(b) for b in udp.get_bounds())
    traj = udp.trajectory(lo + 0.5 * (hi - lo))
    view = TrajectoryView()
    view.show_trajectory(udp, traj)
    t_after, t1 = view.plot.scene.t_after, traj.legs[-1].t_end
    check = view._checks[view._keys.index("after")]
    assert check.isChecked() and view._t_range[1] == pytest.approx(t_after)
    assert view.plot.time == pytest.approx(t_after)
    check.setChecked(False)
    assert view._t_range[1] == pytest.approx(t1) and view.plot.time == pytest.approx(t1)
    check.setChecked(True)
    assert view._t_range[1] == pytest.approx(t_after) and view.plot.time == pytest.approx(t1)


def test_sun_orbit_views(backend):
    """Orbit around the Sun after the last flyby: the 3D view draws the orbit after it ("after" path), the Arrival tab
    shows the last flyby in its own plane, in the conic model and in the n-body scene."""
    import json
    from pathlib import Path
    from hermes import nbody
    from hermes.conic.model import Mga1dsm
    from hermes.gui.views import ArrivalView, FlybyView, TrajectoryView
    from hermes.i18n import tr
    from hermes.report.nbody_scene import build_scene
    data = Path(__file__).parent / "data"
    udp = Mga1dsm(MissionConfig.load(data / "sun_orbit_venus.json"))
    traj = udp.trajectory(json.loads((data / "sun_orbit_venus_reference.json").read_text())["x"])
    res = nbody.NbodyResult.from_dict(json.loads((data / "sun_orbit_venus_nbody.json").read_text()))
    for scene in (None, build_scene(udp, traj, res)):
        view = TrajectoryView()
        view.show_trajectory(udp, traj, scene=scene)
        assert "after" in view._keys and view.plot.scene.t_after > traj.t_arrival
        if scene is not None:       # the legend of the n-body legs and burns
            assert [label.text() for label in view.plot.symbols.labels] == [
                tr(key) for key in (*view.NBODY_LEGEND, "view.legend_i")]
        arrival = ArrivalView()
        arrival.show_trajectory(udp, traj, scene=scene)
        fb = scene.arrival_flyby if scene is not None else None
        if fb is not None:
            assert not fb.captured and not fb.plane_assumed
        FlybyView().show_trajectory(udp, traj, scene=scene)


def test_progress_y_labels_full_numbers(app):
    """Y tick labels of the conic plot: full numbers, all different, no axis offset text."""
    from hermes.conic.optimize import Progress
    from hermes.gui.views import ProgressView
    view = ProgressView()
    view.reset()
    view.add(Progress("search", 25.0, 2324.451, 1, 6))
    view.add(Progress("search", 30.0, 2324.055, 2, 6))
    view.conic.canvas.draw()
    ax = view.conic.ax
    labels = [t.get_text() for t in ax.get_yticklabels() if t.get_text()]
    assert len(labels) > 1 and len(set(labels)) == len(labels)
    assert all(label.startswith("2 32") for label in labels)
    assert ax.yaxis.get_offset_text().get_text() == ""


def test_full_number_formatter_decimals():
    from hermes.gui.views.progress import _FullNumberFormatter
    fmt = _FullNumberFormatter().format_ticks
    assert fmt([2324.05, 2324.10]) == ["2 324.05", "2 324.10"]
    assert fmt([0.25, 0.5, 0.75]) == ["0.25", "0.50", "0.75"]
    assert fmt([1.5, 2.0]) == ["1.5", "2.0"]
    assert fmt([1500, 2000]) == ["1 500", "2 000"]
    assert fmt([3.0]) == ["3"]


def test_search_step_cannot_be_selected(app):
    """The Search pill, first in the bar with the number 0, is only announced: a click, the arrow keys and ``select``
    leave the step that is shown, which is Plan at the start."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from hermes.gui.workflow_bar import WorkflowBar, WorkflowStep
    bar = WorkflowBar()
    chosen = []
    bar.step_selected.connect(chosen.append)
    bar.show()
    search, plan = bar.pill(WorkflowStep.SEARCH), bar.pill(WorkflowStep.PLAN)
    assert [bar.pill(s).badge.text() for s in WorkflowStep] == ["0", "1", "2", "3"]
    assert search.x() < plan.x() and not search.isEnabled() and search.state.text() and search.toolTip()
    assert not search.state.property("done")
    QTest.mouseClick(search, Qt.LeftButton)
    search.click()
    bar.select(WorkflowStep.SEARCH)
    plan.setFocus()
    QTest.keyClick(plan, Qt.Key_Left)
    assert bar.step() is WorkflowStep.PLAN and plan.isChecked() and not search.isChecked() and chosen == []
    bar.close()


def test_workflow_bar(app):
    """Workflow bar: numbered pills with a state line (green when done), a disabled step with its hint, ``select``
    without a signal, a click with ``step_selected``; the variant group holds the widgets put into it."""
    from PySide6.QtWidgets import QLabel
    from hermes.gui.workflow_bar import WorkflowBar, WorkflowStep
    bar = WorkflowBar()
    chosen = []
    bar.step_selected.connect(chosen.append)
    plan, nbody = bar.pill(WorkflowStep.PLAN), bar.pill(WorkflowStep.NBODY)
    assert bar.step() is WorkflowStep.PLAN and plan.isChecked() and not nbody.isChecked()
    assert (plan.badge.text(), nbody.badge.text()) == ("1", "2")
    assert plan.badge.property("selected") and not nbody.badge.property("selected")
    bar.set_state(WorkflowStep.PLAN, "✓ 1 km/s", done=True)
    bar.set_state(WorkflowStep.NBODY, "not computed")
    assert plan.state.text() == "✓ 1 km/s" and plan.state.property("done")
    assert nbody.state.text() == "not computed" and not nbody.state.property("done")
    tip = nbody.toolTip()
    bar.set_enabled(WorkflowStep.NBODY, False, "load a plan")
    assert not nbody.isEnabled() and nbody.toolTip() == "load a plan"
    bar.set_enabled(WorkflowStep.NBODY, True)
    assert nbody.isEnabled() and nbody.toolTip() == tip
    bar.select(WorkflowStep.NBODY)
    assert bar.step() is WorkflowStep.NBODY and not plan.isChecked() and chosen == []
    assert nbody.name.property("selected") and not plan.name.property("selected")
    plan.click()
    assert bar.step() is WorkflowStep.PLAN and chosen == [WorkflowStep.PLAN]
    plan.click()                     # a click on the selected step is reported too
    assert chosen == [WorkflowStep.PLAN] * 2
    label = QLabel("Variant:")
    bar.set_group_rows((QLabel("Mission:"), QLabel("name"), ()), (label, QLabel("variant"), ()))
    assert bar.mission_group.isAncestorOf(label)


def test_corrections_table(app, tmp_path):
    """Corrections list: sorted by the values of a column (a second click reverses), the recalculation first and the
    values an unreadable file does not give last; the selected correction stays selected and visible through sorting and
    ``set_corrections`` without ``correction_selected``, which gives the file of the row the user picks. The number
    column is as wide as two digits, only the manoeuvre column takes the free width."""
    import json
    from hermes.gui.theme import apply_theme
    from hermes.gui.views import NbodyView
    from hermes.i18n import tr

    apply_theme(app)

    def write(day, dv, flyby, created, suffix=""):
        path = tmp_path / f"correction_{day}_10-00-30{suffix}.json"
        name = {"key": "tcm_now", "target": {"kind": "flyby", "n": flyby, "body": "venus"}}
        path.write_text(json.dumps({"created": f"2026-01-{created:02d}T00:00:00", "maneuvers": [{"name": name, "dv": dv}]}),
                        encoding="utf-8")
        return path

    a = write("1997-10-22", [9.0, 0.0, 0.0], 10, 3)
    b = write("1998-11-08", [30.0, 40.0, 0.0], 2, 1, "_next")
    c = write("1999-01-12", [100.0, 0.0, 0.0], 1, 2)
    broken = tmp_path / "correction_1998-01-01_00-00-00.json"      # computed last (its modification time)
    broken.write_text("", encoding="utf-8")
    view = NbodyView()
    table = view.corrections_list
    chosen = []
    view.correction_selected.connect(chosen.append)
    view.set_corrections(tmp_path, current=a)
    table.resize(420, 90)                       # the header and two rows: the others are scrolled
    table.show()
    app.processEvents()

    def order(col=None):
        if col is not None:
            table.horizontalHeader().sectionClicked.emit(col)
            app.processEvents()
        assert table.path_at(table.currentRow()) == view.current_correction() == a
        row = table.visualItemRect(table.item(table.currentRow(), 0))
        assert 0 <= row.top() and row.bottom() <= table.viewport().height()
        assert table.path_at(0) is None and table.item(0, 0).text() == "–"
        return [table.path_at(r) for r in range(1, table.rowCount())]

    assert order() == [b, c, a, broken] and [table.item(r, 0).text() for r in range(1, 5)] == ["1", "2", "3", "4"]
    assert order(table.COL_NUMBER) == [broken, a, c, b]
    assert order(table.COL_DV) == [a, b, c, broken] and order(table.COL_DV) == [c, b, a, broken]
    assert order(table.COL_MEASURED) == [a, broken, b, c]
    assert order(table.COL_MANEUVER) == [c, b, a, broken]         # flyby 1, 2, 10
    assert order(table.COL_SCOPE) == [b, c, a, broken] and chosen == []
    row = next(r for r in range(5) if table.path_at(r) == broken)
    assert [table.item(row, k).text() for k in range(5)] == ["4", "1998-01-01 00:00", "—", "—", tr("view.corrections_scope_all")]
    assert broken.name in table.item(row, 0).toolTip() and "10:00:30" in table.item(1, 0).toolTip()

    order(table.COL_DV)
    table.setCurrentCell(2, table.COL_SCOPE)    # the user picks the second correction in this order
    assert chosen == [b] and view.current_correction() == b
    new = write("1996-01-01", [1.0, 0.0, 0.0], 3, 9)
    view.set_corrections(tmp_path, current=b)
    assert table.rowCount() == 6 and table.path_at(1) == new and table.path_at(table.currentRow()) == b and chosen == [b]
    view.select_correction(None)
    assert table.currentRow() == 0 and chosen == [b, None]

    app.processEvents()
    widths = [table.columnWidth(k) for k in range(5)]
    digits = table.fontMetrics().horizontalAdvance("00")
    assert digits < widths[0] <= digits + 20
    table.resize(700, 90)
    app.processEvents()
    wide = [table.columnWidth(k) for k in range(5)]
    assert wide[2] == widths[2] + 280 and wide[:2] + wide[3:] == widths[:2] + widths[3:]
    table.close()


def test_corrections_table_click_on_cut_row(app, tmp_path):
    """A click on the row the lower edge cuts picks that correction: the panel selects it again during the mouse
    press, which must not scroll."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from hermes.gui.corrections_table import CorrectionsTable
    from hermes.mission import nbody_store

    for day in range(1, 13):
        (tmp_path / f"correction_1998-01-{day:02d}_00-00-00.json").write_text("{}", encoding="utf-8")
    table = CorrectionsTable()
    emitted = []

    def selected(path):
        emitted.append(path)
        table.select_path(path)

    table.entry_selected.connect(selected)
    table.set_entries(nbody_store.correction_entries(tmp_path))
    table.resize(420, 200)
    table.show()
    app.processEvents()
    view = table.viewport()
    # The viewport ends in the middle of a row, whatever the row height, so the lower edge cuts one.
    table.resize(420, table.height() - view.height() + int(9.5 * table.rowHeight(0)))
    app.processEvents()
    y = view.height() - 2
    row = table.rowAt(y)
    assert table.visualItemRect(table.item(row, 0)).bottom() > view.height()      # cut by the edge
    path = table.path_at(row)
    QTest.mouseClick(view, Qt.LeftButton, Qt.NoModifier, QPoint(table.columnViewportPosition(1) + 5, y))
    app.processEvents()
    assert table.currentRow() == row and {i.row() for i in table.selectedIndexes()} == {row}
    assert emitted == [path]
    table.close()
