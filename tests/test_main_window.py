"""Main window (hermes.gui.main_window): missions, variants, results, history, progress."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from hermes.mission.config import MissionConfig, list_presets
from hermes.i18n import tr

from reference import reference_run



def test_trajectory_subtabs(app, tmp_path):
    from PySide6.QtCore import QPoint
    from hermes.gui import settings
    from hermes.gui.main_window import MainWindow
    settings.settings().clear()     # no panel width saved by another test
    w = MainWindow(missions_root=tmp_path)
    assert [w.tabs.widget(i) for i in range(w.tabs.count())] == [w.trajectory_page, w.report_tab, w.progress]
    assert w.runs_drawer.isAncestorOf(w.history)     # the runs are in the Runs drawer, not a tab
    assert w.tabs.tabText(0) == "Trajectory"
    assert [w.trajectory_tabs.widget(i) for i in range(w.trajectory_tabs.count())] == [
        w.view3d, w.legs, w.departure, w.flybys, w.arrival]
    w.show()
    w.plan_tabs = True                     # the tabs instead of the page of a mission without a run
    w.update_workflow()
    page = w.trajectory_page
    app.processEvents()
    minimum = w.minimumSizeHint().width()
    # The shown view's side panel: next to the sub-tabs, from the page's top to its bottom; the Legs have none.
    views = [w.view3d, w.departure, w.flybys, w.arrival]
    for shown in (w.view3d, w.legs, w.departure, w.flybys, w.arrival):
        w.show_trajectory_view(shown)
        app.processEvents()
        assert w.tabs.currentWidget() is page and w.trajectory_tabs.currentWidget() is shown
        assert [v for v in views if v.side.isVisible()] == [v for v in views if v is shown]
        if shown is w.legs:
            assert w.trajectory_tabs.width() == page.width()
        else:
            side = shown.side
            assert side.mapTo(page, QPoint(0, 0)) == QPoint(page.width() - side.width(), 0)
            assert side.height() == page.height() and side.width() == side.WIDTH
            assert w.trajectory_tabs.width() + page.split.handleWidth() + side.width() == page.width()
        assert w.minimumSizeHint().width() == minimum
    w.close()


def test_trajectory_side_width(app, tmp_path):
    """The side panel's width: one for all trajectory views, dragged within limits, kept when the window is widened and
    after the Legs (no panel), remembered between sessions; a double click on the handle: the default width, remembered
    too, and no drag."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from hermes.gui import settings
    from hermes.gui.main_window import MainWindow

    def window():
        w = MainWindow(missions_root=tmp_path)
        w.resize(1700, 950)
        w.show()
        w.plan_tabs = True
        w.update_workflow()
        app.processEvents()
        return w

    def drag(w, width):
        """The handle moved so that the panel gets ``width`` (as dragged: within the limits, splitterMoved emitted)."""
        split = w.trajectory_page.split
        split.moveSplitter(split.width() - split.handleWidth() - width, 1)
        app.processEvents()

    settings.settings().clear()
    w = window()
    page = w.trajectory_page
    assert w.view3d.side.width() == w.view3d.side.WIDTH
    w.show_trajectory_view(w.flybys)
    drag(w, 560)
    for shown in (w.flybys, w.legs, w.view3d, w.departure, w.arrival):
        w.show_trajectory_view(shown)
        app.processEvents()
        assert shown is w.legs or shown.side.width() == 560
    w.resize(1900, 950)
    app.processEvents()
    assert w.arrival.side.width() == 560
    w.close()
    w = window()
    page = w.trajectory_page
    assert w.view3d.side.width() == 560
    drag(w, 0)                              # not collapsed: at the least width its content needs
    least = page.sides.minimumSizeHint().width()
    assert w.view3d.side.width() == least >= w.view3d.side.MIN_WIDTH
    drag(w, 5000)
    assert w.trajectory_tabs.width() == w.trajectory_tabs.minimumSizeHint().width() > 300
    assert page.minimumSizeHint().width() == page.split.minimumSizeHint().width()
    drag(w, 560)
    handle = page.split.handle(1)
    point = QPoint(handle.width() // 2, 200)
    QTest.mouseClick(handle, Qt.LeftButton, Qt.NoModifier, point)
    QTest.mouseDClick(handle, Qt.LeftButton, Qt.NoModifier, point)
    app.processEvents()
    assert w.view3d.side.width() == w.view3d.side.WIDTH
    QTest.mouseMove(handle, point - QPoint(150, 0))
    app.processEvents()
    assert w.view3d.side.width() == w.view3d.side.WIDTH
    w.close()
    w = window()
    assert w.view3d.side.width() == w.view3d.side.WIDTH
    w.close()
    settings.settings().clear()


def test_report_frame_buttons(app, tmp_path):
    import json
    from pathlib import Path
    from PySide6.QtCore import QUrl
    from hermes.report import outputs
    from hermes.conic.model import Mga1dsm
    from hermes.gui.main_window import MainWindow
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    run = outputs.save_run(tmp_path / "Merkury_1969", udp, ref["x"])

    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    html = w.report_view.toHtml()
    assert "UT " not in html
    dsm1 = next(n for n, ev in enumerate(w.report_view.plan.events, 1) if ev.burn_frames)
    helio = w.report_view.plan.events[dsm1 - 1].burn_frames[0]
    earth = w.report_view.plan.events[dsm1 - 1].burn_frames[1]
    assert f"{helio.tangent:+.3f}" in html
    w.report_view.link(QUrl(f"frame:{dsm1}:1"))  # the "Earth" button at DSM 1
    html = w.report_view.toHtml()
    assert w.report_view.selection == {dsm1: 1}
    assert f"{earth.tangent:+.3f}" in html and f"{helio.tangent:+.3f}" not in html
    w.close()


def test_report_collapse(app, tmp_path):
    from PySide6.QtCore import QUrl
    from hermes.gui.main_window import MainWindow
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    ev = w.report_view.plan.events[2]
    marker = ev.highlight[0]
    assert marker in w.report_view.toPlainText()
    w.report_view.link(QUrl("toggle:ev3"))
    text = w.report_view.toPlainText()
    assert "▶ [3]" in text and marker not in text
    w.report_view.link(QUrl("toggle:ev3"))
    assert marker in w.report_view.toPlainText()
    w.btn_collapse.click()
    assert "▼" not in w.report_view.toPlainText()
    w.btn_expand.click()
    assert "▶" not in w.report_view.toPlainText()
    w.close()


def test_copy_mission_and_delete_runs(app, tmp_path):
    from hermes.report import outputs
    from hermes.mission import mission_store, run_store
    from hermes.gui.main_window import MainWindow
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    original = w.form.get_config()
    assert w.mission_dir() == run.parent.parent and w.mission_path == run.parent.parent / "mission.json"

    # Copy: same config, different name, no results; the name is made unique on collision.
    (tmp_path / "Kopia").mkdir()
    name = w.missions.copy_mission("Kopia")
    assert name == "Kopia (2)"
    copy = w.form.get_config()
    assert copy.name == "Kopia (2)" and w.run_dir is None and w.report_view.plan is None
    assert w.mission_dir() == tmp_path / "Kopia_2" and mission_store.read_mission(w.mission_dir()).config == copy
    copy.name = original.name
    assert copy == original
    assert w.history.table.rowCount() == 0

    # Deleting the original mission's results (confirmation replaced in the test).
    mission = run.parent.parent
    w.missions.open_mission(mission)
    assert w.mission_dir() == mission and w.run_dir == run          # the open mission shows the latest result
    run2 = outputs.save_run(mission, udp, list(traj_x(run)))
    w.history.refresh()
    assert w.history.table.rowCount() == 2
    w.confirm_delete = lambda text: False           # Cancel: nothing disappears
    w.delete_run(run2)
    assert run2.exists()
    w.confirm_delete = lambda text: True
    w.delete_run(run2)
    assert not run2.exists() and run_store.latest_run(mission) == run
    assert w.history.table.rowCount() == 1
    w.delete_all_runs()
    assert run_store.saved_runs(mission) == [] and run_store.latest_run(mission) is None
    assert run_store.load_start_point(mission, udp) == (None, None)
    w.close()


def test_save_and_open_mission(app, tmp_path):
    """One mission = one folder: saving a new mission creates a folder with mission.json, renaming does not
    change it, "Save as" creates a new folder without results, a ready-made mission opens as a template."""
    from hermes.mission import mission_store
    from hermes.gui.main_window import MainWindow
    w = MainWindow(missions_root=tmp_path)
    w.missions.open_mission(list_presets()[0][1], as_preset=True)
    assert w.mission_path is None and w.mission_dir() is None
    w.missions.save_mission()
    folder = w.mission_dir()
    assert folder.parent == tmp_path and w.mission_path == folder / "mission.json"
    w.form.name.setText("Nowa nazwa")
    w.missions.save_mission()
    assert w.mission_dir() == folder and mission_store.read_mission(folder).config.name == "Nowa nazwa"
    # Another mission with the same name gets a separate folder.
    w.missions.open_mission(list_presets()[0][1], as_preset=True)
    w.missions.save_mission()
    assert w.mission_dir() != folder and w.mission_dir().name == folder.name + "_2"
    # Opening by folder or by mission file.
    w.missions.open_mission(folder)
    assert w.mission_dir() == folder and w.form.get_config().name == "Nowa nazwa"
    w.missions.open_mission(folder / "mission.json")
    assert w.mission_dir() == folder
    w.close()


def test_new_and_ready_made_missions_simulation_defaults(app, tmp_path):
    """A new mission and every ready-made one (whose files have other values) open with the default simulation settings,
    valid and without unsaved changes; a saved mission keeps its own."""
    from dataclasses import replace
    from hermes.mission.config import SIMULATION_DEFAULTS
    from hermes.gui.main_window import MainWindow
    w = MainWindow(missions_root=tmp_path)
    defaults = MissionConfig(**SIMULATION_DEFAULTS)
    w.missions.new_mission()
    assert w.form.get_config() == defaults and not w.form.btn_reset.isEnabled()
    presets = list_presets()
    assert len(presets) == 12
    for name, path in presets:
        w.missions.open_mission(path, as_preset=True)
        cfg = w.form.get_config()
        assert cfg == replace(MissionConfig.load(path), **SIMULATION_DEFAULTS), name
        assert cfg.validate() == [] and not w.form.btn_reset.isEnabled(), name
        assert not w.missions.has_unsaved_changes(), name
    w.form.ephemeris.setCurrentIndex(w.form.ephemeris.findData("de440"))
    w.form.nbody_burns.setChecked(False)
    saved = w.form.get_config()
    w.missions.save_mission()
    folder = w.mission_dir()
    w.missions.new_mission()
    w.missions.open_mission(folder)
    assert w.form.get_config() == saved and w.form.btn_reset.isEnabled() and not w.missions.has_unsaved_changes()
    w.close()


@pytest.fixture
def informed(monkeypatch):
    """Texts of the information boxes."""
    from PySide6.QtWidgets import QMessageBox
    texts = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: texts.append(a[2]))
    return texts


def _type_name(app, pen, name):
    """A click on the pen and ``name`` typed instead of the old one (not confirmed)."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.mouseClick(pen, Qt.LeftButton)
    assert pen.editor.isVisible() and pen.editor.hasFocus() and pen.editor.selectedText() == pen.name()
    QTest.keyClick(pen.editor, Qt.Key_Delete)
    QTest.keyClicks(pen.editor, name)


def _shown(app, tmp_path):
    from hermes.gui.main_window import MainWindow
    w = MainWindow(missions_root=tmp_path)
    w.show()
    w.activateWindow()
    app.processEvents()
    return w


def test_save_mission_under_its_name(app, tmp_path, informed):
    """Save button: no name and the name of another saved mission (e.g. a ready-made mission saved before) are
    refused."""
    from hermes.mission import mission_store
    from hermes.gui.main_window import MainWindow
    w = MainWindow(missions_root=tmp_path)
    name, path = list_presets()[0]
    w.missions.open_mission(path, as_preset=True)
    w.missions.save_mission_named()
    first = w.mission_dir()
    assert mission_store.read_mission(first).config.name == name and not informed
    w.missions.open_mission(path, as_preset=True)
    assert not w.missions.save_mission_named() and w.mission_dir() is None
    w.form.name.setText("")
    assert not w.missions.save_mission_named() and w.mission_dir() is None
    assert informed == [tr("window.mission_name_exists", name=name), tr("window.mission_name_empty")]
    w.close()


def test_rename_mission_in_place(app, tmp_path, informed):
    """The mission name is edited only after a click on its pen. A saved mission keeps its folder and runs; only the
    name is written, other unsaved changes stay unsaved. Esc cancels; an empty and a taken name are refused once, the
    old name stays."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from hermes.mission import mission_store, run_store
    udp, traj, run = reference_run(tmp_path)
    folder = run.parent.parent
    other = mission_store.Mission.single(MissionConfig(name="Taken"))
    other.dir = mission_store.new_mission_dir(tmp_path, "Taken")
    mission_store.write_mission(other)
    w = _shown(app, tmp_path)
    w.missions.open_mission(folder)
    w.missions.new_variant("second")
    old = w.form.name.text()
    QTest.keyClicks(w.form.name, "typed")
    assert w.form.name.text() == old
    w.form.probe_name.setText("Mariner")
    before = mission_store.read_json(folder / mission_store.MISSION_FILE)
    pen = w.mission_pen

    _type_name(app, pen, "Other")
    QTest.keyClick(pen.editor, Qt.Key_Escape)
    assert not pen.editor.isVisible() and w.form.name.text() == old
    for name, reason in (("", tr("window.mission_name_empty")), ("taken", tr("window.mission_name_exists", name="taken"))):
        for leave in (lambda: QTest.keyClick(pen.editor, Qt.Key_Return), lambda: w.form.probe_name.setFocus()):
            _type_name(app, pen, name)
            leave()
            app.processEvents()
            assert informed == [reason] and not pen.editor.isVisible() and w.form.name.text() == old
            informed.clear()
    assert mission_store.read_json(folder / mission_store.MISSION_FILE) == before

    _type_name(app, pen, " New name ")
    assert w.form.name.text() == old                       # until it is confirmed
    QTest.keyClick(pen.editor, Qt.Key_Return)
    app.processEvents()
    assert w.form.name.text() == "New name" and "New name" in w.windowTitle() and not informed
    assert w.mission_dir() == folder and [r[0] for r in run_store.saved_runs(folder)] == [run]
    for v in before["variants"]:
        v["config"]["name"] = "New name"
    assert mission_store.read_json(folder / mission_store.MISSION_FILE) == before
    assert w.missions.has_unsaved_changes()                # the probe name
    w.form.probe_name.setText("")
    assert not w.missions.has_unsaved_changes()
    w.missions.select_variant("v1")
    assert w.form.name.text() == "New name" and w.run_dir == run

    # A shortcut does not take the focus: Save writes the name typed so far, a computation starts with it confirmed.
    _type_name(app, pen, "By shortcut")
    QTest.keyClick(pen.editor, Qt.Key_S, Qt.ControlModifier)
    assert not pen.editor.isVisible() and mission_store.read_mission(folder).config.name == "By shortcut"
    _type_name(app, pen, "Before a computation")
    w.finish_renaming()
    assert w.form.name.text() == "Before a computation"
    w.set_form_enabled(False)
    QTest.mouseClick(pen, Qt.LeftButton)
    QTest.mouseClick(w.variant_pen, Qt.LeftButton)
    assert not pen.editor.isVisible() and not w.variant_pen.editor.isVisible()
    w.close()


def test_rename_mission_not_saved_yet(app, tmp_path, informed):
    """A mission without a folder just gets the name; the name of a saved mission is refused for it too."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    w = _shown(app, tmp_path)
    w.missions.new_mission()
    for name in ("First", "Second"):
        _type_name(app, w.mission_pen, name)
        QTest.keyClick(w.mission_pen.editor, Qt.Key_Return)
        assert w.form.name.text() == name and w.mission_dir() is None and w.missions.has_unsaved_changes()
    assert list(tmp_path.iterdir()) == [] and w.missions.save_mission_named() and w.mission_dir().name == "Second"
    w.missions.new_mission()
    _type_name(app, w.mission_pen, "Second")
    QTest.keyClick(w.mission_pen.editor, Qt.Key_Return)
    app.processEvents()
    assert informed == [tr("window.mission_name_exists", name="Second")] and w.form.name.text() != "Second"
    w.close()


def test_rename_variant_in_place(app, tmp_path, informed):
    """The variant name through its pen and from the menu; Esc and an empty name keep the old one; the keys do not reach
    the list, nor does the mouse wheel after the editing; a click elsewhere in the field opens it. Locked during a
    computation."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    from hermes.mission import mission_store
    w = _shown(app, tmp_path)
    w.missions.new_mission()
    w.missions.save_mission()
    w.missions.new_variant("second")
    pen, box, folder = w.variant_pen, w.variant_box, w.mission_dir()
    names = lambda: [v.name for v in mission_store.read_mission(folder).variants]
    base = names()[0]

    def ended():
        """The editor is closed, the focus is on the pen (which has not opened it again): the wheel over the field leaves
        the variant, the window's shortcuts work."""
        assert not pen.editor.isVisible() and pen.hasFocus() and not box.hasFocus()
        current = box.currentIndex()
        for place in (QPoint(20, box.height() // 2), pen.geometry().center()):
            QTest.wheelEvent(w.windowHandle(), QPointF(box.mapTo(w, place)), QPoint(0, 120))
            app.processEvents()
        assert box.currentIndex() == current == 1 and w.mission.current == "v2"
        w.form.probe_name.setText(w.form.probe_name.text() + "x")
        assert w.missions.has_unsaved_changes()
        QTest.keyClick(pen, Qt.Key_S, Qt.ControlModifier)
        assert not w.missions.has_unsaved_changes() and not pen.editor.isVisible()

    _type_name(app, pen, "third")
    for key in (Qt.Key_Up, Qt.Key_PageUp):
        QTest.keyClick(pen.editor, key)
    assert w.mission.current == "v2" and box.currentText() == "second"
    QTest.keyClick(pen.editor, Qt.Key_Escape)
    assert box.currentText() == "second"
    ended()
    _type_name(app, pen, "")
    QTest.keyClick(pen.editor, Qt.Key_Return)
    assert box.currentText() == "second" and names() == [base, "second"]
    _type_name(app, pen, "third")
    QTest.keyClick(pen.editor, Qt.Key_Return)
    assert box.currentText() == "third" and names() == [base, "third"] and w.mission.current == "v2"
    ended()
    w.missions.edit_variant_name()                          # the menu
    pen.editor.setText("fourth")
    w.form.probe_name.setFocus()
    assert box.currentText() == "fourth" and names() == [base, "fourth"] and not informed
    QTest.mouseClick(box, Qt.LeftButton, Qt.NoModifier, QPoint(20, box.height() // 2))
    assert box.view().isVisible() and not pen.editor.isVisible()
    box.hidePopup()
    w.tasks.thread = object()                               # as during a computation
    try:
        w.missions.edit_variant_name()
    finally:
        w.tasks.thread = None
    assert informed == [tr("window.variants_cannot_changed_while")] and not pen.editor.isVisible()
    w.close()


def test_unsaved_changes_asked_before_loading(app, tmp_path, monkeypatch):
    """Loading another mission asks to save unsaved changes: Cancel keeps the open mission, Save saves it first,
    Discard drops them; without changes nothing is asked."""
    from PySide6.QtWidgets import QMessageBox
    from hermes.mission import mission_store
    from hermes.gui.main_window import MainWindow
    from hermes.gui.mission_list_dialog import MissionListDialog
    w = MainWindow(missions_root=tmp_path)
    preset = list_presets()[0][1]
    w.missions.open_mission(preset, as_preset=True)
    assert not w.missions.has_unsaved_changes()
    w.form.name.setText("A")
    w.missions.save_mission_named()
    folder = w.mission_dir()
    assert not w.missions.has_unsaved_changes()
    monkeypatch.setattr(MissionListDialog, "exec", lambda d: (setattr(d, "choice", (str(preset), True)), 1)[1])
    answers = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: answers.pop(0))
    w.form.probe_name.setText("Mariner")
    assert w.missions.has_unsaved_changes()
    answers.append(QMessageBox.Cancel)
    w.missions.load_mission_dialog()
    assert w.mission_dir() == folder and w.form.probe_name.text() == "Mariner"
    answers.append(QMessageBox.Save)
    w.missions.load_mission_dialog()
    assert w.mission_dir() is None and mission_store.read_mission(folder).config.probe_name == "Mariner"
    w.form.probe_name.setText("Pioneer")
    answers.append(QMessageBox.Discard)
    w.missions.load_mission_dialog()
    assert w.form.probe_name.text() != "Pioneer"
    w.missions.load_mission_dialog()             # no changes: no question (answers is empty)
    assert not answers
    w.close()


def test_mission_file_with_removed_auto_recalculation(app, tmp_path, monkeypatch):
    """A mission file with the removed setting "nbody_after_optimize" opens without a message and unchanged (also as
    the last mission at the start), and saving it drops the setting."""
    import json
    from PySide6.QtWidgets import QMessageBox
    from hermes.mission.mission_store import MISSION_FILE
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import settings

    def no_message(*args, **kwargs):
        raise AssertionError(args[2])
    for kind in ("warning", "information", "question", "critical"):
        monkeypatch.setattr(QMessageBox, kind, no_message)
    w = MainWindow(missions_root=tmp_path)
    w.missions.open_mission(list_presets()[0][1], as_preset=True)
    w.form.name.setText("Old file")
    w.missions.save_mission_named()
    path = w.mission_dir() / MISSION_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "nbody_after_optimize" not in data["variants"][0]["config"]
    data["variants"][0]["config"]["nbody_after_optimize"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    w.missions.new_mission()
    w.missions.open_mission(path)
    assert w.mission_dir() == path.parent and not w.missions.has_unsaved_changes()
    w.missions.save_last()
    s = settings()
    last = {**json.loads(s.value("last_mission_config")), "nbody_after_optimize": True}
    s.setValue("last_mission_config", json.dumps(last))
    assert w.missions.restore_last() and w.mission_dir() == path.parent and not w.missions.has_unsaved_changes()
    w.missions.save_mission()
    assert "nbody_after_optimize" not in path.read_text(encoding="utf-8")
    w.close()


def traj_x(run):
    import json
    return json.loads((run / "result.json").read_text(encoding="utf-8"))["x"]


def test_from_scratch_skips_start_point(app, tmp_path):
    from hermes.mission.config import OptimizerSettings
    from hermes.gui.worker import OptimizeWorker
    udp, traj, run = reference_run(tmp_path)
    captured = {}

    def fake_optimize(udp, settings, x_start, on_progress=None, stop=None, stop_polish=None):
        captured["x_start"] = x_start
        return traj_x(run)

    import hermes.gui.worker as worker_mod
    original = worker_mod.optimize
    worker_mod.optimize = fake_optimize
    try:
        for scratch in (False, True):
            messages = []
            w = OptimizeWorker(udp.config, OptimizerSettings(islands=1, pop=10, gen=10, rounds=1),
                               run.parent.parent, from_scratch=scratch)
            w.message.connect(messages.append)
            w.run()
            assert (captured["x_start"] is None) == scratch
    finally:
        worker_mod.optimize = original


def test_optimize_stop_two_steps(app):
    """The first optimization Stop ends evolution, the second skips polishing - also when it arrives before the
    evolution islands have finished closing (it used to get lost when the event was cleared)."""
    from hermes.gui.worker import OptimizeWorker

    w = OptimizeWorker(None, None, None)
    w.stop()
    assert w.evolve_stop.is_set() and not w.polish_stop.is_set()
    w.stop()
    assert w.polish_stop.is_set()


def test_optimize_stop_while_preparing_ephemerides(app, tmp_path, monkeypatch):
    """Stop while the Principia ephemerides are prepared (the body motion since 1950, minutes) ends the
    optimization before it starts: the stop event reaches the body motion, the worker reports cancelled. The
    preparation is announced (tables_started, its progress, tables_ended) only when the tables are not ready; then
    the optimization goes on by itself."""
    from hermes.conic.model import Mga1dsm
    from hermes.cancel import Cancelled
    from hermes.gui import worker as worker_mod
    from hermes.gui.worker import OptimizeWorker
    from hermes.mission.config import OptimizerSettings
    udp, traj, run = reference_run(tmp_path)
    ready = []

    def prepare(self, on_message=None, stop=None, on_progress=None):
        assert stop is not None
        on_progress(0.25)
        stop.wait(5)
        raise Cancelled()

    def optimize(*args, **kwargs):
        events.append("optimize")
        raise RuntimeError("test")

    monkeypatch.setattr(Mga1dsm, "ephemerides_ready", lambda self: bool(ready))
    monkeypatch.setattr(Mga1dsm, "prepare_ephemerides", prepare)
    monkeypatch.setattr(worker_mod, "optimize", optimize)

    def worker():
        w = OptimizeWorker(udp.config, OptimizerSettings(islands=1, pop=10, gen=10, rounds=1), run.parent.parent,
                           from_scratch=True)
        w.cancelled.connect(lambda: events.append("cancelled"))
        w.finished.connect(lambda _: events.append("finished"))
        w.failed.connect(lambda _: events.append("failed"))
        w.tables_started.connect(lambda: events.append("tables_started"))
        w.tables_progress.connect(lambda f: events.append(f))
        w.tables_ended.connect(lambda: events.append("tables_ended"))
        return w

    events = []
    w = worker()
    w.stop()
    w.run()
    assert events == ["tables_started", 0.25, "tables_ended", "cancelled"]

    monkeypatch.setattr(Mga1dsm, "prepare_ephemerides", lambda self, on_message, stop, on_progress: on_progress(1.0))
    events = []
    worker().run()
    assert events == ["tables_started", 1.0, "tables_ended", "optimize", "failed"]

    ready.append(True)
    events = []
    worker().run()
    assert events == ["optimize", "failed"]


def test_optimization_tables_progress_window(app, tmp_path, monkeypatch):
    """An optimization whose Principia planet tables are not ready shows the modal progress window of the tables
    (its own text, the preparation's messages and progress) until they are ready, then goes on by itself; Cancel
    stops the preparation and the optimization does not start. With the tables ready no window appears."""
    import threading
    import time
    from hermes.cancel import Cancelled
    from hermes.conic.model import Mga1dsm
    from hermes.gui import runs as runs_mod
    from hermes.gui import settings
    from hermes.gui import worker as worker_mod
    from hermes.gui.background_jobs import PlanetTablesDialog
    from hermes.gui.main_window import MainWindow
    settings.settings().clear()
    udp, traj, run = reference_run(tmp_path)
    ready, gate = threading.Event(), threading.Event()
    shown, optimized, errors = [], [], []

    def prepare(self, on_message=None, stop=None, on_progress=None):
        on_message("tables from the library")
        on_progress(0.5)
        while not gate.is_set():
            if stop.is_set():
                raise Cancelled()
            time.sleep(0.005)
        ready.set()

    def optimize(*args, **kwargs):
        optimized.append(True)
        raise RuntimeError("test")

    def show(dialog):
        shown.append(dialog)
        QDialog.show(dialog)
    from PySide6.QtWidgets import QDialog
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)                                  # the form gets the result's mission (its tables are ready)
    monkeypatch.setattr(Mga1dsm, "ephemerides_ready", lambda self: ready.is_set())
    monkeypatch.setattr(Mga1dsm, "prepare_ephemerides", prepare)
    monkeypatch.setattr(worker_mod, "optimize", optimize)
    monkeypatch.setattr(runs_mod.QMessageBox, "critical", lambda *args: errors.append(args))
    monkeypatch.setattr(PlanetTablesDialog, "show", show)

    def settle(until):
        started = time.perf_counter()
        while not until() and time.perf_counter() - started < 10:
            app.processEvents()
            time.sleep(0.005)

    w.runs.start_optimization()
    settle(lambda: w.runs.tables_dialog is not None and w.runs.tables_dialog.bar.value() > 0)
    dialog = w.runs.tables_dialog
    assert dialog.isModal() and dialog.isVisible()
    assert dialog.text.text() == tr("window.preparing_planet_tables_optimization")
    assert dialog.bar.value() == dialog.STEPS // 2 and dialog.detail.text() == "tables from the library"

    # Cancel: the preparation stops, the optimization does not start.
    dialog.btn_cancel.click()
    settle(lambda: not w.tasks.busy)
    assert not w.tasks.busy and w.runs.tables_dialog is None and not optimized
    assert w.statusBar().currentMessage() == tr("worker.optimization_cancelled_ephemerides")

    # The tables become ready: the window closes and the optimization starts by itself.
    w.runs.start_optimization()
    settle(lambda: w.runs.tables_dialog is not None)
    assert len(shown) == 2
    gate.set()
    settle(lambda: not w.tasks.busy)
    assert optimized and errors and w.runs.tables_dialog is None

    # Ready: no window at all.
    optimized.clear()
    w.runs.start_optimization()
    settle(lambda: not w.tasks.busy)
    assert optimized and len(shown) == 2 and w.runs.tables_dialog is None
    w.close()
    settings.settings().clear()


def test_load_run_prepares_principia_tables_in_background(app, tmp_path, monkeypatch):
    """A result whose Principia planet tables are not computed yet (tens of seconds): load_run returns at once, the
    tables are prepared outside the window's thread with a modal progress window and the result is shown after them.
    A result loaded meanwhile with its tables ready wins over the waiting one; Cancel in the progress window and
    closing the window stop the preparation."""
    import shutil
    import threading
    import time
    from hermes.cancel import Cancelled
    from hermes.conic.model import Mga1dsm
    from hermes.gui import settings
    from hermes.gui.main_window import MainWindow
    settings.settings().clear()
    udp, traj, run = reference_run(tmp_path)
    other = run.with_name(run.name + "_copy")
    shutil.copytree(run, other)
    ready, gate, threads = threading.Event(), threading.Event(), []

    def prepare(self, on_message=None, stop=None, on_progress=None):
        threads.append(threading.current_thread())
        on_message("tables from the library")
        on_progress(0.5)
        while not gate.is_set():
            if stop.is_set():
                raise Cancelled()
            time.sleep(0.005)
        ready.set()
    monkeypatch.setattr(Mga1dsm, "ephemerides_ready", lambda self: ready.is_set())
    monkeypatch.setattr(Mga1dsm, "prepare_ephemerides", prepare)

    def settle(until):
        started = time.perf_counter()
        while not until() and time.perf_counter() - started < 10:
            app.processEvents()
            time.sleep(0.005)

    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    assert w.run_dir is None and w.jobs.ephemerides is not None
    assert not w.tasks.busy                       # a computation can still be started meanwhile
    dialog = w.jobs.tables_dialog
    assert dialog.isModal() and dialog.isVisible() and run.name in dialog.text.text()
    settle(lambda: dialog.bar.value() == dialog.STEPS // 2)
    assert dialog.bar.value() == dialog.STEPS // 2 and dialog.detail.text() == "tables from the library"
    gate.set()
    settle(lambda: w.run_dir == run)
    assert w.run_dir == run and w.report_view.plan is not None and w.jobs.ephemerides is None
    assert w.jobs.tables_dialog is None
    assert "tables from the library" in w.statusBar().currentMessage()       # kept after the window closed
    assert threads and threads[0] is not threading.main_thread()

    # Superseded: while the tables of `other` are prepared, `run` (tables ready) is loaded; `other` is not shown.
    ready.clear()
    gate.clear()
    w.load_run(other)
    assert w.run_dir == run and w.jobs.pending_load == (other, True)
    ready.set()
    w.load_run(run)
    assert w.jobs.pending_load is None
    gate.set()
    settle(lambda: w.jobs.ephemerides is None)
    assert w.run_dir == run

    # Cancel in the progress window: the preparation stops and the result is not shown.
    ready.clear()
    gate.clear()
    w.load_run(other)
    w.jobs.tables_dialog.btn_cancel.click()
    assert w.jobs.pending_load is None
    settle(lambda: w.jobs.ephemerides is None)
    assert w.jobs.ephemerides is None and w.jobs.tables_dialog is None and w.run_dir == run

    # Closing the window while the tables are prepared: the preparation stops.
    ready.clear()
    gate.clear()
    w.load_run(other)
    thread = w.jobs.ephemerides[0]
    w.close()
    assert thread.isFinished() and w.run_dir == run
    assert settings.settings().value("last_run_dir") == str(other)     # restored at the next start
    settings.settings().clear()


def test_restore_last_mission(app, tmp_path):
    """After a restart the window opens the last closed mission and the result being viewed."""
    from hermes.gui import settings
    from hermes.gui.main_window import MainWindow

    settings.settings().clear()
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    cfg = w.form.get_config()
    cfg.name = "Merkury 1969"
    w.form.name.setText("Merkury 1969")
    w.close()
    w2 = MainWindow(missions_root=tmp_path)
    assert w2.form.get_config().name == "Merkury 1969"
    assert w2.run_dir == run and w2.report_view.plan is not None
    w2.close()
    settings.settings().clear()


def test_settings_dialog_column_choice(app):
    """Settings dialog: with more than two columns the compared ones are chosen with check boxes."""
    from hermes.gui.compare_dialog import SettingsDialog
    from hermes.mission.config import MissionConfig
    cfg = MissionConfig.from_dict(MissionConfig().to_dict())
    other = MissionConfig.from_dict(cfg.to_dict())
    other.include_departure_burn = not cfg.include_departure_burn
    columns = [("a", cfg), ("b", cfg), ("c", other)]
    dlg = SettingsDialog(None, "t", columns)
    assert len(dlg.checks) == 3 and dlg.table.columnCount() == 4
    assert [key for key, _, diff in dlg.rows if diff] == ["include_departure_burn"]
    dlg.checks[2].setChecked(False)               # without the different variant: no differences
    assert dlg.table.columnCount() == 3 and not any(diff for *_, diff in dlg.rows) and not dlg.only_diff.isChecked()
    dlg.checks[1].setChecked(False)
    assert dlg.table.columnCount() == 2 and not dlg.only_diff.isEnabled()
    dlg.checks[0].setChecked(False)               # the last one stays
    assert dlg.checks[0].isChecked() and dlg.table.columnCount() == 2
    dlg.checks[2].setChecked(True)
    assert dlg.table.columnCount() == 3 and dlg.only_diff.isChecked()
    assert not SettingsDialog(None, "t", columns[:2]).checks


def test_settings_dialog_select_all(app):
    """Settings dialog: "Select all" and "Deselect all" (the active column stays) with one table rebuild each."""
    from hermes.gui.compare_dialog import SettingsDialog
    from hermes.mission.config import MissionConfig
    cfg = MissionConfig.from_dict(MissionConfig().to_dict())
    other = MissionConfig.from_dict(cfg.to_dict())
    other.include_departure_burn = not cfg.include_departure_burn
    dlg = SettingsDialog(None, "t", [("a", cfg), ("b", cfg), ("c", other), ("d", other)])
    assert dlg.table.columnCount() == 5
    dlg.btn_deselect_all.click()
    assert [c.isChecked() for c in dlg.checks] == [True, False, False, False] and dlg.table.columnCount() == 2
    dlg.checks[2].setChecked(True)
    assert dlg.table.columnCount() == 3
    dlg.btn_select_all.click()
    assert all(c.isChecked() for c in dlg.checks) and dlg.table.columnCount() == 5
    assert SettingsDialog(None, "t", [("a", cfg), ("b", other)]).btn_select_all is None
    # The active column (the current variant) is the one that stays, also when the last one is unchecked.
    dlg = SettingsDialog(None, "t", [("a", cfg), ("b", cfg), ("c", other), ("d", other)], active=2)
    dlg.btn_deselect_all.click()
    assert [c.isChecked() for c in dlg.checks] == [False, False, True, False] and dlg.table.columnCount() == 2
    dlg.checks[2].setChecked(False)
    assert dlg.checks[2].isChecked() and dlg.table.columnCount() == 2


def test_mission_variants(app, tmp_path, monkeypatch):
    """Variants: a new variant copies the settings and has its own results; History shows the current
    variant's results and, separately, labeled by name, the others'; loading another variant's result
    switches the variant."""
    from hermes.mission import mission_store, run_store
    from hermes.gui.compare_dialog import settings_rows
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    udp, traj, run = reference_run(tmp_path)
    mission = run.parent.parent
    w = MainWindow(missions_root=tmp_path)
    w.missions.open_mission(mission)
    assert w.run_dir == run and w.variant_box.count() == 1 and not w.btn_variant_delete.isEnabled()
    base = w.form.get_config()

    w.missions.new_variant("Szybszy")
    assert w.mission.current == "v2" and w.variant_box.currentText() == "Szybszy"
    assert w.form.get_config() == base and w.run_dir is None
    saved = mission_store.read_mission(mission)
    assert saved.current == "v2" and [v.name for v in saved.variants] == ["Podstawowy", "Szybszy"]
    w.form.dep_burn.setChecked(not base.include_departure_burn)
    w.missions.save_mission()
    assert mission_store.read_mission(mission).variant("v1").config == base

    # History: the current variant's results (none), then the greyed-out results of others.
    h = w.history
    assert h.table.rowCount() == 1 and h.run_at(0) == run
    assert h.table.item(0, h.COL_VARIANT).text() == "Podstawowy" and h.table.item(0, h.COL_ID).text() == "Podstawowy - 1"
    assert h.table.item(0, h.COL_DATE).text() == run_store.run_created(run, run_store.read_result(run)).strftime(
        "%Y-%m-%d %H:%M:%S")
    assert h.table.item(0, h.COL_LATEST).text() == "★"

    # Settings preview: only the changed field differs.
    rows = settings_rows([(v.name, v.config) for v in w.mission.variants])
    assert [key for key, _, diff in rows if diff] == ["include_departure_burn"]
    shown = []

    class FakeDialog:
        def __init__(self, parent, title, columns):
            shown.append((title, columns))

        def exec(self):
            pass
    monkeypatch.setattr(main_window, "SettingsDialog", FakeDialog)
    w.history.table.selectRow(0)
    w.history.btn_settings.click()
    (title, columns), = shown
    assert columns[0][0] == f"{run.name}  [Podstawowy]" and columns[0][1] == base
    assert columns[1][1].include_departure_burn != base.include_departure_burn

    # Switching the variant: the form gets its settings, the window - its latest result.
    w.missions.select_variant("v1")
    assert w.form.get_config() == base and w.run_dir == run
    w.missions.select_variant("v2")
    assert w.form.get_config().include_departure_burn != base.include_departure_burn and w.run_dir is None
    # The mission name is shared by the variants.
    w.form.name.setText("Nowa nazwa misji")
    w.missions.save_mission()
    assert {v.config.name for v in mission_store.read_mission(mission).variants} == {"Nowa nazwa misji"}
    base.name = "Nowa nazwa misji"
    # Loading another variant's result switches to that variant.
    w.load_run(run)
    assert w.mission.current == "v1" and w.variant_box.currentText() == "Podstawowy"
    assert mission_store.current_variant(mission) == "v1"

    w.missions.rename_variant("Bazowy")
    assert mission_store.read_mission(mission).variant("v1").name == "Bazowy"
    w.missions.select_variant("v2")
    w.confirm_delete = lambda text: True
    w.missions.delete_variant()
    assert [v.id for v in mission_store.read_mission(mission).variants] == ["v1"] and w.run_dir == run
    assert run_store.latest_run(mission) == run
    w.close()


def test_progress_saved_and_restored(app, tmp_path, monkeypatch):
    """Optimization and n-body progress is saved in the result folder (optimize.log, nbody.log,
    progress.json) and returns to the Progress and N-body tabs after loading the result in a new window."""
    from hermes.mission import run_store
    from hermes.mission.config import OptimizerSettings
    from hermes.conic.optimize import Progress
    import hermes.gui.worker as worker_mod
    from hermes.gui.main_window import MainWindow

    udp, traj, run = reference_run(tmp_path)

    def fake_optimize(udp, settings, x_start, on_progress=None, stop=None, stop_polish=None):
        on_progress(Progress("search", 0.5, 1e7, 0, 3, found=False))   # random population: not saved
        on_progress(Progress("search", 1.0, 9000.0, 3, 3, phase_finished=True, phase_elapsed=1.0))
        on_progress(Progress("hops", 2.0, 8000.0, 4, 4, phase_finished=True, prev_best_dv=9000.0,
                             phase_elapsed=1.0))
        on_progress(Progress("end", 3.0, 7000.0, 1, 1, phase_finished=True, prev_best_dv=8000.0,
                             phase_elapsed=1.0))
        return traj_x(run)

    def fake_nbody(udp, traj, principia_dir, run_dir, previous, say, stop, finish, on_progress):
        say("start n-ciał")
        on_progress(0, 5000.0)
        on_progress(1, 4900.0)
        raise RuntimeError("przerwane w teście")

    monkeypatch.setattr(worker_mod, "optimize", fake_optimize)
    monkeypatch.setattr(worker_mod, "_recalc", fake_nbody)
    w = worker_mod.OptimizeWorker(udp.config, OptimizerSettings(islands=1, pop=10, gen=10, rounds=1),
                                  run.parent.parent)
    done = []
    w.finished.connect(done.append)
    w.run()
    new_run = done[0]
    saved = run_store.load_progress(new_run)
    assert saved["conic_units"] == [(3.0, 9000.0, 1.0), (7.0, 8000.0, 2.0), (8.0, 7000.0, 3.0)]
    assert saved["conic_unit_phases"] == [(3.0, run_store.CONIC_PHASE_HOPS), (7.0, run_store.CONIC_PHASE_POLISHING)]
    assert saved["conic"] == [] and run_store.conic_elapsed(new_run) == 3.0
    log = "\n".join(run_store.read_log(new_run / run_store.OPTIMIZE_LOG))
    assert "=== optymalizacja" in log and "search: 3/3 starts, best Δv 9.000 km/s" in log
    assert "hops: 4/4, best Δv 8.000 km/s (-1.000 vs the search)" in log
    assert "after polishing: Δv 7.000 km/s" in log and "Wyniki zapisane w:" in log

    nb = worker_mod.NbodyWorker(udp, traj, new_run)
    nb.run()                                   # n-body points saved despite the error
    assert run_store.load_progress(new_run)["nbody"] == [(0.0, 5000.0), (1.0, 4900.0)]

    window = MainWindow(missions_root=tmp_path)
    window.load_run(new_run)
    assert window.progress.conic.values == [9000.0, 8000.0, 7000.0]
    assert window.progress.conic.ax.get_xlim() == (0, 8)              # computation units, from 0
    assert window.progress.conic.marks == [3.0, 7.0]                   # hop stage and polishing began
    assert "hops: 4/4" in window.progress.conic.log.toPlainText()
    assert "7.000 km/s" in window.progress.conic.status.text()
    assert window.progress.nbody.values == [5000.0, 4900.0]
    assert "start n-ciał" in window.progress.nbody.log.toPlainText()
    assert "przerwane w teście" in window.nbody.log.toPlainText()
    # A result from an older version (without saved progress) clears the tab.
    window.load_run(run)
    assert window.progress.conic.values == [] and window.progress.nbody.values == []
    assert "nie ma zapisanego przebiegu" in window.progress.conic.status.text()
    window.close()


def test_workflow_pills_and_mission_list(app, tmp_path, monkeypatch):
    """The workflow bar is shown on every tab, also on the Report tab (no separate N-body tab); Load opens
    a mission chosen from the list."""
    from hermes import __version__
    from hermes.gui.workflow_bar import WorkflowStep
    from hermes.gui import settings
    from hermes.gui.main_window import MainWindow
    settings.settings().clear()     # windows closed by earlier tests would restore their mission
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    assert __version__ and __version__ in w.windowTitle()
    assert w.tabs.indexOf(w.nbody) < 0 and w.report_tab.isAncestorOf(w.nbody)
    w.show()
    app.processEvents()
    for show in (lambda: w.tabs.setCurrentWidget(w.report_tab), lambda: w.show_trajectory_view(w.flybys)):
        show()
        assert not w.workflow.isHidden() and w.workflow.isAncestorOf(w.workflow.pill(WorkflowStep.NBODY))

    # Load: a list of the saved and the ready-made missions; cancelling changes nothing.
    from hermes.gui.mission_list_dialog import MissionListDialog
    shown, choice = [], [None]

    def fake_exec(dialog):
        shown.append([dialog.list.item(k).text() for k in range(dialog.list.count())])
        dialog.choice = choice[0]
        return choice[0] is not None

    monkeypatch.setattr(MissionListDialog, "exec", fake_exec)
    w.missions.load_mission_dialog()
    assert any(t.startswith("Gotowa: ") for t in shown[0]) and w.mission.dir is None
    choice[0] = (str(run.parent.parent), False)
    w.missions.load_mission_dialog()
    assert w.mission.dir == run.parent.parent and w.run_dir == run
    w.close()


@pytest.fixture
def work_dirs(app, tmp_path, monkeypatch):
    """(old, new) work folders, the old one in use; the environment and the setting are restored after the test."""
    from hermes import runtime_env
    from hermes.gui.settings import WORK_DIR, settings
    monkeypatch.setenv(runtime_env.HOME_ENV, str(tmp_path / "old"))
    yield tmp_path / "old", tmp_path / "new"
    settings().remove(WORK_DIR)


def _answer(monkeypatch, *answers):
    """The answers to the next questions about unsaved changes, in order (more questions: an error); the ones left."""
    from PySide6.QtWidgets import QMessageBox
    left = list(answers)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: left.pop(0))
    return left


def _is_empty(w):
    """The window as after Mission > New: an unsaved empty mission, no run, nothing to save."""
    return (w.mission_dir() is None and w.mission.config.name == MissionConfig().name and w.run_dir is None
            and w.udp is None and w.history.table.rowCount() == 0 and not w.missions.has_unsaved_changes())


def test_choose_work_dir(app, work_dirs, monkeypatch):
    """Settings → Work folder takes effect at once: new missions, the list of missions and the planet positions use the
    new folder; the open mission is closed with its run and stays in its folder, and the next start does not open it.
    The folder in use: nothing changes, nothing is said."""
    from hermes import runtime_env
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import WORK_DIR, settings
    from hermes.mission import mission_store
    from hermes.nbody.cache import default_cache_dir
    old, new = work_dirs
    shown = []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *a: shown.append(a[2]))
    _answer(monkeypatch)                  # no question without unsaved changes
    _, _, run = reference_run(old / "missions")
    folder = run.parent.parent
    w = MainWindow()
    w.missions.open_mission(folder)
    w.missions.save_last()                # as the last closed mission
    assert w.mission_dir() == folder and w.run_dir == run and w.history.table.rowCount() == 1 and not shown
    w.choose_work_dir(str(old))
    assert w.mission_dir() == folder and w.run_dir == run and not shown
    w.choose_work_dir(str(new))
    assert settings().value(WORK_DIR) == str(new) and runtime_env.home() == new
    assert default_cache_dir() == new / "nbody_cache" and str(new) in w.work_dir_action.toolTip()
    assert len(shown) == 1 and all(str(p) in shown[0] for p in (new, old, folder))
    assert _is_empty(w) and w.missions_root == new / "missions"
    assert mission_store.list_missions(old / "missions") and run.is_dir()
    other = MainWindow()                  # the next start, also when this session is not closed properly
    assert _is_empty(other)
    other.close()
    w.form.name.setText("B")
    w.missions.save_mission_named()
    assert w.mission_dir() == new / "missions" / "B"
    assert [n for n, _ in mission_store.list_missions(w.missions_root)] == ["B"]
    w.close()


@pytest.mark.parametrize("saved_before", [True, False])
def test_choose_work_dir_unsaved_changes(app, work_dirs, monkeypatch, saved_before):
    """Unsaved changes of the open mission, saved before or never: Cancel, and a save that did not happen, keep the
    folder and the mission; Save saves into the previous folder; Discard drops them. The same folder: no question."""
    from PySide6.QtWidgets import QMessageBox
    from hermes import runtime_env
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import WORK_DIR, settings
    from hermes.mission import mission_store
    old, new = work_dirs
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
    w = MainWindow()
    w.missions.new_mission()
    w.form.name.setText("A")
    if saved_before:
        w.missions.save_mission_named()
    folder = w.mission_dir()
    assert (folder is not None) == saved_before
    w.form.probe_name.setText("Mariner")
    answers = _answer(monkeypatch, QMessageBox.Cancel, QMessageBox.Save)

    def nothing_changed():
        return (runtime_env.home() == old and w.missions_root == old / "missions" and w.mission_dir() == folder
                and w.form.probe_name.text() == "Mariner" and w.missions.has_unsaved_changes())
    w.choose_work_dir(str(old))
    assert len(answers) == 2 and nothing_changed()
    settings().remove(WORK_DIR)
    w.choose_work_dir(str(new))
    assert len(answers) == 1 and nothing_changed() and not shown
    w.form.name.setText("")                             # Save refuses a mission without a name
    w.choose_work_dir(str(new))
    assert not answers and nothing_changed() and shown == [tr("window.mission_name_empty")]
    assert settings().value(WORK_DIR) is None
    w.form.name.setText("A")
    _answer(monkeypatch, QMessageBox.Save)
    w.choose_work_dir(str(new))
    saved = old / "missions" / "A"
    assert mission_store.read_mission(saved).config.probe_name == "Mariner"
    assert runtime_env.home() == new and _is_empty(w) and mission_store.list_missions(w.missions_root) == []
    assert len(shown) == 2 and str(saved) in shown[1]
    # Discard, back to the previous folder.
    if saved_before:
        w.missions.open_mission(saved)
    w.form.probe_name.setText("Pioneer")
    _answer(monkeypatch, QMessageBox.Discard)
    w.choose_work_dir(str(old))
    assert runtime_env.home() == old and _is_empty(w) and len(shown) == 3
    assert (tr("window.work_folder_mission_closed", path=saved) in shown[2]) == saved_before
    assert mission_store.read_mission(saved).config.probe_name == "Mariner"
    assert mission_store.list_missions(new / "missions") == []
    w.close()


@pytest.fixture
def ksp_dirs(work_dirs, tmp_path, monkeypatch):
    """(A, B): two KSP installs, copies of the bundled RSS configuration, A in use; B has no Vesta. The check of the
    Principia library is left out."""
    import re
    import shutil
    from hermes.game import install
    from hermes.gui.settings import settings
    from hermes.principia import config as principia_cfg
    a, b = tmp_path / "A", tmp_path / "B"
    for ksp in (a, b):
        shutil.copytree(principia_cfg.bundled_dir(), ksp / "GameData" / "Principia" / "real_solar_system")
        (ksp / "GameData" / "RealSolarSystem").mkdir()
    for file in (b / "GameData" / "Principia" / "real_solar_system").glob("*.cfg"):
        text = file.read_text(encoding="utf-8")
        file.write_text(re.sub(r"(name\s*=\s*)Vesta\b", r"\1Other", text), encoding="utf-8")
    monkeypatch.setattr("hermes.gui.principia_version.check", lambda window: None)
    monkeypatch.setattr(install, "KSP_DIRS", [])
    monkeypatch.setenv(install.KSP_ENV, str(a))
    yield a, b
    settings().clear()


def _offered(w, row):
    combo = w.form.table.cellWidget(row, w.form.table.COL_BODY)
    return [combo.itemData(i) for i in range(combo.count())]


def test_work_folder_switches_the_ksp_folder(app, work_dirs, ksp_dirs, monkeypatch, tmp_path):
    """A work folder without the file gets the KSP folder in use; one that remembers another install switches to it, with
    the settings, the bodies on offer and the Talaria link; the message names both folders. A remembered folder that is
    gone: the one in use stays, the user is told, the file is kept."""
    from hermes.game import install
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import FOLDER_FILE, KSP_DIR, remember_ksp_dir, settings, work_folder_ksp_dir
    old, new = work_dirs
    a, b = ksp_dirs
    remember_ksp_dir(b)                   # of the old folder, not read before it is chosen
    shown, changed = [], []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *args: shown.append(args[2]))
    w = MainWindow()
    w.nbody.ksp_dir_changed.connect(lambda: changed.append(install.ksp_dir()))
    assert "vesta" in _offered(w, 0)
    w.choose_work_dir(str(new))
    assert install.ksp_dir() == a == work_folder_ksp_dir(new) and not changed
    assert str(new) in shown[0] and str(a) in shown[0]
    w.choose_work_dir(str(old))
    assert install.ksp_dir() == b and changed == [b] and settings().value(KSP_DIR) == str(b)
    assert str(old) in shown[1] and str(b) in shown[1] and str(a) not in shown[1]
    assert "vesta" not in _offered(w, 0) and "mars" in _offered(w, 0) and _is_empty(w)
    text = '{"ksp_dir": "%s"}' % (tmp_path / "gone")
    (new / FOLDER_FILE).write_text(text, encoding="utf-8")
    w.choose_work_dir(str(new))
    assert install.ksp_dir() == b and changed == [b] and (new / FOLDER_FILE).read_text(encoding="utf-8") == text
    assert all(str(p) in shown[2] for p in (new, b, tmp_path / "gone")) and len(shown) == 3
    w.close()


def test_work_folder_does_not_remember_a_removed_install(app, work_dirs, ksp_dirs, monkeypatch, tmp_path):
    """The KSP folder in use is gone: a work folder without the file does not get it."""
    from hermes.game import install
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import FOLDER_FILE
    _, new = work_dirs
    shown = []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *args: shown.append(args[2]))
    w = MainWindow()
    monkeypatch.setenv(install.KSP_ENV, str(tmp_path / "gone"))
    w.choose_work_dir(str(new))
    assert len(shown) == 1 and not (new / FOLDER_FILE).exists() and not (tmp_path / "gone").exists()
    w.close()


def test_ksp_folder_change_keeps_the_mission(app, work_dirs, ksp_dirs, monkeypatch):
    """Settings → KSP folder writes the folder to the work folder; the open mission stays, without changes to save, and
    its body the new planet pack lacks stays on its list only. A file that cannot be written: a warning."""
    from hermes.game import install
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import FOLDER_FILE, work_folder_ksp_dir
    from hermes.gui.views import nbody
    from hermes.mission.config import Leg
    old, _ = work_dirs
    a, b = ksp_dirs
    warned = []
    monkeypatch.setattr(nbody.QMessageBox, "warning", lambda *args: warned.append(args[2]))
    monkeypatch.setattr(nbody.QFileDialog, "getExistingDirectory", lambda *args: str(b / "GameData"))
    w = MainWindow()
    w.missions.new_mission()
    w.form.set_config(MissionConfig(name="V", legs=[Leg("earth", [150, 300]), Leg("mars", [150, 300])], target="vesta"))
    w.missions.save_mission_named()
    folder = w.mission_dir()
    config = w.form.get_config()
    assert "vesta" in _offered(w, 0) and not w.missions.has_unsaved_changes()
    w.nbody.dir_action.trigger()
    assert install.ksp_dir() == b == work_folder_ksp_dir(old) and not warned
    assert w.mission_dir() == folder and w.form.get_config() == config and not w.missions.has_unsaved_changes()
    assert "vesta" not in _offered(w, 0) and _offered(w, 2)[-1] == "vesta"
    (old / FOLDER_FILE).unlink()
    (old / FOLDER_FILE).mkdir()
    w.nbody.dir_action.trigger()
    assert len(warned) == 1 and str(old / FOLDER_FILE) in warned[0]
    w.close()


def _damage(ksp, how):
    """Damages the Principia configuration of the install ``ksp``."""
    import shutil
    folder = ksp / "GameData" / "Principia" / "real_solar_system"
    if how == "missing":
        shutil.rmtree(folder)
        return
    for file in folder.glob("*.cfg"):
        text = file.read_text(encoding="utf-8")
        file.write_text({"cut": text[:len(text) // 2], "no value": text.replace("gravitational_parameter", "gp"),
                         "no node": text.replace("principia_gravity_model", "other")}[how], encoding="utf-8")


@pytest.mark.parametrize("how", ["missing", "cut", "no value", "no node"])
def test_unusable_principia_configuration(app, work_dirs, ksp_dirs, monkeypatch, how):
    """An install whose Principia configuration is missing or damaged is refused, by the work folder that remembers it
    (its file stays) and by Settings → KSP folder; a window that starts with it opens and says what is wrong."""
    from hermes.game import install
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import FOLDER_FILE
    from hermes.gui.views import nbody
    _, new = work_dirs
    a, b = ksp_dirs
    _damage(b, how)
    new.mkdir()
    text = '{"ksp_dir": "%s"}' % b
    (new / FOLDER_FILE).write_text(text, encoding="utf-8")
    shown, warned, changed = [], [], []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *args: shown.append(args[2]))
    monkeypatch.setattr(nbody.QMessageBox, "warning", lambda *args: warned.append(args[2]))
    monkeypatch.setattr(nbody.QFileDialog, "getExistingDirectory", lambda *args: str(b))
    w = MainWindow()
    usable = w.nbody.source.text()
    w.nbody.ksp_dir_changed.connect(lambda: changed.append(install.ksp_dir()))
    w.choose_work_dir(str(new))
    assert install.ksp_dir() == a and not changed and (new / FOLDER_FILE).read_text(encoding="utf-8") == text
    assert len(shown) == 1 and all(str(p) in shown[0] for p in (new, a, b)) and "vesta" in _offered(w, 0)
    w.nbody.dir_action.trigger()
    assert install.ksp_dir() == a and not changed and len(warned) == 1 and warned[0] in shown[0]
    w.close()
    install.set_ksp_dir(b)                 # e.g. damaged since the last start
    w = MainWindow()
    if how != "missing":                   # then the bundled copy, as without an install
        assert warned[0] in w.nbody.source.text() and w.nbody.source.text() != usable
        assert "vesta" not in _offered(w, 0) and "mars" in _offered(w, 0)
    w.close()


def test_work_folder_change_tells_the_file_was_not_written(app, work_dirs, ksp_dirs, monkeypatch):
    """A new work folder the KSP folder cannot be written to: used, and the message says so."""
    from hermes import runtime_env
    from hermes.game import install, talaria
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    from hermes.i18n import tr
    _, new = work_dirs
    error, shown = PermissionError("locked"), []

    def refuse(*args):
        raise error
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *args: shown.append(args[2]))
    w = MainWindow()
    monkeypatch.setattr(talaria, "write_json", refuse)
    w.choose_work_dir(str(new))
    assert runtime_env.home() == new and install.ksp_dir() == ksp_dirs[0]
    assert len(shown) == 1 and tr("view.ksp_folder_not_saved", error=error) in shown[0]
    w.close()


def test_ksp_folder_change_fails_halfway(app, work_dirs, ksp_dirs, monkeypatch):
    """An error in the check of the library or in the lists of bodies: the Talaria link is on again, and the lists keep
    their body and their signals."""
    from hermes.astro import bodies
    from hermes.gui.main_window import MainWindow

    def fail(*args):
        raise RuntimeError("failed")
    w = MainWindow()
    combo = w.form.table.cellWidget(0, w.form.table.COL_BODY)
    body = combo.currentData()
    w.corrections.set_link(True)
    for target in ("hermes.gui.principia_version.check", bodies.__name__ + ".selectable"):
        with monkeypatch.context() as m:
            m.setattr(target, fail)
            with pytest.raises(RuntimeError):
                w._ksp_dir_changed()
        assert w.corrections.talaria.enabled and combo.currentData() == body and not combo.signalsBlocked()
    w.close()


def test_link_waits_for_the_check_of_the_library(app, work_dirs, ksp_dirs, monkeypatch):
    """After a change of the KSP folder the Talaria link is off while the user may be asked about its Principia library:
    a request waiting in the new folder computes nothing before the answer. A link that was off stays off."""
    from hermes.gui.main_window import MainWindow
    seen = []
    w = MainWindow()
    monkeypatch.setattr("hermes.gui.principia_version.check",
                        lambda window: seen.append((window.corrections.talaria.enabled, "vesta" in _offered(w, 0))))
    w.corrections.set_link(True)
    w.nbody.set_ksp_dir(ksp_dirs[1])
    assert seen == [(False, False)] and w.corrections.talaria.enabled
    w.corrections.set_link(False)
    w.nbody.set_ksp_dir(ksp_dirs[0])
    assert seen[1:] == [(False, True)] and not w.corrections.talaria.enabled
    w.close()


def test_choose_work_dir_not_while_computing(app, work_dirs, monkeypatch):
    """A computation of the window or the planet tables of a result being loaded: the work folder stays, with a
    message, and the folder is not asked for."""
    from hermes import runtime_env
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import WORK_DIR, settings
    old, new = work_dirs
    shown = []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *a: shown.append(a[2]))
    monkeypatch.setattr(main_window.QFileDialog, "getExistingDirectory", lambda *a: pytest.fail("asked for a folder"))
    w = MainWindow()
    for owner, name in ((w.tasks, "thread"), (w.jobs, "ephemerides")):
        with monkeypatch.context() as m:
            m.setattr(owner, name, object())
            w.work_dir_action.trigger()
            w.choose_work_dir(str(new))
    assert shown == [tr("window.computation_running_wait_finish_or")] * 4
    assert runtime_env.home() == old and not new.exists() and settings().value(WORK_DIR) is None
    w.close()


def test_choose_work_dir_computation_during_the_question(app, work_dirs, monkeypatch):
    """A request of the Talaria mod starts a computation while the user answers the question: the folder and the
    mission stay."""
    from PySide6.QtWidgets import QMessageBox
    from hermes import runtime_env
    from hermes.gui.main_window import MainWindow
    old, new = work_dirs
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
    w = MainWindow()
    w.missions.new_mission()
    w.form.probe_name.setText("Mariner")
    with monkeypatch.context() as m:
        m.setattr(QMessageBox, "question",
                  lambda *a, **k: (m.setattr(w.tasks, "thread", object()), QMessageBox.Discard)[1])
        w.choose_work_dir(str(new))
    assert shown == [tr("window.computation_running_wait_finish_or")]
    assert runtime_env.home() == old and w.form.probe_name.text() == "Mariner"
    w.close()


def test_choose_work_dir_refused(app, work_dirs, monkeypatch):
    """A folder that cannot be written to (no question about unsaved changes), or where the crash log cannot go on
    (after the question): a warning, and everything stays in the folder in use, with the mission open."""
    from PySide6.QtWidgets import QMessageBox
    from hermes import crash_log, runtime_env
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import WORK_DIR, settings
    old, new = work_dirs
    shown, moved = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append(a[2]))
    monkeypatch.setattr(crash_log, "move_to", moved.append)
    w = MainWindow()
    w.missions.new_mission()
    w.form.probe_name.setText("Mariner")
    answers = _answer(monkeypatch, QMessageBox.Discard)
    new.write_text("a file, not a folder", encoding="utf-8")
    w.choose_work_dir(str(new))
    assert len(shown) == 1 and str(new) in shown[0] and str(old) in shown[0] and not moved and len(answers) == 1
    new.unlink()

    def refuse(folder):
        raise PermissionError("log")
    monkeypatch.setattr(crash_log, "move_to", refuse)
    w.choose_work_dir(str(new))
    assert len(shown) == 2 and not answers and list(new.iterdir()) == []
    assert runtime_env.home() == old and w.missions_root == old / "missions" and settings().value(WORK_DIR) is None
    assert str(old) in w.work_dir_action.toolTip()
    assert w.form.probe_name.text() == "Mariner" and w.missions.has_unsaved_changes()
    w.close()


def test_reset_and_method_buttons(app, tmp_path):
    """Reset of the simulation settings is shown in every step; the n-body method has one button, in the N-body step's
    panel; both are locked while the form is."""
    from hermes.gui.workflow_bar import WorkflowStep
    from hermes.gui.main_window import MainWindow
    w = MainWindow(missions_root=tmp_path)
    w.show()
    app.processEvents()
    reset = w.form.btn_reset
    w.form.merge_moons.setChecked(False)
    for step in (WorkflowStep.NBODY, WorkflowStep.FLIGHT, WorkflowStep.PLAN):
        w._set_shown_step(step)
        assert reset.isVisible() and reset.isEnabled()
    method = w.form.nbody_method
    assert not hasattr(w.nbody, "multiple_shooting") and w._step_panels[WorkflowStep.NBODY].isAncestorOf(method)
    for on in (True, False):
        method.setChecked(on)
        assert w.form.get_config().nbody_method == ("multiple_shooting" if on else "sequential")
    w.set_form_enabled(False)
    assert not reset.isEnabled() and not method.isEnabled()
    # A locked form can still be looked through: the sections collapse and expand, only their fields are locked.
    section = w.form.sections["launch"]
    assert section.button.isEnabled() and not section.box.isEnabled()
    assert not w.form.sections["optimizer"].header.isEnabled()
    expanded = section.expanded
    section.button.click()
    assert section.expanded != expanded and section.box.isVisibleTo(w.form) == (not expanded)
    section.button.click()
    w.set_form_enabled(True)
    assert reset.isEnabled() and method.isEnabled() and section.box.isEnabled()
    assert w.form.sections["optimizer"].header.isEnabled()
    w.close()


def test_run_row_and_header_buttons(app, tmp_path):
    """The left panel of each workflow step: Plan holds the plan sections, N-body the n-body sections and the Principia
    model line, Flight the sending to the game, the probe state, the correction and the Corrections list. The start and
    Stop buttons of Plan and N-body are at the right end of the workflow bar, at the same place in both steps, a second
    Send to KSP button of Flight ends where Stop ends; their warm start toggles are on the steps' pills, visible
    in every step. The fields next to the section titles stay visible when a section is collapsed."""
    from PySide6.QtCore import QRect
    from hermes.gui.workflow_bar import WorkflowStep
    from hermes.gui.main_window import MainWindow
    w = MainWindow(missions_root=tmp_path)
    w.show()
    app.processEvents()
    form, nb = w.form, w.nbody
    plan, nbody = w._step_panels[WorkflowStep.PLAN], w._step_panels[WorkflowStep.NBODY]
    assert w.step_panels.currentWidget() is plan
    assert plan.isAncestorOf(form)
    for widget in (form.nbody_page, form.nbody_method, nb.source, w.starts_from):
        assert nbody.isAncestorOf(widget)
    # No quick test and no "Next" links (the workflow pills lead to the next step).
    assert not any(hasattr(owner, name) for owner, name in ((form, "quick"), (w, "btn_next_nbody"),
                                                            (w, "btn_next_flight")))
    assert all(plan.isAncestorOf(form.sections[key]) for key in form.PLAN_SECTIONS)
    assert all(nbody.isAncestorOf(form.sections[key]) for key in form.NBODY_SECTIONS)
    flight = w._step_panels[WorkflowStep.FLIGHT]
    for widget in (nb.btn_ksp, nb.talaria_link, w.btn_flight_folder, w.send_what, nb.btn_talaria_load, nb.btn_manual,
                   nb.krpc_toggle, nb.krpc_box, nb.state_label, nb.btn_copy_vessel, nb.tcm_delay, nb.sync_bodies,
                   nb.btn_resume, nb.btn_resume_next, nb.corrections_list, nb.btn_delete_corrections):
        assert flight.isAncestorOf(widget) and not nb.isAncestorOf(widget)   # the n-body page holds the report only
    controls = {WorkflowStep.PLAN: (w.btn_run, w.btn_stop), WorkflowStep.NBODY: (nb.btn_run, nb.btn_stop),
                WorkflowStep.FLIGHT: (nb.btn_ksp_bar,)}
    toggles = {WorkflowStep.PLAN: form.warm_start, WorkflowStep.NBODY: nb.warm_start}
    place = lambda widget: QRect(widget.mapTo(w.workflow, widget.rect().topLeft()), widget.size())
    places = {}
    for step, widgets in controls.items():
        w._set_shown_step(step)
        for _ in range(3):
            app.processEvents()
        assert all(x.isVisible() == (x in widgets) for row in controls.values() for x in row)
        assert all(w.workflow.isAncestorOf(x) for x in widgets)
        for s, toggle in toggles.items():
            assert toggle.isVisible() and place(w.workflow.pill(s)).contains(place(toggle))
        places[step] = [place(x) for x in (w.workflow.pill(WorkflowStep.PLAN), *widgets)]
    pill, run, stop = places[WorkflowStep.PLAN]
    flight_pill, send = places[WorkflowStep.FLIGHT]
    assert places[WorkflowStep.NBODY] == [pill, run, stop] and flight_pill == pill
    assert (send.right(), send.top(), send.bottom()) == (stop.right(), stop.top(), stop.bottom())
    assert (run.top(), run.bottom()) == (stop.top(), stop.bottom()) == (pill.top(), pill.bottom())
    assert run.right() < stop.left()
    assert w._step_panels[WorkflowStep.PLAN].layout().count() == 1         # nothing under the form's page
    w._set_shown_step(WorkflowStep.PLAN)
    assert w.btn_run.isEnabled()
    w.clear_results("")
    assert w.workflow.pill(WorkflowStep.NBODY).isEnabled()          # also without a plan (its page says so)
    assert w.starts_from.text() == tr("workflow.starts_from_none") and w.starts_from.property("missing")
    assert not nb.btn_run.isEnabled() and nb.btn_run.toolTip() == tr("view.recalculate_needs_plan")
    w.set_form_enabled(False)
    assert not any(b.isEnabled() for b in (form.warm_start, form.nbody_method))
    w.set_form_enabled(True)
    assert all(b.isEnabled() for b in (form.warm_start, form.nbody_method))
    for key, field in (("model", form.nbody_max_iter), ("optimizer", form.rounds)):
        section = form.sections[key]
        assert section.header.isAncestorOf(field)
        section.button.setChecked(False)           # visible also when the section is collapsed
        assert field.isVisibleTo(section) and not section.box.isVisibleTo(section)
    assert form.rounds.parentWidget().isEnabled()
    assert form.warm_start.text().startswith(tr("form.warm_start"))
    assert nb.warm_start.text().startswith(tr("form.warm_start"))
    # The conic optimization starts from the latest result by default.
    assert form.warm_start.isChecked() and not nb.warm_start.isChecked()
    w.close()


def test_start_and_stop_widths(app, tmp_path):
    """The start button (in Flight: Send to KSP) takes the room the pills leave, from its least width in a narrow window
    up to twice that width; it does not move with the step or with Stop's text and state, and does not widen the window
    or move the pills."""
    from PySide6.QtCore import QRect
    from hermes.gui.main_window import MainWindow
    from hermes.gui.workflow_bar import WorkflowStep
    w = MainWindow(missions_root=tmp_path)
    w.show()
    nb, bar = w.nbody, w.workflow
    place = lambda widget: QRect(widget.mapTo(w, widget.rect().topLeft()), widget.size())

    def places(width):
        w.resize(width, 950)
        out = []
        for step, start, stop in ((WorkflowStep.PLAN, w.btn_run, w.btn_stop),
                                  (WorkflowStep.NBODY, nb.btn_run, nb.btn_stop)):
            w._set_shown_step(step)
            for enabled, text in ((False, "■  Stop"), (True, "■  Stop"), (True, tr("window.skip_polishing"))):
                stop.setEnabled(enabled)
                stop.setText(text)
                for _ in range(3):
                    app.processEvents()
                assert stop.width() >= stop.sizeHint().width()
                out.append([place(x) for x in (start, stop, *(bar.pill(s) for s in WorkflowStep))])
            stop.setText("■  Stop")
        assert all(p == out[0] for p in out)
        w._set_shown_step(WorkflowStep.FLIGHT)
        for _ in range(3):
            app.processEvents()
        send, *flight_pills = [place(x) for x in (nb.btn_ksp_bar, *(bar.pill(s) for s in WorkflowStep))]
        assert flight_pills == out[0][2:] and send.right() == out[0][1].right()
        assert nb.btn_ksp_bar.minimumWidth() == w.btn_run.minimumWidth()
        assert nb.btn_ksp_bar.maximumWidth() == w.btn_run.maximumWidth()
        return out[0]

    app.processEvents()
    bar_width = bar.minimumSizeHint().width()
    least = w.minimumSizeHint().width()
    narrow, _, *_ = places(least)
    assert w.width() == least and narrow.width() == w.btn_run.minimumWidth() >= w.btn_run.sizeHint().width()
    wide, stop, *pills = places(least + 1500)
    assert wide.width() == 2 * narrow.width() and pills[-1].right() < wide.left() and wide.right() < stop.left()
    assert [p.width() for p in pills] == [bar.pill(s).sizeHint().width() for s in WorkflowStep]
    between, _, *pills_between = places(pills[-1].right() + stop.width() + round(1.5 * narrow.width()) + 40)
    assert narrow.width() < between.width() < wide.width() and pills_between == pills     # all the room the pills leave
    assert bar.minimumSizeHint().width() == bar_width
    w.close()


def test_search_pill_shrinks_in_a_narrow_window(app, tmp_path):
    """The Search pill is whole while the window has room for all the pills whole, below that width only its number,
    with the same tooltip; the other pills and the start button always show all they have. The look depends on the width
    alone: it changes once on the way down and once on the way up, at the same width in every step."""
    from hermes.gui.main_window import MainWindow
    from hermes.gui.workflow_bar import WorkflowStep
    w = MainWindow(missions_root=tmp_path)
    w.show()
    app.processEvents()
    bar, search = w.workflow, w.workflow.pill(WorkflowStep.SEARCH)
    others = [bar.pill(s) for s in WorkflowStep if s is not WorkflowStep.SEARCH]
    tip = search.toolTip()

    def look(width):
        w.resize(width, 950)
        for _ in range(3):
            app.processEvents()
        assert w.width() == width and search.toolTip() == tip and search.badge.isVisible()
        assert search.name.isVisible() == search.state.isVisible() == (not search.badge_only)
        for pill in others:
            assert not pill.badge_only and pill.name.isVisible() and pill.state.isVisible()
            assert pill.width() >= pill.least_width(False)
        assert w.btn_run.width() >= w.btn_run.minimumWidth()
        if search.badge_only:
            assert search.width() == search.least_width(True) < search.least_width(False)
            assert abs(search.badge.geometry().center().x() - search.rect().center().x()) <= 1
        else:
            assert search.width() >= search.least_width(False)
        return search.badge_only, [pill.geometry() for pill in (search, *others)]

    least = w.minimumSizeHint().width()
    whole = least + search.least_width(False) - search.least_width(True)      # room for all the pills whole
    down = {width: look(width) for width in range(whole + 40, least - 1, -4)}
    assert all(reduced == (width < whole) for width, (reduced, _) in down.items())
    assert w.minimumSizeHint().width() == least
    assert all(look(width) == down[width] for width in sorted(down))
    for step in (WorkflowStep.NBODY, WorkflowStep.FLIGHT):
        w._set_shown_step(step)
        assert not look(whole)[0] and look(whole - 1)[0]
        assert all(look(width) == down[width] for width in list(down)[::5])
    # A state line that needs more room reduces the pill as well, without a change of the window's width.
    look(whole)
    bar.set_state(WorkflowStep.FLIGHT, "a much longer state line than usual")
    for _ in range(3):
        app.processEvents()
    assert search.badge_only and w.width() >= whole
    w.close()


def test_warm_start_toggle_on_pill(app, tmp_path):
    """The warm start toggle on a step's pill is a button of its own: a click on it does not select the step, also when
    it is locked; a click beside it does and leaves it as it is; each has its own keyboard focus and enabled state."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from hermes.gui.main_window import MainWindow
    from hermes.gui.workflow_bar import WorkflowStep
    w = MainWindow(missions_root=tmp_path)
    w.resize(1700, 950)
    w.show()
    for _ in range(3):
        app.processEvents()
    pill, toggle = w.workflow.pill(WorkflowStep.NBODY), w.nbody.warm_start

    def click(widget, point):
        QTest.mouseClick(w.windowHandle(), Qt.LeftButton, Qt.NoModifier, widget.mapTo(w, point))

    toggle.setEnabled(False)
    click(toggle, toggle.rect().center())
    assert w.step is WorkflowStep.PLAN and not toggle.isChecked()
    toggle.setEnabled(True)
    click(toggle, toggle.rect().center())
    assert w.step is WorkflowStep.PLAN and toggle.isChecked()
    click(pill, QPoint(pill.width() - 4, pill.height() // 2))
    assert w.step is WorkflowStep.NBODY and toggle.isChecked()
    w.select_step(WorkflowStep.PLAN)
    toggle.setFocus()
    QTest.keyClick(toggle, Qt.Key_Space)
    assert w.step is WorkflowStep.PLAN and not toggle.isChecked()
    pill.setFocus()
    assert pill.nextInFocusChain() is toggle
    QTest.keyClick(pill, Qt.Key_Space)
    assert w.step is WorkflowStep.NBODY and not toggle.isChecked()
    w.workflow.set_enabled(WorkflowStep.NBODY, False)
    assert toggle.isEnabled()
    w.close()


def test_runs_drawer(app, tmp_path):
    """The Runs button in the row of the result tabs names the loaded run, counts the mission's runs and opens the
    drawer with the runs list under it, over the right part of the result area, without blocking the window; a click in the drawer keeps it open, a click outside
    it, Esc, its ✕ and the button close it; choosing a run loads it and closes the drawer; deleting a run in it keeps
    it open and updates the count."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QPushButton
    from hermes.report import outputs
    from hermes.gui.main_window import MainWindow
    from hermes.gui import settings

    for key in ("runs_drawer/width", "runs_drawer/full"):
        settings.settings().remove(key)
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.resize(1600, 950)
    w.show()
    w.load_run(run)
    run2 = outputs.save_run(run.parent.parent, udp, list(traj_x(run)))
    w.history.refresh()
    drawer, button = w.runs_drawer, w.btn_runs
    assert button.text() == tr("window.runs_button_run", run=w.run_label, n=2) and drawer.isHidden()
    button.click()
    app.processEvents()
    assert drawer.isVisible() and w.history.isVisible() and button.isChecked()
    assert QApplication.activeModalWidget() is None and drawer.parent() is w
    area = w.result_area
    assert drawer.geometry().right() == area.geometry().right() and drawer.width() < area.width()
    assert drawer.geometry().bottom() == area.geometry().bottom()
    assert drawer.y() == w.tab_bar.mapTo(w, w.tab_bar.rect().bottomLeft()).y() + 1       # the button stays uncovered
    assert w.childAt(button.mapTo(w, button.rect().center())) is button
    assert drawer.width() == drawer.default_width() <= max(drawer.needed_width(), drawer.MIN_WIDTH)
    assert w.history.table.currentRow() == w.history.loaded_row()       # the loaded run selected
    QTest.mouseClick(w.history.table.viewport(), Qt.LeftButton)
    assert drawer.isVisible()
    QTest.mouseClick(w.workflow, Qt.LeftButton)          # outside: closes
    assert drawer.isHidden() and not button.isChecked()
    button.click()
    assert drawer.isVisible()
    drawer.escape.activated.emit()                        # Esc anywhere in the window
    assert drawer.isHidden() and drawer.escape.key().toString() == "Esc" and not drawer.escape.isEnabled()
    button.click()
    next(b for b in drawer.findChildren(QPushButton) if b.text() == "✕").click()
    assert drawer.isHidden()
    button.click()
    button.click()
    assert drawer.isHidden()

    button.click()
    row = next(r for r in range(w.history.table.rowCount()) if w.history.run_at(r) == run2)
    w.history.table.cellActivated.emit(row, 0)           # double-click / Enter on a run
    assert w.run_dir == run2 and drawer.isHidden()
    button.click()
    w.confirm_delete = lambda text: True
    w.history.table.selectRow(next(r for r in range(w.history.table.rowCount()) if w.history.run_at(r) == run))
    w.history.btn_delete.click()
    assert not run.exists() and drawer.isVisible() and button.text() == tr("window.runs_button_run", run=w.run_label, n=1)
    for page in (w.plan_empty, w.tabs):          # the page the stack switches to does not cover the open drawer
        w.result_area.setCurrentWidget(page)
        top = w.childAt(drawer.geometry().center())
        assert top is drawer or drawer.isAncestorOf(top)
    w.close()



def test_runs_button_place_and_fit(app, tmp_path):
    """The Runs button is at the right end of the tabs' row, in the same place on the pages shown instead of the tabs
    (without a run it only counts the runs). Short of room the caption is shortened first, then the run on the button,
    and a long name does not limit the window's width."""
    from hermes.gui.main_window import MainWindow
    from hermes.gui.workflow_bar import WorkflowStep

    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.resize(1600, 950)
    w.show()
    button, caption = w.btn_runs, w.result_caption

    def place():
        for _ in range(3):
            app.processEvents()
        assert button.isVisible()
        return button.mapTo(w, button.rect().topRight())

    w.missions.new_mission()
    on_page = place()
    assert w.result_area.currentWidget() is w.plan_empty and w.plan_empty.isAncestorOf(button)
    assert button.text() == tr("window.runs_button", n=w.history.table.rowCount())
    assert button.toolTip() == tr("window.runs_tip")
    w.load_run(run)
    assert place() == on_page and w.tabs.cornerWidget().isAncestorOf(button)
    count = w.history.table.rowCount()
    assert button.text() == tr("window.runs_button_run", run=w.run_label, n=count)
    assert button.toolTip() == f"{w.run_label}\n{tr('window.runs_tip')}"
    assert caption.text() == tr("workflow.caption_plan")
    w.select_step(WorkflowStep.NBODY)
    assert place() == on_page and w.nbody_empty.isAncestorOf(button)
    w.select_step(WorkflowStep.PLAN)

    minimum = w.minimumSizeHint().width()
    metrics = button.fontMetrics()
    room = w.tabs.width() - w.tab_bar.width() - w.model_chip.width() - 60      # the button's frame, count and margins
    name = "n" * (room // metrics.horizontalAdvance("n") - 10)      # fits, but with no room for the caption
    w.run_label = name
    w._update_caption()
    assert place() == on_page
    assert button.text() == tr("window.runs_button_run", run=name, n=count) and caption.text() == ""
    w.run_label = 3 * name
    w._update_caption()
    assert place() == on_page
    assert button.text().endswith(f"… ▾ ({count})") and len(button.text()) > 20 and caption.text() == ""
    assert button.width() >= button.sizeHint().width()
    assert button.mapTo(w, button.rect().topLeft()).x() > w.tab_bar.mapTo(w, w.tab_bar.rect().topRight()).x()
    assert w.minimumSizeHint().width() == minimum
    w.close()


def test_runs_drawer_width(app, tmp_path):
    """The grip on the drawer's left edge sets its width within [MIN_WIDTH, the window's width] (the right edge stays,
    at full width the drawer covers the left panel too); a double click switches between the full and the default
    width; the width is kept after closing the drawer and in the settings. A press on the covered part of the left
    panel lands in the drawer and keeps it open, a press on the uncovered part closes it."""
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from hermes.gui.main_window import MainWindow
    from hermes.gui import settings

    for key in ("runs_drawer/width", "runs_drawer/full"):
        settings.settings().remove(key)
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.resize(1600, 950)
    w.show()
    w.load_run(run)
    drawer, area = w.runs_drawer, w.result_area
    drawer.open_drawer()
    app.processEvents()
    right = drawer.geometry().right()
    grip = drawer.grip                               # a click on the grip without a drag keeps the default width
    press = QMouseEvent(QEvent.MouseButtonPress, QPointF(3, 20), grip.mapToGlobal(QPointF(3, 20)), Qt.LeftButton,
                        Qt.LeftButton, Qt.NoModifier)
    release = QMouseEvent(QEvent.MouseButtonRelease, QPointF(3, 20), grip.mapToGlobal(QPointF(3, 20)),
                          Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
    QApplication.sendEvent(grip, press)
    QApplication.sendEvent(grip, release)
    assert settings.settings().value(drawer.WIDTH_KEY) is None
    drawer.set_width(650)
    assert drawer.width() == 650 and drawer.geometry().right() == right
    drawer.set_width(100)
    assert drawer.width() == drawer.MIN_WIDTH
    drawer.set_width(10 ** 5)
    assert drawer.width() == drawer.max_width() and drawer.x() == 0 and drawer.geometry().right() == right
    dock = w.step_panels
    inside = dock.mapTo(w, QPoint(20, dock.height() // 2))
    top = w.childAt(inside)
    assert drawer.isAncestorOf(top) or top is drawer
    QTest.mouseClick(top, Qt.LeftButton, pos=top.mapFrom(w, inside))
    assert drawer.isVisible()
    drawer.toggle_full_width()                       # double click on the grip: back to the default width
    assert drawer.width() == drawer.default_width() < area.width()
    drawer.toggle_full_width()
    assert drawer.width() == drawer.max_width()
    drawer.set_width(area.width() + 100)             # over a part of the left panel
    assert drawer.x() == area.x() - 100
    uncovered = w.childAt(dock.mapTo(w, QPoint(20, dock.height() // 2)))
    assert not drawer.isAncestorOf(uncovered)
    QTest.mouseClick(uncovered, Qt.LeftButton, pos=uncovered.mapFrom(w, dock.mapTo(w, QPoint(20, dock.height() // 2))))
    assert drawer.isHidden()
    chosen = area.width() + 100
    drawer.open_drawer()
    assert drawer.width() == chosen                  # kept after closing
    w.resize(1900, 950)
    app.processEvents()
    drawer.set_width(10 ** 5)
    w.resize(1600, 950)                              # a narrower window: within it
    app.processEvents()
    assert drawer.width() == drawer.max_width() and drawer.x() == 0
    drawer.set_width(700)
    drawer.close_drawer()
    w.close()
    w2 = MainWindow(missions_root=tmp_path)          # from the settings
    w2.resize(1600, 950)
    w2.show()
    w2.runs_drawer.open_drawer()
    assert w2.runs_drawer.width() == 700
    w2.runs_drawer.set_full_width(False)
    assert settings.settings().value("runs_drawer/width") is None
    w2.close()



def test_workflow_row_lines_up_with_the_panel(app, tmp_path, request):
    """At the left panel's minimum width the frame of the mission and variant rows ends where the panel ends and the
    first workflow pill starts a little right of the result area's left edge; a wider panel leaves the row as it is. The
    pills are lower than the frame."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from hermes.gui import settings
    from hermes.gui.main_window import MainWindow
    from hermes.gui.workflow_bar import WorkflowStep

    settings.settings().clear()     # no mission of an earlier test
    # Measured without the theme an earlier test may have left on (with the wide Linux font the row would not fit).
    sheet = app.styleSheet()
    request.addfinalizer(lambda: app.setStyleSheet(sheet))
    app.setStyleSheet("")
    w = MainWindow(missions_root=tmp_path)
    w.resize(1600, 950)
    w.show()
    w.plan_tabs = True              # the tabs instead of the page of a mission without a run
    w.update_workflow()
    for _ in range(5):
        app.processEvents()
    dock, group, pill = w.config_dock, w.workflow.mission_group, w.workflow.pill(WorkflowStep.SEARCH)

    def edges():
        return (group.mapTo(w, QPoint(group.width(), 0)).x(), pill.mapTo(w, QPoint(0, 0)).x())

    assert dock.width() == dock.minimumSizeHint().width()
    group_right, pill_left = edges()
    assert abs(group_right - (dock.geometry().right() + 1)) <= 2
    assert abs(pill_left - w.workflow.PILL_INDENT - w.result_area.geometry().left()) <= 2
    margin = w.workflow.PILL_MARGIN
    assert pill.y() == group.y() + margin and pill.geometry().bottom() == group.geometry().bottom() - margin
    # Both rows are in the frame, their fields equally wide; the variant's buttons: new, delete, Reset.
    rows = [(w.form.name, w.btn_mission_load, w.btn_mission_save),
            (w.variant_box, w.btn_variant_new, w.btn_variant_delete, w.form.btn_reset)]
    for row in rows:
        assert all(group.isAncestorOf(x) for x in row)
        xs = [x.mapTo(w, QPoint(0, 0)).x() for x in row]
        assert xs == sorted(xs) and abs(row[-1].mapTo(w, QPoint(row[-1].width(), 0)).x() - group_right) < 12
    assert w.form.name.width() == w.variant_box.width() and w.form.name.y() < w.variant_box.y()
    assert not group.isAncestorOf(w.btn_runs)
    w.resizeDocks([dock], [dock.width() + 150], Qt.Horizontal)
    for _ in range(3):
        app.processEvents()
    assert edges() == (group_right, pill_left)
    # A double click on the panel's separator: its default (minimum) width again, and no drag; elsewhere it does nothing.
    wide = dock.width()
    assert wide > dock.minimumSizeHint().width()

    def double_click(x):
        for click in (QTest.mouseClick, QTest.mouseDClick):
            click(w.windowHandle(), Qt.LeftButton, Qt.NoModifier, QPoint(x, 500))
        app.processEvents()

    double_click(wide - 3)
    assert dock.width() == wide
    double_click(wide + 1)
    assert dock.width() == dock.minimumSizeHint().width()
    QTest.mouseMove(w.windowHandle(), QPoint(wide, 500))
    app.processEvents()
    assert dock.width() == dock.minimumSizeHint().width()
    # The caption of the result tabs with the Runs button: in the middle of the tab bar's row.
    corner = w.tabs.cornerWidget(Qt.TopRightCorner)
    middle = lambda x: x.mapTo(w, QPoint(0, 0)).y() + x.height() / 2
    assert abs(middle(corner) - middle(w.tab_bar)) <= 1.5
    w.close()


def test_plan_empty_page(app, tmp_path):
    """Plan step without a run: a page saying how to compute the plan (its button opens the body sequence) instead of
    empty plots; a pointer to the Runs drawer when the mission has runs. The tabs come back with a run, during an
    optimization and after one that ended without a result (Progress and the log say why)."""
    from PySide6.QtCore import QThread
    from hermes.gui.main_window import MainWindow
    from hermes.gui.worker import OptimizeWorker
    from hermes.gui import main_window, settings

    settings.settings().clear()     # windows closed by earlier tests would restore their mission
    w = MainWindow(missions_root=tmp_path)
    w.resize(1600, 950)
    w.show()
    assert w.run_dir is None and w.result_area.currentWidget() is w.plan_empty
    assert w.plan_empty_runs.isHidden() and w.btn_plan_empty_runs.isHidden()
    w.form.sections["sequence"].button.setChecked(False)
    next(b for b in w.plan_empty.findChildren(type(w.btn_run)) if b.text() == tr("workflow.plan_empty_fill")).click()
    assert w.form.sections["sequence"].expanded

    udp, traj, run = reference_run(tmp_path)
    w.load_run(run)
    assert w.result_area.currentWidget() is w.tabs
    w.clear_results(tr("window.result_deleted"))
    assert w.result_area.currentWidget() is w.plan_empty
    assert not w.plan_empty_runs.isHidden() and w.plan_empty_runs.text() == tr("workflow.plan_empty_runs", n=1)
    w.btn_plan_empty_runs.click()
    assert w.runs_drawer.isVisible()
    w.runs_drawer.close_drawer()
    import shutil
    shutil.rmtree(run)
    w.history.refresh()                  # the count and the link follow the runs list
    assert w.history.table.rowCount() == 0 and w.plan_empty_runs.isHidden() and w.btn_plan_empty_runs.isHidden()
    assert w.plan_empty_runs.text() == tr("workflow.plan_empty_runs", n=0)

    # An optimization that ends with an error: the tabs stay (Progress); choosing Plan again brings the page back.
    w.tasks.thread, w.tasks.worker = QThread(), OptimizeWorker(None, None, None)
    w.update_workflow()
    assert w.result_area.currentWidget() is w.tabs                 # running
    main_window.QMessageBox.critical, critical = (lambda *a: None), main_window.QMessageBox.critical
    try:
        w.runs._optimization_failed("boom")
    finally:
        main_window.QMessageBox.critical = critical
    assert not w.tasks.busy and w.result_area.currentWidget() is w.tabs and w.plan_tabs
    w.select_step(w.step)
    assert w.result_area.currentWidget() is w.plan_empty
    w.close()
