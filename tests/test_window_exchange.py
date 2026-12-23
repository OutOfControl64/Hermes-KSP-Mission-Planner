"""Settings > Theme and Language: the change takes effect at once, in a new main window that goes on with the state of the
one it replaces (``MainWindow._exchange``)."""

import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from reference import reference_run
from hermes import i18n
from hermes.gui.workflow_bar import WorkflowStep
from hermes.i18n import tr
from hermes.report import palette

DATA = Path(__file__).parent / "data"


@pytest.fixture
def look(app, monkeypatch):
    """The dark theme on the application; afterwards the look and the language the tests started with. A question
    (save the changes?) fails the test."""
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import settings
    from hermes.gui.theme import apply_theme
    lang, sheet, colours = i18n.language(), app.styleSheet(), app.palette()
    monkeypatch.setattr(main_window.QMessageBox, "question", lambda *a: pytest.fail("asked: " + a[2]))
    palette.set_theme("dark")
    apply_theme(app)
    yield
    if MainWindow.current is not None:
        MainWindow.current.corrections.stop_link()
        MainWindow.current.deleteLater()
        MainWindow.current = None
    palette.set_theme("dark")
    i18n.set_language(lang)
    app.setStyleSheet(sheet)
    app.setPalette(colours)
    for key in ("theme", "language"):
        settings().remove(key)
    _settle(app)


def _settle(app):
    """The events of the exchange, also the deletion of the old window (deleteLater)."""
    from PySide6.QtCore import QEvent
    for _ in range(5):
        app.processEvents()
        app.sendPostedEvents(None, QEvent.DeferredDelete)


def _nbody_run(tmp_path):
    """A run of a saved mission with an n-body recalculation and two corrections: (run folder, the newer correction)."""
    from hermes import nbody
    from hermes.mission import mission_store, nbody_store
    from hermes.mission.config import list_presets
    from hermes.principia import config as principia_cfg
    from hermes.report import outputs
    from nbody_cases import cruise_correction
    udp, _, run = reference_run(tmp_path)
    mission = mission_store.read_mission(list_presets()[0][1])
    mission.dir = run.parent.parent
    mission_store.write_mission(mission)
    base = nbody.NbodyResult.from_dict(json.loads((DATA / "merkury_1969_nbody.json").read_text()))
    outputs.save_nbody(run, udp, base)
    system = principia_cfg.load_system(principia_cfg.bundled_dir())
    flybys = sorted(e.t_pe for e in base.encounters if e.number > 0)
    paths = [nbody_store.write_correction(run, cruise_correction(base, t, system))
             for t in ((flybys[0] + flybys[1]) / 2, (flybys[0] + 2 * flybys[1]) / 3)]
    return run, paths[1]


def _no_loading(monkeypatch):
    """Nothing is read from the run or computed again."""
    from hermes.gui.background_jobs import BackgroundJobs
    from hermes.gui.main_window import MainWindow
    from hermes.gui.missions import MissionController
    from hermes.mission import nbody_store
    from hermes.nbody import ephemeris
    for owner, name in ((MainWindow, "load_run"), (BackgroundJobs, "load_when_ready"),
                        (MissionController, "open_mission"), (MissionController, "restore_last"),
                        (nbody_store, "load_nbody"), (nbody_store, "load_correction"), (ephemeris, "_compute")):
        monkeypatch.setattr(owner, name, lambda *a, _name=name, **k: pytest.fail(_name))


@pytest.mark.parametrize("change", ["theme", "language"])
def test_state_kept(app, look, tmp_path, monkeypatch, change):
    """A loaded run with a recalculation and corrections, unsaved changes, the N-body step: all of it in the new window,
    with the new colours or texts; the changes are still there to save."""
    from PySide6.QtCore import Qt
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import settings
    from hermes.gui.theme import stylesheet
    from hermes.mission import mission_store
    from hermes.report.labels import correction_text
    run, correction = _nbody_run(tmp_path)
    settings().clear()
    i18n.set_language("en")
    w = MainWindow(missions_root=tmp_path)
    w.resize(1650, 980)
    w.show()
    w.load_run(run)
    w.nbody.select_correction(correction)            # for the Flight step; the N-body step keeps the recalculation
    w.select_step(WorkflowStep.NBODY)
    w.missions.save_mission()
    assert not w.missions.has_unsaved_changes()
    w.form.probe_name.setText("Mariner")
    w.form.tcm_delay.setValue(7.5)
    w.form.warm_start.setChecked(False)
    w.nbody.warm_start.setChecked(not w.nbody.warm_start.isChecked())
    w.form.sections["tcm"].button.setChecked(False)
    w.nbody.tcm_delay.setValue(30.0)
    w.nbody.measured = None
    w.nbody.write("n-body note")
    w.progress.conic.restore([(1, 9000.0), (4, 8000.0)], ["10:00:00  search"], [("view.saved_optimisation_log", {})],
                             marks=[(2, "view.mark_hops")])
    w.show_trajectory_view(w.flybys)
    w.flybys.selector.setCurrentIndex(1)
    w.flybys.label_checks["PE"].setChecked(False)
    w.view3d._checks[0].setChecked(False)
    w.view3d.label_buttons["dsm"].setChecked(True)
    w.nbody.report.collapse_all(True)
    w.history._header_clicked(w.history.COL_DATE)
    _settle(app)
    w.resizeDocks([w.config_dock], [w.config_dock.width() + 40], Qt.Horizontal)
    w.tabs.setCurrentWidget(w.report_tab)
    _settle(app)
    config, mission, udp, traj, nbody_result = w.form.get_config(), w.mission, w.udp, w.traj, w.nbody_result
    log, warm, dock = w.nbody.log.toPlainText(), w.nbody.warm_start.isChecked(), w.config_dock.width()
    chosen, collapsed, size = w.correction, set(w.nbody.report.collapsed), w.size()
    entry = w.nbody.current_entry()
    assert w.nbody.btn_run.text() == "▶  Recalculate" and udp is not None and chosen is not None

    with monkeypatch.context() as m:
        _no_loading(m)
        if change == "theme":
            w.theme_actions["light"].trigger()
        else:
            w.set_language("pl")                     # frozen: not in the menu, but the only other one
        old, w = w, MainWindow.current
    assert w is not None and w is not old and settings().value(change) == ("light" if change == "theme" else "pl")
    _settle(app)
    assert w.isVisible()
    if change == "theme":
        assert w.size() == size and w.config_dock.width() == dock
    else:                                            # (longer texts may need a wider panel and window)
        assert w.width() == max(size.width(), w.minimumWidth(), w.minimumSizeHint().width())
    assert w.form.get_config().to_dict() == config.to_dict() and w.form.probe_name.text() == "Mariner"
    assert w.mission is mission and w.missions.has_unsaved_changes()
    assert w.run_dir == run and w.udp is udp and w.traj is traj and w.nbody_result is nbody_result
    assert w.correction is chosen and w.nbody.current_correction() == correction
    assert len(w.nbody.correction_paths()) == 2 and w.history.loaded_row() >= 0 and w.history._sort == (12, False)
    assert w.step is WorkflowStep.NBODY and w.shown_step is WorkflowStep.NBODY and w.nbody.shown is nbody_result
    assert w.tabs.currentWidget() is w.report_tab and w.trajectory_tabs.currentWidget() is w.flybys
    assert w.shown_report() is w.nbody.report and w.nbody.report.collapsed == collapsed
    assert not w.form.warm_start.isChecked() and w.nbody.warm_start.isChecked() == warm
    assert w.nbody.warm_start.isEnabled() and not w.form.sections["tcm"].expanded and w.nbody.tcm_delay.value() == 30.0
    assert w.nbody.log.toPlainText() == log and "n-body note" in log
    page = w.progress.conic
    assert (page.times, page.values, page.marks) == ([1, 4], [9000.0, 8000.0], [2])
    assert page.log.toPlainText() == "10:00:00  search" and page.status.text() == tr("view.saved_optimisation_log")
    assert w.flybys.selector.currentIndex() == 1 and not w.flybys.label_checks["PE"].isChecked()
    assert not w.view3d._checks[0].isChecked() and w.view3d.label_buttons["dsm"].isChecked()

    html, scene = w.nbody.report.toHtml(), w.view3d.plot.scene
    lines = {line.color for line in scene.items if getattr(line, "group", None) == "leg0"}
    if change == "theme":
        assert palette.LIGHT["input"] in app.styleSheet() and palette.DARK["input"] not in app.styleSheet()
        assert palette.LIGHT["legs"][0] in lines and palette.DARK["legs"][0] not in lines
        assert palette.LIGHT["report"]["burn"] in html and palette.DARK["report"]["burn"] not in html
        assert w.theme_actions["light"].isChecked() and not w.theme_actions["dark"].isChecked()
        assert w.menuBar().actions()[0].text() == tr("window.mission")
    else:
        assert app.styleSheet() == stylesheet()
        assert w.menuBar().actions()[0].text() == i18n.table("pl")["window.mission"] != i18n.table("en")["window.mission"]
        assert w.nbody.btn_run.text() == i18n.table("pl")["view.recalculate_n_body_principia"]
        assert w.form.sections["launch"].button.text() == i18n.table("pl")["common.launch"]
        assert i18n.table("pl")["report.dv_budget"] in w.nbody.report.toPlainText()
        assert os.environ[i18n.ENV] == "pl"          # the child processes started from now on
    # Both Send to KSP buttons: gold, for the correction selected for the Flight step.
    w.select_step(WorkflowStep.FLIGHT)
    _settle(app)
    for button in (w.nbody.btn_ksp, w.nbody.btn_ksp_bar):
        assert button.isVisible() and button.isEnabled() and button.text() == tr("talaria.send_to_ksp")
        assert button.toolTip().startswith(w.send_what.text() + "\n") and correction_text(entry) in button.toolTip()
        assert button.grab().toImage().pixelColor(6, button.height() // 2).name() == palette.colors.send
    w.select_step(WorkflowStep.NBODY)

    w.missions.save_mission()                        # into the same mission, by the new window
    saved = mission_store.read_mission(run.parent.parent).config
    assert saved.probe_name == "Mariner" and saved.tcm_delay_days == 7.5 and not w.missions.has_unsaved_changes()
    w.close()


def test_without_a_run(app, look, tmp_path):
    """A new mission that was never saved: its page, the typed values and the unsaved state stay; a variant too."""
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import settings
    settings().clear()
    w = MainWindow(missions_root=tmp_path)
    w.missions.new_mission()
    w.form.name.setText("New one")
    w.missions.new_variant("second")
    w.select_step(WorkflowStep.NBODY)
    w.form.rounds.setValue(7)
    n = w.set_theme("light")
    assert not n.isVisible() and n.run_dir is None and n.mission is w.mission and n.mission_dir() is None
    assert [n.variant_box.itemText(i) for i in range(n.variant_box.count())] == [v.name for v in n.mission.variants]
    assert n.variant_box.currentText() == "second" and n.form.rounds.value() == 7 and n.form.name.text() == "New one"
    assert n.missions.has_unsaved_changes() and n.result_area.currentWidget() is n.nbody_no_plan
    assert n.set_theme("light") is None                # the one in use: nothing to do
    n.missions.save_mission()
    assert n.mission_dir() == tmp_path / "New_one"
    n.close()


def test_typed_number_not_confirmed(app, look, tmp_path):
    """A number typed into a field that still has the focus counts, as when the field is left."""
    from PySide6.QtTest import QTest
    from hermes.gui.main_window import MainWindow
    w = MainWindow(missions_root=tmp_path)
    w.show()
    w.activateWindow()
    _settle(app)
    w.form.sections["optimizer"].button.setChecked(True)
    w.form.pop.setFocus()
    w.form.pop.selectAll()
    QTest.keyClicks(w.form.pop, "37")
    assert app.focusWidget() is w.form.pop and w.form.pop.value() != 37
    assert w.set_theme("light").form.pop.value() == 37


def test_refused_while_computing(app, look, tmp_path, monkeypatch):
    """A computation or the planet tables of a result being loaded: a message, nothing changes and the menu shows the
    theme and the language in use."""
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import settings
    shown = []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *a: shown.append(a[2]))
    w = MainWindow(missions_root=tmp_path)
    before = i18n.language()
    for owner, name in ((w.tasks, "thread"), (w.jobs, "ephemerides")):
        with monkeypatch.context() as m:
            m.setattr(owner, name, object())
            w.theme_actions["light"].trigger()
            assert w.set_language("en" if before != "en" else "pl") is None
        assert w.theme_actions["dark"].isChecked() and not w.theme_actions["light"].isChecked()
        assert all(a.isChecked() == (code == before) for code, a in w.language_actions.items())
    assert shown == [tr("window.computation_running_wait_finish_or")] * 4
    assert palette.theme() == "dark" and i18n.language() == before and MainWindow.current is None
    assert settings().value("theme") is None and settings().value("language") is None
    w.close()


def test_failure_keeps_the_window(app, look, tmp_path, monkeypatch, capsys):
    """The new window cannot be built: the reason is shown and the old one stays in use, with the old theme and the
    Talaria link."""
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import settings
    from hermes.gui import main_window
    w = MainWindow(missions_root=tmp_path)
    w.corrections.start_link()
    w.show()
    shown = []

    def fail(self, old):
        raise RuntimeError("no window")

    def warning(parent, title, text):
        assert parent is w and w.updatesEnabled() and app.overrideCursor() is None
        shown.append(text)
    with monkeypatch.context() as m:
        m.setattr(MainWindow, "_take_over", fail)
        m.setattr(main_window.QMessageBox, "warning", warning)
        assert w.set_theme("light") is None
    assert shown == [tr("window.exchange_failed", error="no window")]
    assert "Traceback" in capsys.readouterr().err                    # stderr is the crash log of the packaged app
    assert palette.theme() == "dark" and palette.DARK["input"] in app.styleSheet() and settings().value("theme") is None
    assert w.isVisible() and w.updatesEnabled() and w.theme_actions["dark"].isChecked() and app.overrideCursor() is None
    assert w.corrections.talaria.enabled and MainWindow.current is None
    w.close()


def test_link_does_not_recreate_a_removed_install(app, tmp_path, monkeypatch):
    """The link folder is created only in an install that is there: an empty GameData would pass for an install. A fixed
    folder, and the one used without a KSP folder, are created as needed."""
    from hermes.game import install, talaria
    from hermes.gui.talaria_link import TalariaLink
    ksp, own = tmp_path / "KSP", tmp_path / "own"
    monkeypatch.setattr(talaria, "link_dir", lambda: own if install.ksp_dir() is None
                        else install.talaria_link_dir(install.ksp_dir()))
    monkeypatch.setenv(install.KSP_ENV, str(ksp))
    link = TalariaLink()
    with pytest.raises(FileNotFoundError, match="KSP"):
        link.set_enabled(True)
    assert not link.enabled and not ksp.exists()
    (ksp / "GameData").mkdir(parents=True)
    link.set_enabled(True)
    assert link.enabled and install.talaria_link_dir(ksp).is_dir()
    link.set_enabled(False)
    monkeypatch.setenv(install.KSP_ENV, str(tmp_path / "gone"))
    fixed = TalariaLink(directory=tmp_path / "fixed")
    fixed.set_enabled(True)
    fixed.set_enabled(False)
    monkeypatch.setenv(install.KSP_ENV, "")
    link.set_enabled(True)
    link.set_enabled(False)
    assert (tmp_path / "fixed").is_dir() and own.is_dir() and not (tmp_path / "gone").exists()


def test_plan_and_query_do_not_recreate_a_removed_install(app, tmp_path, monkeypatch):
    """Sending the plan and the state query create the link folder like the link does: an error, nothing on disk."""
    from hermes.game import install, talaria
    from hermes.gui import corrections
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import settings
    settings().clear()
    ksp, warned = tmp_path / "KSP", []
    monkeypatch.setattr("hermes.gui.principia_version.check", lambda window: None)
    w = MainWindow(missions_root=tmp_path)
    w.nbody.talaria_link.setChecked(False)
    monkeypatch.setattr(talaria, "link_dir", lambda: install.talaria_link_dir(install.ksp_dir()))
    monkeypatch.setattr(talaria, "plan_dict", lambda *args: {})
    monkeypatch.setattr(corrections.QMessageBox, "warning", lambda *args: warned.append(args[2]))
    monkeypatch.setenv(install.KSP_ENV, str(ksp))
    with pytest.raises(FileNotFoundError, match="KSP"):
        talaria.write_plan(None)
    w.corrections.query_talaria_state()
    assert len(warned) == 1 and str(ksp) in warned[0]
    assert w.corrections._talaria_query is None and not ksp.exists()
    w.close()
    settings().clear()


def test_link_folder_unavailable(app, look, tmp_path, monkeypatch):
    """The link folder cannot be created (the drive with KSP is gone): neither a start nor an exchange stops; the link is
    shown as off, with the reason, and the user's choice stays saved for the next window."""
    from hermes import crash_log
    from hermes.game import talaria
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import settings
    settings().clear()
    (tmp_path / "file").write_text("")
    link, logged = tmp_path / "file" / "link", []
    monkeypatch.setattr(crash_log, "write", logged.append)
    monkeypatch.setattr("hermes.gui.principia_version.check", lambda window: None)
    w = MainWindow(missions_root=tmp_path)
    w.nbody.talaria_link.setChecked(False)
    w.nbody.talaria_link.setChecked(True)            # the user's choice, with the folder there
    assert w.corrections.talaria.enabled
    monkeypatch.setattr(talaria, "link_dir", lambda: link)

    def off(window, times):
        return (not window.corrections.talaria.enabled and not window.nbody.talaria_link.isChecked()
                and str(link) in window.nbody.log.toPlainText() and len(logged) == times and str(link) in logged[-1]
                and str(settings().value("talaria_link")).lower() == "true")
    w._ksp_dir_changed()
    assert off(w, 1)
    n = w.set_theme("light")
    assert n is MainWindow.current is not None and palette.theme() == "light" and off(n, 2)
    n.nbody.talaria_link.setChecked(True)            # by the user
    assert off(n, 3)
    started = MainWindow(missions_root=tmp_path)
    started.corrections.start_link()                 # as at a start of the application
    assert off(started, 4)
    monkeypatch.setattr(talaria, "link_dir", lambda: tmp_path / "link")
    n = n.set_theme("dark")
    assert n.corrections.talaria.enabled and n.nbody.talaria_link.isChecked() and len(logged) == 4
    started.close()
    n.close()


@pytest.mark.parametrize("change", ["theme", "language"])
def test_form_state_outside_the_settings(app, look, tmp_path, change):
    """What the form keeps but the settings do not hold: the resonance of a leg whose next body was changed (it returns
    with the body), an empty mission name and the chosen row; Reset of the simulation settings stays available. None of
    them makes the mission count as changed."""
    from hermes.gui.main_window import MainWindow
    from hermes.gui.settings import settings
    settings().clear()
    i18n.set_language("en")
    w = MainWindow(missions_root=tmp_path)
    table = w.form.table
    table.set_rows([["earth", 100.0, 400.0, True], ["venus", 200.0, 500.0, True, True, [2, 3, 10.0]],
                    ["mars", 100.0, 400.0, True], ["mercury", 1.0, 1.0, False]], select=1)
    w.form.merge_moons.setChecked(False)
    w.form.name.setText("")
    w.missions.mark_clean()
    rows = table.rows()
    assert w.form.get_config().legs[1].resonance is None and rows[1][5] == [2, 3, 10.0]
    n = w.set_theme("light") if change == "theme" else w.set_language("pl")
    assert n.form.table.rows() == rows and n.form.table.currentRow() == 1
    assert n.form.name.text() == "" and n.form.btn_reset.isEnabled()
    assert not n.missions.has_unsaved_changes()
    body = n.form.table.cellWidget(2, n.form.table.COL_BODY)
    body.setCurrentIndex(body.findData("venus"))
    assert n.form.get_config().legs[1].resonance == [2, 3, 10.0] and n.missions.has_unsaved_changes()
    n.form.btn_reset.click()
    assert n.form.merge_moons.isChecked() and not n.form.btn_reset.isEnabled()
    n.close()


def test_nothing_left_of_the_old_windows(app, look, tmp_path):
    """Ten changes in a row: one main window, no more top-level widgets, timers or folder watchers than after the
    second one; the Runs drawer open before is open, its filter on the application is not doubled."""
    import shiboken6
    from PySide6.QtCore import QFileSystemWatcher, QObject, QTimer
    from hermes.gui.main_window import MainWindow
    from hermes.gui.runs_drawer import _OutsideClicks
    from hermes.gui.wheel_guard import WheelGuard
    run, _ = _nbody_run(tmp_path)

    def count():
        _settle(app)
        gc.collect()
        live = [o for o in gc.get_objects() if isinstance(o, QObject) and shiboken6.isValid(o)]
        kinds = (MainWindow, QTimer, QFileSystemWatcher, _OutsideClicks, WheelGuard)
        return [sum(isinstance(o, kind) for o in live) for kind in kinds] + [len(app.topLevelWidgets())]

    others = count()[0]                # windows other tests have left
    w = MainWindow(missions_root=tmp_path)
    w.corrections.start_link()
    w.show()
    w.load_run(run)
    w.select_step(WorkflowStep.NBODY)
    w.tabs.setCurrentWidget(w.report_tab)            # (no plots to draw)
    w.runs_drawer.open_drawer()
    counts = []
    for k in range(10):
        w = w.set_theme("light" if k % 2 == 0 else "dark")
        assert w.runs_drawer.isVisible() and w.corrections.talaria.enabled
        _settle(app)
        if k in (1, 9):
            counts.append(count())
    assert counts[0][0] == others + 1 and counts[1] == counts[0], counts
    w.close()


def test_talaria_requests(app, look, tmp_path, _talaria_link_dir):
    """A state query the mod has not answered yet goes on in the new window; a request answered before is not answered
    again, and only the new window watches the folder."""
    from hermes.game import talaria
    from hermes.gui.main_window import MainWindow
    w = MainWindow(missions_root=tmp_path)
    w.corrections.start_link()
    w.corrections.talaria.ignore("seen")
    w.nbody.btn_talaria_load.click()
    query = next(_talaria_link_dir.glob("query_*.json")).stem[len("query_"):]
    n = w.set_theme("light")
    assert not w.corrections.talaria.enabled and w.corrections._talaria_query is None
    assert not w.corrections._query_timer.isActive() and n.corrections._query_timer.isActive()
    assert n.corrections.talaria.enabled and n.corrections.talaria._handled >= {"seen", query}
    assert not n.nbody.btn_talaria_load.isEnabled() and n.nbody.btn_talaria_load.text() == tr("talaria.waiting")
    (_talaria_link_dir / f"reply_{query}.json").write_text(json.dumps(
        {"format": "talaria.reply", "version": 1, "id": query, "state": "error", "message": "Not in flight."}),
        encoding="utf-8")
    assert isinstance(talaria.query_answer(_talaria_link_dir, query), talaria.RequestError)
    shown = []
    from hermes.gui import corrections
    warning, corrections.QMessageBox.warning = corrections.QMessageBox.warning, lambda *a: shown.append(a)
    try:
        n.corrections._talaria_query_poll()
    finally:
        corrections.QMessageBox.warning = warning
    assert len(shown) == 1 and shown[0][0] is n and "Not in flight." in shown[0][2]
    assert n.nbody.btn_talaria_load.isEnabled() and "Not in flight." in n.nbody.log.toPlainText()
    n.close()


CONTEXT = """
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QOpenGLContext
from PySide6.QtWidgets import QApplication
from hermes.gui import gl3d
gl3d.configure()
app = QApplication([])
print(QCoreApplication.testAttribute(Qt.AA_ShareOpenGLContexts), QOpenGLContext.globalShareContext() is None)
"""


@pytest.mark.parametrize("no_gl", ["1", ""])
def test_no_context_without_opengl(no_gl):
    """HERMES_NO_GL keeps the process away from the OpenGL driver: QApplication creates no shared context."""
    out = subprocess.run([sys.executable, "-c", CONTEXT], capture_output=True, text=True, timeout=60,
                         env={**os.environ, "HERMES_NO_GL": no_gl}, cwd=Path(__file__).resolve().parents[1])
    shared, no_context = out.stdout.split()
    assert shared == str(not no_gl) and (no_context == "True" or not no_gl), out.stderr[-2000:]


START = """
import os, sys, tempfile
os.environ["QT_QPA_PLATFORM"] = "offscreen"
home, body_table = sys.argv[1], sys.argv[2] == "table"
from pathlib import Path
from PySide6.QtWidgets import QApplication
from hermes import __main__, runtime_env
from hermes.gui import settings
settings.ORG = "HermesStartTest" + str(body_table)      # never the user's settings
settings.settings().clear()
runtime_env.set_home(home)
if not body_table:
    settings.settings().setValue(settings.WORK_DIR, home)
from hermes.game import talaria
talaria.link_dir = lambda: Path(home) / "link"
from hermes.gui import background_jobs, corrections, principia_version
from hermes.gui.main_window import MainWindow
def step(name):
    print(name, MainWindow.current.corrections.talaria.enabled)
principia_version.check = lambda window: step("check")
background_jobs.BackgroundJobs.start_body_table = lambda self, *a: step("table")
__main__.first_run = lambda: (1.0, 0.0, 1.0)
QApplication.exec = lambda *a: step("running") or 0
sys.argv = ["hermes"]
try:
    __main__.main()
finally:
    settings.settings().clear()
"""


@pytest.mark.parametrize("body_table", [True, False])
def test_link_on_at_the_end_of_the_start(tmp_path, body_table):
    """A waiting request of the Talaria mod computes nothing before the choice of the Principia library and before the
    body motion of the first start."""
    out = subprocess.run([sys.executable, "-c", START, str(tmp_path), "table" if body_table else "-"],
                         capture_output=True, text=True, timeout=120, cwd=Path(__file__).resolve().parents[1])
    steps = ["check False", *(["table False"] if body_table else []), "running True"]
    assert out.returncode == 0 and out.stdout.splitlines() == steps, out.stderr[-2000:]


CHILD = """
import os, sys, tempfile
os.environ["QT_QPA_PLATFORM"] = "offscreen"
start, picture = sys.argv[1:3]
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from hermes import i18n
from hermes.gui import gl3d, settings
settings.ORG = "HermesExchangeTest" + start      # never the user's settings
settings.settings().clear()
i18n.set_language("en")
from hermes.report import palette
palette.set_theme(start)
gl3d.configure()
app = QApplication([])
from hermes.gui.theme import apply_theme
apply_theme(app)
from hermes.gui.main_window import MainWindow
w = MainWindow.current = MainWindow(missions_root=tempfile.mkdtemp())
w.resize(1800, 950)
w.show()
del w
def switch():
    if palette.theme() != "light":
        MainWindow.current.theme_actions["light"].trigger()
    QTimer.singleShot(300, grab)
def grab():                                       # not reached when the application quits with the old window
    w = MainWindow.current
    print("windows", [x.objectName() or type(x).__name__ for x in app.topLevelWidgets() if x.isVisible()])
    w.grab().save(picture)
    settings.settings().clear()
    w.close()                                     # the last window: the application quits
QTimer.singleShot(0, switch)
app.exec()
print("ok")
"""


def test_like_a_start_in_the_theme(tmp_path):
    """The running application: it does not quit between the windows, and the window after the change looks exactly like
    one started in that theme."""
    from PySide6.QtGui import QImage
    images = []
    for start in ("dark", "light"):
        picture = tmp_path / f"{start}.png"
        out = subprocess.run([sys.executable, "-c", CHILD, start, str(picture)], capture_output=True, text=True,
                             timeout=120, cwd=Path(__file__).resolve().parents[1])
        assert out.returncode == 0 and "windows ['MainWindow']" in out.stdout and "ok" in out.stdout, out.stderr[-2000:]
        assert "Traceback" not in out.stderr, out.stderr[-2000:]
        images.append(QImage(str(picture)))
    assert images[0].width() == 1800 and images[0] == images[1]
