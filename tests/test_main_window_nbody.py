"""Main window, n-body tab and in-flight corrections: recomputation, reports, kRPC."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from reference import reference_run
from hermes.gui.workflow_bar import WorkflowStep

PLAN, NBODY, FLIGHT = WorkflowStep.PLAN, WorkflowStep.NBODY, WorkflowStep.FLIGHT


def test_nbody_tab(app, tmp_path):
    """N-body tab: a message without recomputation, after saving a result a report with maneuver frames."""
    from PySide6.QtCore import QUrl
    from hermes.report import outputs
    from hermes.gui.main_window import MainWindow
    from nbody_cases import fake_result

    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    assert w.report_tab.isAncestorOf(w.nbody) and w.report_tab.isAncestorOf(w.nbody.report)
    assert w.nbody.plan is None and "Brak przeliczenia" in w.nbody.report.toPlainText()
    outputs.save_nbody(run, udp, fake_result())
    w.load_run(run)
    assert w.nbody.plan is not None
    text = w.nbody.report.toPlainText()
    assert "N-CIAŁ" in text.upper() and "heliocentryczny" in text
    # Selecting the second DSM frame (Venus–Sun orbit) switches the components.
    dsm = next(n for n, ev in enumerate(w.nbody.plan.events, 1) if ev.kind == "dsm")   # numbering from 1
    w.nbody.report.link(QUrl(f"frame:{dsm}:1"))
    assert w.nbody.report.selection == {dsm: 1}
    assert "+9.0" in w.nbody.report.toPlainText()
    w.close()


def test_nbody_report_page_and_logs(app, tmp_path):
    """The n-body page holds only the n-body report (no controls in its corner, also without a recomputation), the
    recomputation's controls are in the left panel of the N-body step (also on its empty page); the Report tab has no
    log: the Progress tab shows the optimization log in the Plan step and the log of the n-body recalculation and the
    corrections (``NbodyView.log``) in the N-body and Flight steps."""
    from hermes.i18n import tr
    from hermes.report import outputs
    from hermes.gui.main_window import MainWindow
    from nbody_cases import fake_result

    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.resize(1600, 950)
    w.show()
    w.load_run(run)
    w.tabs.setCurrentWidget(w.report_tab)
    report, log = w.nbody.report, w.nbody.log
    assert not hasattr(w, "conic_log") and not hasattr(w, "report_logs")
    assert not w.report_tab.isAncestorOf(log) and w.progress.nbody.isAncestorOf(log) and w.progress.nbody.log is log
    assert w.progress.nbody.split.indexOf(log) == 1 and not w.progress.nbody.own_log
    assert [b.text() for b in w.report_tab.findChildren(type(w.btn_run))] == [
        tr("window.collapse_all"), tr("window.expand_all"), tr("common.open_result_folder")]
    w.tabs.setCurrentWidget(w.progress)
    assert w.progress.conic.log.isVisible() and not log.isVisible()   # Plan: the optimization log
    w.nbody.write("n-body message")
    assert log.toPlainText().endswith("n-body message") and "n-body message" not in w.progress.conic.log.toPlainText()
    w.progress.reset_nbody()           # the owner (the window) clears the n-body log, not the Progress page
    assert log.toPlainText().endswith("n-body message")
    w.tabs.setCurrentWidget(w.report_tab)
    assert w.step_panels.currentWidget() is w._step_panels[PLAN] and w.workflow.pill(NBODY).isEnabled()
    assert w.starts_from.text() == tr("workflow.starts_from", run=w.run_label, dv=traj.total_dv / 1000)
    w.nbody.warm_start.setEnabled(True)     # a recalculation exists: the toggle is available
    w.nbody.warm_start.setChecked(True)
    assert w.starts_from.text() == tr("workflow.starts_from_previous", run=w.run_label)
    w.nbody.warm_start.setChecked(False)
    assert w.starts_from.text() == tr("workflow.starts_from", run=w.run_label, dv=traj.total_dv / 1000)
    w.workflow.pill(NBODY).click()          # no recalculation: the step's page
    assert w.result_area.currentWidget() is w.nbody_empty and not w.tabs.isVisible()
    assert w.workflow.step() is NBODY and w.step_panels.currentWidget() is w._step_panels[NBODY]
    assert w.nbody.btn_run.isVisible() and w.form.nbody_method.isVisible() and not w.btn_run.isVisible()
    assert not hasattr(w, "btn_empty_report") and not w.workflow.pill(FLIGHT).isEnabled()
    assert w.workflow.pill(FLIGHT).toolTip() == tr("workflow.flight_needs_nbody")

    outputs.save_nbody(run, udp, fake_result())
    w.load_run(run)
    app.processEvents()
    assert w.result_area.currentWidget() is w.tabs and w.nbody.plan is not None
    w.tabs.setCurrentWidget(w.report_tab)
    assert w.report_pages.currentWidget() is w.nbody and w.shown_report() is report
    # Only the report on the n-body page: no widget over its corner, the report has the page's full width.
    assert [child for child in report.viewport().children() if child.isWidgetType()] == []
    assert report.width() == w.nbody.width()
    assert w.workflow.pill(FLIGHT).isEnabled()
    w.tabs.setCurrentWidget(w.progress)
    assert log.isVisible() and not w.progress.conic.log.isVisible()
    w.workflow.pill(FLIGHT).click()
    assert log.isVisible()                  # Flight: the same log (with the corrections)
    w.workflow.pill(PLAN).click()
    assert w.progress.conic.log.isVisible() and not log.isVisible()
    assert w.shown_report() is w.report_view
    assert w.step_panels.currentWidget() is w._step_panels[PLAN] and w.btn_run.isVisible()
    w.close()


def fake_nbody_worker(release, calls=None):
    """An ``NbodyWorker`` that waits for ``release`` and fails; its Stop is recorded in ``calls`` (the first soft)."""
    from PySide6.QtCore import QObject, Signal, Slot

    class FakeNbody(QObject):
        message = Signal(str)
        progress = Signal(int, float)
        finished = Signal(object)
        failed = Signal(str)

        def __init__(self, *args, **kwargs):
            super().__init__()

        def stop(self):
            calls.append("stop")
            return len(calls) == 1

        @Slot()
        def run(self):
            release.wait(5)
            self.failed.emit("test")

    return FakeNbody


def test_nbody_recalculation_view(app, tmp_path, monkeypatch):
    """While a recalculation runs, the window shows its progress in the N-body step and the n-body report waits for
    it; changing the mission also clears the n-body tab."""
    import threading
    from hermes.gui import runs
    from hermes.report import outputs
    from hermes.gui.main_window import MainWindow
    from nbody_cases import fake_result

    release = threading.Event()
    monkeypatch.setattr(runs, "NbodyWorker", fake_nbody_worker(release))
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    assert w.view3d.plot.scene is not None and w.report_view.plan is not None
    w.workflow.pill(NBODY).click()
    w.btn_empty_run.click()              # the button of the page of a run without a recalculation
    assert "n-ciał" in w.statusBar().currentMessage() and w.runs.nbody_running
    assert "Trwa przeliczenie" in w.nbody.report.toPlainText()
    # The window moves to the n-body progress, and the n-body panel shows the step as running (Stop works).
    assert w.tabs.currentWidget() is w.progress and w.progress.pages.currentWidget() is w.progress.nbody
    assert w.workflow.pill(NBODY).isEnabled() and w.workflow.step() is NBODY and w.step is NBODY
    assert w.result_area.currentWidget() is w.tabs       # no empty page while the recalculation runs
    assert not w.nbody.btn_run.isEnabled() and w.nbody.btn_stop.isEnabled()
    w.workflow.pill(PLAN).click()
    assert w.progress.pages.currentWidget() is w.progress.conic
    w.workflow.pill(NBODY).click()
    assert w.progress.pages.currentWidget() is w.progress.nbody
    w.progress.add_nbody(0, 5000.0)
    w.progress.add_nbody(1, 4900.0)
    assert w.progress.nbody.values == [5000.0, 4900.0] and w.progress.conic.values == []
    assert list(w.progress.nbody.line.get_ydata()) == [4900.0]   # the starting point does not flatten the plot
    assert w.progress.nbody.ax.get_xlim() == (1, 5)             # n-body axis 1-5 (no value at 0), then grows
    release.set()
    finish_task(app, w)
    assert w.nbody.btn_run.isEnabled() and not w.nbody.btn_stop.isEnabled()
    w.progress.reset()
    assert w.progress.conic.ax.get_xlim() == (0, 1)             # computation units from 0, grows
    w.workflow.pill(PLAN).click()
    assert w.progress.pages.currentWidget() is w.progress.conic
    outputs.save_nbody(run, udp, fake_result())
    w.load_run(run)
    assert w.nbody.plan is not None
    w.missions.new_mission()
    assert w.nbody.plan is None and w.udp is None
    w.close()


def test_nbody_stop_button(app, tmp_path, monkeypatch):
    """The N-body step's Stop during a recalculation stops it, and the n-body log says how."""
    import threading
    from hermes.gui import runs
    from hermes.gui.main_window import MainWindow
    from hermes.i18n import tr

    release, calls = threading.Event(), []
    monkeypatch.setattr(runs, "NbodyWorker", fake_nbody_worker(release, calls))
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    w.tabs.setCurrentIndex(0 if w.tabs.currentWidget() is not w.tabs.widget(0) else 1)
    assert w.tabs.currentWidget() is not w.progress
    w.nbody.btn_run.click()
    assert w.tabs.currentWidget() is w.progress
    w.nbody.btn_stop.click()
    assert calls == ["stop"] and tr("window.stop_finishing_n_body_optimization") in w.nbody.log.toPlainText()
    w.nbody.btn_stop.click()
    assert calls == ["stop"] * 2 and tr("window.stop_interrupting_n_body_recalculation") in w.nbody.log.toPlainText()
    release.set()
    finish_task(app, w)
    w.close()


def test_nbody_stop_routes_to_optimization(app, tmp_path):
    """The n-body panel's Stop also stops a running optimization."""
    from hermes.gui.main_window import MainWindow
    from hermes.gui.worker import OptimizeWorker

    w = MainWindow(missions_root=tmp_path)
    calls = []
    w.runs.stop_optimization = lambda: calls.append("stop_optimization")
    w.tasks.worker = OptimizeWorker(None, None, None)
    w.runs.stop_nbody()
    assert calls == ["stop_optimization"]
    w.tasks.worker = None
    w.close()


def test_nbody_step_switch(app, tmp_path):
    """Workflow step switch: with an n-body recomputation the tabs show the n-body flight."""
    import json
    from pathlib import Path
    from hermes import nbody
    from hermes.report import outputs
    from hermes.gui.main_window import MainWindow

    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    assert w.workflow.pill(NBODY).isEnabled() and w.workflow.step() is PLAN   # N-body page: the button to recalculate
    # A real Mercury 1969 recomputation (multiple shooting), trace thinned out.
    data = Path(__file__).parent / "data" / "merkury_1969_nbody.json"
    outputs.save_nbody(run, udp, nbody.NbodyResult.from_dict(json.loads(data.read_text())))
    w.load_run(run)
    assert w.workflow.pill(NBODY).isEnabled() and w.workflow.step() is PLAN
    # One overlay check box for the other model's path: the n-body flight over the conic plan in Plan, the conic plan
    # over the n-body flight in N-body; unchecked at first, remembered per model like the element selection.
    from hermes.i18n import tr
    v3 = w.view3d
    checks = lambda: dict(zip(v3._keys, (cb.isChecked() for cb in v3._checks)))
    assert "nbody" not in checks() and checks()["leg0"]
    assert not v3.overlay.isHidden() and not v3.overlay.isChecked() and v3.overlay.text() == tr("view.overlay_nbody")
    assert not v3.plot.is_group_visible("nbody") and "heliocentric" in v3.overlay.toolTip()
    v3.overlay.setChecked(True)
    v3._checks[v3._keys.index("leg0")].setChecked(False)
    assert v3.plot.is_group_visible("nbody")
    v3.btn_none.click()                     # All / None leave the overlay alone
    assert v3.overlay.isChecked() and v3.plot.is_group_visible("nbody")
    v3.btn_all.click()
    v3._checks[v3._keys.index("leg0")].setChecked(False)
    plan_title = v3.plot.title.text()
    w.workflow.pill(NBODY).click()
    assert w.progress.pages.currentWidget() is w.progress.nbody
    assert "nbody" not in checks() and checks()["leg0"]
    assert v3.overlay.text() == tr("view.overlay_conic") and not v3.overlay.isChecked()
    assert "conic" in v3.plot.scene.groups() and not v3.plot.is_group_visible("conic")
    v3.overlay.setChecked(True)
    assert v3.plot.is_group_visible("conic")
    v3._checks[v3._keys.index("orbits")].setChecked(False)
    w.workflow.pill(PLAN).click()
    assert not checks()["leg0"] and checks()["orbits"]
    assert v3.overlay.isChecked() and v3.plot.is_group_visible("nbody")
    v3.overlay.setChecked(False)
    w.workflow.pill(NBODY).click()
    assert not checks()["orbits"] and checks()["leg0"] and v3.overlay.isChecked() and v3.plot.is_group_visible("conic")
    v3.overlay.setChecked(False)
    assert "n-ciał" in w.view3d.plot.title.text() and w.view3d.plot.title.text() != plan_title
    # Events of the n-body flight in time order; flybys and the arrival relative to the planet.
    from hermes.report.nbody_scene import build_scene
    from hermes.report.plots import event_points
    points = event_points(udp, traj, nb=build_scene(udp, traj, w.nbody_result))
    assert [p.t for p in points] == sorted(p.t for p in points)
    assert points[-1].altitude is not None and points[-1].body == udp.names[-1]
    assert all(p.altitude is not None for p in points if p.name.lower().startswith("przelot"))
    assert all(p.orbit is not None for p in points if p.altitude is None)
    assert w.departure.obj.source and w.flybys._flybys[0].source
    # Arrival tab: the n-body periapsis at the target (real plane), T+ in the time frame.
    assert w.arrival.obj.arrival and w.arrival.obj.source and not w.arrival.obj.plane_assumed
    assert "T+" in w.arrival.time_box.text() and w.trajectory_tabs.indexOf(w.arrival) == w.trajectory_tabs.indexOf(w.flybys) + 1
    assert len(w.flybys._flybys) == len(udp.names) - 2
    # The selection persists on reload.
    w.load_run(run)
    assert w.workflow.step() is NBODY and w.departure.obj.source
    w.workflow.pill(PLAN).click()
    assert not w.departure.obj.source
    assert w.arrival.obj.plane_assumed and not w.arrival.obj.source
    w.close()


def test_nbody_log(app, tmp_path, monkeypatch):
    """The n-body log goes to nbody.log in the result folder, also on error."""
    import hermes.gui.worker as worker

    def failing(udp, traj, principia_dir, run_dir, previous, say, stop, finish, on_progress):
        say("Impuls ucieczki: iteracja 1, chybienie 12.5 km")
        raise RuntimeError("coś poszło nie tak")

    monkeypatch.setattr(worker, "_recalc", failing)   # the child-process path: tests/test_process.py
    w = worker.NbodyWorker(None, None, tmp_path)
    errors = []
    w.failed.connect(errors.append)
    w.run()
    text = (tmp_path / "nbody.log").read_text(encoding="utf-8")
    assert "=== przeliczenie n-ciał" in text
    assert "iteracja 1, chybienie 12.5 km" in text
    assert "RuntimeError: coś poszło nie tak" in text and errors


def test_nbody_stop_two_steps(app):
    """The first n-body Stop ends the optimization and saves the result, the second aborts immediately."""
    from hermes.gui.worker import NbodyWorker

    w = NbodyWorker(None, None, None)
    assert w.stop() is True
    assert w.finish_event.is_set() and not w.stop_event.is_set()
    assert w.stop() is False
    assert w.stop_event.is_set()


def finish_task(app, w, timeout=30.0):
    """Processes events until the window's background task has finished: the worker's failed signal is delivered
    to the main thread, which then ends the thread. (``thread.wait`` blocks the main thread, so the signal waits
    in the queue and the call always ran into its time limit.) The limit is generous because in the whole suite the
    first ``processEvents`` also runs the pending matplotlib redraws of windows left by earlier tests (measured:
    7.7 s against 0.8 s alone)."""
    import time
    end = time.monotonic() + timeout
    while w.tasks.busy and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert not w.tasks.busy


def test_nbody_rerun_uses_form_settings(app, tmp_path, monkeypatch):
    """Recomputing the n-body flight takes the n-body settings from the form and the trajectory from the
    result, and after saving, the config in the result's result.json has those settings."""
    import json
    from pathlib import Path
    from PySide6.QtCore import QObject, Signal, Slot
    import hermes.gui.main_window as mw
    from hermes.gui import runs
    from hermes import nbody
    from hermes.report import outputs
    from hermes.mission import nbody_store, run_store

    captured = {}

    class FakeWorker(QObject):
        message = Signal(str)
        progress = Signal(int, float)
        finished = Signal(object)
        failed = Signal(str)

        def __init__(self, udp, traj, run_dir, principia_dir=None, previous=None):
            super().__init__()
            captured.update(udp=udp, traj=traj, run_dir=run_dir, previous=previous)

        @Slot()
        def run(self):
            self.failed.emit("test")

    monkeypatch.setattr(runs, "NbodyWorker", FakeWorker)
    udp, traj, run = reference_run(tmp_path)
    w = mw.MainWindow(missions_root=tmp_path)
    w.load_run(run)
    w.form.nbody_method.setChecked(True)
    w.form.nbody_stall_dv.setValue(7.5)
    w.form.name.setText("inna nazwa")                     # non-n-body: stays as in the result
    w.runs.start_nbody()
    finish_task(app, w)
    cfg = captured["udp"].config
    assert cfg.nbody_method == "multiple_shooting" and cfg.nbody_stall_dv == 7.5
    assert cfg.name == udp.config.name and cfg.sequence == udp.config.sequence
    assert captured["traj"].total_dv == pytest.approx(traj.total_dv)
    assert captured["previous"] is None and not w.nbody.warm_start.isEnabled()   # no recomputation
    # Saving the recomputation persists the n-body settings in the config stored in the result.
    data = Path(__file__).parent / "data" / "merkury_1969_nbody.json"
    outputs.save_nbody(run, captured["udp"], nbody.NbodyResult.from_dict(json.loads(data.read_text())))
    saved = run_store.load_result(run)[1]
    assert saved.nbody_stall_dv == 7.5 and saved.name == udp.config.name
    # Start from the previous recomputation: the worker receives the loaded n-body result.
    w.load_run(run)
    assert w.nbody.warm_start.isEnabled()
    w.nbody.warm_start.setChecked(True)
    w.runs.start_nbody()
    finish_task(app, w)
    assert captured["previous"] is not None and captured["previous"].total_dv == pytest.approx(
        nbody_store.load_nbody(run).total_dv)
    # The result already had a recomputation: the new one goes to a copy - a new history entry - and the
    # previous recomputation stays in the original folder.
    copy = captured["run_dir"]
    assert copy != run and w.run_dir == copy and run_store.latest_run(run.parent.parent) == copy
    assert nbody_store.load_nbody(copy) is None and nbody_store.load_nbody(run) is not None
    assert run_store.read_result(copy)["x"] == run_store.read_result(run)["x"]
    assert run_store.copied_from(run_store.read_result(copy)) == run.name
    assert w.history.table.rowCount() == 2 and w.history.run_at(0) == copy and w.history.loaded_row() == 0
    # IDs: "<variant name> <number in the variant>"; the copy has the next number and shows its source's ID.
    h = w.history
    assert h.table.item(1, h.COL_ID).text() == "Podstawowy - 1" and h.table.item(0, h.COL_ID).text() == "Podstawowy - 2"
    assert h.table.item(0, h.COL_COPIED).text() == "Podstawowy - 1" and h.table.item(1, h.COL_COPIED).text() == ""
    assert run_store.run_number(run_store.read_result(copy)) == 2 and run_store.run_number(run_store.read_result(run)) == 1
    # Without a recomputation (e.g. the previous one failed) the copy is recomputed in place.
    w.runs.start_nbody()
    finish_task(app, w)
    assert captured["run_dir"] == copy and w.history.table.rowCount() == 2
    w.close()


def inline_process(task, args=(), on_message=None, on_progress=None, stop=None, finish=None, **_):
    """run_in_process without the child process, so the monkeypatched core functions are used (the process
    itself: tests/test_process.py)."""
    import threading
    from types import SimpleNamespace
    ctx = SimpleNamespace(say=on_message or (lambda text: None), progress=on_progress or (lambda *v: None),
                          stop=stop or threading.Event(), finish=finish or threading.Event())
    return task(ctx, *args)


def test_correction_in_plots(app, tmp_path):
    """The correction selected in the Corrections list is shown in the Flight step on the n-body plots, with the flown
    part (escape, earlier flybys) from the recomputation; the N-body step keeps showing the recomputation; without
    the recomputation the correction's n-body plots are unavailable."""
    import json
    from pathlib import Path
    from hermes import nbody
    from hermes.i18n import tr
    from hermes.report import outputs
    from hermes.principia import config as principia_cfg
    from hermes.mission import nbody_store
    from hermes.gui.main_window import MainWindow
    from nbody_cases import cruise_correction

    udp, traj, run = reference_run(tmp_path)
    base = nbody.NbodyResult.from_dict(json.loads((Path(__file__).parent / "data" / "merkury_1969_nbody.json")
                                                  .read_text()))
    flybys = sorted(e.t_pe for e in base.encounters if e.number > 0)
    corr = cruise_correction(base, (flybys[0] + flybys[1]) / 2, principia_cfg.load_system(principia_cfg.bundled_dir()))
    path = nbody_store.write_correction(run, corr)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    # A saved correction keeps the Flight step available without a recomputation.
    assert w.view_result() is None and w.workflow.pill(NBODY).isEnabled() and w.workflow.pill(FLIGHT).isEnabled()
    w.workflow.pill(FLIGHT).click()
    assert w.workflow.step() is FLIGHT and w.view_result() is None
    w.nbody.select_correction(path)                   # correction after escape, no recomputation to complete it
    assert w.correction is not None and w.workflow.step() is FLIGHT    # the plots stay conic, Flight stays
    assert "n-ciał" in w.statusBar().currentMessage()
    assert w.step_panels.currentWidget() is w._step_panels[FLIGHT]
    assert w.model_chip.text() == tr("workflow.chip_conic")      # the caption names what the plots show
    assert w.result_caption.toolTip() == tr("workflow.caption_plan")
    w.workflow.pill(PLAN).click()
    w.workflow.pill(FLIGHT).click()
    assert w.workflow.step() is FLIGHT and w.step_panels.currentWidget() is w._step_panels[FLIGHT]

    outputs.save_nbody(run, udp, base)
    w.load_run(run)
    assert w.correction is None and w.workflow.step() is FLIGHT and w.view_result() is w.nbody_result
    w.workflow.pill(NBODY).click()
    t_first = w.flybys._flybys[0].t_pe
    w.nbody.select_correction(path)                   # chosen for the Flight step: N-body keeps the recomputation
    assert w.nbody.current_correction() == path and w.view_result() is w.nbody_result
    assert w.nbody.plan.clock == "utc"
    w.workflow.pill(FLIGHT).click()
    assert w.view_result() is w.correction and w.departure.obj.source and w.nbody.plan.clock == "game"
    assert len(w.flybys._flybys) == len(udp.names) - 2 and w.flybys._flybys[0].t_pe == t_first
    w.workflow.pill(NBODY).click()                    # the selection is remembered between the steps
    assert w.view_result() is w.nbody_result and w.nbody.plan.clock == "utc"
    w.workflow.pill(FLIGHT).click()
    assert w.view_result() is w.correction and w.nbody.corrections_list.currentRow() == 1
    w.nbody.select_correction(None)                   # back to the recomputation
    assert w.correction is None and w.workflow.step() is FLIGHT and w.view_result() is w.nbody_result
    w.close()


def test_unreadable_correction(app, tmp_path):
    """An unreadable correction file picked in the list: a message, and the list returns to the recomputation, which
    stays shown."""
    from hermes.mission.run_store import CORRECTION_PREFIX
    from hermes.gui.main_window import MainWindow

    udp, traj, run = reference_run(tmp_path)
    path = run / f"{CORRECTION_PREFIX}1979-01-28_03-59-03.json"
    path.write_text("{ not json", encoding="utf-8")
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    table = w.nbody.corrections_list
    table.setCurrentCell(1, 0)
    app.processEvents()
    assert table.currentRow() == 0 and {i.row() for i in table.selectedIndexes()} <= {0}
    assert w.correction is None and w.nbody.current_correction() is None
    assert path.name in w.nbody.log.toPlainText()
    w.close()


def test_delete_corrections(app, tmp_path, monkeypatch):
    """"Delete corrections": after a confirmation all saved corrections of the result go (with the .html reports
    of versions before 0.26.0), the n-body recomputation and the correction log stay and the recomputation is
    shown; without corrections the button is off."""
    import json
    from pathlib import Path
    from hermes import nbody
    from hermes.report import outputs
    from hermes.principia import config as principia_cfg
    from hermes.mission import nbody_store
    from hermes.gui import main_window
    from hermes.gui.main_window import MainWindow
    from hermes.i18n import tr
    from nbody_cases import cruise_correction

    udp, traj, run = reference_run(tmp_path)
    base = nbody.NbodyResult.from_dict(json.loads((Path(__file__).parent / "data" / "merkury_1969_nbody.json")
                                                  .read_text()))
    outputs.save_nbody(run, udp, base)
    flybys = sorted(e.t_pe for e in base.encounters if e.number > 0)
    system = principia_cfg.load_system(principia_cfg.bundled_dir())
    for t in ((flybys[0] + flybys[1]) / 2, (flybys[1] + flybys[2]) / 2):
        nbody_store.write_correction(run, cruise_correction(base, t, system))
    (run / "correction.log").write_text("log", encoding="utf-8")
    old_report = nbody_store.list_corrections(run)[0].with_suffix(".html")   # saved by an older version
    old_report.write_text("<html></html>", encoding="utf-8")
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    assert w.nbody.btn_delete_corrections.isEnabled() and len(w.nbody.correction_paths()) == 2
    assert w.workflow.pill(FLIGHT).state.text() == tr("workflow.corrections", n=2)
    w.nbody.select_correction(nbody_store.list_corrections(run)[1])
    answers = [main_window.QMessageBox.No, main_window.QMessageBox.Yes]
    asked = []
    monkeypatch.setattr(main_window.QMessageBox, "question", lambda *a: asked.append(a[2]) or answers.pop(0))
    w.nbody.btn_delete_corrections.click()
    assert len(nbody_store.list_corrections(run)) == 2 and "(2)" in asked[0]
    w.nbody.btn_delete_corrections.click()
    assert nbody_store.list_corrections(run) == [] and not old_report.exists()
    assert (run / "correction.log").exists() and nbody_store.load_nbody(run) is not None
    assert w.nbody.corrections_list.rowCount() == 1 and not w.nbody.btn_delete_corrections.isEnabled()
    assert w.correction is None and w.nbody.current_correction() is None
    assert w.workflow.pill(FLIGHT).state.text() == tr("workflow.no_corrections")
    w.close()


def test_correction_from_game_state(app, tmp_path, monkeypatch):
    """Correction from the in-game state: manual entry, recomputation in a thread (stub), saving and
    selecting the correction report."""
    from PySide6.QtCore import QThread
    from hermes.game import ksp_state
    from hermes.report import outputs
    from hermes.principia import config as principia_cfg
    from hermes.mission import nbody_store, run_store
    from hermes.nbody import resume as nbody_resume
    from hermes.gui.main_window import MainWindow
    from hermes.gui.state_dialog import ManualStateDialog
    from hermes.i18n import tr
    from nbody_cases import fake_resume_result, fake_result

    udp, traj, run = reference_run(tmp_path)
    outputs.save_nbody(run, udp, fake_result())
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    nb = w.nbody
    assert not nb.btn_resume.isEnabled() and nb.corrections_list.rowCount() == 1
    assert nb.mission_bodies()[:2] == ["earth", "venus"] and "moon" in nb.mission_bodies()

    system = principia_cfg.load_system(principia_cfg.bundled_dir())
    dlg = ManualStateDialog(system, nb.mission_bodies())
    dlg.date.setText("1969-02-24 01:02:03")
    dlg.launch.setText("1969-02-24 00:00:00")
    dlg.el["a"].setValue(6578.0)
    state = dlg.build_state()
    assert state.ref == "earth" and state.met == pytest.approx(3723.0)
    dlg.by_vector.setChecked(True)
    dlg.vec["x"].setValue(6578.0)
    dlg.vec["vy"].setValue(7784.0)
    assert dlg.build_state().v[1] == 7784.0
    dlg.date.setText("zła data")
    with pytest.raises(ksp_state.StateError):
        dlg.build_state()

    nb.set_measured(state)
    assert not nb.sync_bodies.isEnabled()                # manual entry: no body states from the game
    assert nb.btn_resume.isEnabled() and nb.btn_resume_next.isEnabled()
    assert "ręcznie" in nb.state_label.text() and "T+ 0 d 01:02:03" in nb.state_label.text()

    calls = {}
    fake = fake_resume_result(system)

    def fake_resume(udp_, traj_, measured, previous, delay_h, config_dir, on_message=None, stop=None,
                    sync_bodies=True, finish=None, next_only=False, base=None):
        calls.update(measured=measured, previous=previous, delay=delay_h, sync=sync_bodies, finish=finish,
                     next_only=next_only)
        on_message("atrapa przeliczenia")
        return fake

    monkeypatch.setattr(nbody_resume, "resume_nbody", fake_resume)
    monkeypatch.setattr("hermes.gui.worker.run_in_process", inline_process)
    nb.tcm_delay.setValue(26.5)                          # days, hours, minutes
    assert (nb.tcm_delay.days.value(), nb.tcm_delay.hours.value(), nb.tcm_delay.minutes.value()) == (1, 2, 30)
    nb.tcm_delay.minutes.setValue(5)
    assert abs(nb.tcm_delay.value() - (26 + 5 / 60)) < 1e-12
    nb.tcm_delay.setValue(3.0)
    assert w.workflow.step() is PLAN
    w.corrections.start_resume()
    # The correction selects the Flight step; its pill computes.
    assert w.step is FLIGHT and w.workflow.step() is FLIGHT
    assert w.workflow.pill(FLIGHT).state.text() == tr("workflow.computing")
    assert w.workflow.pill(NBODY).state.text() != tr("workflow.computing")
    for _ in range(500):
        app.processEvents()
        if not w.tasks.busy:
            break
        QThread.msleep(10)
    assert not w.tasks.busy
    assert calls["measured"] is state and calls["previous"] is w.nbody_result and calls["delay"] == 3.0
    assert calls["finish"] is not None                  # two-stage Stop as in the n-body recomputation
    assert calls["next_only"] is False
    assert "atrapa przeliczenia" in nb.log.toPlainText()
    paths = nbody_store.list_corrections(run)
    assert len(paths) == 1 and (run / run_store.CORRECTION_LOG).exists()
    assert nb.correction_paths() == paths and nb.current_correction() == paths[0]
    assert nb.corrections_list.currentRow() == 1 and w.workflow.pill(FLIGHT).state.text() == tr("workflow.one_correction")
    assert nb.plan.clock == "game" and "KOREKTA OD STANU Z GRY" in nb.report.toPlainText().upper()
    nb.corrections_list.setCurrentCell(0, 0)                 # back to the n-body recomputation report
    assert nb.current_correction() is None and nb.plan.clock == "utc" and nb.warm_start.isEnabled()
    w.load_run(run)                                      # list of corrections after reloading
    assert nb.correction_paths() == paths and nb.corrections_list.rowCount() == 2
    assert nb.corrections_list.path_at(1) == paths[0]
    nb.set_measured(state)
    nb.btn_resume_next.click()                           # only the next manoeuvre
    for _ in range(500):
        app.processEvents()
        if not w.tasks.busy:
            break
        QThread.msleep(10)
    assert not w.tasks.busy and calls["next_only"] is True
    w.close()


def test_krpc_read_failure_message(app, tmp_path, monkeypatch):
    """No kRPC server: a readable message, no exception in the window."""
    from PySide6.QtCore import QThread
    from PySide6.QtWidgets import QMessageBox
    from hermes.game import ksp_state
    from hermes.gui.main_window import MainWindow

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))

    def no_server(*a, **k):
        raise ksp_state.StateError("Nie można połączyć się z serwerem kRPC")

    monkeypatch.setattr(ksp_state, "read_krpc", no_server)
    monkeypatch.setattr("hermes.gui.worker.run_in_process", inline_process)
    w = MainWindow(missions_root=tmp_path)
    w.corrections.start_krpc()
    for _ in range(500):
        app.processEvents()
        if not w.tasks.busy:
            break
        QThread.msleep(10)
    assert not w.tasks.busy and shown and "kRPC" in shown[0]
    assert w.nbody.measured is None and w.nbody.btn_krpc.isEnabled()
    w.close()


def test_history_shows_nbody_dv(app, tmp_path):
    """History: Δv [m/s] of the probe alone and with the escape burn, in the conic model and in the n-body
    recalculation (or "—" when there is none)."""
    from hermes.report import outputs
    from hermes.mission import nbody_store
    from hermes.gui.main_window import MainWindow
    from nbody_cases import fake_result

    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    h = w.history
    probe = traj.total_dv - (traj.departure_dv if udp.include_departure_burn else traj.launch_excess_dv)
    assert h.table.item(0, h.COL_CONIC).text() == f"{probe:.1f}"
    assert h.table.item(0, h.COL_CONIC_ESCAPE).text() == f"{probe + traj.departure_dv:.1f}"
    for col in (h.COL_NBODY, h.COL_NBODY_ESCAPE, h.COL_GRAVITY):
        assert h.table.item(0, col).text() in ("—", "")
    # Model of the result: ephemerides from its settings; the loaded result is highlighted.
    from hermes.astro import bodies
    from hermes.i18n import tr
    assert h.table.item(0, h.COL_EPHEMERIS).text() == tr(bodies.EPHEMERIDES[udp.config.ephemeris])
    assert h.table.columnCount() == len(h.COLUMNS) and h.COL_DATE == len(h.COLUMNS) - 1
    assert h.loaded == run and h.loaded_row() == 0 and h.table.item(0, h.COL_ID).font().bold()
    res = fake_result()          # escape 3300 m/s (not counted: the launcher provides it), DSM 10 m/s, TCM 0.01 m/s
    outputs.save_nbody(run, udp, res)
    summary = nbody_store.nbody_summary(run)
    assert summary == (pytest.approx(res.total_dv), pytest.approx(res.total_dv + 3300.0), True, res.geopotential, 1.0)
    h.refresh()
    assert h.table.item(0, h.COL_NBODY).text() == f"{res.total_dv:.1f}"
    assert h.table.item(0, h.COL_NBODY_ESCAPE).text() == f"{res.total_dv + 3300.0:.1f}"
    assert h.table.item(0, h.COL_NBODY_TIME).text() == "1 s"
    from hermes.mission.config import GEOPOTENTIALS
    assert h.table.item(0, h.COL_GRAVITY).text() == tr(GEOPOTENTIALS[res.geopotential])
    # With the escape counted in the objective function the probe's Δv still leaves it out.
    res.include_departure_burn = True
    outputs.save_nbody(run, udp, res)
    assert nbody_store.nbody_summary(run).dv == pytest.approx(10.01)
    assert nbody_store.nbody_summary(run).dv_escape == pytest.approx(3310.01)
    res.converged = False
    outputs.save_nbody(run, udp, res)
    h.refresh()
    assert h.table.item(0, h.COL_NBODY).text().endswith("(!)") and h.table.item(0, h.COL_NBODY_ESCAPE).text().endswith("(!)")
    w.close()


def test_history_conic_dv_of_older_results(app, tmp_path):
    """History: results saved before the probe / escape Δv fields get them from the launch v∞ when the first leg
    has a DSM; without a DSM there the escape burn is unknown ("—"), the Δv fields of a result win over the config."""
    import json
    from hermes.mission import run_store
    from hermes.gui.main_window import MainWindow

    udp, traj, run = reference_run(tmp_path)
    data = run_store.read_result(run)
    assert udp.dsm[0] and data["probe_dv_m_s"] + data["escape_dv_m_s"] == pytest.approx(
        traj.total_dv - traj.launch_excess_dv + traj.departure_dv)
    new = run_store.conic_dv(data)
    for key in ("probe_dv_m_s", "escape_dv_m_s"):
        del data[key]
    assert run_store.conic_dv(data) == (pytest.approx(new[0]), pytest.approx(new[1]))
    # The escape burn counted in the objective function: the probe's part is the rest.
    data["departure_burn"] = True
    probe, with_escape = run_store.conic_dv(data)
    assert with_escape == pytest.approx(data["total_dv_m_s"]) and probe == pytest.approx(with_escape - traj.departure_dv)
    # No DSM on the first leg: v∞ comes from a Lambert arc between the ephemerides - not computed for the list.
    data["config"]["legs"][0]["dsm"] = False
    assert run_store.conic_dv(data) == (None, None)
    assert run_store.conic_dv({"format": 3}) == (None, None)
    # Loading a result without the fields stores them (from the computed trajectory), whatever its first leg.
    path = run / "result.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["probe_dv_m_s"] == pytest.approx(new[0])
    for key in ("probe_dv_m_s", "escape_dv_m_s"):
        del saved[key]
    path.write_text(json.dumps(saved), encoding="utf-8")
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert (stored["probe_dv_m_s"], stored["escape_dv_m_s"] + stored["probe_dv_m_s"]) == (
        pytest.approx(new[0]), pytest.approx(new[1]))
    before = path.read_text(encoding="utf-8")
    run_store.keep_conic_dv(run, udp, traj)            # already there: the file is left alone
    assert path.read_text(encoding="utf-8") == before
    w.close()


def test_report_details_section_and_no_principia_path(app, tmp_path):
    """The computation details of the n-body report are a collapsible section, collapsed at first (Expand all /
    Collapse all include it); neither the report nor the panel shows the folder of the Principia files."""
    from PySide6.QtCore import QUrl
    from hermes.i18n import tr
    from hermes.principia import config as principia_cfg
    from hermes.gui.report_browser import ReportBrowser
    from hermes.gui.views import NbodyView
    from hermes.report.nbody_plan import build_nbody_plan
    from nbody_cases import fake_result

    udp, traj, run = reference_run(tmp_path)
    plan = build_nbody_plan(udp, traj, fake_result())
    report = ReportBrowser()
    report.show_plan(plan)
    probe = plan.details[0][:60]
    assert report.collapsed == {"details"}
    text = report.toPlainText()
    assert tr("report.computation_details") in text and probe not in text
    report.link(QUrl("toggle:details"))
    assert report.collapsed == set() and probe in report.toPlainText()
    report.collapse_all(True)
    assert "details" in report.collapsed and probe not in report.toPlainText()
    report.collapse_all(False)
    assert report.collapsed == set() and probe in report.toPlainText()

    view = NbodyView()
    folder = str(principia_cfg.find_config_dir(view.principia_dir()))
    assert view.source.text() and folder not in view.source.text() and folder not in view.source.toolTip()


def test_history_computation_times(app, tmp_path):
    """History: computation time of the conics optimization (progress.json) and of the n-body recalculation
    (nbody.json), "—" when it is not saved."""
    from hermes.report import outputs
    from hermes.mission import nbody_store, run_store
    from hermes.gui.views import HistoryView
    from nbody_cases import fake_result

    udp, traj, run = reference_run(tmp_path)
    h = HistoryView()
    h.set_dir(run.parent.parent, loaded=run)
    assert run_store.conic_elapsed(run) is None
    assert h.table.item(0, h.COL_CONIC_TIME).text() == "—" and h.table.item(0, h.COL_NBODY_TIME).text() == "—"
    run_store.save_progress(run, "conic", [(1.0, 9000.0), (125.0, 8000.0)])
    res = fake_result()
    res.elapsed = 3700.0
    outputs.save_nbody(run, udp, res)
    h.refresh()
    assert run_store.conic_elapsed(run) == 125.0 and nbody_store.nbody_summary(run).elapsed == 3700.0
    assert h.table.item(0, h.COL_CONIC_TIME).text() == "2 min 05 s"
    assert h.table.item(0, h.COL_NBODY_TIME).text() == "1 h 01 min"


def test_history_id_date_and_copy_of(app, tmp_path):
    """History: the ID is the variant's name and the result's number in it (older results are numbered by their
    dates and the numbers written to their files), the date is the time of the computation, "Copy of" shows the
    source's ID (the folder name when the source is gone); the columns sort by the date and the ID."""
    import json
    from hermes.mission import run_store
    from hermes.gui.views import HistoryView

    def make(name, created=None, **run):
        run_dir = tmp_path / "runs" / name
        run_dir.mkdir(parents=True)
        run = {**run, **({"created": created} if created else {})}
        (run_dir / "result.json").write_text(json.dumps({"format": 3, "variant": "v1", "run": run}),
                                             encoding="utf-8")
        return run_dir
    first = make("2026-03-01_10-00-00", "2026-03-01T10:00:00")
    second = make("2026-03-02_11-30-15_nbody", "2026-03-02T11:30:15", copied_from=first.name)
    third = make("2026-03-03_08-00-00", "2026-03-03T08:00:00", copied_from="2026-02-01_00-00-00_nbody")
    h = HistoryView()
    h.set_dir(tmp_path)
    col = lambda c: [h.table.item(r, c).text() for r in range(h.table.rowCount())]
    assert col(h.COL_ID) == ["v1 - 3", "v1 - 2", "v1 - 1"]                      # newest first, the default order
    assert col(h.COL_DATE) == ["2026-03-03 08:00:00", "2026-03-02 11:30:15", "2026-03-01 10:00:00"]
    assert col(h.COL_COPIED) == ["2026-02-01_00-00-00_nbody", "v1 - 1", ""]
    assert [run_store.run_number(run_store.read_result(p)) for p in (first, second, third)] == [1, 2, 3]
    assert first.name in h.table.item(2, h.COL_ID).toolTip()
    h._header_clicked(h.COL_DATE)
    assert col(h.COL_ID) == ["v1 - 1", "v1 - 2", "v1 - 3"]
    h._header_clicked(h.COL_DATE)
    assert col(h.COL_ID) == ["v1 - 3", "v1 - 2", "v1 - 1"]
    h._header_clicked(h.COL_ID)
    assert col(h.COL_ID) == ["v1 - 1", "v1 - 2", "v1 - 3"]
    h._header_clicked(h.COL_COPIED)
    assert col(h.COL_COPIED) == ["2026-02-01_00-00-00_nbody", "v1 - 1", ""]    # no source - last


def test_history_sorting(app, tmp_path):
    """History: a click on a header sorts all results by the column (ascending, descending, back to the default
    order); empty cells stay last, the sort arrow follows, the selected result stays selected."""
    from pathlib import Path
    from PySide6.QtCore import Qt
    from hermes.gui.views import HistoryView
    from hermes.gui.views.history import _Row

    h = HistoryView()
    values = {"a": (3.0, None), "b": (1.0, 50.0), "c": (2.0, 5.0), "d": (None, 70.0)}   # (Δv conic, n-body time)
    for name, (dv, t) in values.items():
        keys = {col: None for col in range(len(h.COLUMNS))}
        keys[h.COL_CONIC], keys[h.COL_NBODY_TIME] = dv, t
        cells = {col: name for col in range(len(h.COLUMNS))}
        h._rows.append(_Row(Path(name), cells, keys, [], False, False))
    h._fill()

    def order():
        return [h.run_at(r).name for r in range(h.table.rowCount())]
    header = h.table.horizontalHeader()
    assert order() == ["a", "b", "c", "d"] and header.sortIndicatorSection() == -1
    h.table.selectRow(2)                            # "c"
    h._header_clicked(h.COL_CONIC)
    assert order() == ["b", "c", "a", "d"]          # ascending, "d" has no value
    assert header.sortIndicatorSection() == h.COL_CONIC and header.sortIndicatorOrder() == Qt.AscendingOrder
    assert h.run_at(h.table.currentRow()).name == "c"
    h._header_clicked(h.COL_CONIC)
    assert order() == ["a", "c", "b", "d"] and header.sortIndicatorOrder() == Qt.DescendingOrder
    h._header_clicked(h.COL_CONIC)
    assert order() == ["a", "b", "c", "d"] and header.sortIndicatorSection() == -1
    h._header_clicked(h.COL_NBODY_TIME)
    h._header_clicked(h.COL_NBODY_TIME)
    assert order() == ["d", "b", "c", "a"]          # descending: 70, 50, 5, none
    h._header_clicked(h.COL_CONIC)                  # another column starts ascending again
    assert order() == ["b", "c", "a", "d"]


def test_open_result_folder(app, tmp_path, monkeypatch):
    """Result folder from the Report tab (the loaded result) and from history (the selected result)."""
    from pathlib import Path
    from PySide6.QtWidgets import QMessageBox
    from hermes.gui.views import common as views
    from hermes.gui.main_window import MainWindow

    opened, infos = [], []
    monkeypatch.setattr(views.QDesktopServices, "openUrl", lambda url: opened.append(Path(url.toLocalFile())))
    monkeypatch.setattr(QMessageBox, "information", lambda *a: infos.append(a[2]))
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    w.history.table.selectRow(0)
    w.history.btn_folder.click()
    w.open_run_folder()
    assert opened == [Path(run), Path(run)] and not infos
    w.close()


def test_krpc_velocity_fix_toggle(app, tmp_path):
    """The "Velocity correction" field: switches the velocity of an already read state between raw and
    corrected."""
    import dataclasses
    import numpy as np
    from hermes.game import ksp_state
    from hermes.principia import config as principia_cfg
    from hermes.gui.main_window import MainWindow

    system = principia_cfg.load_system(principia_cfg.bundled_dir())
    w = MainWindow(missions_root=tmp_path)
    nb = w.nbody
    nb.fix_velocity.setChecked(True)
    r, v = np.array([6.56e6, 0.0, 0.0]), np.array([0.0, 7794.0, 0.0])
    fix = ksp_state.velocity_fix(system, system.index("Earth"), r, v)
    ms = dataclasses.replace(ksp_state.manual_state(system, 5.8e8, "earth", r=r, v=v + fix),
                             v_raw=v, v_fix=fix, velocity_fixed=True, source="krpc")
    nb.set_measured(ms)
    assert "poprawka prędkości kRPC" in nb.state_label.text()
    nb.fix_velocity.setChecked(False)
    assert np.allclose(nb.measured.v, v) and "bez poprawki" in nb.state_label.text()
    nb.fix_velocity.setChecked(True)
    assert np.allclose(nb.measured.v, v + fix)
    w.close()


def test_copy_vessel_to_form(app, tmp_path, monkeypatch):
    """"Vessel data to the form": mass, engine and RCS from the reading into the n-body section after a confirmation
    listing the changes; a state without them leaves the button disabled."""
    import dataclasses
    import numpy as np
    from hermes.game import ksp_state
    from hermes.gui import main_window
    from hermes.i18n import tr
    from hermes.principia import config as principia_cfg

    system = principia_cfg.load_system(principia_cfg.bundled_dir())
    w = main_window.MainWindow(missions_root=tmp_path)
    nb, form = w.nbody, w.form
    ms = ksp_state.manual_state(system, 5.8e8, "earth", r=np.array([6.56e6, 0.0, 0.0]), v=np.array([0.0, 7794.0, 0.0]))
    nb.set_measured(ms)
    assert not nb.btn_copy_vessel.isEnabled()
    ms = dataclasses.replace(ms, mass=812.5, thrust=450.0, isp=321.5, rcs_thrust=1.25, rcs_isp=240.0)
    nb.set_measured(ms)
    assert nb.btn_copy_vessel.isEnabled() and "silniki 450.0 N, Isp 321.5 s" in nb.state_label.text()
    form.rcs_isp.setValue(240.0)
    asked, answers = [], [main_window.QMessageBox.No, main_window.QMessageBox.Yes]
    monkeypatch.setattr(main_window.QMessageBox, "question", lambda *a: asked.append(a[2]) or answers.pop(0))
    nb.btn_copy_vessel.click()
    assert form.sc_mass.value() != 812.5 and "812" in asked[0] and "Isp RCS" not in asked[0]   # declined; Isp equal
    changed = []
    form.changed.connect(lambda: changed.append(True))
    vehicle = form.sections["vehicle"]
    vehicle.button.setChecked(False)           # the hidden N-body panel is left as the user left it
    form.nbody_page.verticalScrollBar().setValue(0)
    nb.btn_copy_vessel.click()
    cfg = form.get_config()
    assert (cfg.spacecraft_mass_kg, cfg.engine_thrust_n, cfg.engine_isp_s, cfg.rcs_thrust_n, cfg.rcs_isp_s) == \
        (812.5, 450.0, 321.5, 1.25, 240.0)
    assert changed and not vehicle.expanded and form.nbody_page.verticalScrollBar().value() == 0
    assert w.statusBar().currentMessage() == tr("window.vessel_form_copied")
    vehicle.button.setChecked(True)
    infos = []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *a: infos.append(a[2]))
    nb.btn_copy_vessel.click()
    assert len(asked) == 2 and infos                   # nothing to change: only a message
    w.close()


def test_flight_panel_and_krpc_section(app, tmp_path):
    """The controls of the Flight step are in its left panel, shown only in that step; the Report tab shows the report
    of the selected step (the n-body page in N-body and Flight). The kRPC section is collapsed by default."""
    from hermes.report import outputs
    from hermes.gui.main_window import MainWindow
    from nbody_cases import fake_result

    udp, traj, run = reference_run(tmp_path)
    outputs.save_nbody(run, udp, fake_result())
    w = MainWindow(missions_root=tmp_path)
    w.show()
    w.load_run(run)
    nb, panel = w.nbody, w._step_panels[FLIGHT]
    assert panel.isAncestorOf(nb.btn_ksp) and not nb.isAncestorOf(nb.btn_ksp)
    assert nb.krpc_toggle.isVisibleTo(panel) and not nb.krpc_toggle.isChecked()
    w.show_trajectory_view(w.view3d)
    w.workflow.pill(PLAN).click()
    assert not nb.btn_ksp.isVisible()
    w.workflow.pill(NBODY).click()
    assert not nb.btn_ksp.isVisible() and nb.btn_run.isVisible()
    w.workflow.pill(FLIGHT).click()
    assert nb.btn_ksp.isVisible() and nb.corrections_list.isVisible() and not nb.btn_run.isVisible()
    assert w.step_panels.currentWidget() is panel and w.workflow.pill(FLIGHT).isChecked()
    w.tabs.setCurrentWidget(w.report_tab)
    assert w.report_pages.currentWidget() is nb and nb.btn_ksp.isVisible()
    w.btn_collapse.click()
    assert nb.report.collapsed and not w.report_view.collapsed
    assert not nb.krpc_box.isVisible() and not nb.btn_krpc.isVisible()
    nb.krpc_toggle.click()
    assert nb.krpc_box.isVisible() and nb.btn_krpc.isVisible()
    section = w.flight_sections["flight_state"]       # a collapsible section like those of the form
    section.button.click()
    assert not nb.btn_manual.isVisible() and nb.btn_ksp.isVisible()
    section.button.click()
    w.workflow.pill(PLAN).click()       # the conic report, the Plan panel
    assert w.report_pages.currentWidget() is w.report_view and not nb.btn_ksp.isVisible()
    w.close()


def test_flight_step_and_corrections_list(app, tmp_path, monkeypatch):
    """The Flight pill: disabled without a recalculation (its tooltip says why), enabled with one, the number of
    saved corrections as its state. The Corrections list starts with the recalculation;
    an entry chosen in it is what the Flight step shows (plots, report, caption) and Send to KSP writes, while the
    N-body step shows the recalculation."""
    import dataclasses
    import json
    from pathlib import Path
    from hermes import nbody
    from hermes.game import talaria
    from hermes.i18n import tr
    from hermes.mission import nbody_store
    from hermes.principia import config as principia_cfg
    from hermes.report import outputs
    from hermes.report.labels import correction_text
    from hermes.gui.main_window import MainWindow
    from nbody_cases import cruise_correction

    link = tmp_path / "link"
    monkeypatch.setattr(talaria, "link_dir", lambda: link)
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    flight = w.workflow.pill(FLIGHT)
    assert not flight.isEnabled() and flight.toolTip() == tr("workflow.flight_needs_nbody")
    assert flight.state.text() == tr("workflow.no_corrections")
    w.select_step(FLIGHT)                            # (a remembered choice) without a recalculation: N-body
    assert w.step is FLIGHT and w.workflow.step() is NBODY and w.result_area.currentWidget() is w.nbody_empty

    system = principia_cfg.load_system(principia_cfg.bundled_dir())
    base = nbody.NbodyResult.from_dict(json.loads((Path(__file__).parent / "data" / "merkury_1969_nbody.json")
                                                  .read_text()))
    base = dataclasses.replace(base, game_epoch=system.game_epoch)     # (needed by Send to KSP)
    outputs.save_nbody(run, udp, base)
    w.load_run(run)
    assert flight.isEnabled() and flight.toolTip() == tr("workflow.flight_tip") and w.workflow.step() is FLIGHT
    assert not flight.state.property("done")
    assert w.send_what.text() == tr("view.flight_send_recalculation")
    items = w.nbody.corrections_list
    assert [items.path_at(r) for r in range(items.rowCount())] == [None]
    assert items.item(0, items.COL_MANEUVER).text() == tr("common.n_body_recalculation")
    flybys = sorted(e.t_pe for e in base.encounters if e.number > 0)
    for t in ((flybys[0] + flybys[1]) / 2, (flybys[1] + flybys[2]) / 2):
        nbody_store.write_correction(run, cruise_correction(base, t, system))
    paths = nbody_store.list_corrections(run)
    w.load_run(run)
    assert [items.path_at(r) for r in range(items.rowCount())] == [None, *paths] and items.currentRow() == 0
    text = correction_text(nbody_store.correction_entries(run)[1])
    assert text.startswith("#2 · ") and items.item(2, items.COL_MANEUVER).text() == text[len("#2 · "):]
    assert flight.state.text() == tr("workflow.corrections", n=2) and flight.state.property("done")
    assert w.result_caption.toolTip() == tr("workflow.caption_nbody")

    items.setCurrentCell(2, 0)                           # the user picks the second correction
    assert w.nbody.current_correction() == paths[1] and w.view_result() is w.correction
    assert w.result_caption.toolTip() == text
    assert w.model_chip.text() == tr("workflow.chip_nbody")
    assert w.send_what.text() == tr("view.flight_send_correction", correction=text)
    assert w.nbody.plan.clock == "game" and w.view3d.plot.title.text()
    # Send to KSP in the panel and in the workflow bar: the same button twice, for the correction shown.
    buttons = (w.nbody.btn_ksp, w.nbody.btn_ksp_bar)

    def send(source):
        assert len({(b.isEnabled(), b.text(), b.toolTip()) for b in buttons}) == 1
        assert buttons[0].isEnabled() and buttons[0].toolTip().startswith(w.send_what.text() + "\n")
        plans = []
        for button in buttons:
            (link / "plan.json").unlink(missing_ok=True)
            button.click()
            plans.append(json.loads((link / "plan.json").read_text(encoding="utf-8")))
            del plans[-1]["created_utc"]
        assert plans[0] == plans[1] and plans[0]["source"] == source

    send(paths[1].name)
    w.workflow.pill(NBODY).click()                   # the N-body step: the recalculation
    assert w.view_result() is w.nbody_result and w.nbody.plan.clock == "utc"
    assert w.result_caption.toolTip() == tr("workflow.caption_nbody")
    flight.click()                                   # back in Flight: the chosen correction again
    assert w.workflow.step() is FLIGHT and items.currentRow() == 2 and w.view_result() is w.correction
    items.setCurrentCell(0, 0)
    assert w.correction is None and w.view_result() is w.nbody_result and w.nbody.plan.clock == "utc"
    send("nbody.json")
    w.clear_results("")                              # no plan
    assert not any(b.isEnabled() for b in buttons)
    assert len({b.toolTip() for b in buttons}) == 1 and buttons[0].toolTip().startswith(tr("view.flight_send_nothing"))
    w.close()


def test_settings_menu(app, tmp_path):
    """Settings menu: the Principia files (disabled while computing), the work folder, the body radii, theme and
    language submenus; no top-level Language menu and no Principia button in the N-body tab."""
    from PySide6.QtWidgets import QMenu
    from hermes.gui.main_window import MainWindow
    from hermes.i18n import tr

    w = MainWindow(missions_root=tmp_path)
    top = [a.text() for a in w.menuBar().actions()]
    assert tr("window.settings_menu") in top and tr("window.language") not in top
    menus = {m.title(): m for m in w.menuBar().findChildren(QMenu)}
    items = [a for a in menus[tr("window.settings_menu")].actions() if not a.isSeparator()]
    assert items[0] is w.nbody.dir_action
    assert [a.text() for a in items[1:]] == [tr("window.principia_library"), tr("window.work_folder"),
                                             tr("window.body_radii"), tr("window.theme"), tr("window.language")]
    radii = menus[tr("window.body_radii")]
    assert [a.isChecked() for a in radii.actions()] == [True, False]       # radii from the game by default
    theme = menus[tr("window.theme")]
    assert [a.isChecked() for a in theme.actions()] == [True, False]       # dark by default
    language = menus[tr("window.language")]
    assert language.parent() is menus[tr("window.settings_menu")]
    assert [a.text() for a in language.actions() if a.isCheckable()] == ["English"]     # Polish is frozen
    assert not hasattr(w.nbody, "btn_dir")
    w.nbody.set_running(True)
    assert not w.nbody.dir_action.isEnabled()
    w.nbody.set_running(False)
    assert w.nbody.dir_action.isEnabled()
    w.close()


def test_saved_principia_check_shown_at_loading(app, tmp_path, monkeypatch):
    """The recalculation's flight in Principia's planner, checked and saved next to it, is in the report of the run being
    loaded - its own, not the one of the run loaded before."""
    from hermes.gui.main_window import MainWindow
    from hermes.mission import nbody_store, run_store
    from hermes.report import nbody_plan, outputs
    from nbody_cases import fake_result
    udp, _, run = reference_run(tmp_path)
    outputs.save_nbody(run, udp, fake_result())
    other = run_store.copy_run(run)
    outputs.save_nbody(other, udp, fake_result())
    check = {"format": nbody_store.PRINCIPIA_CHECK_FORMAT}
    nbody_store.save_check(run / run_store.NBODY_FILES["data"], check)
    passed, build = [], nbody_plan.build_plan_for
    monkeypatch.setattr(nbody_plan, "build_plan_for",
                        lambda udp, traj, result, check=None: passed.append(check) or build(udp, traj, result))
    w = MainWindow(missions_root=tmp_path)
    passed.clear()
    for loaded in (run, other):
        w.load_run(loaded)
    assert passed == [check, None]
    w.close()


def test_light_theme(monkeypatch):
    """The plots, the report and the window style use the colours of the theme chosen last, also after the modules were
    imported."""
    from hermes.gui import theme
    from hermes.report import html_report, palette, scene3d
    monkeypatch.setattr(palette, "_current", "dark")     # (restored after the test)
    assert scene3d.leg_color(0) == palette.DARK["legs"][0]
    palette.set_theme("light")
    assert palette.colors.bg == palette.LIGHT["bg"] and palette.report_colors.bg == palette.LIGHT["report"]["bg"]
    assert html_report.kind_color("dsm") == palette.LIGHT["report"]["dsm"]
    assert [scene3d.leg_color(i) for i in range(10)] == palette.LIGHT["legs"]
    style = theme.stylesheet()
    assert "arrow_down_dark.svg" in style and palette.LIGHT["input"] in style
    assert os.path.exists(os.path.join(theme.ICONS, "arrow_down_dark.svg"))


def test_help_menu(app, tmp_path, monkeypatch):
    """Help menu last, after Settings and Benchmark: the user guide on GitHub and the About box with the version."""
    from PySide6.QtWidgets import QMenu
    from hermes import __version__
    from hermes.gui import main_window
    from hermes.i18n import tr

    opened, shown = [], []
    monkeypatch.setattr(main_window.QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    monkeypatch.setattr(main_window.QMessageBox, "about", lambda parent, title, text: shown.append((title, text)))
    w = main_window.MainWindow(missions_root=tmp_path)
    top = [a.text() for a in w.menuBar().actions()]
    assert top[-3:] == [tr("window.settings_menu"), tr("window.benchmark_menu"), tr("window.help_menu")]
    menu = {m.title(): m for m in w.menuBar().findChildren(QMenu)}[tr("window.help_menu")]
    guide, about = menu.actions()
    guide.trigger()
    assert opened == [main_window.GUIDE_URL]
    assert opened[0].startswith("https://github.com/OutOfControl64/Hermes-KSP-Mission-Planner/")
    about.trigger()
    assert shown and __version__ in shown[0][1] and main_window.REPO_URL in shown[0][1]
    w.close()


def test_workflow_steps_follow_computations(app, tmp_path, monkeypatch):
    """The workflow steps: an optimization selects Plan, a recalculation N-body (the choice is remembered between
    loads); the pills show "computing…", the Δv or "not computed", Flight is available with a recalculation; the N-body step without a recalculation shows
    its page instead of the tabs until a recalculation starts; the caption of the tabs names the model and the
    run."""
    import threading
    from PySide6.QtCore import QObject, Signal, Slot
    from hermes.gui import runs
    from hermes.gui.main_window import MainWindow
    from hermes.i18n import tr
    from hermes.report import outputs
    from nbody_cases import fake_result

    release = threading.Event()

    class FakeWorker(QObject):
        message = Signal(str)
        progress = Signal(object)
        finished = Signal(object)
        failed = Signal(str)
        cancelled = Signal()
        tables_started = Signal()
        tables_progress = Signal(float)
        tables_ended = Signal()

        def __init__(self, *args, **kwargs):
            super().__init__()

        @Slot()
        def run(self):
            release.wait(5)
            self.cancelled.emit()      # the optimization: cancelled while preparing (no message box)

    class FakeNbody(FakeWorker):
        progress = Signal(int, float)

        @Slot()
        def run(self):
            release.wait(5)
            self.failed.emit("test")

    monkeypatch.setattr(runs, "OptimizeWorker", FakeWorker)
    monkeypatch.setattr(runs, "NbodyWorker", FakeNbody)
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.missions.new_mission()         # (the start mission may load a run of an earlier test)
    plan, nbody, flight = w.workflow.pill(PLAN), w.workflow.pill(NBODY), w.workflow.pill(FLIGHT)
    assert nbody.isEnabled() and not flight.isEnabled() and flight.toolTip() == tr("workflow.flight_needs_nbody")
    assert plan.state.text() == tr("workflow.not_computed") and not w.model_chip.isVisibleTo(w)
    w.load_run(run)
    conic_dv = tr("workflow.dv", dv=traj.total_dv / 1000)
    assert nbody.isEnabled() and plan.state.text() == conic_dv and plan.state.property("done")
    assert nbody.state.text() == tr("workflow.not_computed") and not nbody.state.property("done")
    assert w.run_label.startswith("Podstawowy - 1, ") and w.model_chip.text() == tr("workflow.chip_conic")
    assert w.result_caption.toolTip() == tr("workflow.caption_plan")
    w.missions.rename_variant("Renamed")
    assert w.run_label.startswith("Renamed - 1, ") and "Renamed - 1" in w.btn_runs.text()

    # N-body without a recalculation: the step's page instead of the tabs.
    nbody.click()
    assert w.step is NBODY and w.result_area.currentWidget() is w.nbody_empty
    # An optimization selects Plan; its pill computes.
    w.runs.start_optimization()
    assert w.step is PLAN and w.workflow.step() is PLAN and w.result_area.currentWidget() is w.tabs
    assert plan.state.text() == tr("workflow.computing") and w.tabs.currentWidget() is w.progress
    release.set()
    finish_task(app, w)
    release.clear()
    assert plan.state.text() == conic_dv

    # A recalculation started on the page selects N-body: the tabs come back with its progress.
    nbody.click()
    assert w.result_area.currentWidget() is w.nbody_empty
    w.workflow.pill(PLAN).click()
    w.btn_empty_run.click()          # (hidden page: the slot works the same)
    assert w.step is NBODY and w.workflow.step() is NBODY and nbody.state.text() == tr("workflow.computing")
    assert not w.btn_empty_run.isEnabled() and not flight.isEnabled()
    assert w.result_area.currentWidget() is w.tabs and w.tabs.currentWidget() is w.progress
    assert w.progress.pages.currentWidget() is w.progress.nbody
    release.set()
    finish_task(app, w)
    assert w.btn_empty_run.isEnabled()
    # It failed: the tabs stay (Progress and the log say why); choosing the step again shows the page.
    assert w.result_area.currentWidget() is w.tabs and nbody.state.text() == tr("workflow.not_computed")
    nbody.click()
    assert w.result_area.currentWidget() is w.nbody_empty

    # With a recalculation: its Δv, the n-body caption; the step is remembered between loads.
    result = fake_result()
    outputs.save_nbody(run, udp, result)
    w.load_run(run)
    assert w.workflow.step() is NBODY and w.result_area.currentWidget() is w.tabs
    assert nbody.state.text() == tr("workflow.dv", dv=w.nbody_result.total_dv / 1000) and nbody.state.property("done")
    assert flight.isEnabled() and flight.state.text() == tr("workflow.no_corrections")
    assert w.model_chip.text() == tr("workflow.chip_nbody") and w.model_chip.property("nbody")
    assert w.result_caption.toolTip() == tr("workflow.caption_nbody")
    plan.click()
    assert w.model_chip.text() == tr("workflow.chip_conic")
    assert w.result_caption.toolTip() == tr("workflow.caption_plan")
    # No run: the chosen step N-body stays, with its page saying to compute the plan first; Flight disabled.
    nbody.click()
    w.missions.new_mission()
    assert w.workflow.step() is NBODY and nbody.isEnabled() and not flight.isEnabled() and w.step is NBODY
    assert w.result_area.currentWidget() is w.nbody_no_plan
    assert plan.state.text() == tr("workflow.not_computed") and not w.model_chip.isVisibleTo(w)
    # From Flight: N-body shown, Flight kept as the choice.
    w.load_run(run)
    flight.click()
    assert w.workflow.step() is FLIGHT
    w.clear_results("")
    assert w.workflow.step() is NBODY and w.step is FLIGHT and w.result_area.currentWidget() is w.nbody_no_plan
    w.close()


def test_nbody_step_without_plan(app, tmp_path, monkeypatch):
    """Without a conic plan the N-body step can be chosen: its panel with editable settings (saved with the mission),
    Recalculate locked with a tooltip, the page saying to compute the plan first (its button leads to Plan). An
    optimization started from there selects Plan and ends there with the plan loaded and Recalculate unlocked: no
    recalculation starts by itself."""
    import threading
    from PySide6.QtCore import QObject, Signal, Slot
    from hermes.gui import runs
    from hermes.gui.main_window import MainWindow
    from hermes.i18n import tr

    udp, traj, run = reference_run(tmp_path)
    release = threading.Event()

    class FakeWorker(QObject):
        message = Signal(str)
        progress = Signal(object)
        finished = Signal(object)
        failed = Signal(str)
        cancelled = Signal()
        tables_started = Signal()
        tables_progress = Signal(float)
        tables_ended = Signal()

        def __init__(self, *args, **kwargs):
            super().__init__()

        @Slot()
        def run(self):
            release.wait(5)
            self.finished.emit(run)

    monkeypatch.setattr(runs, "OptimizeWorker", FakeWorker)
    w = MainWindow(missions_root=tmp_path)
    w.missions.new_mission()
    nb, form = w.nbody, w.form
    pill = w.workflow.pill(NBODY)
    assert pill.isEnabled() and w.udp is None
    pill.click()
    assert w.step is NBODY and w.workflow.step() is NBODY
    assert w.step_panels.currentWidget() is w._step_panels[NBODY]
    assert w.result_area.currentWidget() is w.nbody_no_plan
    assert not nb.btn_run.isEnabled() and nb.btn_run.toolTip() == tr("view.recalculate_needs_plan")
    assert w.starts_from.text() == tr("workflow.starts_from_none")
    assert form.nbody_max_iter.isEnabled() and form.nbody_method.isEnabled()
    form.nbody_max_iter.setValue(37)
    form.nbody_method.setChecked(not form.nbody_method.isChecked())
    cfg = form.get_config()
    assert cfg.nbody_max_iter == 37 and cfg.nbody_method == ("multiple_shooting" if form.nbody_method.isChecked()
                                                              else "sequential")
    w.btn_no_plan_go.click()
    assert w.step is PLAN and w.workflow.step() is PLAN and w.result_area.currentWidget() is w.plan_empty
    pill.click()
    assert w.result_area.currentWidget() is w.nbody_no_plan

    # An optimization from the N-body step selects Plan and ends there, without a recalculation.
    w.runs.start_optimization()
    assert w.step is PLAN and w.workflow.step() is PLAN and w.tabs.currentWidget() is w.progress
    assert not nb.btn_run.isEnabled()
    assert nb.btn_stop.isEnabled()          # stops the optimization too
    release.set()
    finish_task(app, w)
    assert w.udp is not None and w.run_dir == run
    assert w.step is PLAN and w.workflow.step() is PLAN and w.result_area.currentWidget() is w.tabs
    assert w.tabs.currentWidget() is w.trajectory_page and not w.runs.nbody_running and w.nbody_result is None
    assert nb.btn_run.isEnabled() and nb.btn_run.toolTip() == tr("view.recalculates_loaded_result_n_body")
    assert w.starts_from.text() == tr("workflow.starts_from", run=w.run_label, dv=traj.total_dv / 1000)
    assert not w.starts_from.property("missing")
    pill.click()                     # the page of a run without a recalculation
    assert w.result_area.currentWidget() is w.nbody_empty and w.btn_empty_run.isEnabled()
    # Deleting the loaded run keeps the step: its page says to compute the plan first.
    w.confirm_delete = lambda text: True
    w.delete_run(run)
    assert w.udp is None and w.workflow.step() is NBODY and w.result_area.currentWidget() is w.nbody_no_plan
    assert not nb.btn_run.isEnabled()
    # A recalculation running without a plan (a new mission opened meanwhile) keeps the result tabs.
    w.runs.nbody_running = True
    w.update_workflow()
    assert w.result_area.currentWidget() is w.tabs
    w.runs.nbody_running = False
    w.update_workflow()
    assert w.result_area.currentWidget() is w.nbody_no_plan
    w.close()


def test_report_kept_between_nbody_and_flight(app, tmp_path, monkeypatch):
    """With a correction selected in Flight, switching between the N-body and Flight steps brings each n-body report
    back as the user left it (collapsed sections, chosen manoeuvre frames), without building it again."""
    import dataclasses
    import json
    from pathlib import Path
    from PySide6.QtCore import QUrl
    from hermes import nbody
    from hermes.mission import nbody_store
    from hermes.principia import config as principia_cfg
    from hermes.report import nbody_plan, outputs
    from hermes.gui.main_window import MainWindow
    from nbody_cases import cruise_correction

    udp, traj, run = reference_run(tmp_path)
    system = principia_cfg.load_system(principia_cfg.bundled_dir())
    base = nbody.NbodyResult.from_dict(json.loads((Path(__file__).parent / "data" / "merkury_1969_nbody.json")
                                                  .read_text()))
    base = dataclasses.replace(base, game_epoch=system.game_epoch)
    outputs.save_nbody(run, udp, base)
    flybys = sorted(e.t_pe for e in base.encounters if e.number > 0)
    nbody_store.write_correction(run, cruise_correction(base, (flybys[0] + flybys[1]) / 2, system))
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    w.select_step(FLIGHT)
    w.nbody.corrections_list.setCurrentCell(1, 0)
    report = w.nbody.report
    correction_plan = report.plan
    assert w.correction is not None and w.nbody.shown is w.correction
    report.collapse_all(True)
    collapsed = set(report.collapsed)
    w.workflow.pill(NBODY).click()
    nbody_plan_shown = report.plan
    assert nbody_plan_shown is not correction_plan and w.nbody.shown is w.nbody_result
    dsm = next(n for n, ev in enumerate(report.plan.events, 1) if ev.kind == "dsm")
    report.link(QUrl(f"frame:{dsm}:1"))
    built = []
    real = nbody_plan.build_plan_for
    monkeypatch.setattr(nbody_plan, "build_plan_for", lambda *a, **k: built.append(a) or real(*a, **k))
    w.workflow.pill(FLIGHT).click()
    assert report.plan is correction_plan and report.collapsed == collapsed and built == []
    w.workflow.pill(NBODY).click()
    assert report.plan is nbody_plan_shown and report.selection == {dsm: 1} and built == []
    w.load_run(run)                    # a new load builds the reports again
    assert len(built) == 1 and report.selection == {}
    w.close()


def test_nbody_page_points_at_previous_recalculation(app, tmp_path):
    """The N-body page of a run without a recalculation points at the newest other run of the variant that has one
    (an optimization makes a new run); its link loads that run."""
    from hermes.i18n import tr
    from hermes.report import outputs
    from hermes.gui.main_window import MainWindow
    from nbody_cases import fake_result

    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    w.select_step(NBODY)
    assert w.result_area.currentWidget() is w.nbody_empty and w.nbody_previous.isHidden()
    outputs.save_nbody(run, udp, fake_result())
    new = outputs.save_run(run.parent.parent, udp, list(run_x(run)))
    w.load_run(new)
    assert w.result_area.currentWidget() is w.nbody_empty and w.previous_recalculation == run
    assert not w.nbody_previous.isHidden() and not w.btn_nbody_previous.isHidden()
    assert w.nbody_previous.text() == tr("workflow.nbody_previous", run=w._run_label(run, {}))
    w.btn_nbody_previous.click()
    assert w.run_dir == run and w.result_area.currentWidget() is w.tabs and w.workflow.step() is NBODY
    w.close()


def run_x(run):
    from hermes.mission import run_store
    return run_store.read_result(run)["x"]
