"""Computations of the main window: the optimization and the n-body recomputation of a loaded result; also the start
and the end of every computation of the N-body and Flight steps (form locked, buttons, the Talaria mod's next
request)."""

import copy
from pathlib import Path

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QMessageBox

from hermes.gui import APP_NAME
from hermes.gui.workflow_bar import WorkflowStep
from hermes.gui.worker import (KrpcWorker, NbodyWorker, OptimizeWorker, ResumeWorker,
                               TalariaStateWorker)
from hermes.i18n import N_, tr
from hermes.mission import nbody_store, run_store


class RunsController(QObject):
    """Starts and stops the optimization and the n-body recomputation. The loaded result (``run_dir``, ``udp``,
    ``traj``, ``nbody_result``) stays in the window; this controller keeps only the state of the running
    computation."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.nbody_running = False   # n-body recomputation in progress (the N-body step then shows its progress)
        self.tables_dialog = None    # progress window of the optimization's Principia planet tables

    @property
    def optimizing(self):
        """The optimization is running."""
        return isinstance(self.window.tasks.worker, OptimizeWorker)

    @property
    def correcting(self):
        """A correction from the game state is being computed (the Flight step's computation)."""
        return isinstance(self.window.tasks.worker, ResumeWorker)

    @property
    def nbody_busy(self):
        """An n-body recalculation or a correction from the game state is running."""
        return self.nbody_running or self.correcting

    def config_valid(self, cfg):
        """Validates the configuration; shows the errors and returns False if there are any."""
        errors = cfg.validate(self.window.nbody.principia_dir())
        if errors:
            QMessageBox.warning(self.window, APP_NAME, tr("window.fix_mission_configuration") + "\n• ".join(errors))
            return False
        return True

    def nbody_udp(self):
        """Copy of the loaded result's problem with the n-body settings from the form (they may have changed
        after loading the result) and the trajectory from the result; None if the settings are invalid."""
        w = self.window
        cfg = w.udp.config.with_nbody_settings(w.form.get_config())
        if not self.config_valid(cfg):
            return None
        udp = copy.copy(w.udp)
        udp.config = cfg
        return udp

    def start_worker(self, worker, finished, failed, status, connections=()):
        """Starts a computation of the N-body or Flight step (n-body recomputation, kRPC, correction): its messages go
        to the n-body log (shown in the Progress tab); the form is locked until it ends."""
        w = self.window
        w.finish_renaming()
        w.tasks.start(worker, [(worker.message, w.nbody.write), *connections, (worker.finished, finished),
                               (worker.failed, failed)])
        w.set_form_enabled(False)
        w.btn_run.setEnabled(False)
        w.nbody.set_running(True)
        w.statusBar().showMessage(status)
        w.update_workflow()

    def finish_thread(self):
        """After a computation's finished/failed signal: ends its thread and unlocks the window."""
        w = self.window
        nbody_ended, correction_ended = self.nbody_busy, self.correcting
        if isinstance(w.tasks.worker, OptimizeWorker):
            w.plan_tabs = True        # without a result the Plan step keeps the tabs: Progress and the log say why
        if self.nbody_running:
            w.progress.nbody_done(N_("window.n_body_recalculation_finished_result"))
            self._set_nbody_running(False)
        w.tasks.finish()
        w.set_form_enabled(True)
        w.btn_run.setEnabled(True)
        w.btn_stop.setEnabled(False)
        w.btn_stop.setText("■  Stop")
        w.nbody.set_running(False)
        if nbody_ended:
            w.nbody_tabs = True       # without a result the N-body step keeps the tabs: Progress and the log say why
        if correction_ended:
            w.show_step(w.step)   # the Flight step stays available only with a result for it
        else:
            w.update_workflow()
        QTimer.singleShot(0, w.corrections.talaria_next)   # a request of the mod that waited for this computation

    def _set_nbody_running(self, running):
        w = self.window
        self.nbody_running = running
        if running:
            w.progress.reset_nbody()
        w.show_step(w.step)

    # --- optimization ------------------------------------------------------------

    def start_optimization(self):
        w = self.window
        if w.tasks.busy:
            return
        w.finish_renaming()
        cfg = w.form.get_config()
        if not self.config_valid(cfg):
            return
        settings = w.form.optimizer_settings()
        w.progress.reset()
        w.progress_run = None
        w.select_step(WorkflowStep.PLAN)     # Progress shows the optimization in the patched-conics model
        w.tabs.setCurrentWidget(w.progress)
        w.update_history_dir()

        worker = OptimizeWorker(cfg, settings, w.missions.ensure_mission_dir(),
                                from_scratch=not w.form.warm_start.isChecked(),
                                principia_dir=w.nbody.principia_dir(), variant=w.mission.current)
        w.tasks.start(worker, [
            (worker.progress, w.progress.add),
            (worker.message, w.progress.write),
            (worker.finished, self._optimization_finished),
            (worker.cancelled, self._optimization_cancelled),
            (worker.failed, self._optimization_failed),
            (worker.tables_started, self._tables_started),
            (worker.message, self._tables_message),
            (worker.tables_progress, self._tables_progress),
            (worker.tables_ended, self._tables_ended),
        ])

        w.set_form_enabled(False)
        w.btn_run.setEnabled(False)
        w.btn_stop.setEnabled(True)
        w.nbody.btn_stop.setEnabled(True)     # the N-body step's Stop stops the optimization too (stop_nbody)
        w.btn_stop.setText("■  Stop")
        w.statusBar().showMessage(tr("window.optimization"))
        w.update_workflow()

    def _tables_started(self):
        """The optimization computes its Principia planet tables first: the modal progress window of the tables
        (``PlanetTablesDialog``, as at loading a result) with the preparation's messages and progress until they are
        ready. Its Cancel (Esc) stops the preparation: the optimization does not start (``cancelled``)."""
        from hermes.gui.background_jobs import PlanetTablesDialog
        w = self.window
        worker = w.tasks.worker
        dialog = self.tables_dialog = PlanetTablesDialog(w, text=tr("window.preparing_planet_tables_optimization"))
        dialog.cancel_requested.connect(lambda: worker.stop())   # direct call: the worker thread is busy in run()
        dialog.show()

    # The worker's signals come queued in the order it sent them: its messages and progress after tables_started
    # find the window open (connected at the start, not to the window, so none sent meanwhile is lost).

    def _tables_message(self, text):
        if self.tables_dialog is not None:
            self.tables_dialog.message(text)

    def _tables_progress(self, fraction):
        if self.tables_dialog is not None:
            self.tables_dialog.progress(fraction)

    def _tables_ended(self):
        dialog, self.tables_dialog = self.tables_dialog, None
        if dialog is not None:
            dialog.finish()

    def stop_optimization(self):
        w = self.window
        worker = w.tasks.worker
        if worker is None:
            return
        second = worker.evolve_stop.is_set()
        worker.stop()
        # Through the worker, so the message is also saved in the optimization log of the result.
        if second:
            worker.say(tr("window.stop_skipping_polishing_best_solution"))
            w.btn_stop.setEnabled(False)
            return
        worker.say(tr("window.stop_interrupting_current_round"))
        w.btn_stop.setText(tr("window.skip_polishing"))

    def _optimization_finished(self, run_dir):
        w = self.window
        self.finish_thread()
        w.progress_run = Path(run_dir)      # the current run stays (with window messages, e.g. Stop)
        w.load_run(run_dir)
        w.show_trajectory_view(w.view3d)

    def _optimization_cancelled(self):
        self.finish_thread()
        self.window.statusBar().showMessage(tr("worker.optimization_cancelled_ephemerides"))

    def _optimization_failed(self, text):
        w = self.window
        self.finish_thread()
        w.progress.write(text)
        w.statusBar().showMessage(tr("window.optimization_ended_error"))
        QMessageBox.critical(w, APP_NAME, tr("window.optimization_ended_with_an_error") + text[-1500:])

    # --- n-body ------------------------------------------------------------------

    def start_nbody(self):
        w = self.window
        if w.check_busy():
            return
        if w.udp is None or w.run_dir is None:
            QMessageBox.information(w, APP_NAME, tr("window.load_or_compute_optimization_result"))
            return
        udp = self.nbody_udp()
        if udp is None:
            return
        previous = w.nbody_result if w.nbody.warm_start.isChecked() else None
        if w.nbody_result is not None or (w.run_dir / run_store.NBODY_FILES["data"]).exists():
            # The result already has a recomputation: the new one goes to a copy (a new history entry).
            try:
                run_dir = run_store.copy_run(w.run_dir)
            except (OSError, ValueError) as e:
                QMessageBox.warning(w, APP_NAME, tr("window.failed_copy_result", path=w.run_dir, error=e))
                return
            w.load_run(run_dir, set_form=False)
            if w.run_dir != run_dir:     # the copy could not be loaded (load_run showed the error)
                return
        w.udp = udp
        w.nbody.log.clear()
        w.nbody.clear(tr("window.n_body_principia_recalculation_progress"))
        w.progress_run = w.run_dir
        worker = NbodyWorker(udp, w.traj, w.run_dir, w.nbody.principia_dir(), previous)
        self.start_worker(worker, self._nbody_finished, self._nbody_failed,
                          tr("common.n_body_principia_recalculation"), [(worker.progress, w.progress.add_nbody)])
        w.step = WorkflowStep.NBODY       # the Report tab and the plots follow the recomputation
        self._set_nbody_running(True)
        w.tabs.setCurrentWidget(w.progress)

    def stop_nbody(self):
        worker = self.window.tasks.worker
        if isinstance(worker, OptimizeWorker):       # the N-body step chosen during an optimization
            self.stop_optimization()
        elif isinstance(worker, (NbodyWorker, ResumeWorker)):
            self._stop_nbody_message(worker.stop())
        elif isinstance(worker, (KrpcWorker, TalariaStateWorker)):
            worker.stop()
            self.window.nbody.write(tr("window.stop_interrupting"))

    def _stop_nbody_message(self, soft):
        self.window.nbody.write(tr("window.stop_finishing_n_body_optimization") if soft
                                else tr("window.stop_interrupting_n_body_recalculation"))

    def _nbody_finished(self, run_dir):
        w = self.window
        self.finish_thread()
        result = nbody_store.load_nbody(run_dir)
        if result is not None and Path(run_dir) == w.run_dir:
            w.nbody.set_corrections(run_dir)
            w.nbody.show_result(w.udp, w.traj, result)
            w.nbody_result, w.correction = result, None
            w.show_views()
        w.history.refresh()          # n-body Δv in the results list
        w.statusBar().showMessage(tr("window.n_body_dv_dv_km", dv=result.total_dv / 1000) if result
                                  else tr("window.n_body_done"))

    def _nbody_failed(self, text):
        w = self.window
        self.finish_thread()
        w.progress.nbody_done(N_("window.n_body_recalculation_failed"))
        w.nbody.clear(tr("window.n_body_recalculation_failed"))
        w.nbody.write(text)
        w.statusBar().showMessage(tr("window.n_body_recalculation_failed"))
