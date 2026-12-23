"""Long one-off jobs of the main window: the benchmark (Benchmark menu) and the body motion of the Principia model
computed at the first start, with their own progress windows, and the Principia planet tables of a result being
loaded, with a modal progress window."""

import threading
import time
import traceback

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton, QVBoxLayout

from hermes.gui import APP_NAME
from hermes.i18n import tr


class BackgroundJobs(QObject):
    """Starts the benchmark and the body table in the window's task runner (one computation at a time) and shows
    their progress windows; when a job ends, a waiting request of the Talaria mod gets its turn."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.benchmark_dialog = None    # progress window of the running benchmark
        self.body_table_dialog = None   # progress window of the body motion computed at the first start
        self.ephemerides = None         # (QThread, EphemeridesWorker) preparing the tables of a result to load
        self.tables_dialog = None       # its progress window
        self.tables_messages = []       # what the preparation said, for the status bar after the window closed
        self.pending_load = None        # (run_dir, set_form) of the result shown when the tables are ready

    # --- benchmark ---------------------------------------------------------------

    def start_benchmark(self):
        """Benchmark menu: after confirmation runs the n-body benchmark with a progress window; at the end the
        user saves the results (folder or ZIP)."""
        from hermes.app import benchmark
        from hermes.gui.benchmark_dialog import BenchmarkProgressDialog, BenchmarkWorker
        from hermes.nbody.cache import REFERENCE_CPU
        w = self.window
        if w.check_busy():
            return
        text = tr("benchmark.confirm", count=len(benchmark.CASES), minutes=max(1.0, benchmark.estimate_s() / 60),
                  cpu=REFERENCE_CPU, memory=benchmark.MEMORY_GB)
        if QMessageBox.question(w, tr("benchmark.confirm_title"), text) != QMessageBox.Yes:
            return
        worker = BenchmarkWorker()
        dialog = self.benchmark_dialog = BenchmarkProgressDialog(w, worker.cases)
        dialog.cancel_requested.connect(lambda: worker.stop())   # direct call: the worker thread is busy in run()
        w.tasks.start(worker, [(worker.case_started, dialog.case_started), (worker.message, dialog.message),
                               (worker.finished, self._benchmark_finished),
                               (worker.cancelled, self._benchmark_cancelled),
                               (worker.failed, self._benchmark_failed)])
        w.statusBar().showMessage(tr("benchmark.running"))
        dialog.show()

    def _benchmark_end(self):
        w = self.window
        w.tasks.finish()
        self.benchmark_dialog.finish()
        self.benchmark_dialog = None
        w.statusBar().showMessage(tr("window.ready"))
        QTimer.singleShot(0, w.corrections.talaria_next)   # a request of the mod that waited for the benchmark

    def _benchmark_finished(self, payload):
        import shutil
        from hermes.gui.benchmark_dialog import BenchmarkResultDialog
        work_dir, result = payload
        self._benchmark_end()
        try:
            dialog = BenchmarkResultDialog(self.window, work_dir, result)
            dialog.exec()
            if dialog.saved_path is not None:
                self.window.statusBar().showMessage(tr("benchmark.saved", path=dialog.saved_path))
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _benchmark_cancelled(self):
        self._benchmark_end()
        self.window.statusBar().showMessage(tr("benchmark.interrupted"))

    def _benchmark_failed(self, error):
        self._benchmark_end()
        QMessageBox.warning(self.window, APP_NAME, tr("benchmark.failed", error=error))

    # --- body motion of the Principia model (first start) ----------------------

    def start_body_table(self, t_end, t_start, estimate_s):
        """Computes the Solar System body motion up to t_end [MJD2000 TT] (stored so far up to t_start) with a
        progress window; cancelling keeps the part already computed and the rest comes with the first
        computation in the Principia model."""
        from hermes.gui.first_run import BodyTableProgressDialog, BodyTableWorker
        w = self.window
        if w.check_busy():
            return
        worker = BodyTableWorker(t_end, w.nbody.principia_dir())
        dialog = self.body_table_dialog = BodyTableProgressDialog(w, t_start, t_end, estimate_s)
        dialog.cancel_requested.connect(lambda: worker.stop())   # direct call: the worker thread is busy in run()
        w.tasks.start(worker, [(worker.progress, dialog.progress),
                               (worker.finished, self._body_table_finished),
                               (worker.cancelled, self._body_table_cancelled),
                               (worker.failed, self._body_table_failed)])
        w.statusBar().showMessage(tr("first_run.running"))
        dialog.show()

    def _body_table_end(self):
        self.window.tasks.finish()
        self.body_table_dialog.finish()
        self.body_table_dialog = None
        QTimer.singleShot(0, self.window.corrections.talaria_next)   # a request of the mod that waited for this job

    def _body_table_finished(self, t_saved):
        from hermes.i18n.fmt import fmt_date
        from hermes.nbody.timescales import tt_to_utc
        self._body_table_end()
        self.window.statusBar().showMessage(tr("first_run.done", date=fmt_date(tt_to_utc(t_saved))))

    def _body_table_cancelled(self):
        self._body_table_end()
        self.window.statusBar().showMessage(tr("first_run.interrupted"))

    def _body_table_failed(self, error):
        self._body_table_end()
        QMessageBox.warning(self.window, APP_NAME, tr("first_run.failed", error=error))

    # --- Principia planet tables of a result being loaded ------------------------

    def load_when_ready(self, udp, run_dir, set_form):
        """``MainWindow.load_run`` of a result whose Principia planet tables are neither in memory nor on disk:
        prepares them in a thread of their own (the library or the port runs in a child process, tens of seconds)
        with a modal progress window, and loads the result after it. Outside the window's task runner, so it also
        works while a computation runs. A later request replaces a waiting one; the thread already running ends
        first."""
        self.pending_load = (run_dir, set_form)
        if self.ephemerides is not None:
            self.tables_dialog.set_name(run_dir.name)
            return
        worker = EphemeridesWorker(udp)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        dialog = self.tables_dialog = PlanetTablesDialog(self.window, run_dir.name)
        dialog.cancel_requested.connect(self._cancel_ephemerides)
        self.tables_messages = []
        worker.message.connect(dialog.message)
        worker.message.connect(self.tables_messages.append)
        worker.progress.connect(dialog.progress)
        worker.finished.connect(self._ephemerides_finished)
        worker.failed.connect(self._ephemerides_failed)
        worker.cancelled.connect(self._ephemerides_cancelled)
        self.ephemerides = (thread, worker)
        thread.start()
        dialog.show()

    def _cancel_ephemerides(self):
        """Cancel in the progress window: the result is not shown; the window closes when the child has stopped."""
        self.pending_load = None
        self.ephemerides[1].stop()

    def cancel_load(self):
        """A result loaded meanwhile (its tables were ready): the waiting one is not shown any more."""
        self.pending_load = None

    def _ephemerides_end(self):
        thread, _ = self.ephemerides
        thread.quit()
        thread.wait()
        self.ephemerides = None
        self.tables_dialog.finish()
        self.tables_dialog = None
        pending, self.pending_load = self.pending_load, None
        return pending

    def _ephemerides_cancelled(self):
        self._ephemerides_end()
        self.window.statusBar().showMessage(tr("window.planet_tables_cancelled"))

    def _ephemerides_finished(self):
        pending = self._ephemerides_end()
        said, self.tables_messages = self.tables_messages, []
        if pending is not None:
            self.window.load_run(*pending)     # the tables are in memory now (another result: prepares its own)
        if said:
            # After the message of the loaded result: the progress window that showed them has closed.
            bar = self.window.statusBar()
            bar.showMessage(" · ".join(filter(None, [bar.currentMessage(), *said])))

    def _ephemerides_failed(self, error):
        pending = self._ephemerides_end()
        if pending is not None:
            QMessageBox.warning(self.window, APP_NAME, tr("window.failed_load_result_from_path", path=pending[0],
                                                           error=error))

    def stop_ephemerides(self, timeout_ms):
        """Closing the window: stops the preparation (the child process ends) and waits for the thread."""
        if self.ephemerides is not None:
            thread, worker = self.ephemerides
            self.pending_load = None
            worker.stop()
            thread.quit()
            thread.wait(timeout_ms)


class EphemeridesWorker(QObject):
    """Prepares the Principia planet tables of a conic model (``Mga1dsm.prepare_ephemerides``) in its thread."""

    message = Signal(str)
    progress = Signal(float)
    finished = Signal()
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, udp):
        super().__init__()
        self.udp = udp
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()

    @Slot()
    def run(self):
        from hermes.cancel import Cancelled
        from hermes.process import ProcessCrashed
        try:
            self.udp.prepare_ephemerides(on_message=self.message.emit, stop=self.stop_event,
                                         on_progress=self.progress.emit)
            self.finished.emit()
        except Cancelled:
            self.cancelled.emit()
        except ProcessCrashed as e:
            self.failed.emit(str(e))
        except Exception:
            self.failed.emit(traceback.format_exc())


class PlanetTablesDialog(QDialog):
    """Modal progress window of the Principia planet tables of a result being loaded (``name``) or of an optimization
    about to start (its ``text``): what is prepared, a bar (busy until the first progress), the time taken and left,
    and Cancel (also Esc; the window closes when the child process has stopped)."""

    cancel_requested = Signal()
    STEPS = 1000

    def __init__(self, parent, name=None, text=None):
        super().__init__(parent)
        self.setWindowTitle(tr("window.planet_tables_title"))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)
        self.setMinimumWidth(560)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.hide()
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.elapsed = QLabel()
        self.btn_cancel = QPushButton(tr("window.cancel"))
        self.btn_cancel.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        for w in (self.text, self.detail, self.bar, self.elapsed):
            layout.addWidget(w)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.btn_cancel)
        layout.addLayout(row)
        if text is None:
            self.set_name(name)
        else:
            self.text.setText(text)
        self.started = time.monotonic()
        self.fraction = 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(500)
        self._tick()

    def set_name(self, name):
        self.text.setText(tr("window.preparing_planet_tables", name=name))

    def message(self, text):
        self.detail.setText(text)
        self.detail.show()

    def progress(self, fraction):
        if self.bar.maximum() == 0:
            self.bar.setRange(0, self.STEPS)
        self.fraction = min(max(fraction, 0.0), 1.0)
        self.bar.setValue(round(self.STEPS * self.fraction))
        self._tick()

    def _tick(self):
        from hermes.i18n.fmt import fmt_runtime
        elapsed = time.monotonic() - self.started
        if self.fraction >= 0.02:
            self.elapsed.setText(tr("window.planet_tables_time", elapsed=fmt_runtime(elapsed),
                                    remaining=fmt_runtime(elapsed * (1.0 - self.fraction) / self.fraction)))
        else:
            self.elapsed.setText(tr("window.planet_tables_elapsed", elapsed=fmt_runtime(elapsed)))

    def reject(self):
        if self.btn_cancel.isEnabled():
            self.btn_cancel.setEnabled(False)
            self.text.setText(tr("window.planet_tables_cancelling"))
            self.cancel_requested.emit()

    def finish(self):
        self.timer.stop()
        self.done(QDialog.Rejected)
        self.deleteLater()
