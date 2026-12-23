"""Benchmark menu: the worker running ``hermes.app.benchmark``, the progress window and the results window."""

import shutil
import tempfile
import threading
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QVBoxLayout,
)

from hermes import runtime_env
from hermes.app import benchmark
from hermes.cancel import Cancelled
from hermes.gui.theme import mono
from hermes.i18n import tr

PROGRESS_STEPS = 1000
EXPECTED_SHARE = 0.95     # a case longer than its estimate stays at this part of its share of the bar


def _clock(seconds):
    """Minutes and seconds, e.g. "3:07"."""
    m, s = divmod(round(seconds), 60)
    return f"{m}:{s:02d}"


class BenchmarkWorker(QObject):
    """Runs the benchmark in a temporary work folder; ``finished`` - (work folder, results dict)."""

    case_started = Signal(int)
    message = Signal(str)
    finished = Signal(object)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, cases=None):
        super().__init__()
        self.cases = cases or benchmark.CASES
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()
        return False

    @Slot()
    def run(self):
        work_dir = Path(tempfile.mkdtemp(prefix="hermes_benchmark_"))
        try:
            result = benchmark.run_benchmark(work_dir, self.cases, on_case=lambda i, case: self.case_started.emit(i),
                                             on_message=self.message.emit, stop=self.stop_event)
            self.finished.emit((work_dir, result))
        except Cancelled:
            shutil.rmtree(work_dir, ignore_errors=True)
            self.cancelled.emit()
        except Exception:
            shutil.rmtree(work_dir, ignore_errors=True)
            self.failed.emit(traceback.format_exc())


class BenchmarkProgressDialog(QDialog):
    """Modal progress window: the current step, the last message and a bar weighted by the cases' estimated
    times (between messages the bar follows the elapsed time, up to the estimate of the current case)."""

    cancel_requested = Signal()

    def __init__(self, parent, cases=None):
        super().__init__(parent)
        self.cases = cases or benchmark.CASES
        self.setWindowTitle(tr("benchmark.progress_title"))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)
        self.setMinimumWidth(560)
        self.step = QLabel()
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.elapsed = QLabel()
        self.bar = QProgressBar()
        self.bar.setRange(0, PROGRESS_STEPS)
        self.btn_cancel = QPushButton(tr("window.cancel"))
        self.btn_cancel.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        for w in (self.step, self.detail, self.bar, self.elapsed):
            layout.addWidget(w)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.btn_cancel)
        layout.addLayout(row)
        self.total = benchmark.estimate_s(self.cases) or 1.0
        self.started = time.monotonic()
        self.index, self.case_started_at, self.done_s = -1, self.started, 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(500)
        self._tick()

    def case_started(self, index):
        if self.index >= 0:
            self.done_s += self.cases[self.index].estimate_s
        self.index, self.case_started_at = index, time.monotonic()
        self.step.setText(tr("benchmark.step", n=index + 1, count=len(self.cases), name=tr(self.cases[index].name)))
        self.detail.clear()
        self._tick()

    def message(self, text):
        lines = [line for line in str(text).splitlines() if line.strip()]
        if lines and self.btn_cancel.isEnabled():
            self.detail.setText(lines[-1])

    def _tick(self):
        now = time.monotonic()
        value = self.done_s
        if self.index >= 0:
            estimate = self.cases[self.index].estimate_s
            value += min(now - self.case_started_at, EXPECTED_SHARE * estimate)
        self.bar.setValue(round(PROGRESS_STEPS * min(value / self.total, 1.0)))
        self.elapsed.setText(tr("benchmark.elapsed", elapsed=_clock(now - self.started),
                                estimate=_clock(self.total)))

    def reject(self):
        """Cancel (also Esc): asks the worker to stop; the window closes when the benchmark has ended."""
        self.btn_cancel.setEnabled(False)
        self.detail.setText(tr("benchmark.cancelling"))
        self.cancel_requested.emit()

    def finish(self):
        self.timer.stop()
        self.done(QDialog.Accepted)


class BenchmarkResultDialog(QDialog):
    """Summary of the results; the user chooses where to save them and whether to pack them into a ZIP."""

    def __init__(self, parent, work_dir, result):
        super().__init__(parent)
        self.results_dir = Path(work_dir) / "results"
        self.result = result
        self.saved_path = None
        self.setWindowTitle(tr("benchmark.finished_title"))
        self.resize(1000, 460)
        text = mono(QPlainTextEdit(benchmark.summary_text(result)))
        text.setReadOnly(True)
        text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.zip_box = QCheckBox(tr("benchmark.zip"))
        self.zip_box.setChecked(True)
        self.btn_save = QPushButton(tr("benchmark.save"))
        self.btn_save.setProperty("accent", True)
        self.btn_save.setDefault(True)
        self.btn_save.clicked.connect(self.save)
        self.btn_discard = QPushButton(tr("benchmark.discard"))
        self.btn_discard.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(text, 1)
        row = QHBoxLayout()
        row.addWidget(self.zip_box)
        row.addStretch(1)
        row.addWidget(self.btn_save)
        row.addWidget(self.btn_discard)
        layout.addLayout(row)

    def _target(self):
        """Path chosen by the user: a .zip file or a new folder inside the chosen one (None - cancelled)."""
        name = benchmark.default_name(self.result)
        if self.zip_box.isChecked():
            path, _ = QFileDialog.getSaveFileName(self, tr("benchmark.save_zip_dialog"),
                                                  str(runtime_env.home() / f"{name}.zip"), tr("benchmark.zip_filter"))
            return Path(path) if path else None
        folder = QFileDialog.getExistingDirectory(self, tr("benchmark.save_folder_dialog"), str(runtime_env.home()))
        return Path(folder) / name if folder else None

    def save(self):
        target = self._target()
        if target is None:
            return
        try:
            self.saved_path = benchmark.save_results(self.results_dir, target, self.zip_box.isChecked())
        except OSError as e:
            QMessageBox.warning(self, tr("benchmark.finished_title"), tr("benchmark.save_failed", error=e))
            return
        self.accept()

    def reject(self):
        answer = QMessageBox.question(self, tr("benchmark.finished_title"), tr("benchmark.discard_confirm"))
        if answer == QMessageBox.Yes:
            super().reject()
