"""First start of the window: the work folder, the KSP folder and the Solar System body motion of the Principia model.

The n-body model (and the Principia ephemerides of the conic model) needs the motion of all bodies from
Principia's initial state (1950-01-01) to the mission, computed like Principia does in the game (the states of
Principia's own library of the installed mod, else ``nbody.BodyCache``). It is computed once and kept in the work
folder (nbody_cache); without this step the first such computation does it (its log says so). ``FirstRunDialog``
asks for the folder and whether to compute the motion now and up to which date (estimate from the benchmark), and
for the KSP folder (Principia files, the folder
shared with the Talaria mod); ``BodyTableWorker`` and
``BodyTableProgressDialog`` compute it in a child process with a progress bar.
"""

import threading
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QProgressBar, QPushButton, QSlider, QVBoxLayout,
)

from hermes import runtime_env
from hermes.i18n.fmt import J2000_DATE, fmt_runtime
from hermes.i18n import tr

YEAR_MIN, YEAR_MAX = 1951, 2150     # end of the computed motion: 1 January of the year (start: 1950-01-01)
PROGRESS_STEPS = 1000


def year_mjd(year):
    """1 January of ``year`` 00:00 UTC [MJD2000]."""
    return (datetime(year, 1, 1) - J2000_DATE).total_seconds() / 86400.0


def default_year():
    """Default end of the motion: what the first n-body computation of the default new mission would compute
    (to the end of its launch window plus the longest flight), rounded up to the next 1 January."""
    from hermes.mission.config import MissionConfig
    cfg = MissionConfig()
    end = datetime.fromisoformat(cfg.launch_window[1]) + timedelta(days=sum(hi for _, hi in cfg.leg_tof_bounds()))
    return min(max(end.year + 1, YEAR_MIN), YEAR_MAX)


class FirstRunDialog(QDialog):
    """Work folder (default Documents/Hermes), KSP folder (default: a typical Steam install) and the body motion:
    compute now (up to the slider's date, with the estimated time) or at the first computation in the Principia
    model."""

    def __init__(self, parent=None, ksp_dir=None):
        super().__init__(parent)
        from hermes.game import install
        self.setWindowTitle(tr("first_run.title"))
        self.setMinimumWidth(640)
        self.system, self._system_error = None, None

        intro = QLabel(tr("first_run.intro"))
        intro.setWordWrap(True)

        folder_box = QGroupBox(tr("first_run.work_folder"))
        fl = QVBoxLayout(folder_box)
        note = QLabel(tr("first_run.work_folder_note"))
        note.setWordWrap(True)
        row = QHBoxLayout()
        self.folder = QLineEdit(str(runtime_env.default_home()))
        self.folder.textChanged.connect(self._refresh)
        self.folder.editingFinished.connect(self._folder_changed)
        browse = QPushButton(tr("first_run.browse"))
        browse.clicked.connect(self._browse)
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        fl.addWidget(note)
        fl.addLayout(row)

        ksp_box = QGroupBox(tr("first_run.ksp_folder"))
        kl = QVBoxLayout(ksp_box)
        ksp_note = QLabel(tr("first_run.ksp_folder_note"))
        ksp_note.setWordWrap(True)
        ksp_row = QHBoxLayout()
        self.ksp = QLineEdit(str(ksp_dir or install.default_ksp_dir()))
        self._ksp_chosen = False         # by the user, in this dialog: the work folder's one does not replace it
        self.ksp.textChanged.connect(self._ksp_edited)
        self.ksp.editingFinished.connect(self._ksp_changed)
        ksp_browse = QPushButton(tr("first_run.browse"))
        ksp_browse.clicked.connect(self._browse_ksp)
        ksp_row.addWidget(self.ksp, 1)
        ksp_row.addWidget(ksp_browse)
        self.ksp_status = QLabel()
        self.ksp_status.setWordWrap(True)
        kl.addWidget(ksp_note)
        kl.addLayout(ksp_row)
        kl.addWidget(self.ksp_status)

        body_box = QGroupBox(tr("first_run.body_motion"))
        bl = QVBoxLayout(body_box)
        explain = QLabel(tr("first_run.body_motion_note"))
        explain.setWordWrap(True)
        self.source = QLabel()
        self.source.setWordWrap(True)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.compute = QCheckBox(tr("first_run.compute_now"))
        self.compute.toggled.connect(self._refresh)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(YEAR_MIN, YEAR_MAX)
        self.slider.setValue(default_year())
        self.slider.setToolTip(tr("first_run.range_tip"))
        self.slider.valueChanged.connect(self._refresh)
        self.range = QLabel()
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        self.later = QLabel(tr("first_run.compute_later"))
        self.later.setWordWrap(True)
        for w in (explain, self.source, self.status, self.compute, self.range, self.slider, self.estimate,
                  self.later):
            bl.addWidget(w)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("first_run.start"))
        buttons.button(QDialogButtonBox.Ok).setProperty("accent", True)
        buttons.button(QDialogButtonBox.Cancel).setText(tr("window.cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(folder_box)
        layout.addWidget(ksp_box)
        layout.addWidget(body_box)
        layout.addWidget(buttons)
        self._read_folder()
        self._load_system()
        self.compute.setChecked(self.system is not None)
        self._refresh()

    def work_dir(self):
        return Path(self.folder.text().strip()).expanduser()

    def ksp_dir(self):
        """KSP install folder from the field (also when a folder inside it was typed), or None if it is not one."""
        from hermes.game import install
        text = self.ksp.text().strip()
        return install.ksp_root(Path(text).expanduser()) if text else None

    def _load_system(self):
        """Principia files from the KSP folder (or a typical install, or the copy bundled with Hermes)."""
        self.system, self._system_error = None, None
        try:
            from hermes.principia import config as principia_cfg
            ksp = self.ksp_dir()
            self.system = principia_cfg.load_system(str(ksp) if ksp else None)
        except Exception as e:      # missing or broken files: the folder can still be chosen
            self._system_error = str(e)
        self.compute.setEnabled(self.system is not None)
        if self.system is None:
            self.compute.setChecked(False)

    def _ksp_edited(self):
        self._ksp_chosen = True

    def _ksp_changed(self):
        self._load_system()
        self._refresh()

    def _browse_ksp(self):
        path = QFileDialog.getExistingDirectory(self, tr("first_run.ksp_folder"), self.ksp.text())
        if path:
            self.ksp.setText(path)
            self._ksp_chosen = True      # also the folder that was in the field
            self._ksp_changed()

    def t_end(self):
        """End of the motion chosen on the slider [MJD2000 TT]."""
        from hermes.nbody.timescales import utc_to_tt
        return utc_to_tt(year_mjd(self.slider.value()))

    def saved_until(self):
        """Time up to which the motion is already in the chosen folder [MJD2000 TT] or None."""
        if self.system is None or not self.folder.text().strip():
            return None
        from hermes.nbody.cache import saved_until
        return saved_until(self.system, self.work_dir() / "nbody_cache", self.ksp_dir())

    def span(self):
        """(start, end) of the computation that stores the motion up to the slider's date [MJD2000 TT]."""
        from hermes.nbody.cache import precompute_span
        return precompute_span(self.system, self.t_end(), self.work_dir() / "nbody_cache", self.ksp_dir())

    def compute_until(self):
        """End of the motion to compute after the dialog [MJD2000 TT], None: nothing to compute now."""
        if not self.compute.isChecked() or self.system is None:
            return None
        saved = self.saved_until()
        t_end = self.t_end()
        return t_end if saved is None or saved < t_end else None

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, tr("first_run.work_folder"), self.folder.text())
        if path:
            self.folder.setText(path)
            self._folder_changed()

    def _folder_changed(self):
        if self.work_dir() != self._folder_read and self.folder.text().strip():
            self._read_folder()
            self._ksp_changed()

    def _read_folder(self):
        """A work folder used before: the KSP folder it remembers is put into its field, unless the user has chosen one
        here. One that cannot be used: a note in the status (``_refresh``)."""
        from hermes.gui.settings import work_folder_ksp_dir
        self._folder_read, self._ksp_refused = self.work_dir(), None
        try:
            ksp = work_folder_ksp_dir(self.work_dir())
        except OSError as e:
            self._ksp_refused = e
            return
        if ksp is not None and not self._ksp_chosen:
            self.ksp.setText(str(ksp))
            self._ksp_chosen = False

    def _refresh(self):
        from hermes.i18n.fmt import fmt_date
        from hermes.nbody.cache import REFERENCE_CPU, body_table_s
        from hermes.nbody.timescales import tt_to_utc
        if self.system is None:
            self.source.setText(tr("first_run.no_principia", error=self._system_error))
        else:
            self.source.setText(tr("first_run.principia_files", path=self.system.source))
        status = tr("first_run.ksp_found") if self.ksp_dir() is not None else tr("first_run.ksp_not_found")
        if self._ksp_refused is not None:
            status = tr("first_run.ksp_remembered_refused", error=self._ksp_refused) + "\n" + status
        self.ksp_status.setText(status)
        saved = self.saved_until()
        self.status.setText(tr("first_run.saved_until", date=fmt_date(tt_to_utc(saved))) if saved is not None
                            else tr("first_run.not_saved"))
        on = self.compute.isChecked()
        for w in (self.slider, self.range, self.estimate):
            w.setEnabled(on)
        self.later.setVisible(not on)
        self.range.setText(tr("first_run.range", start="1950-01-01", end=f"{self.slider.value()}-01-01"))
        if self.system is None:
            self.estimate.clear()
            return
        if saved is not None and saved >= self.t_end():
            self.estimate.setText(tr("first_run.nothing_to_compute"))
        else:
            start, end = self.span()
            self.estimate.setText(tr("first_run.estimate", time=fmt_runtime(body_table_s(end - start)),
                                     cpu=REFERENCE_CPU))

    def accept(self):
        if not self.folder.text().strip():
            QMessageBox.warning(self, tr("first_run.title"), tr("first_run.folder_empty"))
            return
        try:
            self.work_dir().mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, tr("first_run.title"), tr("first_run.folder_failed", path=self.work_dir(),
                                                                error=e))
            return
        super().accept()


class BodyTableWorker(QObject):
    """Computes the body motion up to ``t_end`` [MJD2000 TT] in a child process (heyoka, like the n-body
    recomputation); ``progress`` - the time computed so far, ``finished`` - the time it is stored up to."""

    message = Signal(str)
    progress = Signal(float)
    finished = Signal(float)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, t_end, principia_dir=None):
        super().__init__()
        self.t_end = t_end
        self.principia_dir = principia_dir
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()
        return False

    @Slot()
    def run(self):
        from hermes.mission import run_store
        from hermes.nbody.cache import default_cache_dir
        from hermes.cancel import Cancelled
        from hermes.app.tasks import body_table_task
        from hermes.process import ProcessCrashed, run_in_process
        try:
            done = run_in_process(body_table_task, (self.principia_dir, self.t_end, str(default_cache_dir())),
                                  on_message=self.message.emit, on_progress=self.progress.emit,
                                  stop=self.stop_event, stderr_path=runtime_env.home() / run_store.BODY_TABLE_PROCESS_LOG,
                                  passthrough=(Cancelled,))
            self.finished.emit(float(done))
        except Cancelled:
            self.cancelled.emit()
        except ProcessCrashed as e:
            self.failed.emit(str(e))
        except Exception:
            self.failed.emit(traceback.format_exc())


class BodyTableProgressDialog(QDialog):
    """Modal progress window of the body motion: the date reached, a bar and the remaining time (from the
    benchmark estimate at first, then from the measured pace). Cancel keeps what is already computed."""

    cancel_requested = Signal()

    def __init__(self, parent, t_start, t_end, estimate_s):
        super().__init__(parent)
        self.t_start, self.t_end, self.estimate_s = t_start, t_end, estimate_s
        self.setWindowTitle(tr("first_run.progress_title"))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)
        self.setMinimumWidth(560)
        self.detail = QLabel(tr("first_run.progress_starting"))
        self.detail.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, PROGRESS_STEPS)
        self.elapsed = QLabel()
        note = QLabel(tr("first_run.progress_cancel_note"))
        note.setWordWrap(True)
        self.btn_cancel = QPushButton(tr("window.cancel"))
        self.btn_cancel.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        for w in (self.detail, self.bar, self.elapsed, note):
            layout.addWidget(w)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.btn_cancel)
        layout.addLayout(row)
        self.started = time.monotonic()
        self.fraction = 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(500)
        self._tick()

    def progress(self, t):
        from hermes.i18n.fmt import fmt_date
        from hermes.nbody.timescales import tt_to_utc
        span = self.t_end - self.t_start
        self.fraction = min(max((t - self.t_start) / span, 0.0), 1.0) if span > 0 else 1.0
        if self.btn_cancel.isEnabled():
            self.detail.setText(tr("first_run.progress_date", date=fmt_date(tt_to_utc(t))[:10]))
        self.bar.setValue(round(PROGRESS_STEPS * self.fraction))
        self._tick()

    def _tick(self):
        elapsed = time.monotonic() - self.started
        # The first percent includes compiling the forces (a few seconds): until then the benchmark estimate.
        if self.fraction >= 0.01:
            remaining = elapsed * (1.0 - self.fraction) / self.fraction
        else:
            remaining = max(self.estimate_s - elapsed, 0.0)
        self.elapsed.setText(tr("first_run.progress_time", elapsed=fmt_runtime(elapsed),
                                remaining=fmt_runtime(remaining)))

    def reject(self):
        """Cancel (also Esc): asks the worker to stop; the window closes when it has stopped."""
        self.btn_cancel.setEnabled(False)
        self.detail.setText(tr("first_run.progress_cancelling"))
        self.cancel_requested.emit()

    def finish(self):
        self.timer.stop()
        self.done(QDialog.Accepted)
