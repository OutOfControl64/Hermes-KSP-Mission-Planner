"""Optimization and n-body recomputation in a separate thread so the window does not freeze."""

import threading
import traceback
from datetime import datetime

from PySide6.QtCore import QObject, Signal, Slot

from hermes import runtime_env
from hermes.report import outputs
from hermes.mission import run_store
from hermes.report.labels import progress_line
from hermes.conic.model import Mga1dsm
from hermes.cancel import Cancelled
from hermes.app.tasks import krpc_task, recalc_task, resume_task, talaria_state_task
from hermes.conic.optimize import optimize
from hermes.process import ProcessCrashed, run_in_process
from hermes.i18n import tr


def _recalc(udp, traj, principia_dir, run_dir, previous, say, stop, finish, on_progress):
    """N-body recomputation in a child process (a crash of LLVM in heyoka must not close the window)."""
    run_in_process(recalc_task, (udp, traj, principia_dir, run_dir, previous), on_message=say,
                   on_progress=on_progress, stop=stop, finish=finish,
                   stderr_path=run_dir / run_store.PROCESS_LOG, passthrough=(Cancelled,))


class _NbodyPoints:
    """N-body progress plot points: sent to the window (signal) and written straight to progress.json in
    the result folder, so they survive an abort or a crash."""

    def __init__(self, run_dir, signal):
        self.run_dir, self.signal, self.points = run_dir, signal, []
        run_store.save_progress(run_dir, "nbody", [])   # a new recomputation replaces the previous run

    def __call__(self, iteration, dv):
        if self.points and iteration <= self.points[-1][0]:
            self.points = []           # the computation started again (after a crash of its process)
        self.points.append((iteration, dv))
        run_store.save_progress(self.run_dir, "nbody", self.points)
        self.signal.emit(iteration, dv)


class OptimizeWorker(QObject):
    progress = Signal(object)          # hermes.conic.optimize.Progress
    message = Signal(str)
    finished = Signal(object)          # Path of the results folder
    cancelled = Signal()               # Stop before the optimization started (while preparing the ephemerides)
    failed = Signal(str)
    tables_started = Signal()          # the Principia planet tables are computed before the optimization
    tables_progress = Signal(float)    # the part of them done, 0-1
    tables_ended = Signal()            # they are ready, or their computation stopped

    def __init__(self, config, settings, mission_dir, from_scratch=False, principia_dir=None, variant=None):
        super().__init__()
        self.config = config
        self.settings = settings
        self.mission_dir = mission_dir
        self.variant = variant             # mission variant id (the result is saved as that variant's)
        self.from_scratch = from_scratch   # do not start from the saved result
        self.principia_dir = principia_dir # Principia files for the planet tables (None = search)
        self.evolve_stop = threading.Event()    # optimization: the first Stop ends the evolution
        self.polish_stop = threading.Event()    # optimization: the second Stop skips the polishing
        # Optimization log and plot; the result folder is created only after the optimization, so
        # we save them together with the result (optimize.log, progress.json).
        self.started = datetime.now()
        self.log = []                            # (moment, text)
        self.units = run_store.ConicUnits()      # X of the progress chart
        self.points = []                         # (units, best Δv [m/s], time [s])
        self.phases = []                         # (units, run_store.CONIC_PHASE_*): the phases that began

    def stop(self):
        """Optimization Stop: the first ends the evolution (polishing starts), the second skips polishing."""
        if self.evolve_stop.is_set():
            self.polish_stop.set()
        self.evolve_stop.set()

    def say(self, text):
        self.log.append((datetime.now(), text))
        self.message.emit(text)

    def _progress(self, p):
        x = self.units(p)
        # Before found, best_dv is only the random population's best. A report with an unchanged point only moves
        # the point's time (the last one is the computation time, run_store.conic_elapsed).
        if p.found:
            if self.points and self.points[-1][:2] == (x, p.best_dv):
                self.points[-1] = (x, p.best_dv, p.elapsed)
            else:
                self.points.append((x, p.best_dv, p.elapsed))
        mark = run_store.conic_phase_mark(p)
        if mark is not None:
            self.phases.append((x, mark))
        line = progress_line(p)
        if line:
            self.log.append((datetime.now(), line))
        self.progress.emit(p)

    def _save_log(self, run_dir):
        run_store.save_progress(run_dir, "conic_units", self.points)
        run_store.save_progress(run_dir, "conic_unit_phases", self.phases)
        log = run_store.RunLog(run_dir, run_store.OPTIMIZE_LOG, tr("worker.optimisation"), self.started)
        for when, text in self.log:
            log.write(text, when)

    @Slot()
    def run(self):
        try:
            udp = Mga1dsm(self.config, self.principia_dir)
            if not udp.ephemerides_ready():
                # Principia planet tables to compute first (a pass from 1950, a minute or more): the window shows
                # their progress window between tables_started and tables_ended; its Cancel (Stop) ends the
                # preparation and the optimization does not start.
                self.tables_started.emit()
                try:
                    udp.prepare_ephemerides(on_message=self.say, stop=self.evolve_stop,
                                            on_progress=self.tables_progress.emit)
                    cancelled = self.evolve_stop.is_set()
                except Cancelled:
                    cancelled = True
                finally:
                    self.tables_ended.emit()
                if cancelled:
                    self.say(tr("worker.optimization_cancelled_ephemerides"))
                    self.cancelled.emit()
                    return
            if self.from_scratch:
                start_dir, x_prev = None, None
                self.say(tr("worker.computing_from_scratch_ignoring_saved"))
            else:
                start_dir, x_prev = run_store.load_start_point(self.mission_dir, udp, self.variant)
                if start_dir is None:
                    self.say(tr("worker.no_matching_results_variant_starting"))
            if start_dir is not None:
                self.say(tr("worker.starting_point_name_dv_dv", name=start_dir.name,
                            dv=udp.fitness(x_prev)[0] / 1000))
            s = self.settings
            self.say(tr("worker.optimization_islands_islands_pop",
                        islands=s.resolved_islands(), pop=s.pop, rounds=s.rounds, gen=s.gen))
            x = optimize(udp, s, x_prev, on_progress=self._progress, stop=self.evolve_stop,
                         stop_polish=self.polish_stop)
            if x_prev is not None and udp.fitness(x_prev)[0] <= udp.fitness(x)[0]:
                self.say(tr("worker.no_better_solution_than_starting"))
                x = x_prev
            self.say(tr("worker.saving_results"))
            run_dir = outputs.save_run(self.mission_dir, udp, x, command="Hermes GUI",
                                       variant=self.variant)
            self.say(tr("worker.results_saved_path", path=run_dir))
            self._save_log(run_dir)
            self.finished.emit(run_dir)
        except Exception:
            self.failed.emit(traceback.format_exc())


class _NbodyTask(QObject):
    """Base of the n-body workers of a saved result: two-step Stop, the log in the result folder and
    the common handling of an abort and of errors. A subclass computes and saves in ``compute``."""

    message = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, udp, traj, run_dir, principia_dir=None):
        super().__init__()
        self.udp = udp
        self.traj = traj
        self.run_dir = run_dir
        self.principia_dir = principia_dir
        self.stop_event = threading.Event()
        self.finish_event = threading.Event()

    def stop(self):
        """The first Stop ends the n-body optimization at the best point and saves the result, the second
        aborts immediately. Returns True if this is the first Stop."""
        if self.finish_event.is_set():
            self.stop_event.set()
            return False
        self.finish_event.set()
        return True

    def open_log(self):
        return run_store.RunLog(self.run_dir)

    def known_errors(self):
        """Exceptions whose message is shown as is (without the traceback)."""
        return (ProcessCrashed,)

    def compute(self, log, say):
        """Computes and saves; returns the value for ``finished``."""
        raise NotImplementedError

    @Slot()
    def run(self):
        log = self.open_log()

        def say(text):
            log.write(text)
            self.message.emit(text)

        try:
            self.finished.emit(self.compute(log, say))
        except self.known_errors() as e:
            log.write(str(e))
            self.failed.emit(str(e))
        except Cancelled:
            log.write(tr("common.interrupted"))
            self.failed.emit(tr("common.interrupted"))
        except Exception:
            log.write(tr("worker.error") + traceback.format_exc())
            self.failed.emit(traceback.format_exc())


class NbodyWorker(_NbodyTask):
    """Recomputation of a saved result in Principia's n-body model; ``finished`` - Path of the results folder."""

    progress = Signal(int, float)      # n-body optimization iteration and Δv [m/s]

    def __init__(self, udp, traj, run_dir, principia_dir=None, previous=None):
        super().__init__(udp, traj, run_dir, principia_dir)
        self.previous = previous       # NbodyResult: start from the previous recomputation (None = patched-conics model)

    def compute(self, log, say):
        _recalc(self.udp, self.traj, self.principia_dir, self.run_dir, self.previous, say, self.stop_event,
                self.finish_event, _NbodyPoints(self.run_dir, self.progress))
        log.write(tr("worker.saved_files", files=run_store.NBODY_FILES["data"]))
        return self.run_dir


class _StateWorker(QObject):
    """Vessel state from the game for a correction (ksp_state.MeasuredState). The body states of the model
    take a while and come from heyoka, so ``task`` runs in a child process (LLVM crash, see hermes.process)."""

    message = Signal(str)
    finished = Signal(object)          # ksp_state.MeasuredState
    failed = Signal(str)

    def __init__(self, task, args):
        super().__init__()
        self.task, self.args = task, args
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()
        return False

    @Slot()
    def run(self):
        from hermes.game.ksp_state import StateError
        from hermes.game.talaria import RequestError
        try:
            state = run_in_process(self.task, self.args, on_message=self.message.emit, stop=self.stop_event,
                                   stderr_path=runtime_env.home() / run_store.KRPC_PROCESS_LOG,
                                   passthrough=(StateError, RequestError, Cancelled))
            self.finished.emit(state)
        except (StateError, RequestError, ProcessCrashed) as e:
            self.failed.emit(str(e))
        except Cancelled:
            self.failed.emit(tr("common.interrupted"))
        except Exception:
            self.failed.emit(traceback.format_exc())


class KrpcWorker(_StateWorker):
    """Read the ship state from the game via kRPC and calibrate to ICRF."""

    def __init__(self, principia_dir, host, rpc_port, stream_port, fix_velocity=True):
        super().__init__(krpc_task, (principia_dir, host, rpc_port, stream_port, fix_velocity))


class TalariaStateWorker(_StateWorker):
    """Vessel state from a request of the Talaria mod (read from Principia, already in ICRS)."""

    def __init__(self, principia_dir, request, request_id=""):
        super().__init__(talaria_state_task, (principia_dir, request))
        self.request, self.request_id = request, request_id


class ResumeWorker(_NbodyTask):
    """Recompute the rest of the mission from the state measured in the game; save the correction in the result
    folder. ``finished`` - Path of the correction file (.json); Stop in two steps as in NbodyWorker."""

    def __init__(self, udp, traj, run_dir, measured, previous, delay_h, principia_dir=None, sync_bodies=True,
                 next_only=False):
        super().__init__(udp, traj, run_dir, principia_dir)
        self.sync_bodies, self.next_only = sync_bodies, next_only
        self.measured, self.previous, self.delay_h = measured, previous, delay_h

    def open_log(self):
        return run_store.RunLog(self.run_dir, run_store.CORRECTION_LOG, tr("worker.correction_from_game_state"))

    def known_errors(self):
        from hermes.nbody.resume import ResumeError
        return (ResumeError, ProcessCrashed)

    def compute(self, log, say):
        from hermes.nbody.resume import ResumeError
        path = run_in_process(resume_task, (self.udp, self.traj, self.measured, self.previous, self.delay_h,
                                            self.principia_dir, self.sync_bodies, self.run_dir, self.next_only),
                              on_message=say, stop=self.stop_event, finish=self.finish_event,
                              stderr_path=self.run_dir / run_store.CORRECTION_PROCESS_LOG,
                              passthrough=(ResumeError, Cancelled))
        log.write(tr("worker.saved_files", files=path.name))
        return path
