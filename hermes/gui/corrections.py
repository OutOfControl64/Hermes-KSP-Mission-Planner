"""Corrections from the in-game state (the Flight step): the probe state read through kRPC or from the Talaria mod,
the requests of the mod (vessel state, TCM computed and sent back), the recomputation from the measured state and
deleting the saved corrections."""

from pathlib import Path

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QMessageBox

from hermes import crash_log
from hermes.gui import APP_NAME
from hermes.gui.talaria_link import TalariaLink
from hermes.gui.workflow_bar import WorkflowStep
from hermes.gui.worker import KrpcWorker, ResumeWorker, TalariaStateWorker
from hermes.i18n import tr
from hermes.mission import nbody_store


def _last_line(text):
    """Last non-empty line of a worker's message (the error without its traceback)."""
    lines = [line for line in str(text).strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else str(text)


class CorrectionsController(QObject):
    """kRPC, the link with the Talaria mod and the recomputation from the measured state. The computations run
    through the runs controller (``start_worker`` / ``finish_thread``), one at a time with the window's others;
    requests of the mod wait in a queue until the window is free (``talaria_next``)."""

    TALARIA_STATUS_S = 0.5             # the running status is written at most this often [s]

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        # Requests of the Talaria mod (vessel state read from Principia), answered one at a time between computations.
        self.talaria = TalariaLink(self)
        self._talaria_queue = []           # [(id, request dict)] waiting for the window to be free
        # Request being computed: {"id", "tcm", "cancel", "message", ...}; "manual" - loaded with the button
        # (no status for the mod).
        self._talaria_active = None
        self._talaria_query = None         # Hermes' state query waiting for the mod: {"id", "started"}
        self._talaria_state = None         # (id, request dict) answering it, waiting for the window to be free
        self._query_timer = QTimer(self)
        self._query_timer.setInterval(250)
        self._query_timer.timeout.connect(self._talaria_query_poll)
        self.talaria.request.connect(self._talaria_request)
        self.talaria.tick.connect(self._talaria_tick)

    # --- the link on and off; window replaced by another one (MainWindow._exchange) -----------------------------

    def set_link(self, on):
        """Watches the link folder or stops. When the folder cannot be used (e.g. the drive with KSP is gone) the link
        stays off and its check box shows it; the saved choice stays, so the next window tries again."""
        try:
            self.talaria.set_enabled(on)
        except OSError as e:
            crash_log.write(f"Talaria link off: {e}")
            w = self.window
            box = w.nbody.talaria_link
            box.blockSignals(True)               # not the user's choice: not saved
            box.setChecked(False)
            box.blockSignals(False)
            text = tr("talaria.link_failed", folder=self.talaria.folder(), error=e)
            w.nbody.write(text)
            w.statusBar().showMessage(text)

    def start_link(self):
        """Watches the link folder when the link is on (the Flight panel) and goes on with what waits: the window can
        answer requests now."""
        self.set_link(self.window.nbody.talaria_link.isChecked())
        if self._talaria_query is not None:
            self.window.nbody.set_waiting(True)
            self.window.statusBar().showMessage(tr("talaria.waiting"))
            self._query_timer.start()
        QTimer.singleShot(0, self.talaria_next)

    def stop_link(self):
        self.set_link(False)
        self._query_timer.stop()

    def take_over(self, other):
        """The requests of the mod ``other`` (the controller of the window this one replaces) has seen and those still
        waiting, and Hermes' own state query the mod has not answered yet; ``start_link`` goes on with them."""
        self.talaria.take_over(other.talaria)
        self._talaria_queue = list(other._talaria_queue)
        self._talaria_query, self._talaria_state = other._talaria_query, other._talaria_state

    def forget_requests(self):
        """Another controller has taken them over."""
        self._talaria_queue, self._talaria_query, self._talaria_state = [], None, None

    # --- state read through kRPC ---------------------------------------------------

    def start_krpc(self):
        w = self.window
        if w.check_busy():
            return
        host, rpc, stream = w.nbody.krpc_address()
        w.runs.start_worker(KrpcWorker(w.nbody.principia_dir(), host, rpc, stream,
                                       fix_velocity=w.nbody.fix_velocity.isChecked()), self._krpc_finished,
                            self._krpc_failed, tr("window.reading_state_from_game_krpc"))

    def _krpc_finished(self, state):
        w = self.window
        w.runs.finish_thread()
        w.nbody.set_measured(state)
        w.nbody.write(tr("window.state_read_from_game"))
        w.statusBar().showMessage(tr("window.probe_state_read_from_game"))

    def _krpc_failed(self, text):
        w = self.window
        w.runs.finish_thread()
        w.nbody.write(text)
        w.statusBar().showMessage(tr("window.reading_from_game_failed"))
        QMessageBox.warning(w, APP_NAME, text[-1500:])

    # --- requests of the Talaria mod ------------------------------------------------------------------------------

    def _talaria_request(self, request_id, data):
        """New request in the link folder: queued until the window is free ("tcm" answered "queued" at once)."""
        from hermes.game import talaria
        if isinstance(data, talaria.RequestError):
            self._talaria_answer(request_id, "error", str(data))
            return
        kind = data.get("kind")
        if kind not in ("state", "tcm"):
            self._talaria_answer(request_id, "error", tr("talaria.request_kind", kind=kind))
            return
        if kind == "tcm":
            delay = (data.get("tcm") or {}).get("delay_h")
            if not isinstance(delay, (int, float)) or delay < 0:
                self._talaria_answer(request_id, "error", tr("talaria.request_delay", delay=delay))
                return
            try:
                talaria.request_scope(data)
            except talaria.RequestError as e:
                self._talaria_answer(request_id, "error", str(e))
                return
            self._talaria_answer(request_id, "queued")
        self._talaria_queue.append((request_id, data))
        self.talaria_next()

    def query_talaria_state(self):
        """Asks the Talaria mod for the current vessel state (query_<id>.json); the answer is polled by
        ``_talaria_query_poll``. Works also with the link off: the answer is read here, not by the link."""
        import time
        from hermes.game import talaria
        w = self.window
        if w.check_busy() or self._talaria_query is not None:
            return
        try:
            query_id = talaria.write_state_query(self.talaria.make_folder())
        except OSError as e:
            QMessageBox.warning(w, APP_NAME, tr("talaria.query_write_failed", error=e))
            return
        self.talaria.ignore(query_id)
        self._talaria_query = {"id": query_id, "started": time.monotonic()}
        w.nbody.set_waiting(True)
        w.nbody.write(tr("talaria.query_sent", id=query_id))
        w.statusBar().showMessage(tr("talaria.waiting"))
        self._query_timer.start()

    def _talaria_query_poll(self):
        """Answer of the mod to the state query: the state is loaded (when the window is free), an error is shown;
        without an answer in QUERY_TIMEOUT_S the query is withdrawn and the newest saved state is offered."""
        import time
        from hermes.game import talaria
        w = self.window
        query = self._talaria_query
        if query is None:
            self._query_timer.stop()
            return
        folder = self.talaria.folder()
        answer = talaria.query_answer(folder, query["id"])
        timed_out = answer is None and time.monotonic() - query["started"] > talaria.QUERY_TIMEOUT_S
        if answer is None and not timed_out:
            return
        self._query_timer.stop()
        talaria.end_query(folder, query["id"])
        self._talaria_query = None
        w.nbody.set_waiting(False)
        w.statusBar().clearMessage()
        if timed_out:
            text = tr("talaria.query_timeout", s=talaria.QUERY_TIMEOUT_S)
            w.nbody.write(text)
            if QMessageBox.question(w, APP_NAME, text + "\n\n" + tr("talaria.query_load_latest")) \
                    == QMessageBox.Yes:
                self.load_talaria_latest()
            QTimer.singleShot(0, self.talaria_next)
            return
        if isinstance(answer, talaria.RequestError):
            w.nbody.write(str(answer))
            QMessageBox.warning(w, APP_NAME, str(answer))
            QTimer.singleShot(0, self.talaria_next)
            return
        self._talaria_state = (query["id"], answer)
        self.talaria_next()

    def load_talaria_latest(self):
        """Vessel state from the newest request in the link folder, whatever its status and age (e.g. after an
        error, or with the link off). The mod does not wait for it, so no status is written."""
        from hermes.game import talaria
        w = self.window
        if w.check_busy():
            return
        path = talaria.latest_request(self.talaria.folder())
        if path is None:
            QMessageBox.information(w, APP_NAME, tr("talaria.no_request", folder=self.talaria.folder()))
            return
        try:
            data = talaria.read_request(path)
        except (talaria.RequestError, OSError) as e:
            QMessageBox.warning(w, APP_NAME, str(e))
            return
        self._load_talaria_state(path.name[len(talaria.REQUEST_PREFIX):-len(".json")], data)

    def _load_talaria_state(self, request_id, data):
        """Loads the vessel state of a request the mod does not wait an answer for (no status is written)."""
        w = self.window
        vessel = (data.get("vessel") or {}).get("name", "")
        w.nbody.write(tr("talaria.state_request", vessel=vessel, id=request_id))
        self._talaria_active = {"id": request_id, "tcm": False, "manual": True, "cancel": False, "message": None,
                                "written": 0.0, "delay_h": 0.0, "next_only": False}
        w.runs.start_worker(TalariaStateWorker(w.nbody.principia_dir(), data, request_id),
                            self._talaria_state_finished, self._talaria_state_failed, tr("talaria.reading_state"))

    def _talaria_answer(self, request_id, state, message=None, result=None):
        from hermes.game import talaria
        nbody = self.window.nbody
        if message and state in ("error", "cancelled"):
            nbody.write(tr("talaria.request_failed", id=request_id, error=message))
        try:
            talaria.write_status(self.talaria.folder(), request_id, state, message, result=result)
        except OSError as e:
            nbody.write(tr("talaria.status_write_failed", error=e))

    def talaria_next(self):
        """Starts the oldest waiting request if nothing else is computing: first the vessel state (both kinds),
        then for "tcm" the correction as after "Recalculate from current state" (or "Next manoeuvre only" for
        tcm.scope "next")."""
        from hermes.game import talaria
        w = self.window
        if w.tasks.busy or self._talaria_query is not None:
            return
        if self._talaria_state is not None:
            # The answer to Hermes' own state query goes first (the user is waiting for it).
            (request_id, data), self._talaria_state = self._talaria_state, None
            self._load_talaria_state(request_id, data)
            return
        if not self._talaria_queue:
            return
        request_id, data = self._talaria_queue.pop(0)
        tcm = data.get("kind") == "tcm"
        if tcm and (w.udp is None or w.run_dir is None):
            self._talaria_answer(request_id, "error", tr("talaria.no_mission_result"))
            QTimer.singleShot(0, self.talaria_next)
            return
        vessel = (data.get("vessel") or {}).get("name", "")
        next_only = tcm and talaria.request_scope(data) == talaria.SCOPE_NEXT
        key = ("talaria.tcm_request_next" if next_only else "talaria.tcm_request") if tcm else "talaria.state_request"
        w.nbody.write(tr(key, vessel=vessel, id=request_id))
        self._talaria_active = {"id": request_id, "tcm": tcm, "cancel": False, "message": None, "written": 0.0,
                                "delay_h": float((data.get("tcm") or {}).get("delay_h", 0.0)), "next_only": next_only}
        worker = TalariaStateWorker(w.nbody.principia_dir(), data, request_id)
        w.runs.start_worker(worker, self._talaria_state_finished, self._talaria_state_failed,
                            tr("talaria.reading_state"), [(worker.message, self._talaria_progress)])
        if tcm:
            self._talaria_progress(tr("talaria.reading_state"))

    def _talaria_progress(self, text):
        """Message of the running "tcm" request for the mod: one line, written at most every TALARIA_STATUS_S
        (the rest by ``_talaria_tick``)."""
        active = self._talaria_active
        if active is None or not active["tcm"]:
            return
        lines = [line.strip() for line in str(text).splitlines() if line.strip()]
        if not lines:
            return
        line = lines[-1]
        active["message"] = line if len(line) <= 200 else line[:199] + "…"
        self._talaria_flush()

    def _talaria_flush(self, force=False):
        import time
        active = self._talaria_active
        if active is None or active["message"] is None or active["cancel"]:
            return
        now = time.monotonic()
        if force or now - active["written"] >= self.TALARIA_STATUS_S:
            active["written"] = now
            self._talaria_answer(active["id"], "running", active["message"])
            active["message"] = None

    def _talaria_tick(self):
        """Every second: the pending status message and cancel requests of the mod."""
        from hermes.game import talaria
        folder = self.talaria.folder()
        for item in list(self._talaria_queue):
            if talaria.cancel_requested(folder, item[0]):
                self._talaria_queue.remove(item)
                self._talaria_answer(item[0], "cancelled", tr("talaria.cancelled"))
        active = self._talaria_active
        if active is None or active.get("manual"):
            return
        if not active["cancel"] and talaria.cancel_requested(folder, active["id"]):
            active["cancel"] = True
            self.window.nbody.write(tr("talaria.cancel_received", id=active["id"]))
            worker = self.window.tasks.worker
            if worker is not None:
                worker.stop()
                worker.stop()              # the second Stop aborts at once (no saving of the best point)
            return
        self._talaria_flush()

    def _talaria_end(self, state, message=None, result=None):
        """Final status of the active request (cancelled if the mod asked for it) and the next request."""
        active, self._talaria_active = self._talaria_active, None
        if active is None:
            return
        if active.get("manual"):
            if message:
                self.window.nbody.write(message)
                QMessageBox.warning(self.window, APP_NAME, message)
            return
        if active["cancel"]:
            state, message, result = "cancelled", tr("talaria.cancelled"), None
        self._talaria_answer(active["id"], state, message, result)

    def _talaria_state_finished(self, state):
        w = self.window
        w.runs.finish_thread()
        w.nbody.set_measured(state)
        w.nbody.write(tr("talaria.state_received"))
        w.statusBar().showMessage(tr("window.probe_state_read_from_game"))
        active = self._talaria_active
        if active is None or not active["tcm"] or active["cancel"]:
            self._talaria_end("done")
            return
        if not self.start_resume(state, active["delay_h"], next_only=active.get("next_only", False)):
            self._talaria_end("error", tr("talaria.resume_not_started"))

    def _talaria_state_failed(self, text):
        self.window.runs.finish_thread()
        self.window.statusBar().showMessage(tr("window.reading_from_game_failed"))
        self._talaria_end("error", _last_line(text))

    def _talaria_result(self, path):
        """result_<id>.json of the finished correction, then the "done" status."""
        from hermes.game import talaria
        active = self._talaria_active
        if active["cancel"]:
            self._talaria_end("cancelled")
            return
        result = nbody_store.load_correction(path)
        try:
            if result is None:
                raise talaria.ExportError(tr("window.cannot_load_correction_path", path=path))
            # Result folders are <mission>/runs/<run>.
            name = talaria.write_result(self.talaria.folder(), active["id"], result, path.parent.parent.parent.name,
                                        path.name)
        except (talaria.ExportError, OSError) as e:
            self._talaria_end("error", str(e))
            return
        self.window.nbody.write(tr("talaria.result_sent", name=name))
        self._talaria_end("done", result=name)

    # --- recomputation from the measured state ---------------------------------------

    def start_resume(self, measured=None, delay_h=None, next_only=False):
        """Recomputation from the state measured in the game (the one in the Flight panel, or ``measured`` with the
        TCM delay ``delay_h`` for a request of the Talaria mod). next_only: only the next maneuver. Once started,
        the Flight step is selected: it shows the correction when it is saved. Returns True if started."""
        w = self.window
        talaria_request = measured is not None
        if w.tasks.busy:
            if not talaria_request:
                w.check_busy()
            return False
        if w.udp is None or w.run_dir is None:
            if not talaria_request:
                QMessageBox.information(w, APP_NAME, tr("window.load_result_mission_you_are"))
            return False
        measured = measured or w.nbody.measured
        if measured is None:
            return False
        udp = w.runs.nbody_udp()
        if udp is None:
            return False
        w.nbody.log.clear()
        w.progress_run = w.run_dir
        worker = ResumeWorker(udp, w.traj, w.run_dir, measured, w.nbody_result,
                              w.nbody.delay_hours() if delay_h is None else delay_h, w.nbody.principia_dir(),
                              sync_bodies=w.nbody.sync_bodies.isChecked(), next_only=next_only)
        w.runs.start_worker(worker, self._resume_finished, self._resume_failed,
                            tr("window.recalculation_from_game_state_stop"), [(worker.message, self._talaria_progress)])
        w.select_step(WorkflowStep.FLIGHT)
        return True

    def _resume_finished(self, path):
        w = self.window
        w.runs.finish_thread()
        if w.run_dir is not None and Path(path).parent == w.run_dir:
            w.nbody.set_corrections(w.run_dir, current=path)
            w.show_correction(path)
        w.statusBar().showMessage(tr("window.correction_saved_name", name=Path(path).name))
        if self._talaria_active is not None:
            self._talaria_result(Path(path))

    def _resume_failed(self, text):
        w = self.window
        w.runs.finish_thread()
        w.nbody.write(text)
        w.statusBar().showMessage(tr("window.recalculation_from_game_state_failed"))
        if self._talaria_active is not None:
            # The user is in the game: the message goes to the mod's window instead of a dialog.
            self._talaria_end("error", _last_line(text))
            return
        if "Traceback" not in text and text != tr("common.interrupted"):
            QMessageBox.warning(w, APP_NAME, text)

    # --- saved corrections ---------------------------------------------------------

    def delete_corrections(self):
        """Deletes all saved corrections of the loaded result (after a confirmation); the n-body recomputation
        stays and is shown."""
        w = self.window
        if w.run_dir is None or w.check_busy():
            return
        count = len(nbody_store.list_corrections(w.run_dir))
        if not count:
            return
        if QMessageBox.question(w, APP_NAME, tr("window.delete_corrections_confirm", n=count,
                                                folder=w.run_dir)) != QMessageBox.Yes:
            return
        try:
            deleted = nbody_store.delete_corrections(w.run_dir)
        except OSError as e:
            QMessageBox.warning(w, APP_NAME, tr("window.delete_corrections_failed", error=e))
            deleted = None
        w.nbody.set_corrections(w.run_dir)
        w.show_correction(None)
        if deleted is not None:
            w.nbody.write(tr("window.corrections_deleted", n=deleted))
