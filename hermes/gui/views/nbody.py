"""N-body page of the Report tab: recomputation in Principia's model, its report and log, and the controls of the
correction from the in-game state (placed by the main window in the left panel of the Flight step)."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QGridLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QToolButton,
    QVBoxLayout, QWidget,
)

from hermes.principia import config as principia_cfg
from hermes.mission import nbody_store, run_store
from hermes.astro import bodies
from hermes.astro.bodies import CATALOG, body_name
from hermes.i18n.fmt import fmt_game_date, fmt_met, fmt_num
from hermes.game.ksp_state import CALIB_BODIES, calibration_summary, rotation_summary, velocity_fix_summary
from hermes.report.labels import source_text
from hermes.report.palette import report_colors
from hermes.gui import theme
from hermes.gui.corrections_table import CorrectionsTable
from hermes.gui.form_widgets import ActionButton, warm_start_button
from hermes.gui.report_browser import ReportBrowser
from hermes.game import install
from hermes.gui.settings import apply_ksp_dir, settings
from hermes.gui.state_dialog import ManualStateDialog
from hermes.gui.views.common import DelayEdit, log_view
from hermes.i18n import tr


class NbodyView(QWidget):
    """Recomputation of the result in Principia's n-body model and the correction from the probe state measured in the
    game (kRPC, the Talaria mod or manual entry). The n-body page of the Report tab holds only the report of the
    shown n-body result (the recalculation, or a correction in the Flight step); the main window places the log
    (``log``, of the recalculation and the corrections) in the Progress tab, the recalculation's controls
    (``btn_run``, ``btn_stop``, ``warm_start``) in the workflow bar, the Principia model line ``source`` in the left
    panel of the N-body step and the rest (``btn_ksp``, ``talaria_link``, the probe state, the correction and
    ``corrections_list``) in the left panel of the Flight step; a second Send to KSP button (``btn_ksp_bar``) in the
    workflow bar."""

    run_requested = Signal()
    stop_requested = Signal()
    krpc_requested = Signal()          # read the state from the game (kRPC) - in the main window thread
    resume_requested = Signal(bool)    # recomputation from the state in ``measured`` (True: only the next maneuver)
    talaria_load_requested = Signal()  # ask the Talaria mod for the current vessel state
    copy_vessel_requested = Signal()   # copy the vessel data of ``measured`` (mass, engine, RCS) into the mission form
    delete_corrections_requested = Signal()   # delete all saved corrections of the result
    correction_selected = Signal(object)   # Path of the correction file or None (n-body recomputation)
    ksp_dir_changed = Signal()             # a new KSP folder (the Talaria link folder and the bodies change with it)

    def __init__(self):
        super().__init__()
        self.btn_run = QPushButton(tr("view.recalculate_n_body_principia"))
        self.btn_run.setProperty("run", True)
        self.btn_run.setToolTip(tr("view.recalculates_loaded_result_n_body"))
        self.btn_stop = QPushButton("■  Stop")
        self.btn_stop.setProperty("danger", True)
        self.btn_stop.setEnabled(False)
        # In the window's Settings menu (the main window adds it); disabled while computing, like the run buttons (in the workflow bar).
        self.dir_action = QAction(tr("view.ksp_folder_action"), self)
        self.dir_action.setToolTip(tr("view.ksp_folder_tip"))
        self.dir_action.setStatusTip(tr("view.ksp_folder_tip"))
        self.btn_run.clicked.connect(self.run_requested)
        self.btn_stop.clicked.connect(self.stop_requested)
        self.dir_action.triggered.connect(self.choose_dir)
        self.warm_start = warm_start_button(tr("view.instead_conic_model_burns_shooting"),
                                            tr("view.warm_start_on"), tr("view.warm_start_off"))
        self.warm_start.setEnabled(False)
        self.source = QLabel("")
        self.source.setWordWrap(True)
        theme.hint(self.source)

        self._build_flight_controls()
        self.report = ReportBrowser()
        self.log = log_view()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.report)
        self.run_dir = None            # folder of the loaded result (set_corrections)
        self.measured = None           # ksp_state.MeasuredState for the correction
        self.manual_bodies = ["earth"] # mission bodies (the main window sets them after loading a result)
        self._has_result = False       # an n-body recomputation exists (start from the previous recomputation)
        self._shown = None             # NbodyResult of the report shown (sent to KSP)
        self._views = []               # [(NbodyResult, ReportBrowser.view_state)] of results shown before (show_result)
        self._running = False
        self._has_plan = True          # a conic plan to recalculate is loaded (set_has_plan)
        self._waiting = False          # waiting for the Talaria mod to answer a state query (set_waiting)
        self._update_source()
        self.set_corrections(None)
        self.clear(tr("common.no_n_body_recalculation_result"))

    # --- Flight step: sending the plan, correction from the in-game state ----------------------------------------

    def _build_flight_controls(self):
        """The controls of the Flight step (the main window places them in its left panel): sending the shown result
        to the game, the probe state from the game, the correction and the table of the saved corrections."""
        s = settings()
        self.krpc_host = QLineEdit(s.value("krpc_host") or "127.0.0.1")
        self.krpc_host.setToolTip(tr("view.krpc_server_address_krpc_window"))
        self.krpc_rpc = QSpinBox()
        self.krpc_stream = QSpinBox()
        for w, key, default in ((self.krpc_rpc, "krpc_rpc_port", 50000), (self.krpc_stream, "krpc_stream_port", 50001)):
            w.setRange(1, 65535)
            w.setValue(int(s.value(key) or default))
        self.btn_krpc = QPushButton(tr("view.read_from_ksp_krpc"))
        self.btn_krpc.setToolTip(tr("view.reads_game_time_position_velocity"))
        self.fix_velocity = QCheckBox(tr("view.velocity_correction"))
        self.fix_velocity.setChecked(str(s.value("krpc_fix_velocity", "true")).lower() != "false")
        self.fix_velocity.setToolTip(
            tr("view.krpc_gives_velocity_from_half"))
        self.fix_velocity.toggled.connect(self._fix_velocity_toggled)
        self.btn_manual = QPushButton(tr("view.enter_manually"))
        self.btn_manual.setToolTip(tr("view.game_date_reference_body_orbital"))
        self.btn_krpc.clicked.connect(self._request_krpc)
        self.btn_manual.clicked.connect(self._manual)
        self.talaria_link = QCheckBox(tr("talaria.link"))
        self.talaria_link.setChecked(str(s.value("talaria_link", "true")).lower() != "false")
        self.talaria_link.setToolTip(tr("talaria.link_tooltip"))
        self.talaria_link.toggled.connect(lambda on: settings().setValue("talaria_link", on))
        self.btn_talaria_load = QPushButton(tr("talaria.load_latest"))
        self.btn_talaria_load.setToolTip(tr("talaria.load_latest_tooltip"))
        self.btn_talaria_load.clicked.connect(self.talaria_load_requested)
        # kRPC reading in a section collapsed by default (the Talaria mod and manual entry are the usual sources).
        self.krpc_toggle = QToolButton()
        self.krpc_toggle.setText("kRPC")
        self.krpc_toggle.setToolTip(tr("view.krpc_section"))
        self.krpc_toggle.setCheckable(True)
        self.krpc_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.krpc_toggle.setAutoRaise(True)
        self.krpc_box = QWidget()
        krpc_grid = QGridLayout(self.krpc_box)
        krpc_grid.setContentsMargins(0, 0, 0, 0)
        krpc_grid.addWidget(self.krpc_host, 0, 0, 1, 4)
        for k, w in enumerate((QLabel("port RPC"), self.krpc_rpc, QLabel(tr("view.stream")), self.krpc_stream)):
            krpc_grid.addWidget(w, 1, k)
        krpc_grid.addWidget(self.btn_krpc, 2, 0, 1, 2)
        krpc_grid.addWidget(self.fix_velocity, 2, 2, 1, 2)
        self.krpc_toggle.toggled.connect(self._krpc_toggled)
        self.krpc_toggle.setChecked(str(s.value("krpc_expanded", "false")).lower() == "true")
        self._krpc_toggled(self.krpc_toggle.isChecked())
        self.state_label = QLabel(tr("view.no_state_read_from_game"))
        self.state_label.setWordWrap(True)
        self.state_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        theme.hint(self.state_label)
        self.btn_copy_vessel = QPushButton(tr("view.copy_vessel_to_form"))
        self.btn_copy_vessel.setToolTip(tr("view.copy_vessel_to_form_tooltip"))
        self.btn_copy_vessel.setEnabled(False)
        self.btn_copy_vessel.clicked.connect(self.copy_vessel_requested)
        self.tcm_delay = DelayEdit(float(s.value("resume_tcm_delay_h") or 1.0))
        self.tcm_delay.setToolTip(
            tr("view.after_escape_tcm_long_after"))
        self.sync_bodies = QCheckBox(tr("view.bodies_from_game"))
        self.sync_bodies.setChecked(str(s.value("resume_sync_bodies", "true")).lower() != "false")
        self.sync_bodies.setEnabled(False)
        self.sync_bodies.setToolTip(
            tr("view.positions_velocities_sun_planets_moons"))
        self.sync_bodies.toggled.connect(lambda on: settings().setValue("resume_sync_bodies", on))
        self.btn_resume = QPushButton(tr("view.recalculate_from_current_state"))
        self.btn_resume.setProperty("accent", True)
        self.btn_resume.setEnabled(False)
        self.btn_resume.clicked.connect(lambda: self._request_resume(False))
        self.btn_resume_next = QPushButton(tr("view.recalculate_next_manoeuvre"))
        self.btn_resume_next.setToolTip(tr("view.recalculate_next_manoeuvre_tooltip"))
        self.btn_resume_next.setEnabled(False)
        self.btn_resume_next.clicked.connect(lambda: self._request_resume(True))
        self._correction = None            # correction file selected in the list (Path) or None - the recalculation
        self._entries = {}                 # saved corrections of the result: file -> CorrectionEntry
        self.corrections_list = CorrectionsTable()
        self.corrections_list.setToolTip(tr("view.corrections_list_tip"))
        self.corrections_list.entry_selected.connect(self.select_correction)
        self.btn_delete_corrections = QPushButton(tr("view.delete_corrections"))
        self.btn_delete_corrections.setToolTip(tr("view.delete_corrections_tooltip"))
        self.btn_delete_corrections.setEnabled(False)
        self.btn_delete_corrections.clicked.connect(self.delete_corrections_requested)
        # Send to KSP: one action, a button in the panel and one in the workflow bar.
        self.send_action = QAction(tr("talaria.send_to_ksp"), self)
        self.send_action.setEnabled(False)
        self.send_action.triggered.connect(self._send_to_ksp)
        self.set_send_what("")
        self.btn_ksp, self.btn_ksp_bar = ActionButton(self.send_action), ActionButton(self.send_action)
        for button in (self.btn_ksp, self.btn_ksp_bar):
            button.setProperty("send", True)           # gold: it computes nothing, it sends to the game

    def _krpc_toggled(self, on):
        self.krpc_box.setVisible(on)
        self.krpc_toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        settings().setValue("krpc_expanded", on)

    def krpc_address(self):
        """(host, RPC port, stream port); remembers them in settings."""
        s = settings()
        host = self.krpc_host.text().strip() or "127.0.0.1"
        s.setValue("krpc_host", host)
        s.setValue("krpc_rpc_port", self.krpc_rpc.value())
        s.setValue("krpc_stream_port", self.krpc_stream.value())
        return host, self.krpc_rpc.value(), self.krpc_stream.value()

    def delay_hours(self):
        settings().setValue("resume_tcm_delay_h", self.tcm_delay.value())
        return self.tcm_delay.value()

    def _request_krpc(self):
        self.krpc_requested.emit()

    def _request_resume(self, next_only):
        if self.measured is not None:
            self.resume_requested.emit(next_only)

    def mission_bodies(self):
        """Bodies to choose from in manual entry: mission bodies (set by the main window), the Sun and the Moon."""
        return list(dict.fromkeys(self.manual_bodies + ["sun", "moon"]))

    def _manual(self):
        try:
            system = principia_cfg.load_system(self.principia_dir())
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Hermes", tr("view.cannot_load_principia_files_error", error=e))
            return
        dlg = ManualStateDialog(system, self.mission_bodies(), self)
        if dlg.exec() and dlg.state is not None:
            self.set_measured(dlg.state)

    def _fix_velocity_toggled(self, on):
        settings().setValue("krpc_fix_velocity", on)
        if self.measured is not None and self.measured.v_fix is not None:
            self.set_measured(self.measured.with_velocity_fix(on))

    def set_measured(self, ms):
        """Shows the state for the correction (MeasuredState)."""
        self.measured = ms
        dist = float(np.linalg.norm(ms.r))
        radius = ms.ref_radius or (bodies.radius(ms.ref) if ms.ref in CATALOG else None)
        where = (tr("view.altitude_km_km", km=(dist - radius) / 1e3) if radius and dist < 1e9
                 else tr("view.distance_km_km", km=dist / 1e3)).replace(",", " ")
        parts = [f"{source_text(ms.source)}" + (f" „{ms.vessel}”" if ms.vessel else ""),
                 fmt_game_date(ms.t) + (f", {fmt_met(ms.met)}" if ms.met is not None else ""),
                 tr("view.relative_body_where_v_v", body=body_name(ms.ref), where=where,
                    v=np.linalg.norm(ms.v))]
        if ms.mass:
            parts.append(tr("view.mass_kg_kg", kg=ms.mass).replace(",", " "))
        if ms.thrust:
            parts.append(tr("view.engines_thrust_isp", thrust=fmt_num(ms.thrust, 1), isp=fmt_num(ms.isp, 1)))
        if ms.rcs_thrust:
            parts.append(tr("view.rcs_thrust_isp", thrust=fmt_num(ms.rcs_thrust, 2), isp=fmt_num(ms.rcs_isp, 1)))
        calib = calibration_summary(ms)
        if calib:
            parts.append(calib)
        for extra in (velocity_fix_summary(ms), rotation_summary(ms)):
            if extra:
                parts.append(extra)
        if ms.checks:
            moon = next((c for c in ms.checks if c.name == "Moon"), None)
            planets = [c for c in ms.checks if c.name in CALIB_BODIES and c.name != "Sun"]
            text = tr("view.ephemerides_hermes_game")
            if moon:
                text += tr("view.moon_km_km", km=moon.dr / 1e3).replace(",", " ")
            if planets:
                worst = max(planets, key=lambda c: c.dr)
                text += tr("view.planets_up_km_km_body", km=worst.dr / 1e3,
                           body=body_name(worst.name.lower())).replace(",", " ")
            parts.append(text + (" ⚠" if any(c.warn for c in ms.checks) else "") + tr("view.details_correction_report"))
        self.state_label.setText("   •   ".join(parts))
        self.sync_bodies.setEnabled(bool(ms.bodies) and not self._running)
        theme.hint(self.state_label, False)         # normal theme text color (the hint was grayed out)
        self.btn_resume.setEnabled(not self._running)
        self.btn_resume_next.setEnabled(not self._running)
        self.btn_copy_vessel.setEnabled(not self._running and bool(ms.vessel_config()))

    def current_correction(self):
        """Selected correction file (Path) or None - the n-body recomputation."""
        return self._correction

    def current_entry(self):
        """``CorrectionEntry`` of the selected correction or None - the n-body recomputation."""
        return self._entries.get(self._correction)

    def set_corrections(self, run_dir, current=None):
        """Result folder (None - absent) and the Corrections list: the n-body recomputation and the saved
        corrections; ``current`` is selected (without emitting the selection)."""
        self.run_dir = None if run_dir is None else Path(run_dir)
        entries = [] if run_dir is None else nbody_store.correction_entries(run_dir)
        self._entries = {entry.path: entry for entry in entries}
        self._correction = Path(current) if current is not None and Path(current) in self._entries else None
        self.corrections_list.set_entries(entries, self._correction)
        self.btn_delete_corrections.setEnabled(bool(self._entries) and not self._running)

    def correction_paths(self):
        """The saved corrections of the result, from the oldest measurement."""
        return list(self._entries)

    def select_correction(self, path):
        """Selects the correction ``path`` (None: the n-body recomputation) in the table and emits the selection."""
        path = None if path is None else Path(path)
        if path == self._correction:
            return
        self._correction = path
        self.corrections_list.select_path(path)
        self.correction_selected.emit(path)

    # --- KSP folder and the Principia files ----------------------------------------------

    def principia_dir(self):
        """Where the Principia files are looked for: the KSP folder from the settings (None: typical installs)."""
        ksp = install.ksp_dir()
        return str(ksp) if ksp else None

    def _update_source(self):
        try:
            d = principia_cfg.load_system(self.principia_dir()).source
            # Which files, not where they are: the folder is set in Settings → KSP folder.
            where = (tr("view.copy_bundled_hermes") if d == principia_cfg.bundled_dir()
                     else tr("view.module_manager_cache") if d.is_file() else tr("view.files_from_ksp_install"))
            self.source.setText(tr("view.principia_model_where", where=where))
        except FileNotFoundError as e:
            self.source.setText(str(e))
        except (OSError, ValueError) as e:      # a damaged configuration
            self.source.setText(tr("view.cannot_load_principia_files_error", error=e))

    @staticmethod
    def check_ksp_dir(root):
        """OSError or ValueError, with a message for the user, unless ``root`` (None: no install) is a KSP install whose
        Principia configuration Hermes can read."""
        if root is None or principia_cfg.config_location(root) is None:
            raise FileNotFoundError(tr("view.directory_has_no_principia_files"))
        principia_cfg.load_system(root)

    def choose_dir(self):
        path = QFileDialog.getExistingDirectory(self, tr("view.ksp_folder_title"),
                                                self.principia_dir() or str(install.default_ksp_dir()))
        if not path:
            return
        root = install.ksp_root(path)
        try:
            self.check_ksp_dir(root)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Hermes", str(e))
            return
        error = self.set_ksp_dir(root)
        if error is not None:
            QMessageBox.warning(self, "Hermes", tr("view.ksp_folder_not_saved", error=error))

    def set_ksp_dir(self, root):
        """Uses another KSP folder from now on, chosen in the settings or remembered in the work folder. Returns the
        error when it could not be written to the work folder."""
        error = apply_ksp_dir(root)
        self._update_source()
        self.ksp_dir_changed.emit()
        return error

    def take_over(self, other):
        """The controls and the log of ``other``, the page of the window this one replaces: the values its fields have
        (they are saved in the settings only when they are used) and the probe state read from the game."""
        self.krpc_host.setText(other.krpc_host.text())
        self.krpc_rpc.setValue(other.krpc_rpc.value())
        self.krpc_stream.setValue(other.krpc_stream.value())
        self.tcm_delay.setValue(other.tcm_delay.value())
        self.warm_start.setChecked(other.warm_start.isChecked())
        self.log.setPlainText(other.log.toPlainText())
        self.corrections_list.take_over(other.corrections_list)
        if other.measured is not None:
            self.set_measured(other.measured)

    # --- result -----------------------------------------------------------------------

    def set_has_plan(self, has_plan):
        """Whether a conic plan is loaded: without one the Recalculate button is locked, its tooltip says why."""
        self._has_plan = has_plan
        self.btn_run.setEnabled(has_plan and not self._running)
        self.btn_run.setToolTip(tr("view.recalculates_loaded_result_n_body") if has_plan
                                else tr("view.recalculate_needs_plan"))

    def set_running(self, running):
        self._running = running
        self.btn_run.setEnabled(not running and self._has_plan)
        self.btn_stop.setEnabled(running)
        self.dir_action.setEnabled(not running)
        self.warm_start.setEnabled(not running and self._has_result)
        for w in (self.btn_krpc, self.btn_manual):
            w.setEnabled(not running)
        self.corrections_list.setEnabled(not running)
        self.btn_talaria_load.setEnabled(not running and not self._waiting)
        self.btn_delete_corrections.setEnabled(not running and bool(self._entries))
        self.btn_resume.setEnabled(not running and self.measured is not None)
        self.btn_resume_next.setEnabled(self.btn_resume.isEnabled())
        self.sync_bodies.setEnabled(not running and self.measured is not None and bool(self.measured.bodies))
        self.btn_copy_vessel.setEnabled(not running and self.measured is not None
                                        and bool(self.measured.vessel_config()))

    def set_waiting(self, waiting):
        """Waiting for the Talaria mod to answer a state query: the load button shows it and is locked."""
        self._waiting = waiting
        self.btn_talaria_load.setText(tr("talaria.waiting") if waiting else tr("talaria.load_latest"))
        self.btn_talaria_load.setEnabled(not waiting and not self._running)

    @property
    def shown(self):
        """NbodyResult whose report is shown (None: a message)."""
        return self._shown

    @property
    def plan(self):
        """Plan of the report shown (None - a message)."""
        return self.report.plan

    def clear(self, text):
        self._has_result = False
        self._shown = None
        self._views = []
        self.send_action.setEnabled(False)
        self.warm_start.setEnabled(False)
        self.report.show_text(f"<p style='color: {report_colors.muted}; font-size: 11pt;'>{text}</p>")

    def shown_path(self):
        """File of the shown result (nbody.json or the correction's), or None."""
        if self._shown is None or self.run_dir is None:
            return None
        if self._shown.method == "resume":
            return self.current_correction()
        return self.run_dir / run_store.NBODY_FILES["data"]

    VIEWS_KEPT = 3     # reports of the results shown last that come back as the user left them (show_result)

    def show_result(self, udp, traj, result):
        """Report of the n-body recomputation or of a correction from the in-game state (result.method == "resume"),
        with its flight in Principia's flight planner when it has been checked. A result shown shortly before (the
        same object, e.g. when the N-body and Flight steps alternate) comes back without being built again, with its
        chosen maneuver frames, collapsed sections and scroll position."""
        from hermes.mission.nbody_store import load_check
        from hermes.report.nbody_plan import build_plan_for
        if result.method != "resume":
            self._has_result = True
        if self._shown is not None and self.report.plan is not None:
            kept = [view for view in self._views if view[0] is not self._shown][1 - self.VIEWS_KEPT:]
            self._views = [*kept, (self._shown, self.report.view_state())]
        self._shown = result
        saved = next((state for shown, state in self._views if shown is result), None)
        self.send_action.setEnabled(True)
        self.warm_start.setEnabled(self._has_result and not self._running)
        if saved is not None:
            self.report.restore_view(saved)
            return
        path = self.shown_path()
        self.report.show_plan(build_plan_for(udp, traj, result, None if path is None else load_check(path)))

    def set_send_what(self, text):
        """``text``, which result Send to KSP writes (the main window knows it), above the buttons' tooltip."""
        tip = tr("talaria.send_to_ksp_tooltip")
        self.send_action.setToolTip(f"{text}\n\n{tip}" if text else tip)

    def _send_to_ksp(self):
        """Writes the shown result for the Talaria mod (plan.json in talaria.link_dir()); the buttons are shown in the
        Flight step, which shows the entry selected in the Corrections list."""
        from hermes.game import talaria
        if self._shown is None:
            return
        path = self.shown_path()
        source = path.name if path is not None else run_store.NBODY_FILES["data"]
        # Result folders are <mission>/runs/<run>.
        mission = self.run_dir.parent.parent.name if self.run_dir is not None else ""
        try:
            path = talaria.write_plan(self._shown, mission, source)
        except (talaria.ExportError, OSError) as e:
            QMessageBox.warning(self, "Hermes", tr("talaria.send_failed", error=e))
            return
        self.write(tr("talaria.sent", path=path))

    def write(self, text):
        self.log.appendPlainText(run_store.stamped(text))
