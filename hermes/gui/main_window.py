"""Main window of the Hermes application."""

import contextlib
import copy
import gc
import traceback
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QComboBox, QDockWidget, QFileDialog, QGroupBox, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QTabWidget, QToolBar, QVBoxLayout,
    QWidget,
)

from hermes.report import palette
from hermes.mission import mission_store, nbody_store, run_store
from hermes.mission.config import list_presets
from hermes.conic.model import Mga1dsm
from hermes.report.plan import build_plan
from hermes.mission.session import MissionSession
from hermes.gui import APP_NAME
from hermes.gui.background_jobs import BackgroundJobs
from hermes.gui.compare_dialog import SettingsDialog
from hermes.gui.corrections import CorrectionsController
from hermes.gui.form_widgets import CollapsibleSection
from hermes.gui.mission_form import MissionForm
from hermes.gui import principia_version, wheel_guard
from hermes.gui.missions import MissionController
from hermes.gui.name_pen import NamePen
from hermes.gui.report_browser import ReportBrowser
from hermes.gui.runs import RunsController
from hermes.gui.runs_drawer import RunsDrawer
from hermes.gui.tasks import TaskRunner
from hermes.gui.theme import apply_colors, compact, hint
from hermes.gui.workflow_bar import WorkflowBar, WorkflowStep
from hermes.gui.views import (ArrivalView, DepartureView, FlybyView, HistoryView, LegsView, NbodyView, ProgressView,
                              TrajectoryPage, TrajectoryView)
from hermes import i18n, runtime_env
from hermes.i18n import SELECTABLE, N_, has, language, tr

REPO_URL = "https://github.com/OutOfControl64/Hermes-KSP-Mission-Planner"
GUIDE_URL = f"{REPO_URL}/blob/master/docs/wiki/Home.md"   # user guide (Help menu)


class _TabRowCorner(QWidget):
    """Corner widget of the result tabs, from the top of their tab bar to the pane: the tab widget puts a lower one at
    the bottom of the row, so its content would not be in the middle of it. The pages shown instead of the tabs have
    one at their top, so that the Runs button stays in its place."""

    def __init__(self, tab_bar):
        super().__init__()
        self.tab_bar = tab_bar
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 0, 6, 0)

    def minimumSizeHint(self):
        # The texts are fitted to the window (MainWindow._fit_caption), they do not limit its width.
        hint = self.sizeHint()
        hint.setWidth(0)
        return hint

    def sizeHint(self):
        hint = super().sizeHint()
        # The corner ends right above the pane's top border, which overlaps the tab bar by 1 px (the theme): 2 px less
        # make it start at the top of the tab bar.
        hint.setHeight(self.tab_bar.sizeHint().height() - 2)
        return hint


class MainWindow(QMainWindow):
    """The window: mission form and variants, result tabs, menus and the loaded result. Missions and variants are
    opened and saved by ``missions``; the computations are started by the other controllers (``runs``,
    ``corrections``, ``jobs``), which read and update the state below. Its texts and colours are set when it is built: a
    change of the theme or the language builds another window, which takes its place (``_exchange``). The Talaria link is
    switched on by whoever starts the window (``corrections.start_link``); a window that replaces another one does it
    itself."""

    current = None      # the application's window; this reference keeps it (a window without one would be deleted)

    def __init__(self, missions_root=None, previous=None):
        """``previous``: the window this one replaces; its state is taken over (``_take_over``) instead of opening the last
        mission."""
        super().__init__()
        # Open mission with variants.
        self.session = MissionSession(missions_root or mission_store.app_missions_root())
        self.run_dir = None            # folder of the currently shown result
        self.udp = self.traj = None    # loaded result (for the n-body recomputation)
        self.nbody_result = None       # n-body recomputation of the loaded result (NbodyResult)
        self.correction = None         # correction selected in the Corrections list (NbodyResult; None - the recalculation)
        self.step = WorkflowStep.PLAN  # workflow step chosen by the user, remembered between loads (show_step)
        self.shown_step = WorkflowStep.PLAN   # the step the bar and the result area show
        self.drawn_result = None            # the n-body result (as view_result returned it) the plots show; None: conic
        self.run_label = None          # the loaded run on the Runs button: Runs list ID and date
        self.caption_run = None        # the run the Runs button names (None: only the number of saved runs)
        # The N-body step shows the result tabs although the run has no recalculation: a recalculation or a
        # correction of the run ended without a result (Progress and the log say why).
        self.nbody_tabs = False
        # The Plan step shows the result tabs although no run is loaded: an optimization ended without a result.
        self.plan_tabs = False
        self.progress_run = None       # result whose progress and logs the Progress tab shows
        self.tasks = TaskRunner(self)  # the running computation (optimization, n-body, kRPC, correction)
        self.missions = MissionController(self)         # open, save, copy missions; variants
        self.runs = RunsController(self)                # optimization and n-body recomputation
        self.corrections = CorrectionsController(self)  # kRPC, requests of the Talaria mod, correction
        self.jobs = BackgroundJobs(self)                # benchmark, body motion at the first start
        self.resize(1600, 1000)
        wheel_guard.install(QApplication.instance())    # before the fields are shown

        self._build_result_tabs()
        self._build_config_dock()     # after the result tabs: the N-body and Flight panels hold controls of the n-body page
        self._build_header()
        self._build_result_area()
        self._build_menu()
        self._connect_signals()
        self.statusBar().showMessage(tr("window.ready"))
        if previous is None:
            self.missions.open_start_mission()
        else:
            self._take_over(previous)
            self.corrections.start_link()

    def _build_config_dock(self):
        """Left panel: a panel per workflow step (``step_panels``, the shown step's one is visible), each with the form
        sections of its step."""
        self.form = MissionForm()
        dock = QDockWidget()
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        dock.setTitleBarWidget(QWidget())      # an empty one: no title bar
        dock.toggleViewAction().setVisible(False)     # no nameless entry in the window's context menu
        self._step_panels = {WorkflowStep.PLAN: self._build_plan_panel(), WorkflowStep.NBODY: self._build_nbody_panel(),
                             WorkflowStep.FLIGHT: self._build_flight_panel()}
        self.step_panels = QStackedWidget()
        for panel in self._step_panels.values():
            self.step_panels.addWidget(panel)
        dock.setWidget(self.step_panels)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.config_dock = dock
        dock.installEventFilter(self)          # the workflow bar lines up with the panel (_align_workflow)

    PANEL_MARGIN = 4        # [px] around the content of the left panel

    @classmethod
    def _step_panel(cls, top, page, bottom):
        """A step's left panel: widgets above the form page, the page (scrolled), widgets below it."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(*[cls.PANEL_MARGIN] * 4)
        for item in [*top, page, *bottom]:
            layout.addWidget(item, 1 if item is page else 0)
        return panel

    @staticmethod
    def _row(*widgets):
        """A row of widgets; None takes the free room."""
        row = QHBoxLayout()
        for w in widgets:
            if w is None:
                row.addStretch(1)
            else:
                row.addWidget(w)
        return row

    @staticmethod
    def _next_step_button(text):
        """Link-like button (the empty pages of the Plan and N-body steps: open the runs, load a recalculation)."""
        button = QPushButton(text)
        button.setObjectName("nextStep")
        button.setCursor(Qt.PointingHandCursor)
        return button

    def _build_plan_panel(self):
        """Left panel of the Plan step: the plan's form sections. The optimization's buttons go to the workflow bar
        (``_build_header``)."""
        self.btn_run = QPushButton(tr("window.optimize_f5"))
        self.btn_run.setProperty("run", True)
        self.btn_stop = QPushButton("■  Stop")
        self.btn_stop.setProperty("danger", True)
        self.btn_stop.setEnabled(False)
        return self._step_panel([], self.form, [])

    def _build_nbody_panel(self):
        """Left panel of the N-body step: what the recalculation starts from, the n-body form sections and the
        Principia model line (of the n-body page, ``NbodyView``)."""
        self.starts_from = QLabel()
        self.starts_from.setObjectName("startsFrom")
        self.starts_from.setWordWrap(True)
        return self._step_panel([self.starts_from], self.form.nbody_page, [self.nbody.source])

    def _build_flight_panel(self):
        """Left panel of the Flight step, in collapsible sections (the controls of the n-body page, ``NbodyView``):
        sending the shown result to the game, the probe state from the game, the correction from it and the
        Corrections list, which chooses what the step shows and sends. The table takes the height the sections above it
        leave; in a low window they scroll together."""
        nb = self.nbody
        self.send_what = QLabel()
        self.send_what.setWordWrap(True)
        hint(self.send_what)
        self.btn_flight_folder = QPushButton(tr("common.open_result_folder"))
        self.btn_flight_folder.setToolTip(tr("view.folder_selected_result_conic_model"))
        self.btn_flight_folder.clicked.connect(self.open_run_folder)
        nb.btn_resume.setMinimumHeight(34)
        rows = {
            "flight_send": [self.send_what, self._row(nb.btn_ksp, nb.talaria_link, None, self.btn_flight_folder)],
            "flight_state": [self._row(nb.btn_talaria_load, nb.btn_manual, None), nb.krpc_toggle, nb.krpc_box,
                             nb.state_label, self._row(nb.btn_copy_vessel, None)],
            "flight_correction": [self._row(QLabel(tr("view.tcm_after")), nb.tcm_delay, None), nb.sync_bodies,
                                  nb.btn_resume, nb.btn_resume_next],
            "flight_corrections": [nb.corrections_list, self._row(None, nb.btn_delete_corrections)],
        }
        titles = {"flight_send": N_("view.flight_send"), "flight_state": N_("view.flight_probe_state"),
                  "flight_correction": N_("view.flight_correction"),
                  "flight_corrections": N_("view.flight_corrections")}
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # the panel is as wide as the other steps' ones
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setSpacing(10)
        self.flight_sections = {}
        for key, items in rows.items():
            box = QGroupBox(tr(titles[key]))
            col = QVBoxLayout(box)
            for item in items:
                if isinstance(item, QHBoxLayout):
                    col.addLayout(item)
                else:
                    col.addWidget(item)
            if key == "flight_corrections":          # the table as wide as the other sections' boxes
                box.setProperty("frameless", True)
                col.setContentsMargins(0, 0, 0, 0)
            section = self.flight_sections[key] = CollapsibleSection(box, key)
            section.restore()
            layout.addWidget(section)
        # The free height: the table's while its section is expanded, otherwise under the sections.
        layout.addStretch(0)
        section.button.toggled.connect(lambda on: layout.setStretchFactor(section, int(on)))
        layout.setStretchFactor(section, int(section.button.isChecked()))
        page.setWidget(inner)
        page.setMinimumHeight(0)
        return self._step_panel([], page, [])

    def _build_header(self):
        """Header across the window, above the form and the result tabs (a fixed tool bar): the workflow bar with the
        mission row (name, Load, Save) and the variant row (with Reset of the simulation settings) in a frame over the
        left panel, the workflow steps
        with the warm start toggles of Plan and N-body on them and the start and Stop buttons of the shown step's
        computation (Plan, N-body) or Send to KSP (Flight)."""
        self.form.name.setToolTip(tr("window.mission_name_tip"))
        self.btn_mission_load = compact(QPushButton(tr("window.load")))
        self.btn_mission_load.setToolTip(tr("window.load_mission_tip"))
        self.btn_mission_load.clicked.connect(self.missions.load_mission_dialog)
        self.btn_mission_save = compact(QPushButton(tr("window.save")))
        self.btn_mission_save.setToolTip(tr("window.save_mission_tip"))
        self.btn_mission_save.clicked.connect(self.missions.save_mission_named)
        self.variant_box = QComboBox()
        self.variant_box.setToolTip(tr("window.mission_variant_its_own_settings"))
        self.variant_box.setMinimumWidth(160)
        self.variant_box.currentIndexChanged.connect(self.missions.variant_chosen)
        self.btn_variant_new = compact(QPushButton("+"))
        self.btn_variant_new.setProperty("mark", "add")
        self.btn_variant_new.setToolTip(tr("window.new_variant_copy_current_settings"))
        self.btn_variant_new.clicked.connect(self.missions.new_variant_dialog)
        self.btn_variant_delete = compact(QPushButton("✕"))
        self.btn_variant_delete.setProperty("mark", "delete")
        self.btn_variant_delete.setToolTip(tr("window.delete_variant_together_its_results"))
        self.btn_variant_delete.clicked.connect(self.missions.delete_variant)
        for b in (self.btn_variant_new, self.btn_variant_delete):
            b.setFixedWidth(34)
        self.mission_pen = NamePen(self.form.name, tr("window.rename_mission"), self.missions.rename_mission)
        self.variant_pen = NamePen(self.variant_box, tr("window.rename_variant"), self.missions.rename_variant)
        self.workflow = WorkflowBar()
        self.workflow.set_group_rows(
            (QLabel(tr("window.mission_colon")), self.form.name, (self.btn_mission_load, self.btn_mission_save)),
            (QLabel(tr("window.variant")), self.variant_box,
             (self.btn_variant_new, self.btn_variant_delete, self.form.btn_reset)))
        form, nb = self.form, self.nbody
        self.workflow.set_toggle(WorkflowStep.PLAN, form.warm_start)
        self.workflow.set_toggle(WorkflowStep.NBODY, nb.warm_start)
        self.workflow.set_run_controls(WorkflowStep.PLAN, self.btn_run, self.btn_stop)
        self.workflow.set_run_controls(WorkflowStep.NBODY, nb.btn_run, nb.btn_stop)
        self.workflow.set_run_controls(WorkflowStep.FLIGHT, nb.btn_ksp_bar)
        self.workflow.step_selected.connect(self.select_step)
        self.workflow.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)   # the tool bar's full width
        # A tool bar spans the whole window above the dock and the tabs; this one cannot be moved or hidden.
        bar = QToolBar()
        bar.setObjectName("header")
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.toggleViewAction().setVisible(False)
        bar.addWidget(self.workflow)
        self.addToolBar(Qt.TopToolBarArea, bar)

    def _build_result_tabs(self):
        """Centre: the result tabs; the Report tab holds the conic report or the n-body page, the Progress tab the
        progress and log of the optimization or of the n-body recalculation and the corrections."""
        self.tabs = QTabWidget()
        self.tabs.setObjectName("resultTabs")
        self.tab_bar = self.tabs.tabBar()
        self.view3d = TrajectoryView()
        self.legs = LegsView()
        self.departure = DepartureView()
        self.flybys = FlybyView()
        self.arrival = ArrivalView()
        # Report tab: the conic report or the n-body page (by the workflow step).
        self.report_view = ReportBrowser()
        self.nbody = NbodyView()
        self.progress = ProgressView(nbody_log=self.nbody.log)
        self.report_pages = QStackedWidget()
        self.report_pages.addWidget(self.report_view)
        self.report_pages.addWidget(self.nbody)
        reports = self.report_tab = QWidget()
        rl = QVBoxLayout(reports)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.report_pages, 1)
        rb = QHBoxLayout()
        self.btn_collapse = QPushButton(tr("window.collapse_all"))
        self.btn_collapse.clicked.connect(lambda: self.shown_report().collapse_all(True))
        self.btn_expand = QPushButton(tr("window.expand_all"))
        self.btn_expand.clicked.connect(lambda: self.shown_report().collapse_all(False))
        rb.addWidget(self.btn_collapse)
        rb.addWidget(self.btn_expand)
        btn_folder = QPushButton(tr("common.open_result_folder"))
        btn_folder.clicked.connect(self.open_run_folder)
        rb.addWidget(btn_folder)
        rb.addStretch(1)
        rl.addLayout(rb)
        self.history = HistoryView()     # in the Runs drawer (_build_result_area)
        # The five trajectory views are sub-tabs of one Trajectory tab, their side panels next to them.
        self.trajectory_tabs = QTabWidget()
        self.trajectory_tabs.setObjectName("subtabs")
        self.trajectory_tabs.setDocumentMode(True)
        self.trajectory_tabs.addTab(self.view3d, tr("window.view_3d"))
        self.trajectory_tabs.addTab(self.legs, tr("window.legs"))
        self.trajectory_tabs.addTab(self.departure, tr("window.departure"))
        self.trajectory_tabs.addTab(self.flybys, tr("common.flybys"))
        self.trajectory_tabs.addTab(self.arrival, tr("window.arrival"))
        self.trajectory_page = TrajectoryPage(self.trajectory_tabs)
        self.tabs.addTab(self.trajectory_page, tr("window.trajectory"))
        self.tabs.addTab(self.report_tab, tr("window.report"))
        self.tabs.addTab(self.progress, tr("window.progress"))

    def show_trajectory_view(self, view):
        """Select one of the trajectory views (Overview, Legs, Departure, Flybys, Arrival) in the Trajectory tab."""
        self.tabs.setCurrentWidget(self.trajectory_page)
        self.trajectory_tabs.setCurrentWidget(view)

    def _build_result_area(self):
        """Centre: the result tabs, with a caption in their top right corner (the model chip, what the tabs show and
        the Runs button, which names the loaded run), or the page of the Plan step without a run or of the N-body step
        without a plan or without a recalculation, with the Runs button in the same place; over them the Runs drawer,
        which the button opens."""
        self.model_chip = QLabel()
        self.model_chip.setObjectName("modelChip")
        self.result_caption = QLabel()
        self.result_caption.setObjectName("resultCaption")
        self.btn_runs = QPushButton()
        self.btn_runs.setObjectName("runsButton")
        corner = self.tabs.runs_row = _TabRowCorner(self.tab_bar)
        for w in (self.model_chip, self.result_caption, self.btn_runs):
            corner.layout().addWidget(w, 0, Qt.AlignVCenter)
        self.tabs.setCornerWidget(corner, Qt.TopRightCorner)
        self.plan_empty = self._build_plan_empty()
        self.nbody_empty = self._build_nbody_empty()
        self.nbody_no_plan = self._build_nbody_no_plan()
        self.result_area = QStackedWidget()
        for page in (self.tabs, self.plan_empty, self.nbody_empty, self.nbody_no_plan):
            self.result_area.addWidget(page)
            page.installEventFilter(self)      # the caption and the Runs button are fitted to the room
        self.result_area.currentChanged.connect(self._place_runs_button)
        self.setCentralWidget(self.result_area)
        self.runs_drawer = RunsDrawer(self.result_area, self.history, self.btn_runs, self.tab_bar)
        model = self.history.table.model()
        for signal in (model.rowsInserted, model.rowsRemoved):
            signal.connect(self._update_runs_button)
        self._update_runs_button()
        self.show_step(WorkflowStep.PLAN)

    def _update_runs_button(self):
        """The Runs button counts the runs of the mission listed in the drawer (of all its variants)."""
        self._fit_caption()
        self._update_empty_pages()

    def _place_runs_button(self, _index=None):
        """The Runs button moves to the page the result area shows: the corner of the result tabs or the row at the
        top of a step's page."""
        row = self.result_area.currentWidget().runs_row
        if self.btn_runs.parentWidget() is not row:
            row.layout().addWidget(self.btn_runs, 0, Qt.AlignVCenter)
            self.btn_runs.show()
        self._fit_caption()

    def _empty_page(self, column_items, left=()):
        """Page of a step with nothing to show yet: ``column_items`` ((label, button or row, space below)) in a column
        of limited width in the middle; the texts wrap in it (word-wrapped labels need the column's width, so they
        are not aligned in the layout themselves) and are centred, except the labels in ``left``; buttons centred.
        Above it a row for the Runs button (``runs_row``, _place_runs_button)."""
        page = QWidget()
        column = QWidget()
        column.setMaximumWidth(680)
        cl = QVBoxLayout(column)
        for item, space in column_items:
            if isinstance(item, QLabel):
                item.setWordWrap(True)
                item.setAlignment(Qt.AlignLeft | Qt.AlignTop if item in left else Qt.AlignCenter)
                cl.addWidget(item)
            elif isinstance(item, QHBoxLayout):
                cl.addLayout(item)
            else:
                cl.addWidget(item, 0, Qt.AlignHCenter)
            cl.addSpacing(space)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(column, 4)
        row.addStretch(1)
        page.runs_row = _TabRowCorner(self.tab_bar)
        page.runs_row.layout().addStretch(1)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(page.runs_row)
        layout.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(2)
        return page

    def _build_plan_empty(self):
        """Page of the Plan step while no run is loaded (a new mission or variant): how to compute the plan, and the
        saved runs of the mission when it has some."""
        title = QLabel(tr("workflow.plan_empty_title"))
        title.setObjectName("emptyTitle")
        text = QLabel(tr("workflow.plan_empty_text"))
        text.setTextFormat(Qt.RichText)
        text.setObjectName("emptyCard")
        btn_fill = QPushButton(tr("workflow.plan_empty_fill"))
        btn_fill.setProperty("accent", True)
        btn_fill.clicked.connect(self._show_sequence)
        self.plan_empty_runs = QLabel()
        hint(self.plan_empty_runs)
        self.btn_plan_empty_runs = self._next_step_button(tr("workflow.plan_empty_open_runs"))
        self.btn_plan_empty_runs.clicked.connect(lambda: self.runs_drawer.open_drawer())
        runs = QHBoxLayout()
        runs.addStretch(1)
        runs.addWidget(self.plan_empty_runs)
        runs.addWidget(self.btn_plan_empty_runs)
        runs.addStretch(1)
        return self._empty_page([(title, 14), (text, 14), (btn_fill, 18), (runs, 0)], left=[text])

    def _show_sequence(self):
        """The body sequence section of the Plan panel, expanded and with the focus in its table."""
        section = self.form.sections["sequence"]
        section.button.setChecked(True)
        self.form.ensureWidgetVisible(section)
        self.form.table.setFocus()

    def _build_nbody_empty(self):
        """Page of the N-body step while the loaded run has no n-body recalculation: why the step is needed and its
        start button."""
        title = QLabel(tr("workflow.nbody_empty_title"))
        title.setObjectName("emptyTitle")
        text = QLabel(tr("workflow.nbody_empty_text"))
        self.btn_empty_run = QPushButton(tr("view.recalculate_n_body_principia"))
        self.btn_empty_run.setObjectName("emptyRun")
        self.btn_empty_run.setProperty("run", True)
        self.btn_empty_run.setToolTip(tr("view.recalculates_loaded_result_n_body"))
        self.btn_empty_run.clicked.connect(self.runs.start_nbody)
        # An earlier run of the variant with a recalculation (an optimization makes a new run without one).
        self.previous_recalculation = None
        self.nbody_previous = QLabel()
        hint(self.nbody_previous)
        self.btn_nbody_previous = self._next_step_button(tr("workflow.nbody_previous_load"))
        self.btn_nbody_previous.clicked.connect(lambda: self.load_run(self.previous_recalculation))
        previous = QHBoxLayout()
        previous.addStretch(1)
        previous.addWidget(self.nbody_previous)
        previous.addWidget(self.btn_nbody_previous)
        previous.addStretch(1)
        return self._empty_page([(title, 10), (text, 18), (self.btn_empty_run, 16), (previous, 0)])

    def _build_nbody_no_plan(self):
        """Page of the N-body step while no conic plan is loaded (a new mission or variant): the recalculation starts
        from the plan, whose step it leads to; the panel's settings can be set meanwhile."""
        title = QLabel(tr("workflow.nbody_no_plan_title"))
        title.setObjectName("emptyTitle")
        text = QLabel(tr("workflow.nbody_no_plan_text"))
        self.btn_no_plan_go = QPushButton(tr("workflow.nbody_no_plan_go"))
        self.btn_no_plan_go.setProperty("accent", True)
        self.btn_no_plan_go.clicked.connect(lambda: self.select_step(WorkflowStep.PLAN))
        return self._empty_page([(title, 10), (text, 18), (self.btn_no_plan_go, 0)])

    def _previous_recalculation(self):
        """The newest other run (older or newer than the loaded one) of the current variant that has an n-body recalculation (its folder), or None."""
        if self.mission_dir() is None or self.run_dir is None:
            return None
        runs = run_store.saved_runs(self.mission_dir(), self.mission.current)
        return next((run_dir for run_dir, _ in reversed(runs) if run_dir != self.run_dir
                     and (run_dir / run_store.NBODY_FILES["data"]).exists()), None)

    def _connect_signals(self):
        self.btn_run.clicked.connect(self.runs.start_optimization)
        self.btn_stop.clicked.connect(self.runs.stop_optimization)
        self.nbody.warm_start.toggled.connect(lambda _checked: self._update_caption())   # the "Starts from" line
        self.history.run_selected.connect(self.load_run)
        self.history.run_selected.connect(lambda _run: self.runs_drawer.close_drawer())
        self.history.settings_requested.connect(self.show_run_settings)
        self.nbody.run_requested.connect(self.runs.start_nbody)
        self.nbody.stop_requested.connect(self.runs.stop_nbody)
        self.nbody.krpc_requested.connect(self.corrections.start_krpc)
        self.nbody.resume_requested.connect(self._resume_requested)
        self.nbody.correction_selected.connect(self.show_correction)
        self.nbody.talaria_load_requested.connect(self.corrections.query_talaria_state)
        self.nbody.delete_corrections_requested.connect(self.corrections.delete_corrections)
        self.nbody.copy_vessel_requested.connect(self._copy_vessel_to_form)
        self.nbody.talaria_link.toggled.connect(self.corrections.set_link)
        self.nbody.ksp_dir_changed.connect(self._ksp_dir_changed)
        self.history.delete_requested.connect(self.delete_run)
        self.form.probe_name.textChanged.connect(self.view3d.set_probe_name)

    # --- menu ------------------------------------------------------------------

    def _build_menu(self):
        missions = self.missions
        mission = self.menuBar().addMenu(tr("window.mission"))
        for text, shortcut, slot in [
            (tr("window.new"), QKeySequence.New, lambda _=False: missions.confirm_unsaved() and missions.new_mission()),
            (tr("window.new_based_current_one"), QKeySequence("Ctrl+Shift+N"), missions.copy_mission_dialog),
            (tr("window.open"), QKeySequence.Open, missions.open_mission_dialog),
            (tr("window.save"), QKeySequence.Save, missions.save_mission),
            (tr("window.save_as"), QKeySequence.SaveAs, missions.save_mission_as),
        ]:
            action = QAction(text, self)
            action.setShortcut(shortcut)
            action.triggered.connect(slot)
            mission.addAction(action)
        presets = mission.addMenu(tr("window.preset_missions"))
        for name, path in list_presets():
            # Menu name is translated (key preset.<file name>); the mission keeps its own name
            # (the results folder depends on it).
            key = f"preset.{path.stem}"
            action = QAction(tr(key) if has(key) else name, self)
            action.triggered.connect(
                lambda _=False, p=path: missions.confirm_unsaved() and missions.open_mission(p, as_preset=True))
            presets.addAction(action)
        mission.addSeparator()
        for text, slot in [
            (tr("window.new_variant"), missions.new_variant_dialog),
            (tr("window.rename_variant_ellipsis"), missions.edit_variant_name),
            (tr("window.delete_variant"), missions.delete_variant),
            (tr("window.compare_variant_settings"), missions.compare_variants),
        ]:
            action = QAction(text, self)
            action.triggered.connect(slot)
            mission.addAction(action)
        mission.addSeparator()
        quit_action = QAction(tr("window.quit"), self)
        quit_action.triggered.connect(self.close)
        mission.addAction(quit_action)

        results = self.menuBar().addMenu(tr("window.results"))
        run = QAction(tr("window.optimize"), self)
        run.setShortcut("F5")
        run.triggered.connect(self.runs.start_optimization)
        results.addAction(run)
        latest = QAction(tr("window.load_latest_result"), self)
        latest.setShortcut("Ctrl+L")
        latest.triggered.connect(self.load_latest)
        results.addAction(latest)
        load = QAction(tr("window.load_result_from_folder"), self)
        load.triggered.connect(self.load_run_dialog)
        results.addAction(load)
        folder = QAction(tr("window.open_mission_results_folder"), self)
        folder.triggered.connect(lambda: self._open_folder(self.mission_dir() or self.missions_root))
        results.addAction(folder)
        results.addSeparator()
        delete_all = QAction(tr("window.delete_all_results_variant"), self)
        delete_all.triggered.connect(self.delete_all_runs)
        results.addAction(delete_all)

        options = self.menuBar().addMenu(tr("window.settings_menu"))
        options.setToolTipsVisible(True)
        options.addAction(self.nbody.dir_action)
        library = QAction(tr("window.principia_library"), self)
        library.setToolTip(tr("window.principia_library_tooltip"))
        library.triggered.connect(lambda: principia_version.check(self, ask_again=True, report=True))
        options.addAction(library)
        self.work_dir_action = QAction(tr("window.work_folder"), self)
        self.work_dir_action.setToolTip(tr("window.work_folder_tooltip", path=runtime_env.home()))
        self.work_dir_action.triggered.connect(lambda: self.choose_work_dir())
        options.addAction(self.work_dir_action)
        self._build_radii_menu(options)
        options.addSeparator()
        theme_menu = options.addMenu(tr("window.theme"))
        themes = QActionGroup(self)
        self.theme_actions = {}
        labels = {"dark": N_("window.theme_dark"), "light": N_("window.theme_light")}
        for name in palette.THEMES:
            action = QAction(tr(labels[name]), self)
            action.setCheckable(True)
            action.setChecked(name == palette.theme())
            action.triggered.connect(lambda _=False, n=name: self.set_theme(n))
            themes.addAction(action)
            theme_menu.addAction(action)
            self.theme_actions[name] = action
        # Language: menu in the current language, items - language names in their own language.
        lang_menu = options.addMenu(tr("window.language"))
        group = QActionGroup(self)
        self.language_actions = {}
        for code, label in SELECTABLE.items():
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(code == language())
            action.triggered.connect(lambda _=False, c=code: self.set_language(c))
            group.addAction(action)
            lang_menu.addAction(action)
            self.language_actions[code] = action
        self._build_benchmark_menu()
        self._build_help_menu()

    def _build_radii_menu(self, options):
        """Settings > Body radii: from the game (the default) or Hermes' catalogue; the tips say where the game's radii
        come from (refreshed when the menu opens: the KSP folder may have changed)."""
        from hermes.game import install
        from hermes.gui.settings import saved_radii_source
        menu = options.addMenu(tr("window.body_radii"))
        menu.setToolTipsVisible(True)
        group = QActionGroup(self)
        self.radii_actions = {}
        labels = {"game": N_("window.body_radii_game"), "catalog": N_("window.body_radii_catalog")}
        for source in install.RADII_SOURCES:
            action = QAction(tr(labels[source]), self)
            action.setCheckable(True)
            action.setChecked(source == saved_radii_source())
            action.triggered.connect(lambda _=False, s=source: self.set_radii_source(s))
            group.addAction(action)
            menu.addAction(action)
            self.radii_actions[source] = action
        menu.aboutToShow.connect(self._radii_tips)

    def _radii_tips(self):
        from hermes.astro.bodies import CATALOG
        from hermes.i18n.fmt import fmt_num
        from hermes.principia import config as principia_cfg
        try:
            cache = principia_cfg.game_cache(principia_cfg.find_config_dir())
        except (OSError, ValueError):
            cache = None
        game = principia_cfg.scan_config_cache(cache).radii.get("Jupiter") if cache is not None else None
        self.radii_actions["game"].setToolTip(
            tr("window.body_radii_game_tip", path=cache, jupiter=fmt_num(game / 1000)) if game
            else tr("window.body_radii_game_none_tip"))
        self.radii_actions["catalog"].setToolTip(
            tr("window.body_radii_catalog_tip", jupiter=fmt_num(CATALOG["jupiter"].radius / 1000)))

    def set_radii_source(self, source):
        """Remembers the source of the body radii; takes effect from the next launch (missions, results and the
        child processes read the radii once)."""
        from hermes.game import install
        from hermes.gui.settings import BODY_RADII, settings
        settings().setValue(BODY_RADII, source)
        if source != install.radii_source():
            QMessageBox.information(self, APP_NAME, tr("window.body_radii_change_restart"))

    def _build_benchmark_menu(self):
        menu = self.menuBar().addMenu(tr("window.benchmark_menu"))
        run = QAction(tr("window.run_benchmark"), self)
        run.triggered.connect(self.jobs.start_benchmark)
        menu.addAction(run)

    def _build_help_menu(self):
        help_menu = self.menuBar().addMenu(tr("window.help_menu"))
        guide = QAction(tr("window.user_guide"), self)
        guide.setShortcut(QKeySequence.HelpContents)
        guide.triggered.connect(lambda: QDesktopServices.openUrl(QUrl(GUIDE_URL)))
        help_menu.addAction(guide)
        about = QAction(tr("window.about"), self)
        about.triggered.connect(self.show_about)
        help_menu.addAction(about)

    def show_about(self):
        """Version, purpose, project page, licence and credits."""
        from PySide6 import __version__ as pyside_version
        import platform
        from hermes import __version__
        text = tr("window.about_text", app=APP_NAME, version=__version__, url=REPO_URL,
                  python=platform.python_version(), qt=pyside_version)
        QMessageBox.about(self, tr("window.about_title", app=APP_NAME), text)

    # --- theme and language: another window with the same state ------------------

    def set_theme(self, name):
        """Settings > Theme: at once, also remembered. Returns the window with the new colours (None: no change)."""
        def choose(theme):
            palette.set_theme(theme)
            apply_colors(QApplication.instance())
        return self._exchange("theme", name, palette.theme(), choose, self.theme_actions)

    def set_language(self, code):
        """Settings > Language: at once, also remembered. Returns the window with the new texts (None: no change)."""
        return self._exchange("language", code, language(), i18n.set_language, self.language_actions)

    def _exchange(self, key, value, current, choose, actions):
        """Changes the setting ``key`` from ``current`` to ``value`` (``choose`` puts it into effect in the process) and
        replaces this window by a new one, which reads the colours and texts anew and goes on with this one's state.
        Not while anything computes: ``actions`` (of the menu, by value) then show the current value again; so too when
        the new window cannot be built: this one stays in use, with a message."""
        from hermes.gui.settings import settings
        if value == current:
            settings().setValue(key, value)      # may still be the default one, never chosen
            return None
        if self.check_busy(tables=True):
            self._check_value(actions, current)
            return None
        field = QApplication.focusWidget()
        if isinstance(field, QAbstractSpinBox):
            field.interpretText()                # a number typed and not confirmed yet
        self.corrections.stop_link()             # one window at a time answers the Talaria mod
        self.setUpdatesEnabled(False)            # it stays as it is until the new one is there
        QApplication.setOverrideCursor(Qt.WaitCursor)
        window = None
        try:
            choose(value)
            window = MainWindow(previous=self)
        except Exception as e:
            traceback.print_exc()                # to the crash log
            error = str(e) or type(e).__name__
            choose(current)
            self._check_value(actions, current)
            self.setUpdatesEnabled(True)
            self.corrections.start_link()
        finally:
            QApplication.restoreOverrideCursor()
        if window is None:
            QMessageBox.warning(self, APP_NAME, tr("window.exchange_failed", error=error))
            return None
        settings().setValue(key, value)
        MainWindow.current = window
        window._show_instead(self)
        return window

    @staticmethod
    def _check_value(actions, value):
        for v, action in actions.items():
            action.setChecked(v == value)

    def _take_over(self, old):
        """The state of ``old``, the window this one replaces (it is only read): the open mission with its changes, the
        loaded run with its recalculation and corrections (the same objects: nothing is loaded or computed again), the
        Progress tab and the logs, the workflow step and the tabs. The settings (collapsed sections, widths ...) are
        read by the parts of the window themselves."""
        self.session = old.session
        self.step = old.step
        self.missions.take_over(old.missions)
        self.corrections.take_over(old.corrections)
        self.nbody.take_over(old.nbody)
        self.progress.take_over(old.progress)
        self.progress_run = old.progress_run
        self.history.take_over(old.history)
        for name in ("view3d", "departure", "flybys", "arrival"):
            getattr(self, name).take_over(getattr(old, name))
        if old.udp is None:
            self.mission_changed()
        else:
            self.run_dir, self.udp, self.traj = old.run_dir, old.udp, old.traj
            self.nbody_result, self.correction = old.nbody_result, old.correction
            self._show_run(correction=old.nbody.current_correction())
            self.flybys.selector.setCurrentIndex(old.flybys.selector.currentIndex())
            self.report_view.keep_choices(old.report_view)
            if self.nbody.shown is old.nbody.shown:
                self.nbody.report.keep_choices(old.nbody.report)
        self.nbody_tabs, self.plan_tabs = old.nbody_tabs, old.plan_tabs
        self.update_workflow()
        self.tabs.setCurrentIndex(old.tabs.currentIndex())
        self.trajectory_tabs.setCurrentIndex(old.trajectory_tabs.currentIndex())

    def _show_instead(self, old):
        """Shown in the place of ``old`` with its sizes (the splitters and the Runs drawer have theirs from the settings);
        then ``old`` is deleted, with its timers, the watcher of the Talaria link and the event filters. It is hidden
        last: without a visible window the application would quit."""
        self.restoreGeometry(old.saveGeometry())
        if not old.isMaximized() and not old.isFullScreen():
            self.setGeometry(old.geometry())     # as it is: restoreGeometry fits it to the screen
        if old.isVisible():
            self.show()
            self.resizeDocks([self.config_dock], [old.config_dock.width()], Qt.Horizontal)
            if not old.runs_drawer.isHidden():
                self.runs_drawer.open_drawer()
        old.corrections.forget_requests()
        old.runs_drawer.close_drawer()
        old.hide()
        old.deleteLater()
        QTimer.singleShot(0, gc.collect)     # after that: its Python objects, here and not in a computation's thread

    def choose_work_dir(self, path=None):
        """Work folder (new missions, the list of missions, planet positions, logs, numba cache): saved in the
        settings and used at once, not while anything computes. Nothing is moved: the open mission is closed, after
        the question about its unsaved changes (saved in the previous folder), and the window is as after Mission > New.
        The KSP folder changes to the one the new folder remembers, if any; otherwise it stays and is written there.
        path - the folder without asking (tests)."""
        from hermes import crash_log
        from hermes.game import install
        from hermes.gui.settings import WORK_DIR, remember_ksp_dir, settings, work_folder_ksp_dir
        if self.check_busy(tables=True):
            return
        current = runtime_env.home()
        if path is None:
            path = QFileDialog.getExistingDirectory(self, tr("window.work_folder"), str(current))
            if not path:
                return
        new = Path(path).expanduser().resolve()
        if new == current.resolve():
            settings().setValue(WORK_DIR, str(new))      # may still be the default one, never chosen
            return
        if self.check_busy(tables=True):       # a request of the Talaria mod may have started one meanwhile
            return

        def refused(error):
            QMessageBox.warning(self, APP_NAME, tr("window.work_folder_failed", path=new, error=error, current=current))
        try:
            runtime_env.check_home(new)
        except OSError as e:
            refused(e)
            return
        if not self.missions.confirm_unsaved() or self.check_busy(tables=True):     # during the question, as above
            return
        try:
            crash_log.move_to(new)
        except OSError as e:
            refused(e)
            return
        runtime_env.set_home(new)
        settings().setValue(WORK_DIR, str(new))
        self.session.missions_root = mission_store.app_missions_root()
        self.work_dir_action.setToolTip(tr("window.work_folder_tooltip", path=new))
        closed = self.mission.dir
        self.missions.new_mission()
        self.missions.save_last()        # the next start does not open the closed mission, however this session ends
        ksp = ksp_error = not_saved = None
        try:
            ksp = work_folder_ksp_dir(new)
            if ksp is None:
                if install.ksp_dir() is not None and install.is_install(install.ksp_dir()):
                    not_saved = remember_ksp_dir(install.ksp_dir())
            elif ksp != install.ksp_dir():
                self.nbody.check_ksp_dir(ksp)
                self.nbody.set_ksp_dir(ksp)        # an error of writing does not matter: the file names it already
        except (OSError, ValueError) as e:         # the KSP folder in use and the file stay
            ksp_error = e if ksp is None else f"{ksp}: {e}"
        text = tr("window.work_folder_changed", path=new, current=current,
                  ksp=install.ksp_dir() or tr("window.no_ksp_folder"))
        if ksp_error is not None:
            text += "\n\n" + tr("window.work_folder_ksp_refused", error=ksp_error)
        if not_saved is not None:
            text += "\n\n" + tr("view.ksp_folder_not_saved", error=not_saved)
        if closed is not None:
            text += "\n\n" + tr("window.work_folder_mission_closed", path=closed)
        QMessageBox.information(self, APP_NAME, text)

    # --- mission (operations: ``missions``) ------------------------------------

    @property
    def missions_root(self):
        """Folder of new missions and of the list of missions (the open mission may be in another one)."""
        return self.session.missions_root

    @property
    def mission(self):
        return self.session.mission

    @property
    def mission_path(self):
        """Mission file (mission.json in the mission folder) or None if the mission is not saved yet."""
        return self.session.path

    def mission_dir(self):
        """Mission folder (with the mission file and results) or None if the mission is not saved yet."""
        return self.session.dir

    def update_history_dir(self):
        self.history.set_dir(self.mission.dir, self.mission.current, self.run_dir)

    def set_title(self):
        name = self.form.get_config().name
        variant = f" / {self.mission.variant().name}" if len(self.mission.variants) > 1 else ""
        where = f"  [{self.mission.dir}]" if self.mission.dir else ""
        from hermes import __version__
        self.setWindowTitle(f"{APP_NAME} {__version__} — {name}{variant}{where}")

    def mission_changed(self):
        """Another mission or variant is open: no result shown until one is loaded."""
        self.clear_results(tr("common.no_trajectory"), view3d_text=tr("window.no_trajectory_run_optimization_f5"),
                           nbody_text=tr("window.no_result_mission"))
        self.update_history_dir()
        self.set_title()

    def _ksp_dir_changed(self):
        """The KSP folder changed: the form offers the bodies of its planet pack, the version of its Principia library is
        checked and the Talaria link folder inside it is watched. The link is on again last: a request that already waits
        there starts a computation at once, which needs the choice of the library."""
        linked = self.corrections.talaria.enabled
        self.corrections.set_link(False)
        try:
            self.form.refresh_bodies()
            principia_version.check(self)
        finally:
            if linked:
                self.corrections.set_link(True)

    def finish_renaming(self):
        """A mission or variant name being edited is confirmed (before a computation takes and locks the settings)."""
        for pen in (self.mission_pen, self.variant_pen):
            pen.finish()

    def set_form_enabled(self, enabled):
        """Form and variant selection (cannot be changed while a variant is being computed)."""
        self.form.set_enabled(enabled)
        for w in (self.btn_mission_load, self.btn_mission_save, self.variant_box, self.btn_variant_new):
            w.setEnabled(enabled)
        self.btn_variant_delete.setEnabled(enabled and len(self.mission.variants) > 1)

    def show_run_settings(self, run_dir):
        """Settings the result was computed with, next to the current form settings."""
        try:
            data, cfg = run_store.load_result(run_dir)
        except (OSError, ValueError, KeyError) as e:
            QMessageBox.warning(self, APP_NAME, tr("window.failed_load_result_from_path", path=run_dir,
                                                   error=e))
            return
        mission = mission_store.saved_mission(run_store.run_mission_dir(run_dir))
        variant = mission.variant(run_store.run_variant(data)) if mission else None
        label = f"{Path(run_dir).name}" + (f"  [{variant.name}]" if variant else "")
        columns = [(label, cfg), (tr("window.current_name", name=self.mission.variant().name), self.form.get_config())]
        SettingsDialog(self, tr("common.result_settings"), columns).exec()

    # --- results ---------------------------------------------------------------

    def load_latest(self):
        run_dir = self.session.latest_run()
        if run_dir is None:
            QMessageBox.information(self, APP_NAME, tr("window.no_saved_results_path",
                                                       path=self.mission_dir() or self.missions_root))
            return
        self.load_run(run_dir)

    def load_run_dialog(self):
        start = run_store.runs_dir(self.mission.dir) if self.mission.dir else self.missions_root
        path = QFileDialog.getExistingDirectory(self, tr("window.result_folder"), str(start))
        if path:
            self.load_run(Path(path))

    def _adopt_run_mission(self, run_dir, data):
        """The result belongs to the mission in the folder: that mission becomes the open one and the result's
        variant the current one. Returns True if the mission or variant changed (the form must then be reset)."""
        changed = self.session.adopt_run(run_dir, data, self.form.get_config)
        if changed is None:
            return False
        self.missions.refresh_variants()
        return changed

    def load_run(self, run_dir, set_form=True):
        """Loads a result. set_form=False: the form keeps the variant's settings (e.g. after opening a mission),
        otherwise it gets the settings the result was computed with."""
        run_dir = Path(run_dir)
        try:
            data, cfg = run_store.load_result(run_dir)
            udp = Mga1dsm(cfg, self.nbody.principia_dir())
            if not udp.ephemerides_ready():
                # Principia planet tables to compute first (tens of seconds): in the background, then loaded again.
                self.jobs.load_when_ready(udp, run_dir, set_form)
                return
            self.jobs.cancel_load()
            traj = udp.trajectory(data["x"])
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, tr("window.failed_load_result_from_path", path=run_dir,
                                                   error=e))
            return
        switched = self._adopt_run_mission(run_dir, data)
        if run_dir != self.run_dir:
            self.nbody_tabs = False
        if set_form:
            form_cfg = copy.deepcopy(cfg)
            if self.mission.dir is not None:
                # The open mission keeps its name: it may have changed after the computation, and a result from a folder
                # without a mission belongs to none.
                form_cfg.name = self.mission.config.name
            self.form.set_config(form_cfg)
        elif switched:
            self.form.set_config(copy.deepcopy(self.mission.config))
        self.run_dir = run_dir
        self.udp, self.traj = udp, traj
        run_store.keep_conic_dv(run_dir, udp, traj)
        self.nbody_result, self.correction = nbody_store.load_nbody(run_dir), None
        self._restore_progress(run_dir)
        self._show_run(data)
        self.statusBar().showMessage(tr("window.result_name_dv_dv_km", name=run_dir.name,
                                        dv=traj.total_dv / 1000))

    def _show_run(self, data=None, correction=None):
        """The loaded run (``run_dir``, ``udp``, ``traj``, ``nbody_result``) in the views, the reports and the lists.
        ``data``: its result file's; ``correction``: the file selected in the Corrections list (``self.correction``)."""
        self.run_label = None
        self.nbody.manual_bodies = list(self.udp.names)
        self.nbody.set_corrections(self.run_dir, current=correction)
        if self.nbody_result is not None:
            self.nbody.show_result(self.udp, self.traj, self.nbody_result)
        else:
            self.nbody.clear(tr("common.no_n_body_recalculation_result"))
        self.show_views()
        self.report_view.show_plan(build_plan(self.udp, self.traj))
        self.update_history_dir()
        self.run_label = self._run_label(self.run_dir, data or {})    # after the Runs list has numbered the runs
        self.update_workflow()
        self.set_title()

    def _restore_progress(self, run_dir):
        """Saved progress and logs of the result in the Progress tab - not during computations
        (they then show the current run) and not when they already show this result (e.g. after its computation
        ends)."""
        if self.tasks.busy or run_dir == self.progress_run:
            return
        self.progress_run = run_dir
        self.progress.restore(run_dir)
        lines = run_store.read_log(run_dir / run_store.NBODY_FILES["log"])
        corrections = run_store.read_log(run_dir / run_store.CORRECTION_LOG)
        self.nbody.log.setPlainText("\n".join(lines + ([""] if lines and corrections else []) + corrections))

    def _run_label(self, run_dir, data):
        """The run as the Runs list shows it: its ID ("<variant> - <number>") and date; the folder name when it has no
        number or belongs to another mission."""
        with contextlib.suppress(OSError, ValueError):
            data = run_store.read_result(run_dir)      # with the number the Runs list may have just given it
        number = run_store.run_number(data)
        variant = (self.mission.variant(run_store.run_variant(data))
                   if self.mission.dir == run_store.run_mission_dir(run_dir) else None)
        if number is None or variant is None:
            return run_dir.name
        created = run_store.run_created(run_dir, data).strftime("%Y-%m-%d %H:%M")
        return f"{run_store.run_label(variant.name, number)}, {created}"

    # --- workflow step: what the result area shows --------------------------------------

    def flight_result(self):
        """N-body result of the Flight step: the correction selected in the Corrections list or the recalculation."""
        return self.correction if self.correction is not None else self.nbody_result

    def view_result(self):
        """N-body result for the plots and the n-body report: in the Flight step the entry selected in the
        Corrections list, otherwise the recalculation (also the n-body flight drawn over the conic plan)."""
        return self.flight_result() if self.shown_step is WorkflowStep.FLIGHT else self.nbody_result

    def show_views(self):
        """Plots of the loaded result from the selected workflow step (patched-conics or n-body model); the Flight
        step shows the correction selected in the Corrections list (with the flown part from the recomputation).
        The method records in ``drawn_result`` what the plots show, for the caption."""
        from hermes.report.nbody_scene import build_scene, with_history
        # The N-body step is available without a recalculation too: its page has the button to start one.
        self.show_step(self.step)
        source = self.view_result()
        udp, traj, result = self.udp, self.traj, source
        scene = None
        try:
            result = None if result is None else with_history(result, self.nbody_result)
        except ValueError as e:
            self.statusBar().showMessage(tr("window.failed_build_n_body_view", error=e))
            if self.shown_step is not WorkflowStep.FLIGHT:
                # Leaving Flight here would make its panel (Corrections list, Delete) unreachable for good:
                # there the step stays and the views draw the conic plan.
                self.show_step(WorkflowStep.PLAN)
            result = None
        if result is not None and self.shows_nbody():
            try:
                scene = build_scene(udp, traj, result)
            except Exception as e:
                self.statusBar().showMessage(tr("window.failed_build_n_body_view", error=e))
                # as above: Flight stays, the views draw the conic plan
                if self.shown_step is not WorkflowStep.FLIGHT:
                    self.show_step(WorkflowStep.PLAN)
        self.view3d.show_trajectory(udp, traj, result, scene, probe_name=self.form.probe_name.text())
        self.legs.show_trajectory(udp, traj, scene)
        self.departure.show_trajectory(udp, traj, scene)
        self.flybys.show_trajectory(udp, traj, scene)
        self.arrival.show_trajectory(udp, traj, scene)
        self.drawn_result = source if scene is not None else None
        self._update_caption()

    def _update_report_source(self):
        """The Report tab shows the report of the shown step's model: in the n-body steps the n-body page with the
        step's result."""
        nbody = self.shows_nbody()
        if nbody:
            self._show_nbody_report()
        self.report_pages.setCurrentWidget(self.nbody if nbody else self.report_view)

    def _show_nbody_report(self):
        """The n-body page shows the result of the shown step (``view_result``); a message it shows instead (e.g. a
        recalculation in progress) stays until there is a result."""
        result = self.view_result()
        if self.udp is None or result is self.nbody.shown:
            return
        if result is not None:
            self.nbody.show_result(self.udp, self.traj, result)
        else:
            self.nbody.clear(tr("common.no_n_body_recalculation_result"))

    def shown_report(self):
        """The report shown in the Report tab (conic or n-body)."""
        return self.nbody.report if self.report_pages.currentWidget() is self.nbody else self.report_view

    def shows_nbody(self):
        """The result area shows the n-body flight (the N-body or Flight step), not the conic plan."""
        return self.shown_step in (WorkflowStep.NBODY, WorkflowStep.FLIGHT)

    def flight_available(self):
        """The Flight step can be chosen: the loaded run has an n-body recalculation or saved corrections, or a
        correction is being computed."""
        return ((self.udp is not None and (self.nbody_result is not None or bool(self.nbody.correction_paths())))
                or self.runs.correcting)

    def show_step(self, step):
        """Step shown by the workflow bar and the result area, without changing the user's choice (``self.step``):
        N-body instead of Flight when the run has nothing for it. The N-body step is always available (without a
        plan its page says to compute one first). During the n-body recalculation the N-body step stays shown (the
        Progress tab then shows the n-body progress); so does the Flight step during a correction."""
        if (self.runs.nbody_running or self.runs.correcting) and step is WorkflowStep.PLAN:
            step = self.step
        flight_enabled = self.flight_available()
        if step is WorkflowStep.FLIGHT and not flight_enabled:
            step = WorkflowStep.NBODY
        self.workflow.set_enabled(WorkflowStep.FLIGHT, flight_enabled, tr("workflow.flight_needs_nbody"))
        self._set_shown_step(step)
        self.update_workflow()

    def select_step(self, step):
        """Step chosen by the user (a pill, or a computation that starts): remembered between
        loads; the result area follows it. Choosing the N-body step again brings back its page when the run has no
        recalculation."""
        changed = step is not self.shown_step     # (a clicked pill is already checked)
        self.step = step
        self.nbody_tabs = self.plan_tabs = False
        if not changed:
            self.update_workflow()
            return
        self._set_shown_step(step)
        if self.udp is not None:
            self.show_views()
        else:
            self.update_workflow()

    def _set_shown_step(self, step):
        """The bar, the left panel, the Progress tab and the Report tab show ``step``."""
        self.workflow.select(step)
        self.shown_step = step
        self.step_panels.setCurrentWidget(self._step_panels[step])
        self.progress.show_model(self.shows_nbody())
        self._update_report_source()

    def update_workflow(self):
        """States of the workflow steps, the result area (the tabs, or the page of the step: Plan without a run,
        N-body without a plan, or with a run that has no recalculation while none is running), the N-body step's
        Recalculate button (locked without a plan) and the caption in the corner of the tabs."""
        plan, nbody, flight = WorkflowStep.PLAN, WorkflowStep.NBODY, WorkflowStep.FLIGHT
        if self.runs.optimizing:
            self.workflow.set_state(plan, tr("workflow.computing"))
        elif self.traj is None:
            self.workflow.set_state(plan, tr("workflow.not_computed"))
        else:
            # Δv as the status bar shows it
            self.workflow.set_state(plan, tr("workflow.dv", dv=self.traj.total_dv / 1000), done=True)
        if self.runs.nbody_running:
            self.workflow.set_state(nbody, tr("workflow.computing"))
        elif self.nbody_result is not None:
            self.workflow.set_state(nbody, tr("workflow.dv", dv=self.nbody_result.total_dv / 1000), done=True)
        else:
            self.workflow.set_state(nbody, tr("workflow.not_computed"))
        count = len(self.nbody.correction_paths()) if self.udp is not None else 0
        if self.runs.correcting:
            self.workflow.set_state(flight, tr("workflow.computing"))
        else:
            text = (tr("workflow.no_corrections") if not count else tr("workflow.one_correction") if count == 1
                    else tr("workflow.corrections", n=count))
            self.workflow.set_state(flight, text, done=bool(count))
        nbody_no_plan = self.shown_step is WorkflowStep.NBODY and self.udp is None and not self.runs.nbody_busy
        nbody_empty = (self.shown_step is WorkflowStep.NBODY and self.udp is not None and self.nbody_result is None
                       and not self.runs.nbody_busy and not self.nbody_tabs)
        plan_empty = (self.shown_step is WorkflowStep.PLAN and self.udp is None and not self.tasks.busy
                      and not self.plan_tabs)
        self.result_area.setCurrentWidget(self.nbody_no_plan if nbody_no_plan else self.nbody_empty if nbody_empty
                                          else self.plan_empty if plan_empty else self.tabs)
        self._update_empty_pages()
        self.btn_empty_run.setEnabled(not self.tasks.busy)
        self.nbody.set_has_plan(self.udp is not None)
        self._update_caption()

    def _update_empty_pages(self):
        """Hints of the empty pages that depend on the runs list: the run with a recalculation the N-body page points
        at and the number of saved runs on the Plan page."""
        nbody_empty = self.result_area.currentWidget() is self.nbody_empty
        self.previous_recalculation = self._previous_recalculation() if nbody_empty else None
        if self.previous_recalculation is not None:
            self.nbody_previous.setText(tr("workflow.nbody_previous",
                                           run=self._run_label(self.previous_recalculation, {})))
        self.nbody_previous.setVisible(self.previous_recalculation is not None)
        self.btn_nbody_previous.setVisible(self.previous_recalculation is not None)
        runs = self.history.table.rowCount()
        self.plan_empty_runs.setText(tr("workflow.plan_empty_runs", n=runs))
        self.plan_empty_runs.setVisible(runs > 0)
        self.btn_plan_empty_runs.setVisible(runs > 0)

    def refresh_run_label(self):
        """The Runs button and the panel lines after the variant of the loaded run was renamed."""
        if self.run_dir is not None:
            self.run_label = self._run_label(self.run_dir, {})
            self._update_caption()

    def _update_caption(self):
        """Caption in the corner of the result tabs: the model chip, what the tabs show (nothing without a run) and
        the run named by the Runs button; the line of the N-body panel saying what the recalculation starts from; the
        line of the Flight panel and the tooltip of Send to KSP saying what it writes."""
        from hermes.report.labels import correction_text
        run = self.run_label or (self.run_dir.name if self.run_dir is not None else "")
        entry = self.nbody.current_entry()
        if self.udp is None or self.flight_result() is None:
            send_what = tr("view.flight_send_nothing")
        elif self.correction is not None and entry is not None:
            send_what = tr("view.flight_send_correction", correction=correction_text(entry))
        else:
            send_what = tr("view.flight_send_recalculation")
        self.send_what.setText(send_what)
        self.nbody.set_send_what(send_what)
        no_plan = self.traj is None
        if self.starts_from.property("missing") != no_plan:      # highlighted while there is nothing to start from
            self.starts_from.setProperty("missing", no_plan)
            self.starts_from.style().unpolish(self.starts_from)
            self.starts_from.style().polish(self.starts_from)
        if no_plan:
            self.starts_from.setText(tr("workflow.starts_from_none"))
        elif self.nbody.warm_start.isEnabled() and self.nbody.warm_start.isChecked():
            self.starts_from.setText(tr("workflow.starts_from_previous", run=run))   # see RunsController.start_nbody
        else:       # the run as the Runs button names it, its Δv as the Plan pill shows it
            self.starts_from.setText(tr("workflow.starts_from", run=self.run_label or self.run_dir.name,
                                        dv=self.traj.total_dv / 1000))
        shown = self.udp is not None and self.run_label is not None
        self.model_chip.setVisible(shown)
        self.result_caption.setVisible(shown)
        self.caption_run = self.run_label if shown else None
        tip = tr("window.runs_tip")
        self.btn_runs.setToolTip(f"{self.caption_run}\n{tip}" if shown else tip)     # the name may be elided
        if not shown:
            self._fit_caption()
            return
        # N-body only when the plots drew it (show_views): a result that could not be drawn leaves them conic.
        result = self.view_result() if self.shows_nbody() else None
        if result is not self.drawn_result:
            result = None
        nbody = result is not None
        self.model_chip.setText(tr("workflow.chip_nbody") if nbody else tr("workflow.chip_conic"))
        self.model_chip.setProperty("nbody", nbody)
        self.model_chip.style().unpolish(self.model_chip)
        self.model_chip.style().polish(self.model_chip)
        if not nbody:
            text = tr("workflow.caption_plan")
        elif result is self.correction and entry is not None:
            text = correction_text(entry)
        else:
            text = tr("workflow.caption_nbody")
        self.result_caption.setProperty("full", text)
        self.result_caption.setToolTip(text)
        self.model_chip.setToolTip(text)     # also when the caption has no room
        self._fit_caption()

    def _fit_caption(self):
        """The texts in the row of the result tabs get the room the tab bar leaves (they keep their full width when it
        is enough): first the caption is elided, down to nothing, then the run on the Runs button, down to the button's
        text without a run; the full texts are in the tooltips."""
        label, button, run = self.result_caption, self.btn_runs, self.caption_run
        page, count = self.result_area.currentWidget(), self.history.table.rowCount()
        metrics = button.fontMetrics()

        def button_text(name):
            # (& in a name would mark a shortcut key)
            return tr("window.runs_button_run", run=name.replace("&", "&&"), n=count)

        def button_width(text):
            frame = button.sizeHint().width() - metrics.size(Qt.TextShowMnemonic, button.text()).width()
            return frame + metrics.size(Qt.TextShowMnemonic, text).width()

        layout = page.runs_row.layout()
        margins = layout.contentsMargins()
        room = page.width() - margins.left() - margins.right() - 16
        if page is self.tabs:
            room -= self.tab_bar.sizeHint().width() + self.model_chip.sizeHint().width() + 2 * layout.spacing()
        text = tr("window.runs_button", n=count)
        if run is not None:
            room -= button_width(button_text(run))          # left for the caption
            if room >= 0:
                text = button_text(run)
            else:
                run_room = metrics.horizontalAdvance(run) + room
                if run_room >= self.MIN_ELIDED:
                    text = button_text(metrics.elidedText(run, Qt.ElideRight, run_room))
            full = label.property("full") or ""
            caption = label.fontMetrics().elidedText(full, Qt.ElideRight, room) if room >= self.MIN_ELIDED else ""
            if caption != label.text():
                label.setText(caption)
        if text != button.text():
            button.setText(text)

    MIN_ELIDED = 60         # [px] a shortened text of the row of the result tabs narrower than this is left out

    def eventFilter(self, watched, event):
        if watched is self.config_dock:
            if event.type() in (QEvent.Resize, QEvent.Move, QEvent.Show):
                QTimer.singleShot(0, self, self._align_workflow)     # once the result area has its new place too
        elif event.type() == QEvent.Resize and watched is self.result_area.currentWidget():
            self._fit_caption()
        return super().eventFilter(watched, event)

    def _dock_separator(self):
        """Area between the left panel and the result area by which the panel's width is dragged: the main window's own,
        no widget there."""
        panel, area = self.config_dock.geometry(), self.centralWidget().geometry()
        return QRect(QPoint(panel.right() + 1, panel.top()), QPoint(area.left() - 1, panel.bottom()))

    def mouseDoubleClickEvent(self, event):
        """A double click on the left panel's separator: the default width, which is the panel's minimum (it starts with
        it, and the workflow bar is lined up with it)."""
        if event.button() == Qt.LeftButton and self._dock_separator().contains(event.position().toPoint()):
            self.resizeDocks([self.config_dock], [self.config_dock.minimumSizeHint().width()], Qt.Horizontal)
            return
        super().mouseDoubleClickEvent(event)

    def _align_workflow(self):
        """The workflow bar lined up with the window below it as it is at the left panel's minimum width: the mission
        group ends where the panel then ends, the first pill starts a little right of the result area's left edge
        then (WorkflowBar.PILL_INDENT; from the widgets' geometry, so the margins and the panel's separator count). A
        wider panel leaves the bar as it is."""
        dock, area = self.config_dock, getattr(self, "result_area", None)
        if area is None or not (dock.isVisible() and area.isVisible()) or dock.isFloating():
            return
        excess = dock.width() - dock.minimumSizeHint().width()       # the user's widening of the panel
        bar = self.workflow
        group_right = bar.mapFrom(self, QPoint(dock.geometry().right() + 1 - excess, 0)).x()
        pills_left = bar.mapFrom(self, QPoint(area.geometry().left() - excess, 0)).x()
        bar.align(group_right, pills_left)

    def _resume_requested(self, next_only):
        """Recomputation from the in-game state started in the Flight panel (``start_resume`` selects the Flight
        step, which shows its result)."""
        self.corrections.start_resume(next_only=next_only)

    def _copy_vessel_to_form(self):
        """Mass, engine and RCS of the vessel read from the game into the "Vehicle and burns" section of the form (after a
        confirmation listing the changes). The section is in the N-body step's panel, hidden in the Flight step: it is
        left as it is, the status bar says where the values went."""
        ms = self.nbody.measured
        if ms is None or self.check_busy():
            return
        values = ms.vessel_config()
        changes = self.form.value_changes(values)
        if not changes:
            QMessageBox.information(self, APP_NAME, tr("window.vessel_form_unchanged"))
            return
        lines = [tr("window.vessel_form_change", label=label, old=old, new=new) for label, old, new in changes]
        notes = [tr("window.vessel_form_mass_note")] if "spacecraft_mass_kg" in values else []
        if "engine_thrust_n" not in values or "rcs_thrust_n" not in values:
            notes.append(tr("window.vessel_form_missing"))
        if not self.form.nbody_burns.isChecked():
            notes.append(tr("window.vessel_form_impulse_note"))
        elif "rcs_thrust_n" in values and not self.form.rcs_enabled.isChecked():
            notes.append(tr("window.vessel_form_rcs_off_note"))
        text = tr("window.vessel_form_question", changes="\n".join(lines))
        if QMessageBox.question(self, APP_NAME, "\n\n".join([text, *notes])) != QMessageBox.Yes:
            return
        self.form.set_values(values)
        self.statusBar().showMessage(tr("window.vessel_form_copied"))

    def show_correction(self, path):
        """Entry selected in the Corrections list: a correction from a file or (path None) the n-body recomputation.
        The Flight step shows it (n-body report and plots); the other steps keep showing theirs."""
        if self.udp is None:
            return
        if path is None:
            self.correction = None
        else:
            result = nbody_store.load_correction(path)
            if result is None:
                self.nbody.write(tr("window.cannot_load_correction_path", path=path))
                # Back to the recalculation; deferred: the call comes from the table's mouse press.
                QTimer.singleShot(0, lambda: self.nbody.select_correction(None))
                return
            self.correction = result
        self.show_views()

    def confirm_delete(self, text):
        box = QMessageBox(QMessageBox.Warning, APP_NAME, text, QMessageBox.Yes | QMessageBox.Cancel, self)
        box.button(QMessageBox.Yes).setText(tr("window.delete"))
        box.button(QMessageBox.Cancel).setText(tr("window.cancel"))
        box.setDefaultButton(QMessageBox.Cancel)
        return box.exec() == QMessageBox.Yes

    def clear_results(self, text, view3d_text=None, nbody_text=None):
        """No result shown: the plots and the n-body page show ``text`` (the 3D view and the n-body page their own
        texts, if given). The chosen step stays (Flight shows N-body, whose page says to compute the plan first)."""
        self.run_dir = None
        self.view3d.clear(view3d_text or text)
        for view in (self.legs, self.departure, self.flybys, self.arrival):
            view.clear(text)
        self.nbody.clear(nbody_text or text)
        self.nbody.set_corrections(None)
        self.udp = self.traj = self.nbody_result = self.correction = self.run_label = None
        self.plan_tabs = False
        self.show_step(self.step)
        self.report_view.show_text()

    def delete_run(self, run_dir):
        run_dir = Path(run_dir)
        if self.tasks.busy:
            QMessageBox.information(self, APP_NAME, tr("window.results_cannot_deleted_during"))
            return
        try:
            dv = run_store.read_result(run_dir)["total_dv_m_s"]
            dv = f"Δv = {dv / 1000:.3f} km/s"   # i18n: ok
        except (OSError, ValueError, KeyError):
            dv = tr("window.dv_unknown")
        if not self.confirm_delete(tr("window.delete_result_name_dv_folder", name=run_dir.name,
                                       dv=dv)):
            return
        run_store.delete_run(run_dir)
        if self.run_dir == run_dir:
            self.clear_results(tr("window.result_deleted"))
        self.history.refresh()
        self.statusBar().showMessage(tr("window.deleted_result_name", name=run_dir.name), 5000)

    def delete_all_runs(self):
        if self.tasks.busy:
            QMessageBox.information(self, APP_NAME, tr("window.results_cannot_deleted_during"))
            return
        mission_dir, variant = self.mission_dir(), self.mission.variant()
        count = len(run_store.saved_runs(mission_dir, variant.id)) if mission_dir else 0
        if count == 0:
            QMessageBox.information(self, APP_NAME, tr("window.no_saved_results_path",
                                                       path=mission_dir or self.missions_root))
            return
        if not self.confirm_delete(tr("window.delete_all_results_variant_variant",
                                       variant=variant.name, name=self.form.get_config().name, n=count,
                                       path=run_store.runs_dir(mission_dir))):
            return
        run_store.delete_all_runs(mission_dir, variant.id)
        self.clear_results(tr("window.result_deleted"))
        self.history.refresh()
        self.statusBar().showMessage(tr("window.deleted_n_results_variant", n=count), 5000)

    def open_run_folder(self):
        self._open_folder(self.run_dir or self.mission_dir() or self.missions_root)

    def _open_folder(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # --- computations (controllers: runs, corrections, jobs) ------------------------

    def check_busy(self, tables=False):
        """A computation is running: tells the user and returns True. ``tables``: also while the planet tables of a
        result being loaded are prepared, outside the task runner - for a setting that changes what everything works
        with."""
        if self.tasks.busy or (tables and self.jobs.ephemerides is not None):
            QMessageBox.information(self, APP_NAME, tr("window.computation_running_wait_finish_or"))
            return True
        return False

    def closeEvent(self, event):
        if self.tasks.busy:
            answer = QMessageBox.question(self, APP_NAME, tr("window.computation_running_interrupt_close"))
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.tasks.abort(15000)
        self.finish_renaming()
        self.missions.save_last()
        self.jobs.stop_ephemerides(15000)
        event.accept()
