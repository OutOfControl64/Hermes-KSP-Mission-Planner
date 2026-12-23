"""Mission configuration panel: edits a MissionConfig. Its parts: the generic widgets (``form_widgets``), the body
sequence table (``sequence_table``) and the fields bound to the configuration (``form_fields``)."""

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from hermes.astro import bodies
from hermes.astro.osculating import period
from hermes.gui.form_fields import FIELDS, config_value, read_field, write_field
from hermes.gui.form_widgets import (CollapsibleSection, ToleranceSpin, choice_combo, date_field, dspin, header_field,
                                     hint, multiple_shooting_button, range_row, spin, warm_start_button,
                                     with_hint)
from hermes.gui.name_pen import NameField
from hermes.gui.sequence_table import SequenceTable
from hermes.gui.theme import compact
from hermes.gui.toggle import ToggleButton
from hermes.i18n.fmt import fmt_duration, fmt_num
from hermes.i18n import tr
from hermes.mission.config import (BURN_DIRECTIONS, ESCAPE_ENGINES, RCS_MANEUVERS, SIMULATION_DEFAULTS,
                                   TARGET_TYPES, MissionConfig, OptimizerSettings)


class MissionForm(QScrollArea):
    """Mission form. get_config()/set_config() convert it to and from a MissionConfig. The form owns every field but
    shows them on two pages: this scroll area holds the sections of the Plan step, ``nbody_page`` those of the N-body
    step; the mission name, the Reset button of the simulation settings and the run option ``warm_start`` are on neither
    page: the main window places the pages in the left panels of the workflow steps and the others in the workflow
    bar."""

    changed = Signal()

    PLAN_SECTIONS = ("sequence", "launch", "target", "conic", "optimizer")
    NBODY_SECTIONS = ("vehicle", "tcm", "model")
    COLLAPSED = ("optimizer", "model")      # collapsed until the user expands them (the former Advanced settings)

    def __init__(self):
        super().__init__()
        self.nbody_page = QScrollArea()
        self.sections = {}
        self._locked = False        # by a computation (set_enabled)
        self._headers = {}          # section key -> widget next to the section's title (set by its _build_ method)
        self._header_fields = []    # the labelled spin boxes of the headers (aligned by _align_headers)
        # Mission name: outside the form (the main window shows it above the variant, with Load and Save, and adds the
        # pen that edits it).
        self.name = NameField()
        self.name.textChanged.connect(self.changed)
        self._build_warm_start()
        self._inners = []
        for page, keys in ((self, self.PLAN_SECTIONS), (self.nbody_page, self.NBODY_SECTIONS)):
            page.setWidgetResizable(True)
            # Horizontal scrollbar only as a fallback (e.g. a different system font) - the panel is content-wide.
            page.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            inner = QWidget()
            layout = QVBoxLayout(inner)
            layout.setSpacing(10)
            page.setWidget(inner)
            for key in keys:
                box = getattr(self, f"_build_{key}")()
                self.sections[key] = CollapsibleSection(box, key, header=self._headers.get(key),
                                                        expanded=key not in self.COLLAPSED)
                layout.addWidget(self.sections[key])
            layout.addStretch(1)
            self._inners.append(inner)
        self._build_reset()
        self._align_headers()
        self._fit_table_width()

        # Both pages should be at least as wide as the wider content (all rows shown) so that no sideways scrolling
        # is needed and the two step panels are equally wide. Texts set later (e.g. thread count) must wrap.
        width = (max(inner.minimumSizeHint().width() for inner in self._inners)
                 + self.verticalScrollBar().sizeHint().width() + 4)
        for page in (self, self.nbody_page):
            page.setMinimumWidth(width)
        # Rows of the other target types and of unused engine settings hidden only after that.
        self._update_target_rows()
        self._update_finite_widgets()
        # Collapsed sections only after the width is taken from the whole content.
        for section in self.sections.values():
            section.restore()
        signals = {QLineEdit: "textChanged", QCheckBox: "toggled", ToggleButton: "toggled", QComboBox: "currentIndexChanged",
                   QDateEdit: "dateChanged", QSpinBox: "valueChanged", QDoubleSpinBox: "valueChanged"}
        for inner in self._inners:
            for widget_type, signal in signals.items():
                for w in inner.findChildren(widget_type):
                    if w.parent() is not self.table.viewport():  # the table has its own connections
                        getattr(w, signal).connect(self.changed)
        self.warm_start.toggled.connect(self.changed)       # outside the pages (the workflow bar): not found above
        for name in SIMULATION_DEFAULTS:
            widget = self._widget(FIELDS[name][0])
            (widget.toggled if isinstance(widget, ToggleButton) else widget.currentIndexChanged).connect(
                self._update_reset)
        self.changed.connect(self._update_threads_info)
        self.changed.connect(self._update_launch_dv)
        self.changed.connect(self._update_target_orbit)
        self._update_threads_info()
        self._update_launch_dv()
        self._update_target_orbit()

    def _build_warm_start(self):
        """Option of the optimization, shown by the main window on the Plan step's pill, not on the pages: "start
        from the previous result" (not a mission setting)."""
        self.warm_start = warm_start_button(tr("form.warm_start_conic_tip"), tr("form.warm_start_conic_on"),
                                            tr("form.warm_start_conic_off"))
        self.warm_start.setChecked(True)

    # --- form sections ---------------------------------------------------------

    def _build_sequence(self):
        box = QGroupBox(tr("form.body_sequence_flight_times"))
        v = QVBoxLayout(box)
        self.table = SequenceTable()
        self.table.changed.connect(self.changed)
        v.addWidget(self.table)
        buttons = QHBoxLayout()
        for text, slot in [(tr("form.add"), self.table.add_row), (tr("form.remove"), self.table.remove_row),
                           ("↑", lambda: self.table.move_row(-1)), ("↓", lambda: self.table.move_row(1))]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        v.addLayout(buttons)
        # Lambert arcs of every leg; a k:n resonance needs at least k revolutions (MissionConfig.validate).
        revs = QFormLayout()
        self.max_revs = spin(0, 10)
        self.max_revs.setToolTip(tr("form.maximum_number_full_revolutions_around"))
        revs.addRow(tr("form.max_revolutions"), self.max_revs)
        v.addLayout(revs)
        return box

    def _build_launch(self):
        box = QGroupBox(tr("common.launch"))
        form = QFormLayout(box)
        self.launch_from, self.launch_to = date_field("T00:00:00"), date_field("T23:59:59")
        form.addRow(tr("form.launch_window"), range_row(self.launch_from, self.launch_to))
        self.vinf_min = dspin(0, 30, 0.1, 2, " km/s")
        self.vinf_max = dspin(0, 30, 0.1, 2, " km/s")
        # Under each v∞ field: the launcher's Δv for that v∞.
        self.launch_dv = (hint(""), hint(""))
        for label in self.launch_dv:
            label.setWordWrap(False)
            label.setToolTip(tr("form.launcher_dv_tip"))
        form.addRow(tr("form.launch_vinf"), range_row(self.vinf_min, self.vinf_max, below=self.launch_dv))
        self.dep_alt = dspin(50, 1_000_000, 50, 0, " km")
        form.addRow(tr("form.parking_orbit"), self.dep_alt)
        self.dep_min_incl = dspin(0, 90, 1, 1, "°", special=tr("form.parking_min_inclination_none"))
        self.dep_min_incl.setToolTip(tr("form.parking_min_inclination_tip"))
        form.addRow(tr("form.parking_min_inclination"), self.dep_min_incl)
        self.dep_burn = ToggleButton(tr("form.include_escape_burn_dv"), tr("form.escape_burn_dv_tip"),
                                     tr("form.escape_burn_dv_on"), tr("form.escape_burn_dv_off"))
        form.addRow("", self.dep_burn)
        return box

    def _build_target(self):
        box = QGroupBox(tr("form.target"))
        form = QFormLayout(box)
        self.target_type = choice_combo(TARGET_TYPES)
        form.addRow(tr("form.type"), self.target_type)
        self.target_alt = dspin(0, 10_000_000, 100, 0, " km")
        self.target_e = dspin(0, 0.999, 0.01, 3)
        self.target_incl = dspin(-1, 180, 1, 2, "°", special=tr("form.target_inclination_smallest"))
        self.target_incl.setToolTip(tr("form.target_inclination_tooltip"))
        self.flyby_vmax = dspin(0, 50, 0.5, 2, " km/s")
        self.flyby_vmax.setSpecialValueText(tr("common.no_limit"))
        # Orbit around the Sun after the last flyby: largest perihelion (solar radii, AU and km under it) and the
        # smallest inclination to the Sun's equator.
        self.target_perihelion = dspin(1, 10_000, 0.5, 2, " R☉")
        self.target_perihelion.setToolTip(tr("form.target_perihelion_tip"))
        self.target_perihelion_info = hint("")
        self.target_sun_incl = dspin(-1, 90, 1, 1, "°", special=tr("form.target_sun_inclination_none"))
        self.target_sun_incl.setToolTip(tr("form.target_sun_inclination_tip"))
        self._target_rows = {
            "orbit": [form.rowCount() + k for k in range(3)],
            "flyby": [form.rowCount() + 3],
            "sun_orbit": [form.rowCount() + 4, form.rowCount() + 5],
        }
        # Under the eccentricity: PE, AP and period of the target orbit (like the launcher's Δv under the launch v∞).
        self.target_orbit_info = hint("")
        self.target_orbit_info.setToolTip(tr("form.target_orbit_info_tip"))
        form.addRow(tr("form.periapsis_altitude"), self.target_alt)
        form.addRow(tr("form.eccentricity"), with_hint(self.target_e, self.target_orbit_info))
        form.addRow(tr("form.target_inclination"), self.target_incl)
        form.addRow(tr("form.arrival_vinf_limit"), self.flyby_vmax)
        form.addRow(tr("form.target_perihelion"), with_hint(self.target_perihelion, self.target_perihelion_info))
        form.addRow(tr("form.target_sun_inclination"), self.target_sun_incl)
        self.target_perihelion.valueChanged.connect(self._update_target_perihelion)
        self._update_target_perihelion()
        self._target_form = form
        self.target_type.currentIndexChanged.connect(self._update_target_rows)
        self.target_type.currentIndexChanged.connect(self._update_final_flyby)
        self._update_final_flyby()
        return box

    def _build_conic(self):
        """Patched conics model: the model (the ephemerides are one of the fields Reset sets), its bounds
        and the random seed."""
        box = QGroupBox(tr("form.conic_model"))
        form = QFormLayout(box)
        self.ephemeris = choice_combo(bodies.EPHEMERIDES)
        form.addRow(tr("form.ephemerides"), self.ephemeris)
        self.eta_min, self.eta_max = dspin(0.01, 0.99, 0.05, 2), dspin(0.01, 0.99, 0.05, 2)
        form.addRow(tr("form.dsm_position_eta"), range_row(self.eta_min, self.eta_max))
        self.rp_min, self.rp_max = dspin(1.0, 1000, 0.05, 2), dspin(1.0, 1000, 1, 2)
        form.addRow(tr("form.flyby_periapsis_r"), range_row(self.rp_min, self.rp_max))
        self.ratio_min, self.ratio_max = dspin(0.1, 1.0, 0.05, 2), dspin(1.0, 10.0, 0.05, 2)
        ratio_row = range_row(self.ratio_min, self.ratio_max)
        ratio_row.setToolTip(tr("form.powered_flyby_leg_dsm_burn"))
        form.addRow(tr("form.vinf_change_pe"), ratio_row)
        self.seed = spin(0, 2_000_000_000)
        form.addRow(tr("form.random_seed"), self.seed)
        return box

    def _build_optimizer(self):
        """Optimizer of the conic phase (pygmo); the number of rounds and the leg-by-leg build next to the section's
        title."""
        box = QGroupBox(tr("form.optimizer_section"))
        form = QFormLayout(box)
        self.islands = spin(0, 1024, special=tr("form.auto_number_cores"))
        self.pop = spin(7, 10_000)
        self.gen = spin(10, 1_000_000)
        form.addRow(tr("form.islands"), self.islands)
        form.addRow(tr("form.individuals_per_island"), self.pop)
        form.addRow(tr("form.generations_sade_run"), self.gen)
        self.sade_ftol, self.sade_xtol = ToleranceSpin(), ToleranceSpin()
        for w in (self.sade_ftol, self.sade_xtol):
            w.setToolTip(tr("form.sade_tolerance_tip"))
        form.addRow(tr("form.sade_tolerances"), range_row(self.sade_ftol, self.sade_xtol, "/"))
        self.rounds = spin(1, 1000)
        rounds = header_field(tr("form.rounds"), self.rounds, tr("form.rounds_tip"))
        self.growth = compact(ToggleButton(tr("form.growth"), tr("form.growth_tip"), tr("form.growth_on"),
                                           tr("form.growth_off")))
        self._headers["optimizer"] = self._header(rounds, self.growth)
        return box

    def _header(self, *widgets):
        """Labelled fields (``header_field``) and toggles next to a section's title (visible also when the section is
        collapsed), all as high as the highest of them."""
        header = QWidget()
        header.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        row = QHBoxLayout(header)
        row.setContentsMargins(0, 0, 0, 0)
        for w in widgets:
            w.setSizePolicy(w.sizePolicy().horizontalPolicy(), QSizePolicy.Expanding)
            row.addWidget(w)
        self._header_fields += [w for w in widgets if w.property("headerField")]
        return header

    def _build_vehicle(self):
        """The probe in the n-body recalculation: its name, engines of the probe and the escape stage, RCS; the burn
        model next to the section's title."""
        box = QGroupBox(tr("form.vehicle_section"))
        form = QFormLayout(box)
        self.probe_name = QLineEdit()
        self.probe_name.setPlaceholderText(tr("common.probe"))
        self.probe_name.setToolTip(tr("form.probe_label_3d_trajectory_view"))
        form.addRow(tr("form.probe_name"), self.probe_name)
        self.nbody_burns = ToggleButton(tr("form.finite_burns"), tr("form.impulsive_instantaneous_manoeuvres_conic"),
                                        tr("form.finite_burns_on"), tr("form.finite_burns_off"),
                                        on_value="finite", off_value="impulse")
        self.nbody_burns.toggled.connect(self._update_finite_widgets)
        self._headers["vehicle"] = self._header(self.nbody_burns)
        self.burn_direction = choice_combo(BURN_DIRECTIONS)
        form.addRow(tr("form.thrust_direction"), self.burn_direction)
        self.sc_mass = dspin(1, 1e7, 100, 2, " kg")
        self.sc_thrust = dspin(0.001, 1e8, 10, 2, " N")
        self.sc_isp = dspin(1, 1e5, 10, 2, " s")
        self.stage_mass = dspin(0, 1e7, 1000, 2, tr("form.kg_probe"))
        self.stage_thrust = dspin(0.001, 1e8, 1000, 2, " N")
        self.stage_isp = dspin(1, 1e5, 10, 2, " s")
        self.stage_mass.setToolTip(tr("form.total_mass_escape_rocket_stage"))
        self.escape_engine = choice_combo(ESCAPE_ENGINES)
        self.escape_engine.setToolTip(
            tr("form.who_performs_escape_burn_n"))
        self.escape_engine.currentIndexChanged.connect(self._update_finite_widgets)
        self._stage_widgets = [self.stage_mass, self.stage_thrust, self.stage_isp]
        form.addRow(tr("form.probe_mass"), self.sc_mass)
        form.addRow(tr("form.probe_thrust"), self.sc_thrust)
        form.addRow(tr("form.probe_isp"), self.sc_isp)
        form.addRow(tr("form.escape_performed"), self.escape_engine)
        form.addRow(tr("form.mass_escape"), self.stage_mass)
        form.addRow(tr("form.stage_thrust"), self.stage_thrust)
        form.addRow(tr("form.stage_isp"), self.stage_isp)
        self.rcs_enabled = ToggleButton(tr("form.small_manoeuvres_rcs_thrusters"),
                                        tr("form.manoeuvres_selected_types_that_fit"),
                                        tr("form.rcs_on"), tr("form.rcs_off"))
        form.addRow("", self.rcs_enabled)
        # Rows that matter only for finite maneuvers (the RCS rows besides: _update_finite_widgets).
        self._finite_widgets = [self.burn_direction, self.sc_mass, self.sc_thrust, self.sc_isp,
                                self.escape_engine, *self._stage_widgets, self.rcs_enabled]
        self.rcs_thrust = dspin(0.001, 1e6, 1, 3, " N")
        self.rcs_thrust.setToolTip(tr("form.total_rcs_thrust_manoeuvre_direction"))
        self.rcs_isp = dspin(1, 1e5, 10, 2, " s")
        self.rcs_max_dv = dspin(0, 1e5, 1, 2, " m/s", special=tr("common.no_limit"))
        self.rcs_max_burn = dspin(0, 1e7, 60, 0, " s", special=tr("common.no_limit"))
        self.rcs_total = dspin(0, 1e5, 10, 1, " m/s", special=tr("common.no_limit"))
        self.rcs_total.setToolTip(tr("form.total_rcs_dv_budget_whole"))
        self.rcs_kinds = {}
        kinds = QWidget()
        kinds_row = QHBoxLayout(kinds)
        kinds_row.setContentsMargins(0, 0, 0, 0)
        short = {"tcm": "TCM", "dsm": "DSM", "pe_burn": "PE", "arrival": tr("form.insertion")}
        for key, label in RCS_MANEUVERS.items():
            box_k = QCheckBox(short.get(key, label))
            label = tr(label)
            box_k.setToolTip(label[0].upper() + label[1:] + ".")
            kinds_row.addWidget(box_k)
            self.rcs_kinds[key] = box_k
        kinds_row.addStretch(1)
        self._rcs_widgets = [self.rcs_thrust, self.rcs_isp, self.rcs_max_dv, self.rcs_max_burn, self.rcs_total, kinds]
        form.addRow(tr("form.rcs_thrust"), self.rcs_thrust)
        form.addRow(tr("form.rcs_isp"), self.rcs_isp)
        form.addRow(tr("form.max_dv_rcs_manoeuvre"), self.rcs_max_dv)
        form.addRow(tr("form.max_duration_rcs_manoeuvre"), self.rcs_max_burn)
        form.addRow(tr("form.total_rcs_dv_limit"), self.rcs_total)
        form.addRow(tr("form.rcs_manoeuvres"), kinds)
        self.rcs_enabled.toggled.connect(self._update_finite_widgets)
        return box

    def _build_tcm(self):
        """Where the n-body recalculation puts the TCMs and when it leaves a small one out."""
        box = QGroupBox(tr("form.tcm_section"))
        form = QFormLayout(box)
        self.tcm_delay = dspin(0.5, 100, 0.5, 1, " d")
        self.tcm_delay.setToolTip(tr("form.tcm_after_flyby_leg_without"))
        form.addRow(tr("form.tcm_after_flyby"), self.tcm_delay)
        self.min_tcm = dspin(0, 100, 0.1, 2, " m/s", special=tr("form.min_tcm_none"))
        self.min_tcm.setToolTip(tr("form.min_tcm_rule_tooltip"))
        form.addRow(tr("form.min_tcm"), self.min_tcm)
        self.max_tcm_skip = dspin(0, 10_000, 5, 1, " m/s", special=tr("common.no_limit"))
        self.max_tcm_skip.setToolTip(tr("form.max_tcm_skip_tooltip"))
        form.addRow(tr("form.max_tcm_skip"), self.max_tcm_skip)
        return box

    def _build_model(self):
        """The n-body numerics and physics (distant moons, one of the SIMULATION_DEFAULTS fields); the iteration
        limit and the n-body method next to the section's title."""
        box = QGroupBox(tr("form.model_section"))
        form = QFormLayout(box)
        self.nbody_threads = spin(0, 1024, special=tr("form.auto_joints_cores"))
        self.nbody_threads.setToolTip(tr("form.multiple_shooting_threads_arcs_between"))
        # The thread info under the field, wrapping: in the same row as the spin box it widened the whole panel.
        self.threads_info = hint("")
        self.threads_info.setToolTip(tr("form.how_many_threads_dv_optimization"))
        form.addRow(tr("form.n_body_threads"), with_hint(self.nbody_threads, self.threads_info))
        self.nbody_stall_dv = dspin(0.0, 99.0, 0.5, 2, " m/s")
        self.nbody_stall_dv.setToolTip(tr("form.stall_dv_optimization_ends_when"))
        self.nbody_stall_iters = spin(1, 100, tr("form.stall_steps_suffix"))
        self.nbody_stall_iters.setToolTip(self.nbody_stall_dv.toolTip())
        form.addRow(tr("form.stall_gain_below"), range_row(self.nbody_stall_dv, self.nbody_stall_iters, tr("form.text")))
        self.nbody_max_rejected = spin(0, 100, special=tr("form.max_rejected_none"))
        self.nbody_max_rejected.setToolTip(tr("form.max_rejected_tip"))
        form.addRow(tr("form.max_rejected"), self.nbody_max_rejected)
        self.nbody_subproblem_iter = spin(10, 100_000)
        self.nbody_subproblem_iter.setToolTip(tr("form.subproblem_iter_tip"))
        form.addRow(tr("form.subproblem_iter"), self.nbody_subproblem_iter)
        self.merged_cruise = ToggleButton(tr("form.merged_cruise"), tr("form.merged_cruise_tip"),
                                          tr("form.merged_cruise_on"), tr("form.merged_cruise_off"))
        form.addRow("", self.merged_cruise)
        self.merge_moons = ToggleButton(tr("form.faster_flight_distant_moon_systems"),
                                        tr("form.moons_planets_outside_mission_sequence"),
                                        tr("form.merge_moons_on"), tr("form.merge_moons_off"))
        form.addRow("", self.merge_moons)
        self.nbody_max_iter = spin(1, 1000)
        iterations = header_field(tr("form.iterations"), self.nbody_max_iter,
                                  tr("form.maximum_number_dv_optimization"))
        self.nbody_method = compact(multiple_shooting_button())
        self._headers["model"] = self._header(iterations, self.nbody_method)
        return box

    def _build_reset(self):
        """Button that sets the simulation settings (SIMULATION_DEFAULTS) of the conic-model, vehicle and model sections
        to their defaults, outside the form (the main window shows it in the variant row)."""
        self.btn_reset = compact(QPushButton(tr("form.reset")))
        self.btn_reset.setToolTip(tr("form.reset_tip"))
        self.btn_reset.clicked.connect(lambda: self.set_values(SIMULATION_DEFAULTS))
        self._update_reset()

    def _update_reset(self):
        """Reset is available when it would change something and the form is not locked."""
        values = {name: read_field(self._widget(FIELDS[name][0])) for name in SIMULATION_DEFAULTS}
        self.btn_reset.setEnabled(not self._locked and values != SIMULATION_DEFAULTS)

    def _align_headers(self):
        """Lines up the headers next to the section titles: they start at the same x although the titles differ in
        width, and the labels of their fields are equally wide."""
        self._refresh_layouts()
        sections = [s for s in self.sections.values() if s.header is not None]
        widest = max(s.button.sizeHint().width() for s in sections)
        for s in sections:
            s.header.layout().setContentsMargins(widest - s.button.sizeHint().width(), 0, 0, 0)
        labels = [f.findChild(QLabel) for f in self._header_fields]
        label_width = max(label.sizeHint().width() for label in labels)
        for label in labels:
            label.setMinimumWidth(label_width)
        for w in (*self._header_fields, *(s.header for s in sections)):    # their cached size hints are stale now
            w.layout().invalidate()
            w.layout().activate()
        self._refresh_layouts()

    def _fit_table_width(self):
        """The sequence table as wide as the widest other section allows (the day columns take the rest), but not
        narrower than _table_min_width (5 digits in the day fields)."""
        self._refresh_layouts()
        others = max(s.minimumSizeHint().width() for key, s in self.sections.items() if key != "sequence")
        box = self.sections["sequence"].box
        overhead = box.minimumSizeHint().width() - self.table.minimumWidth()
        self.table.setMinimumWidth(max(self.table.min_width(), others - overhead))
        self._refresh_layouts()

    def _refresh_layouts(self):
        """Recomputes the layouts of the sections and the panel: before the window is shown Qt keeps the size hints
        cached from before the fields got their widths (range rows, the table), and the style sheet is applied to the
        fields only when they are polished."""
        for w in (w for inner in self._inners for w in inner.findChildren(QWidget)):
            w.ensurePolished()
        for w in [*(x for s in self.sections.values() for x in (s.box, s)), *self._inners]:
            w.layout().invalidate()
            w.layout().activate()

    def _update_finite_widgets(self):
        """The rows of the engine data, the thrust direction and RCS only for finite maneuvers, the RCS data also
        only when RCS is on (hidden with their labels otherwise); the stage data greyed out when the probe performs
        the escape."""
        finite = self.nbody_burns.isChecked()
        self._show_rows(self._finite_widgets, finite)
        self._show_rows(self._rcs_widgets, finite and self.rcs_enabled.isChecked())
        for w in self._stage_widgets:
            w.setEnabled(self.escape_engine.currentData() == "stage")

    @staticmethod
    def _show_rows(widgets, shown):
        """Shows or hides the form rows (label and field) of these field widgets."""
        for w in widgets:
            w.parentWidget().layout().setRowVisible(w, shown)

    def _update_threads_info(self):
        """Planned number of multiple-shooting threads for the current sequence."""
        from hermes.nbody.multishoot import default_workers, node_count
        rows = self.table.rows()
        n = node_count(len(rows), sum(bool(r[3]) for r in rows[:-1]))
        threads = self.nbody_threads.value()
        planned = threads or default_workers(n)
        word = tr("form.thread") if planned == 1 else tr("form.threads") if planned % 10 in (2, 3, 4) and planned % 100 not in (12, 13, 14) \
            else tr("form.threads_2")
        text = tr("form.n_word_arcs_arcs_nodes", n=planned, word=word, arcs=n - 1, nodes=n)
        text += tr("form.cores_cores", cores=os.cpu_count()) if not threads else ")"
        self.threads_info.setText(text)

    def _update_launch_dv(self):
        """Escape burn from the circular parking orbit for the launch v∞ range: the Δv the launcher must
        deliver (model.hyperbolic_burn, the same formula as the objective function)."""
        from hermes.conic.model import hyperbolic_burn
        rows = self.table.rows()
        body = bodies.CATALOG.get(rows[0][0]) if rows else None
        for label, field in zip(self.launch_dv, (self.vinf_min, self.vinf_max)):
            if body is None:
                label.clear()
                continue
            rp = bodies.radius(body.key) + self.dep_alt.value() * 1000.0
            label.setText(tr("form.launcher_dv", dv=hyperbolic_burn(field.value() * 1000.0, body.mu, rp)))

    def _update_target_orbit(self):
        """PE and AP altitudes and the period of the target orbit (catalog radius and μ of the target body)."""
        rows = self.table.rows()
        body = bodies.CATALOG.get(rows[-1][0]) if rows else None
        if body is None:
            self.target_orbit_info.clear()
            return
        e = self.target_e.value()
        radius = bodies.radius(body.key)
        rp = radius + self.target_alt.value() * 1000.0
        a = rp / (1.0 - e)
        self.target_orbit_info.setText(tr("form.target_orbit_info", pe=fmt_num((rp - radius) / 1000.0),
                                          ap=fmt_num((a * (1.0 + e) - radius) / 1000.0),
                                          period=fmt_duration(period(a, body.mu) / 86400.0)))

    def _update_target_perihelion(self):
        """The target perihelion in AU and million km under the field in solar radii."""
        from hermes.astro.final_orbit import R_SUN
        from hermes.nbody.constants import AU
        m = self.target_perihelion.value() * R_SUN
        self.target_perihelion_info.setText(tr("form.target_perihelion_info", au=m / AU, mkm=m / 1e9))

    def _update_final_flyby(self):
        """With a flyby target (or an orbit around the Sun after the last flyby) the last body of the sequence is the
        final flyby, not a target."""
        self.table.set_final_flyby(self.target_type.currentData() in ("flyby", "sun_orbit"))

    def _update_target_rows(self):
        kind = self.target_type.currentData()
        for key, rows in self._target_rows.items():
            for row in rows:
                self._target_form.setRowVisible(row, key == kind)

    # --- conversion from/to MissionConfig --------------------------------------

    def set_config(self, cfg: MissionConfig):
        self.blockSignals(True)
        # Row r: body r, the leg from it and the burn at Pe of the flyby at it; the target row has no leg.
        rows = [[leg.body, *leg.tof_days, leg.dsm, leg.pe_burn if r > 0 else False, leg.resonance]
                for r, leg in enumerate(cfg.legs)]
        self.table.set_rows(rows + [[cfg.target, *self.table.END_PLACEHOLDER, False, None]])
        for name, (widget, _label) in FIELDS.items():
            write_field(self._widget(widget), config_value(cfg, name))
        self.blockSignals(False)
        self._update_reset()
        self._update_target_rows()
        self._update_finite_widgets()
        self._update_threads_info()
        self._update_launch_dv()
        self._update_target_orbit()

    def refresh_bodies(self):
        """The KSP folder has changed: the bodies on offer and the values computed from their radii follow the game's
        planet pack; the settings stay."""
        self.table.refresh_bodies()
        self._update_launch_dv()
        self._update_target_orbit()

    def take_over(self, other):
        """The state of ``other`` (the form of the window this one's replaces): the settings and what they do not hold,
        i.e. an empty name, a resonance of a leg to another planet (shown again when the body is changed back), the chosen
        row and the warm start option."""
        self.set_config(other.get_config())
        self.blockSignals(True)
        self.name.setText(other.name.text())
        self.table.set_rows(other.table.rows(), select=other.table.currentRow())
        self.warm_start.setChecked(other.warm_start.isChecked())
        self.blockSignals(False)

    def get_config(self) -> MissionConfig:
        values = {name: read_field(self._widget(widget)) for name, (widget, _label) in FIELDS.items()}
        optimizer = {name.split(".", 1)[1]: values.pop(name) for name in list(values) if name.startswith("optimizer.")}
        return MissionConfig(
            **{**values, "name": values["name"] or tr("common.new_mission")},
            legs=self.table.legs(),
            target=self.table.rows()[-1][0],
            optimizer=OptimizerSettings(**optimizer),
        )

    def _widget(self, attr):
        """Form widget (or a tuple of widgets for a [min, max] range) by its attribute name(s) from FIELDS."""
        return tuple(getattr(self, a) for a in attr) if isinstance(attr, tuple) else getattr(self, attr)

    def optimizer_settings(self):
        """Optimizer settings for this run."""
        return self.get_config().optimizer

    def value_changes(self, values):
        """[(label, shown text, new text)] of the number fields that ``values`` ({MissionConfig field: value}) would
        change (values rounded as the field shows them)."""
        changes = []
        for name, value in values.items():
            widget, label = FIELDS[name]
            spin = self._widget(widget)
            if round(value, spin.decimals()) != spin.value():
                changes.append((tr(label), spin.text(), spin.textFromValue(value) + spin.suffix()))
        return changes

    def set_values(self, values):
        """Writes {MissionConfig field: value} into the form (the ``changed`` signal follows as after an edit)."""
        for name, value in values.items():
            write_field(self._widget(FIELDS[name][0]), value)

    def set_enabled(self, enabled):
        """Locks the fields and the warm start option; the sections can still be collapsed and expanded and the pages
        scrolled."""
        for section in self.sections.values():
            section.set_content_enabled(enabled)
        for w in (self.name, self.warm_start):
            w.setEnabled(enabled)
        self._locked = not enabled
        self._update_reset()

