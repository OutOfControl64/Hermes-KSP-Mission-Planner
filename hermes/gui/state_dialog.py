"""Manual entry of the probe state (without kRPC): in-game date, reference body, orbital elements or state vector."""

from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QRadioButton, QVBoxLayout,
)

from hermes.astro.bodies import body_name
from hermes.i18n import N_, tr

ELEMENTS = [("a", N_("state.semi_major_axis_km"), -1e12, 1e12, 3, 6578.0),
            ("e", N_("state.eccentricity_e"), 0.0, 100.0, 7, 0.0),
            ("i", N_("state.inclination_deg"), 0.0, 180.0, 4, 28.5),
            ("lan", "LAN [°]", 0.0, 360.0, 4, 0.0),
            ("argp", N_("state.argument_periapsis_deg"), 0.0, 360.0, 4, 0.0),
            ("nu", N_("state.true_anomaly_deg"), 0.0, 360.0, 4, 0.0)]
VECTOR = [("x", "x [km]"), ("y", "y [km]"), ("z", "z [km]"), ("vx", "vx [m/s]"), ("vy", "vy [m/s]"),
          ("vz", "vz [m/s]")]


def _spin(lo, hi, decimals, value=0.0):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setValue(value)
    return s


class ManualStateDialog(QDialog):
    """Returns the MeasuredState (``state``) once accepted."""

    def __init__(self, system, bodies, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("state.probe_state_manual_entry"))
        self.system = system
        self.state = None
        form = QFormLayout()
        self.ref = QComboBox()
        for key in bodies:
            self.ref.addItem(body_name(key), key)
        form.addRow(tr("state.reference_body"), self.ref)
        self.date = QLineEdit()
        self.date.setPlaceholderText(tr("state.yyyy_mm_dd_hh_mm"))
        self.date.setToolTip(tr("state.date_game_shows_game_time"))
        form.addRow(tr("state.game_date"), self.date)
        self.launch = QLineEdit()
        self.launch.setPlaceholderText(tr("state.empty_unknown_report_without_t"))
        self.launch.setToolTip(tr("state.launch_date_game_time_since"))
        form.addRow(tr("state.launch_date_optional"), self.launch)
        self.mass = _spin(0.0, 1e7, 1)
        self.mass.setSpecialValueText(tr("common.from_mission_configuration"))
        form.addRow(tr("state.vessel_mass_kg"), self.mass)

        self.by_elements = QRadioButton(tr("state.orbital_elements"))
        self.by_vector = QRadioButton(tr("state.state_vector"))
        self.by_elements.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.by_elements)
        group.addButton(self.by_vector)
        modes = QHBoxLayout()
        modes.addWidget(self.by_elements)
        modes.addWidget(self.by_vector)
        modes.addStretch(1)

        self.el_box = QGroupBox(tr("state.osculating_elements_relative_body"))
        el_form = QFormLayout(self.el_box)
        self.el = {}
        for key, label, lo, hi, dec, val in ELEMENTS:
            self.el[key] = _spin(lo, hi, dec, val)
            el_form.addRow(tr(label), self.el[key])
        note = QLabel(tr("state.equator_axis_from_principia_file"))
        note.setWordWrap(True)
        el_form.addRow(note)
        self.vec_box = QGroupBox(tr("state.state_vector_relative_body_icrf"))
        vec_form = QFormLayout(self.vec_box)
        self.vec = {}
        for key, label in VECTOR:
            self.vec[key] = _spin(-1e12, 1e12, 4)
            vec_form.addRow(label, self.vec[key])
        self.vec_box.setVisible(False)
        self.by_vector.toggled.connect(lambda on: (self.vec_box.setVisible(on), self.el_box.setVisible(not on)))

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(modes)
        layout.addWidget(self.el_box)
        layout.addWidget(self.vec_box)
        layout.addWidget(buttons)

    def build_state(self):
        """MeasuredState from the fields (StateError on invalid data)."""
        from hermes.game.ksp_state import manual_state, parse_game_date
        ut = parse_game_date(self.date.text(), self.system)
        launch = parse_game_date(self.launch.text(), self.system) if self.launch.text().strip() else None
        mass = self.mass.value() or None
        ref = self.ref.currentData()
        if self.by_elements.isChecked():
            e = self.el
            elements = (e["a"].value() * 1e3, e["e"].value(), e["i"].value(), e["lan"].value(),
                        e["argp"].value(), e["nu"].value())
            return manual_state(self.system, ut, ref, elements=elements, mass=mass, launch_ut=launch)
        v = {k: w.value() for k, w in self.vec.items()}
        return manual_state(self.system, ut, ref, r=[v["x"] * 1e3, v["y"] * 1e3, v["z"] * 1e3],
                            v=[v["vx"], v["vy"], v["vz"]], mass=mass, launch_ut=launch)

    def _accept(self):
        from hermes.game.ksp_state import StateError
        try:
            self.state = self.build_state()
        except StateError as e:
            QMessageBox.warning(self, "Hermes", str(e))
            return
        self.accept()
