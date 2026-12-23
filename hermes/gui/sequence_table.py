"""Body sequence table of the mission form: the bodies, the flight times of the legs between them, DSM and Pe burn
choices and leg resonances (``ResonanceDialog``)."""

from html import escape

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
    QTableWidget, QToolButton, QVBoxLayout, QWidget,
)

from hermes.astro import bodies
from hermes.gui.form_widgets import dspin, spin, spin_width, tof_spin
from hermes.i18n import N_, tr
from hermes.mission.config import TOF_MAX_DAYS, Leg


class ResonanceDialog(QDialog):
    """Resonance of a leg from a planet back to the same planet: k probe revolutions, n planet revolutions, ± days."""

    def __init__(self, key, value, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("form.resonance_body_body", body=bodies.body_name(key)))
        self.period = bodies.SIDEREAL_DAYS[key]
        k, n, tol = value or (2, 3, 10.0)
        self.enabled = QCheckBox(tr("form.flight_time_from_resonance_instead"))
        self.enabled.setChecked(value is not None)
        self.k = spin(1, 50)
        self.k.setValue(int(k))
        self.n = spin(1, 50)
        self.n.setValue(int(n))
        self.tol = dspin(0.1, 5000, 1, 1, " d")
        self.tol.setValue(float(tol))
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        form = QFormLayout()
        form.addRow(self.enabled)
        form.addRow(tr("form.probe_revolutions_k"), self.k)
        form.addRow(tr("form.planet_revolutions_n_body_period", body=bodies.body_name(key), period=self.period), self.n)
        form.addRow(tr("form.flight_time_tolerance"), self.tol)
        form.addRow(self.info)
        for w in (self.enabled, self.k, self.n, self.tol):
            (w.toggled if w is self.enabled else w.valueChanged).connect(self._update)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)
        self._update()
        size = self.sizeHint()
        self.resize(round(1.3 * size.width()), round(1.3 * size.height()))

    def _update(self):
        on = self.enabled.isChecked()
        for w in (self.k, self.n, self.tol):
            w.setEnabled(on)
        if not on:
            self.info.setText(escape(tr("form.flight_time_from_range_days")))
            return
        k, n, tol = self.k.value(), self.n.value(), self.tol.value()
        t = n * self.period
        lines = [tr("form.resonance_ratio", ratio=f"\0{k}:{n}\1", decimal=f"\0{k / n:.3f}\1"),
                 tr("form.resonance_revolutions", k=f"\0{k}\1", n=f"\0{n}\1"),
                 tr("form.resonance_flight_time", lo=f"\0{t - tol:.1f}", hi=f"{t + tol:.1f}\1",
                    period=f"\0{t / k:.1f}\1")]
        # Numbers in bold: marked with \0 ... \1 and turned into tags after escaping the translated text.
        self.info.setText("<br>".join(escape(line).replace("\0", "<b>").replace("\1", "</b>") for line in lines))

    def value(self):
        return [self.k.value(), self.n.value(), self.tol.value()] if self.enabled.isChecked() else None


class SequenceTable(QTableWidget):
    """The body sequence: row r is body r with the leg from it to body r+1 (flight time range, DSM, resonance) and
    the burn at Pe of the flyby at it; the last row (the target) has no leg. ``changed`` follows every edit."""

    changed = Signal()

    COL_BODY, COL_TOF_MIN, COL_TOF_MAX, COL_DSM, COL_PWR, COL_RES = range(6)
    RES_TIP = (N_("form.leg_from_planet_back_same"))
    PWR_START_TIP = N_("form.launch_escape_burn_parking_orbit")
    PWR_FREE_TIP = (N_("form.leg_from_body_has_no"))
    PWR_TIP = (N_("form.powered_flyby_burn_periapsis_planet"))
    END_PLACEHOLDER = [1.0, 1.0, True]     # TOF min, max, DSM of the Target row (unused)
    NEW_LEG = [100.0, 400.0, True]         # default leg of the new body
    MIN_HEIGHT = 230                       # [px]
    MAX_ROWS = 7                           # the table grows to show this many rows, more rows scroll
    TOF_SPARE = 6                          # [px] of a flight time column beyond what its digits and header need

    def __init__(self):
        super().__init__(0, 6)
        self.setObjectName("sequenceTable")      # without a frame (the theme): the form section has one
        self.final_flyby = False     # the last body is the final flyby (flyby target, orbit around the Sun after it)
        self.setHorizontalHeaderLabels([tr("form.body"), tr("form.flight_next_min_d"), tr("form.flight_next_max_d"), "DSM",
                                        tr("form.burn_pe"), tr("form.reso_nance")])
        self.horizontalHeaderItem(self.COL_RES).setToolTip(tr(self.RES_TIP))
        self.horizontalHeaderItem(self.COL_PWR).setToolTip(tr(self.PWR_TIP))
        for col in (self.COL_TOF_MIN, self.COL_TOF_MAX):
            self.horizontalHeaderItem(col).setToolTip(
                tr("form.flight_time_leg_starting_body"))
        self.horizontalHeaderItem(self.COL_DSM).setToolTip(
            tr("form.deep_space_manoeuvre_dsm_way"))
        # Row role labels (Start / Flyby n / Target); the active row's label is highlighted.
        self.verticalHeader().setHighlightSections(True)
        self.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.horizontalHeader().setSectionResizeMode(self.COL_DSM, QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(self.COL_PWR, QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(self.COL_RES, QHeaderView.ResizeToContents)
        # Body column as wide as the combo box with the longest name (widgets in cells
        # do not affect ResizeToContents).
        self.horizontalHeader().setSectionResizeMode(self.COL_BODY, QHeaderView.Fixed)
        self.setColumnWidth(self.COL_BODY, self._body_width())
        self.setMinimumWidth(self.min_width())
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setMinimumHeight(self.MIN_HEIGHT)
        self.currentCellChanged.connect(lambda row, *_: self._highlight_row(row))

    def _body_combo(self, key):
        combo = QComboBox()
        self._fill_bodies(combo, key)
        combo.currentIndexChanged.connect(self.changed)
        return combo

    @staticmethod
    def _fill_bodies(combo, key):
        """The bodies of the game's planet pack, with ``key`` chosen."""
        offered = bodies.selectable()
        combo.clear()
        for k in offered:
            combo.addItem(bodies.body_name(k), k)
        if combo.findData(key) < 0 and key in bodies.CATALOG:
            combo.addItem(bodies.body_name(key), key)      # a saved mission's body the game no longer has
        combo.setCurrentIndex(max(0, combo.findData(key)))

    def refresh_bodies(self):
        """Another planet pack: the lists offer its bodies, the sequence stays (nothing is emitted)."""
        for r in range(self.rowCount()):
            combo = self.cellWidget(r, self.COL_BODY)
            with QSignalBlocker(combo):
                self._fill_bodies(combo, combo.currentData())

    def _body_width(self):
        """Width of a body combo box that shows the longest name of the catalogue (a saved mission may have a body that is
        not on the list)."""
        combo = QComboBox()
        combo.addItems([bodies.body_name(k) for k in bodies.CATALOG])
        combo.ensurePolished()               # the theme's font and padding applied before measuring
        return combo.sizeHint().width() + 4      # 4: the grid line and the active row's wider border

    def min_width(self):
        """Narrowest table in which the time fields still show 5 digits and the headers are not cut: row labels,
        body, two time columns (the wider of the digits in the field and the header) and the checkbox / resonance
        columns. Measured from the fonts and the style, so it holds for any theme and language."""
        header = self.horizontalHeader()
        field = tof_spin()
        field.ensurePolished()               # the style sheet (no room for the arrow buttons) applied before measuring
        tof = max(spin_width(field, "9" * len(str(TOF_MAX_DAYS))),
                  *(header.sectionSizeHint(c) for c in (self.COL_TOF_MIN, self.COL_TOF_MAX)))
        vfm = self.verticalHeader().fontMetrics()
        row_labels = max(vfm.horizontalAdvance(t) for t in
                         (tr("common.launch"), tr("form.target"), tr("form.flyby_n", n=10))) + 2 * 8 + 4
        rest = sum(header.sectionSizeHint(c) for c in (self.COL_DSM, self.COL_PWR, self.COL_RES))
        return (row_labels + self.columnWidth(self.COL_BODY) + 2 * (tof + self.TOF_SPARE) + rest + 2 * self.frameWidth()
                + self.verticalScrollBar().sizeHint().width())

    def _fit_height(self):
        """High enough to show the rows without scrolling, up to MAX_ROWS of them (at least MIN_HEIGHT)."""
        rows = sum(self.rowHeight(r) for r in range(min(self.rowCount(), self.MAX_ROWS)))
        frame = self.height() - self.viewport().height() - self.horizontalHeader().height()   # style-sheet padding too
        self.setMinimumHeight(max(self.MIN_HEIGHT, self.horizontalHeader().sizeHint().height() + rows + frame))

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_height()          # the header's height is known once the style sheet is applied

    def dsm_check(self, r):
        return self.cellWidget(r, self.COL_DSM).check

    def pwr_check(self, r):
        return self.cellWidget(r, self.COL_PWR).check

    def _check_cell(self, checked, enabled):
        """Checkbox centered in a cell (a bare QCheckBox sticks to the left edge)."""
        cell = QWidget()
        lay = QHBoxLayout(cell)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setAlignment(Qt.AlignCenter)
        cell.check = QCheckBox()
        cell.check.setChecked(checked)
        cell.check.setEnabled(enabled)
        cell.check.toggled.connect(self.changed)
        lay.addWidget(cell.check)
        return cell

    def rows(self):
        """[body, TOF min, TOF max, DSM of the leg from the body, propulsion at Pe at this body (user choice),
        resonance of the leg from the body ([k, n, ± days] or None)]."""
        rows = []
        for r in range(self.rowCount()):
            key = self.cellWidget(r, self.COL_BODY).currentData()
            lo = self.cellWidget(r, self.COL_TOF_MIN).value()
            hi = self.cellWidget(r, self.COL_TOF_MAX).value()
            saved = getattr(self.cellWidget(r, self.COL_RES), "saved", None)
            if saved is not None:          # resonance: the fields show the computed range, we store our own
                lo, hi = saved
            rows.append([key, lo, hi, self.dsm_check(r).isChecked(),
                         self.cellWidget(r, self.COL_PWR).choice,
                         self.cellWidget(r, self.COL_RES).value])
        return rows

    def legs(self):
        """Legs from the rows; a resonance only on a leg from a planet to the same planet."""
        rows = self.rows()
        return [Leg(r[0], [r[1], r[2]], r[3], bool(r[4]) if i > 0 else False,
                    list(r[5]) if r[5] and r[0] == nxt[0] else None)
                for i, (r, nxt) in enumerate(zip(rows[:-1], rows[1:]))]

    def _res_cell(self, value):
        """Resonance button in a cell: shows k:n ± days, a click opens the edit dialog."""
        button = QToolButton()
        button.value = list(value) if value else None
        button.saved = None            # the table's day range is overridden by the one computed from the resonance
        button.setToolTip(tr(self.RES_TIP))
        button.clicked.connect(lambda: self.edit_resonance(button))
        return button

    def edit_resonance(self, button):
        r = next(r for r in range(self.rowCount()) if self.cellWidget(r, self.COL_RES) is button)
        dlg = ResonanceDialog(self.cellWidget(r, self.COL_BODY).currentData(), button.value, self)
        if dlg.exec():
            button.value = dlg.value()
            self._update_resonance_cells()
            self.changed.emit()

    def _update_resonance_cells(self):
        """Resonance only on a leg from a planet to the same planet; the flight time then follows from k:n
        (the day fields show the computed range and are locked)."""
        n = self.rowCount()
        keys = [self.cellWidget(r, self.COL_BODY).currentData() for r in range(n)]
        for r in range(n):
            button = self.cellWidget(r, self.COL_RES)
            if button is None:
                continue
            same = r < n - 1 and keys[r] == keys[r + 1] and keys[r] in bodies.SIDEREAL_DAYS
            active = same and button.value is not None
            button.setEnabled(same)
            button.setText(f"{button.value[0]}:{button.value[1]}" if active else "k:n" if same else "—")
            button.setToolTip(tr("form.resonance_k_n_probe_planet", k=button.value[0], n=button.value[1], tol=button.value[2])
                              if active else tr(self.RES_TIP))
            spins = [self.cellWidget(r, c) for c in (self.COL_TOF_MIN, self.COL_TOF_MAX)]
            if r == n - 1 or None in spins:
                continue
            if active:
                if button.saved is None:
                    button.saved = [s.value() for s in spins]
                k, nn, tol = button.value
                t = nn * bodies.SIDEREAL_DAYS[keys[r]]
                values = (t - tol, t + tol)
            elif button.saved is not None:
                values, button.saved = button.saved, None
            else:
                values = None
            for i, s in enumerate(spins):
                if values is not None:
                    s.blockSignals(True)
                    s.setValue(values[i])
                    s.blockSignals(False)
                s.setEnabled(not active)

    def _update_power_cells(self):
        """Start: always propulsion (escape impulse); target: no leg; flybys: user's choice - on a
        leg without DSM, unchecking means a free flyby."""
        n = self.rowCount()
        for r in range(n):
            cell = self.cellWidget(r, self.COL_PWR)
            if cell is None:
                continue
            check = cell.check
            check.blockSignals(True)
            if r == 0:
                check.setChecked(True)
                check.setEnabled(False)
                check.setToolTip(tr(self.PWR_START_TIP))
            elif r == n - 1:
                check.setChecked(False)
                check.setEnabled(False)
                check.setToolTip(tr("form.target_burn_pe_only_applies"))
            else:
                check.setChecked(cell.choice)
                check.setEnabled(True)
                check.setToolTip(tr(self.PWR_TIP) if self.dsm_check(r).isChecked() else tr(self.PWR_FREE_TIP))
            check.blockSignals(False)

    def set_rows(self, rows, select=None):
        self.setRowCount(0)
        rows = [list(row) + [False] * (5 - len(row)) + [None] * (6 - max(5, len(row))) for row in rows]
        for r, (key, lo, hi, dsm, pwr, res) in enumerate(rows):
            self.insertRow(r)
            self.setCellWidget(r, self.COL_BODY, self._body_combo(key))
            last = r == len(rows) - 1
            for col, value in [(self.COL_TOF_MIN, lo), (self.COL_TOF_MAX, hi)]:
                field = tof_spin()
                field.setValue(value)
                field.setEnabled(not last)  # there is no leg after the target
                if last:
                    field.setSpecialValueText("—")
                    field.setMinimum(1)
                    field.setValue(1)
                field.valueChanged.connect(self.changed)
                self.setCellWidget(r, col, field)
            cell = self._check_cell(bool(dsm) and not last, not last)
            cell.check.toggled.connect(self._update_power_cells)
            self.setCellWidget(r, self.COL_DSM, cell)
            cell = self._check_cell(False, False)
            cell.choice = bool(pwr)   # user's choice (remembered while propulsion is forced)
            cell.check.toggled.connect(lambda on, c=cell: setattr(c, "choice", on) if c.check.isEnabled() else None)
            self.setCellWidget(r, self.COL_PWR, cell)
            self.setCellWidget(r, self.COL_RES, self._res_cell(None if last else res))
            self.cellWidget(r, self.COL_BODY).currentIndexChanged.connect(self._update_resonance_cells)
        n = len(rows)
        self._update_power_cells()
        self._update_resonance_cells()
        self._update_row_labels()
        self._fit_height()
        if select is not None and 0 <= select < n:
            self.selectRow(select)
        self._highlight_row(self.currentRow())
        self.changed.emit()

    def set_final_flyby(self, final_flyby):
        """The last body is the final flyby (a flyby target or an orbit around the Sun after it), not a target."""
        self.final_flyby = final_flyby
        self._update_row_labels()

    def _update_row_labels(self):
        """Row names: launch, flybys and the target; with a flyby target (or an orbit around the Sun after the last
        flyby) the last body is the final flyby, so its row is named as one (no separate Target row)."""
        n = self.rowCount()
        self.setVerticalHeaderLabels(
            [tr("common.launch") if r == 0 else tr("form.target") if r == n - 1 and not self.final_flyby
             else tr("form.flyby_n", n=r) for r in range(n)])

    def _highlight_row(self, row):
        """Highlights the fields of the active row: widgets in cells cover
        the table's normal selection highlight."""
        for r in range(self.rowCount()):
            for c in range(self.columnCount()):
                w = self.cellWidget(r, c)
                if w is not None and w.property("activeRow") != (r == row):
                    w.setProperty("activeRow", r == row)
                    w.style().unpolish(w)
                    w.style().polish(w)

    def add_row(self):
        rows = self.rows()
        r = self.currentRow()
        r = len(rows) if r < 0 else r + 1
        key = rows[r - 1][0] if 0 < r <= len(rows) else "earth"
        # A new body gets a default leg from itself to the next one; the previous body's
        # leg (now to the new body) keeps its values. Added after the target: the former target
        # gets a default leg to the new one.
        if r == len(rows):
            rows[-1][1:4] = list(self.NEW_LEG)
            rows.insert(r, [key, *self.END_PLACEHOLDER, False, None])
        else:
            rows.insert(r, [key, *self.NEW_LEG, False])
        self.set_rows(rows, select=r)

    def remove_row(self):
        rows = self.rows()
        r = self.currentRow()
        if len(rows) <= 2 or r < 0:
            return
        # Removing a body removes the leg starting at it; the previous body's leg stays.
        rows.pop(r)
        rows[-1][1:4] = list(self.END_PLACEHOLDER)
        rows[-1][5] = None
        self.set_rows(rows, select=min(r, len(rows) - 1))

    def move_row(self, delta):
        rows = self.rows()
        r = self.currentRow()
        if r < 0 or not 0 <= r + delta < len(rows):
            return
        # We move the body together with its propulsion at Pe; flight times and DSM stay with the legs.
        a, b = rows[r], rows[r + delta]
        a[0], b[0] = b[0], a[0]
        a[4], b[4] = b[4], a[4]
        self.set_rows(rows, select=r + delta)
