"""Side-by-side view of mission settings (variants, result vs. current settings), differences highlighted."""

import json

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from hermes.report.palette import colors
from hermes.gui.form_fields import setting_label
from hermes.i18n import tr


def flat_settings(config):
    """Settings as [(key, value text)]; nested ones as "optimizer.pop", the legs as "legs.2.dsm"."""
    out = []

    def walk(prefix, data):
        for key, value in data.items():
            if isinstance(value, dict):
                walk(f"{prefix}{key}.", value)
            elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
                for i, item in enumerate(value, 1):      # legs: "legs.2.dsm"
                    walk(f"{prefix}{key}.{i}.", item)
            else:
                out.append((prefix + key, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)))
    walk("", config.to_dict())
    return out


def row_labels(keys):
    """Names of the settings shown in the table: the form label (the field name when there is none, or when
    two fields share a label)."""
    labels = {key: setting_label(key) or key for key in keys}
    shared = {label for label in labels.values() if list(labels.values()).count(label) > 1}
    return {key: f"{label} ({key})" if label in shared else label for key, label in labels.items()}


def settings_rows(columns):
    """Table rows: [(key, [value in each column], whether they differ)] for [(name, MissionConfig)]."""
    values = [dict(flat_settings(cfg)) for _, cfg in columns]
    # Settings order of the column with the most of them (the one with the most legs).
    keys = list(dict.fromkeys(k for v in sorted(values, key=len, reverse=True) for k in v))
    rows = []
    for key in keys:
        cells = [v.get(key, "—") for v in values]
        rows.append((key, cells, len(set(cells)) > 1))
    return rows


class SettingsDialog(QDialog):
    """Settings table: one row per config field, one column per variant or result. With more than two columns
    the ones to compare are chosen with check boxes above the table; ``active`` is the index of the column
    that stays chosen when no other is (e.g. the current variant)."""

    def __init__(self, parent, title, columns, active=0):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 700)
        self.columns = columns
        self.active = active
        self.rows, self.labels, self.shown = [], {}, list(columns)
        layout = QVBoxLayout(self)
        self.checks = []
        self.btn_select_all = self.btn_deselect_all = None
        if len(columns) > 2:
            choice = QHBoxLayout()
            choice.addWidget(QLabel(tr("compare.columns_to_compare")))
            self.btn_select_all = QPushButton(tr("compare.select_all"))
            self.btn_select_all.clicked.connect(lambda: self._set_all(True))
            self.btn_deselect_all = QPushButton(tr("compare.deselect_all"))
            self.btn_deselect_all.setToolTip(tr("compare.deselect_all_tip"))
            self.btn_deselect_all.clicked.connect(lambda: self._set_all(False))
            choice.addWidget(self.btn_select_all)
            choice.addWidget(self.btn_deselect_all)
            for name, _ in columns:
                check = QCheckBox(name)
                check.setChecked(True)
                check.toggled.connect(self._columns_changed)
                self.checks.append(check)
                choice.addWidget(check)
            choice.addStretch(1)
            layout.addLayout(choice)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        self.only_diff = QCheckBox(tr("compare.differences_only"))
        self.only_diff.toggled.connect(self._fill)
        layout.addWidget(self.only_diff)
        self.table = QTableWidget(0, 0)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._columns_changed()

    def _set_all(self, checked):
        """Check or uncheck all columns at once (the active one stays chosen when unchecking), one table rebuild."""
        for i, check in enumerate(self.checks):
            check.blockSignals(True)
            check.setChecked(checked or i == self.active)
            check.blockSignals(False)
        self._columns_changed()

    def _columns_changed(self):
        """The table of the chosen columns (at least one stays chosen): rows, differences and header."""
        chosen = [c for c, check in zip(self.columns, self.checks) if check.isChecked()] if self.checks else self.columns
        if not chosen:       # the last column cannot be unchecked: the active one stays
            self.checks[self.active].setChecked(True)
            return
        self.shown = chosen
        self.rows = settings_rows(chosen)
        self.labels = row_labels([key for key, *_ in self.rows])
        n_diff = sum(1 for *_, diff in self.rows if diff)
        many = len(chosen) > 1
        self.summary.setText(tr("compare.differences_n_highlighted", n=n_diff) if many else "")
        self.only_diff.setEnabled(many)
        self.only_diff.setChecked(many and n_diff > 0)
        self.table.setColumnCount(len(chosen) + 1)
        self.table.setHorizontalHeaderLabels([tr("compare.setting")] + [name for name, _ in chosen])
        self._fill()

    def _fill(self):
        rows = [r for r in self.rows if r[2] or not self.only_diff.isChecked()]
        self.table.setRowCount(len(rows))
        for i, (key, cells, diff) in enumerate(rows):
            for j, text in enumerate([self.labels[key]] + cells):
                item = QTableWidgetItem(text)
                item.setToolTip(key if j == 0 else text)
                if diff:
                    item.setBackground(QBrush(QColor(colors.diff_bg)))
                    font = item.font()
                    font.setBold(j > 0)
                    item.setFont(font)
                item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                self.table.setItem(i, j, item)
