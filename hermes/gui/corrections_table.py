"""Corrections list of the Flight step, a table: the n-body recalculation and the saved corrections of the run, which the user
sorts by a click on a column header."""

import re
from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem

from hermes.i18n import N_, tr
from hermes.i18n.fmt import J2000_DATE
from hermes.report.labels import NO_VALUE, correction_maneuver


def _natural(text):
    """Sort key of a text with numbers in it: "flyby 2" before "flyby 10"."""
    return [int(part) if part.isdecimal() else part.casefold() for part in re.split(r"(\d+)", text)]


def _measured_key(entry):
    """Measurement time [MJD2000 TT], for an unreadable file from the date in its name (None: not a date)."""
    if entry.t_measured is not None:
        return entry.t_measured
    try:
        return (datetime.fromisoformat(entry.date.split(" (")[0]) - J2000_DATE).total_seconds() / 86400
    except ValueError:
        return None


class CorrectionsTable(QTableWidget):
    """A row per saved correction (``nbody_store.CorrectionEntry``) under the row of the n-body recalculation, which stays
    first in every sorting. A click on a header sorts by its column, the next one reverses the order; the selected row
    stays selected and visible. ``entry_selected`` follows the user's selection, not the program's."""

    entry_selected = Signal(object)      # Path of the correction file or None (the n-body recalculation)

    COL_NUMBER, COL_MEASURED, COL_MANEUVER, COL_DV, COL_SCOPE = range(5)
    HEADERS = ("#", N_("view.corrections_col_measured"), N_("view.corrections_col_maneuver"), "Δv [m/s]",
               N_("view.corrections_col_scope"))
    HEADER_TIPS = (N_("view.corrections_number_tip"), N_("view.corrections_measured_tip"),
                   N_("view.corrections_maneuver_tip"), N_("view.corrections_dv_tip"), N_("view.corrections_scope_tip"))
    MIN_ROWS = 5         # rows shown in a window too low for the panel, which then scrolls

    def __init__(self):
        super().__init__(0, len(self.HEADERS))
        self.setObjectName("correctionsTable")
        self._entries = []
        self._sort = (self.COL_NUMBER, False)       # (column, descending)
        self.setHorizontalHeaderLabels([tr(text) if text.startswith("view.") else text for text in self.HEADERS])
        for col, tip in enumerate(self.HEADER_TIPS):
            self.horizontalHeaderItem(col).setToolTip(tr(tip))
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.verticalHeader().hide()
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        header = self.horizontalHeader()
        header.setMinimumSectionSize(1)         # the number column is narrower than the style's least width
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(self.COL_NUMBER, QHeaderView.Fixed)
        header.setSectionResizeMode(self.COL_MANEUVER, QHeaderView.Stretch)      # elided when the panel is narrow
        header.setHighlightSections(False)
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(True)
        header.sectionClicked.connect(self._header_clicked)
        self.currentCellChanged.connect(self._row_selected)
        self._show_sort()

    def set_entries(self, entries, current=None):
        """The saved corrections; the one of the file ``current`` (None: the recalculation) is selected."""
        self._entries = list(entries)
        self._fill(current)

    def path_at(self, row):
        """Correction file of a table row (None: the recalculation)."""
        return self.item(row, self.COL_NUMBER).data(Qt.UserRole)

    def select_path(self, path):
        """Selects and shows the row of the correction file ``path`` (None: the recalculation) without
        ``entry_selected``. A current row is left as it is: scrolling during its mouse press would end the click on
        another row."""
        row = next(r for r in range(self.rowCount()) if self.path_at(r) == path)
        if row == self.currentRow():
            return
        self.blockSignals(True)
        self.setCurrentCell(row, self.COL_NUMBER)
        self.blockSignals(False)
        self.scrollToItem(self.item(row, self.COL_NUMBER))

    def take_over(self, other):
        """The sorting of ``other``, the table of the window this one replaces; before ``set_entries``."""
        self._sort = other._sort
        self._show_sort()

    def _row_selected(self, row, _col, previous, _previous_col):
        if row >= 0 and row != previous:
            self.entry_selected.emit(self.path_at(row))

    def _header_clicked(self, col):
        self._sort = (col, not self._sort[1] if col == self._sort[0] else False)
        self._show_sort()
        self._fill(self.path_at(self.currentRow()))

    def _show_sort(self):
        """Sort arrow on the header of the sorted column."""
        col, descending = self._sort
        self.horizontalHeader().setSortIndicator(col, Qt.DescendingOrder if descending else Qt.AscendingOrder)

    def _key(self, entry):
        """Value of an entry in the sorted column (None: no value)."""
        col = self._sort[0]
        if col == self.COL_NUMBER:
            return entry.number
        if col == self.COL_MEASURED:
            return _measured_key(entry)
        if col == self.COL_MANEUVER:
            name = correction_maneuver(entry)
            return None if name == NO_VALUE else _natural(name)
        return entry.dv if col == self.COL_DV else not entry.next_only

    def _ordered(self):
        """The entries in the chosen order; those with equal values by number, those without a value last."""
        entries = sorted(self._entries, key=lambda entry: entry.number)
        present = [entry for entry in entries if self._key(entry) is not None]
        missing = [entry for entry in entries if self._key(entry) is None]
        return sorted(present, key=self._key, reverse=self._sort[1]) + missing

    def _fill(self, current):
        self.blockSignals(True)
        self.setRowCount(0)
        self._add_row(None, ("–", "", tr("common.n_body_recalculation"), "", ""), "")
        for entry in self._ordered():
            measured = entry.date.split(" (")[0]
            cells = (str(entry.number), re.sub(r"(\d\d:\d\d):\d\d$", r"\1", measured), correction_maneuver(entry),
                     NO_VALUE if entry.dv is None else f"{entry.dv:.2f}",
                     tr("view.corrections_scope_next") if entry.next_only else tr("view.corrections_scope_all"))
            computed = entry.created.strftime("%Y-%m-%d %H:%M:%S") if entry.created else NO_VALUE
            self._add_row(entry.path, cells, tr("view.correction_entry_tip", maneuver=correction_maneuver(entry, route=True),
                                                measured=measured, computed=computed, file=entry.path.name))
        self.blockSignals(False)
        self._fit()
        self.scrollToTop()                   # the first row in view when the selected one allows it
        self.select_path(current)

    def _add_row(self, path, cells, tip):
        row = self.rowCount()
        self.insertRow(row)
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setToolTip(tip)
            if col in (self.COL_NUMBER, self.COL_DV):
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.setItem(row, col, item)
        self.item(row, self.COL_NUMBER).setData(Qt.UserRole, path)

    def _fit(self):
        """The number column as wide as two digits (as the longest number when it has more), the least height."""
        self.ensurePolished()                # the theme's font applied before measuring
        digits = max(2, len(str(len(self._entries))))
        metrics, first = self.fontMetrics(), self.item(0, self.COL_NUMBER)
        margins = self.sizeHintForIndex(self.indexFromItem(first)).width() - metrics.horizontalAdvance(first.text())
        self.setColumnWidth(self.COL_NUMBER, metrics.horizontalAdvance("0" * digits) + margins)
        self.setMinimumHeight(self.horizontalHeader().sizeHint().height() + self.MIN_ROWS * self.rowHeight(0)
                              + 2 * self.frameWidth())

    def showEvent(self, event):
        super().showEvent(event)
        self._fit()                          # the header's height is known once the style sheet is applied
        self.scrollToItem(self.currentItem())
