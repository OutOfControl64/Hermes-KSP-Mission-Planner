"""Runs list (in the Runs drawer of the main window): saved runs of the mission and its variants."""

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from hermes.mission import mission_store, nbody_store, run_store
from hermes.mission.config import CHOICES, GEOPOTENTIALS, OLD_CHOICES
from hermes.report.palette import colors
from hermes.gui.settings import settings
from hermes.gui.views.common import open_path
from hermes.i18n import N_, tr
from hermes.i18n.fmt import fmt_runtime


@dataclass
class _Row:
    """A result in the table: texts of the cells and their sort keys (None - no value, always last)."""
    run_dir: Path
    cells: dict
    keys: dict
    tips: list
    loaded: bool
    other_variant: bool


class HistoryView(QWidget):
    """Table of saved mission runs: the current variant's results first, newest at the top; the loaded result
    is highlighted. Columns can be resized with the mouse; their widths are remembered. A click on a column
    header sorts all results by it (ascending, descending, and the third click restores the order above)."""

    run_selected = Signal(object)  # Path of the run folder
    delete_requested = Signal(object)  # Path of the folder to delete (confirmed by the main window)
    settings_requested = Signal(object)  # Path of the result folder whose settings to show

    COLUMNS = (N_("view.history_col_latest"), N_("view.history_col_id"), N_("view.history_col_variant"),
               N_("view.history_col_conic_dv"), N_("view.history_col_conic_dv_escape"),
               N_("view.history_col_time_conic"), N_("view.history_col_nbody_dv"),
               N_("view.history_col_nbody_dv_escape"), N_("view.history_col_time_nbody"), N_("form.ephemerides"),
               N_("form.gravity_field"), N_("view.history_col_copied_from"),
               N_("view.history_col_date"))
    (COL_LATEST, COL_ID, COL_VARIANT, COL_CONIC, COL_CONIC_ESCAPE, COL_CONIC_TIME, COL_NBODY, COL_NBODY_ESCAPE,
     COL_NBODY_TIME, COL_EPHEMERIS, COL_GRAVITY, COL_COPIED, COL_DATE) = range(len(COLUMNS))
    NUMERIC = (COL_CONIC, COL_CONIC_ESCAPE, COL_CONIC_TIME, COL_NBODY, COL_NBODY_ESCAPE, COL_NBODY_TIME)   # right-aligned
    # "history/columns", "columns2" ... "columns5": widths of the table before the model, time, date, ID and Δv columns
    # and with the arc centre column
    SETTINGS_KEY = "history/columns6"

    def __init__(self):
        super().__init__()
        self.mission_dir = None
        self.variant = None
        self.loaded = None             # folder of the result loaded in the window (highlighted)
        self._rows = []                # results of the mission folder, in the default order
        self._sort = None              # (column, descending) chosen by a click on a header, None - default order
        self.header = QLabel("")
        self.header.setWordWrap(True)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels([tr(key) for key in self.COLUMNS])
        for col, tip in ((self.COL_CONIC, "view.history_dv_tip"), (self.COL_NBODY, "view.history_dv_tip"),
                         (self.COL_CONIC_ESCAPE, "view.history_dv_escape_tip"),
                         (self.COL_NBODY_ESCAPE, "view.history_dv_escape_tip")):
            self.table.horizontalHeaderItem(col).setToolTip(tr(tip))
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        columns = self.table.horizontalHeader()
        columns.setSectionResizeMode(QHeaderView.Interactive)
        columns.setStretchLastSection(True)
        columns.setHighlightSections(False)
        columns.setSectionsClickable(True)
        columns.setSortIndicatorShown(True)
        self._filling = False   # widths changed by the program (not by the user) are not saved
        state = settings().value(self.SETTINGS_KEY)
        self._sized = state is not None and columns.restoreState(state)   # widths set by the user
        columns.sectionResized.connect(self._save_columns)
        columns.sectionClicked.connect(self._header_clicked)
        self._show_sort()           # the saved header state may carry the indicator of another session
        self.table.cellActivated.connect(self._activated)
        buttons = QHBoxLayout()
        self.btn_load = QPushButton(tr("view.load_selected"))
        self.btn_refresh = QPushButton(tr("view.refresh"))
        self.btn_delete = QPushButton(tr("view.delete_selected_result"))
        self.btn_delete.setProperty("danger", True)
        self.btn_folder = QPushButton(tr("common.open_result_folder"))
        self.btn_folder.setToolTip(tr("view.folder_selected_result_conic_model"))
        self.btn_load.clicked.connect(self._load_selected)
        self.btn_refresh.clicked.connect(self.refresh)
        self.btn_delete.clicked.connect(self._delete_selected)
        self.btn_folder.clicked.connect(self._open_folder)
        self.btn_settings = QPushButton(tr("common.result_settings"))
        self.btn_settings.setToolTip(tr("view.settings_selected_result_was_computed"))
        self.btn_settings.clicked.connect(self._show_settings)
        buttons.addWidget(self.btn_load)
        buttons.addWidget(self.btn_refresh)
        buttons.addWidget(self.btn_folder)
        buttons.addWidget(self.btn_settings)
        buttons.addWidget(self.btn_delete)
        buttons.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addWidget(self.header)
        layout.addWidget(self.table, 1)
        layout.addLayout(buttons)

    def _save_columns(self, *_):
        if self._filling:
            return
        self._sized = True
        settings().setValue(self.SETTINGS_KEY, self.table.horizontalHeader().saveState())

    def take_over(self, other):
        """The sorting of ``other``, the list of the window this one replaces; before ``set_dir``."""
        self._sort = other._sort
        self._show_sort()

    def set_dir(self, mission_dir, variant=None, loaded=None):
        """Mission folder, id of the current variant (None: the current variant stored in the mission file) and
        the folder of the result loaded in the window (None: none)."""
        self.mission_dir = None if mission_dir is None else Path(mission_dir)
        self.variant = variant
        self.loaded = None if loaded is None else Path(loaded)
        self.refresh()

    def refresh(self):
        """Results of the current variant, and below them - grayed out - results of other variants."""
        self._rows = []
        self.table.setRowCount(0)
        if self.mission_dir is None:
            self.header.setText(tr("view.mission_not_saved_yet_results"))
            return
        self.header.setText(tr("view.results_path_hint", path=self.mission_dir))
        mission = mission_store.saved_mission(self.mission_dir)
        current = self.variant or (mission.current if mission else "v1")
        names = {v.id: v.name for v in mission.variants} if mission else {}
        latest = {vid: run_store.latest_run(self.mission_dir, vid) for vid in names}
        runs = run_store.saved_runs(self.mission_dir)
        if not runs:
            self.header.setText(tr("view.no_saved_results_path", path=self.mission_dir))
            return
        run_store.assign_run_numbers(runs)       # results of older versions get their numbers, by date
        runs.reverse()
        # ID of a result: its variant's name - its number in the variant (the id of a deleted variant);
        # with the sort key: by the variant, then the number.
        ids = {}
        for run_dir, d in runs:
            prefix = names.get(run_store.run_variant(d), run_store.run_variant(d))
            number = run_store.run_number(d) or 0
            ids[run_dir.name] = (run_store.run_label(prefix, number), (prefix.casefold(), number))
        groups = [current] + [vid for vid in names if vid != current]
        groups += sorted({run_store.run_variant(d) for _, d in runs} - set(groups))
        for vid in groups:
            name = names.get(vid, tr("view.deleted_variant"))
            for run_dir, data in runs:
                if run_store.run_variant(data) == vid:
                    self._rows.append(self._row(run_dir, data, run_dir == latest.get(vid), name, vid != current,
                                                ids))
        self._fill()
        if not self._sized:
            self._filling = True
            self.table.resizeColumnsToContents()
            self._filling = False
        row = self.loaded_row()
        if row >= 0:
            self.table.scrollToItem(self.table.item(row, self.COL_ID))     # (the date is the last column)

    def _row(self, run_dir, data, is_latest, variant_name, other_variant, ids):
        """Texts, sort keys and tooltip of a result's row; a result of another variant is grayed out.
        ``ids``: {run folder name: (ID, its sort key)} of the mission's results (for the "copy of" column)."""
        conic_dv, conic_dv_escape = run_store.conic_dv(data)
        nb = nbody_store.nbody_summary(run_dir)
        nb_dv, nb_dv_escape = (None, None) if nb is None else (nb.dv, nb.dv_escape)
        nb_mark = " (!)" if nb is not None and not nb.converged else ""
        conic_s = run_store.conic_elapsed(run_dir)
        nbody_s = None if nb is None else nb.elapsed
        config = data.get("config", {})
        created = run_store.run_created(run_dir, data)
        source = run_store.copied_from(data) or ""       # folder of the result this one was copied from
        cells = {self.COL_ID: ids[run_dir.name][0], self.COL_LATEST: "★" if is_latest else "",
                 self.COL_DATE: created.strftime("%Y-%m-%d %H:%M:%S"),
                 self.COL_VARIANT: variant_name, self.COL_CONIC: _dv_text(conic_dv),
                 self.COL_CONIC_ESCAPE: _dv_text(conic_dv_escape),
                 self.COL_CONIC_TIME: "—" if conic_s is None else fmt_runtime(conic_s),
                 self.COL_NBODY: _dv_text(nb_dv, nb_mark), self.COL_NBODY_ESCAPE: _dv_text(nb_dv_escape, nb_mark),
                 self.COL_NBODY_TIME: "—" if nbody_s is None else fmt_runtime(nbody_s),
                 self.COL_EPHEMERIS: _choice("ephemeris", config.get("ephemeris")),
                 # the model the n-body recalculation was computed with (not the form setting)
                 self.COL_GRAVITY: "" if nb is None else _label(GEOPOTENTIALS, nb.geopotential),
                 self.COL_COPIED: ids[source][0] if source in ids else source}   # deleted source: its folder
        # Numbers sort as numbers, texts case-insensitively; an empty cell ("—", "") is always last.
        keys = {col: text.casefold() if text not in ("", "—") else None for col, text in cells.items()}
        keys[self.COL_ID] = ids[run_dir.name][1]
        if source:
            keys[self.COL_COPIED] = ids[source][1] if source in ids else (source.casefold(), 0)
        keys[self.COL_DATE] = created
        keys[self.COL_LATEST] = not is_latest          # the latest first when ascending
        keys[self.COL_CONIC] = _dv_key(conic_dv)
        keys[self.COL_CONIC_ESCAPE] = _dv_key(conic_dv_escape)
        keys[self.COL_CONIC_TIME] = conic_s
        keys[self.COL_NBODY] = _dv_key(nb_dv)
        keys[self.COL_NBODY_ESCAPE] = _dv_key(nb_dv_escape)
        keys[self.COL_NBODY_TIME] = nbody_s
        loaded = run_dir == self.loaded
        tips = [tr("view.loaded_result")] if loaded else []
        if is_latest:
            tips.append(tr("view.latest"))
        if other_variant:
            tips.append(tr("view.result_variant_name_loading_switches", name=variant_name))
        if nb is not None and not nb.converged:
            tips.append(tr("view.n_body_recalculation_did_not"))
        if nb is not None:
            tips.append(tr("view.probe_flight") + (tr("view.geopotential_all_bodies_damping")
                                         if nb.geopotential == "principia" else tr("view.old_model_j2_without_damping")))
        if cells[self.COL_COPIED]:
            tips.append(tr("view.copied_from_tip", name=cells[self.COL_COPIED]))
        tips.append(tr("view.history_folder_tip", name=run_dir.name))
        return _Row(run_dir, cells, keys, tips, loaded, other_variant)

    def _ordered(self):
        """Rows in the order of the chosen column (None - default); results without a value stay last."""
        if self._sort is None:
            return self._rows
        col, descending = self._sort
        present = [r for r in self._rows if r.keys[col] is not None]
        missing = [r for r in self._rows if r.keys[col] is None]
        present.sort(key=lambda r: r.keys[col], reverse=descending)   # stable: ties keep the default order
        return present + missing

    def _fill(self):
        self.table.setRowCount(0)
        for row in self._ordered():
            self._add_row(row)

    def _header_clicked(self, col):
        """Sorting by the clicked column: ascending, then descending, then the default order."""
        if self._sort is None or self._sort[0] != col:
            self._sort = (col, False)
        elif not self._sort[1]:
            self._sort = (col, True)
        else:
            self._sort = None
        self._show_sort()
        selected = self._current()
        self._fill()
        row = next((r for r in range(self.table.rowCount()) if self.run_at(r) == selected), -1)
        if row >= 0:
            self.table.selectRow(row)

    def _show_sort(self):
        """Sort arrow on the header of the sorted column."""
        col, descending = self._sort or (-1, False)
        order = Qt.DescendingOrder if descending else Qt.AscendingOrder
        self.table.horizontalHeader().setSortIndicator(col, order)

    def _add_row(self, row):
        table_row = self.table.rowCount()
        self.table.insertRow(table_row)
        for col, text in row.cells.items():
            item = QTableWidgetItem(text)
            if col in self.NUMERIC:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            elif col == self.COL_LATEST:
                item.setTextAlignment(Qt.AlignCenter)
            if row.loaded:
                item.setBackground(QColor(colors.active))
                item.setForeground(QColor(colors.accent))
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            elif row.other_variant:
                item.setForeground(QColor(colors.muted))
            item.setToolTip("\n".join(row.tips))
            item.setData(Qt.UserRole, row.run_dir)
            self.table.setItem(table_row, col, item)

    def loaded_row(self):
        """Row of the loaded result (-1: not in the table)."""
        return next((row for row in range(self.table.rowCount()) if self.run_at(row) == self.loaded), -1)

    def run_at(self, row):
        """Run folder in the table row (None: no such row)."""
        item = self.table.item(row, self.COL_ID)
        return None if item is None else Path(item.data(Qt.UserRole))

    def _current(self):
        return self.run_at(self.table.currentRow())

    def _activated(self, row, _column):
        run_dir = self.run_at(row)
        if run_dir is not None:
            self.run_selected.emit(run_dir)

    def _load_selected(self):
        run_dir = self._current()
        if run_dir is not None:
            self.run_selected.emit(run_dir)

    def _delete_selected(self):
        run_dir = self._current()
        if run_dir is not None:
            self.delete_requested.emit(run_dir)

    def _show_settings(self):
        run_dir = self._selected_dir()
        if run_dir is not None:
            self.settings_requested.emit(run_dir)

    def _selected_dir(self):
        run_dir = self._current()
        if run_dir is None:
            QMessageBox.information(self, "Hermes", tr("view.select_result_list"))
        return run_dir

    def _open_folder(self):
        run_dir = self._selected_dir()
        if run_dir is not None:
            open_path(self, run_dir, tr("view.result_folder_does_not_exist", path=run_dir))


def _dv_text(dv, mark=""):
    """Δv in m/s with 0.1 m/s precision followed by ``mark`` ("—": unknown)."""
    return "—" if _dv_key(dv) is None else f"{dv:.1f}{mark}"


def _dv_key(dv):
    """Sort key of a Δv: the value, None (always last) when it is unknown."""
    return None if dv is None or dv != dv else dv


def _choice(field, value):
    """Label of a configuration value with a fixed set of options (the value itself if unknown, "" if missing); a
    removed value is shown as the one it loads as (``OLD_CHOICES``)."""
    return _label(CHOICES[field][0], OLD_CHOICES.get(field, {}).get(value, value))


def _label(options, value):
    """Label of a value from ``options`` {value: label key} (the value itself if unknown, "" if missing)."""
    if value is None:
        return ""
    key = options.get(value)
    return value if key is None else tr(key)
