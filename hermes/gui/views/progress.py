"""Progress tab: best-Δv plot and log of the optimization and of the n-body recomputation."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import Formatter, MaxNLocator
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QSplitter, QStackedWidget, QVBoxLayout, QWidget

from hermes.report.palette import colors
from hermes.mission import run_store
from hermes.report.labels import progress_line
from hermes.gui.theme import hint
from hermes.gui.views.common import figure_canvas, log_view, remember_split
from hermes.i18n import N_, tr
from hermes.i18n.fmt import fmt_num

# Conic page: a value that was the best for less than this share of the charted computation units may run off the top
# of the Y axis.
_Y_TOP_SHARE = 0.02

# Status line of the patched-conics page by optimize.Progress.phase.
_STATUS = {"search": N_("view.status_search"), "growth": N_("view.status_growth"), "hops": N_("view.status_hops"),
           "polishing": N_("view.status_polishing"), "end": N_("view.status_finished")}
# Labels of the phase marks by run_store.conic_phase_mark code.
_MARKS = {run_store.CONIC_PHASE_HOPS: N_("view.mark_hops"), run_store.CONIC_PHASE_POLISHING: N_("view.mark_polishing"),
          run_store.CONIC_PHASE_GROWTH: N_("view.mark_growth")}


class _FullNumberFormatter(Formatter):
    """Y tick labels as full numbers with spaces between thousands, never with an offset or scientific notation.
    All ticks of the axis share the smallest number of decimals (0-6) that shows every tick exactly, so that
    neighbouring ticks never print the same text."""

    def format_ticks(self, values):
        values = [float(v) for v in values]
        if not values:
            return []
        steps = [abs(b - a) for a, b in zip(values, values[1:]) if b != a]
        tol = 1e-6 * min(steps) if steps else 1e-9
        decimals = next((d for d in range(7) if all(abs(v - round(v, d)) <= tol for v in values)), 6)
        return [fmt_num(v, decimals) for v in values]

    def __call__(self, x, pos=None):
        x = float(x)
        if x.is_integer():
            return fmt_num(x, 0)
        text = fmt_num(x, 6).rstrip("0")
        return text.rstrip(".")


class _ProgressPage(QWidget):
    """Status, best-Δv plot and log of one model. A page given a ``log`` shows it but leaves writing, clearing and
    restoring it to the log's owner."""

    def __init__(self, xlabel, ylabel, split_key, xmax, xmin=0, drop_start=True, clip_top=False, log=None):
        super().__init__()
        self.xlabel, self.ylabel = xlabel, ylabel
        self.xmin = xmin                   # X axis from xmin (when the plot has more than the starting point);
                                           # None: from the first drawn point (0 while nothing is drawn)
        self.xmax = self.min_xmax = xmax   # X axis up to at least xmax, then grows with the data
        self.drop_start = drop_start       # the starting point is drawn only while it is alone
        self.clip_top = clip_top           # Y axis ignores values that were the best only for a moment (see _set_ylim)
        self.fig = Figure(facecolor=colors.bg)
        self.canvas = figure_canvas(self.fig)
        # The plot, or a note instead of it (show_note).
        self.note = hint(QLabel(""))
        self.note.setAlignment(Qt.AlignCenter)
        self.note.setWordWrap(True)
        self.plot = QStackedWidget()
        self.plot.addWidget(self.canvas)
        self.plot.addWidget(self.note)
        self.own_log = log is None
        self.log = log_view() if log is None else log
        self.status = QLabel("")
        self.status.setStyleSheet("font-size: 12pt; font-weight: bold;")
        # Plot and log separated by a movable divider.
        self.split = QSplitter(Qt.Vertical)
        self.split.addWidget(self.plot)
        self.split.addWidget(self.log)
        self.split.setChildrenCollapsible(False)
        remember_split(self.split, split_key, [500, 220])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.status)
        layout.addWidget(self.split, 1)
        self.reset()

    def reset(self):
        self.times, self.values, self.marks = [], [], []
        self.mark_keys = []
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(colors.bg)
        for spine in self.ax.spines.values():
            spine.set_color(colors.orbit)
        self.ax.tick_params(colors=colors.muted)
        self.ax.set_xlabel(self.xlabel, color=colors.muted)
        self.ax.set_ylabel(self.ylabel, color=colors.muted)
        self.ax.grid(color=colors.orbit, alpha=0.3)
        self.ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        self.ax.yaxis.set_major_formatter(_FullNumberFormatter())
        (self.line,) = self.ax.plot([], [], color=colors.accent, lw=2, drawstyle="steps-post")
        self._set_xlim()
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self.show_note(None)
        for log in self._logs():
            log.clear()
        self.show_status()

    def show_status(self, *parts):
        """Status line: ``parts`` - (text key, its fields), one after another."""
        self.status_parts = parts
        self.status.setText("".join(tr(key, **fields) for key, fields in parts))

    def show_note(self, key):
        """The text of ``key`` in place of the plot; None: the plot."""
        self.note_key = key
        self.note.setText("" if key is None else tr(key))
        self.plot.setCurrentWidget(self.canvas if key is None else self.note)

    def point(self, x, y):
        self.points([(x, y)])

    def points(self, pts):
        for x, y in pts:
            self.times.append(x)
            self.values.append(y)
        # The starting point (unoptimized n-body start) usually has a Δv orders of magnitude larger and
        # flattens the rest of the plot - with drop_start we draw it only while there is nothing else.
        start = next((i for i, x in enumerate(self.times) if x != self.times[0]), 0) if self.drop_start else 0
        self.line.set_data(self.times[start:], self.values[start:])
        self._set_ylim(self.times[start:], self.values[start:])
        self._set_xlim(self.times[start:])
        self.canvas.draw_idle()

    def _set_ylim(self, times, values):
        """Y axis autoscaled to all drawn values; with clip_top the top is the largest value that was the best for at
        least _Y_TOP_SHARE of the charted X span (the last value always counts), the larger ones run off the axes."""
        if self.clip_top and values:
            span = times[-1] - times[0]
            counted = []                       # values of the runs of equal values that count
            for i, v in enumerate(values):
                if i and v == values[i - 1]:
                    continue
                nxt = next((j for j in range(i + 1, len(values)) if values[j] != v), None)
                end = times[-1] if nxt is None else times[nxt]
                if nxt is None or end - times[i] >= _Y_TOP_SHARE * span:
                    counted.append(v)
            top, low = max(counted), min(values)
            if top > low:
                m = 0.05 * (top - low)
                self.ax.set_ylim(low - m, top + m)
                return
        self.ax.set_autoscaley_on(True)
        self.ax.relim()
        self.ax.autoscale_view(scalex=False)

    def mark(self, x, key):
        """A phase that begins at ``x``: a thin dashed vertical line with the text of ``key`` at the top of the axes.
        The labels alternate between two rows: a short phase (the leg-by-leg build is a few units) puts two marks close
        together."""
        row = len(self.marks) % 2
        self.marks.append(x)
        self.mark_keys.append(key)
        self.ax.axvline(x, color=colors.muted, lw=0.8, ls="--")
        self.ax.annotate(tr(key), (x, 1), xycoords=self.ax.get_xaxis_transform(), xytext=(3, -3 - 11 * row),
                         textcoords="offset points", ha="left", va="top", fontsize=8, color=colors.muted)
        self._set_xlim(list(self.line.get_xdata()))
        self.canvas.draw_idle()

    def _set_xlim(self, drawn=()):
        """X axis from xmin; the starting point (drawn alone, before the first step) is not cut off. Without xmin
        the axis begins at the first drawn point and is at least 1 wide."""
        right = max([self.xmax, *self.times, *self.marks])
        if self.xmin is None:
            left = min(drawn) if len(drawn) else 0
            self.ax.set_xlim(left, max(right, left + 1))
            return
        self.ax.set_xlim(min([self.xmin, *drawn]), right)

    def _logs(self):
        return [self.log] if self.own_log else []

    def write(self, text):
        for log in self._logs():
            log.appendPlainText(run_store.stamped(text))

    def restore(self, pts, lines, status, xmax=None, marks=(), note=None):
        """Saved run: plot, log and status (parts as in ``show_status``); ``marks`` - (x, label key) of the phases that
        began; ``note`` - key of a text shown instead of the plot."""
        self.xmax = self.min_xmax if xmax is None else xmax
        self.reset()
        self.show_note(note)
        if pts:
            self.points(pts)
        for x, key in marks:
            self.mark(x, key)
        for log in self._logs():
            log.setPlainText("\n".join(lines))
        self.show_status(*status)

    def take_over(self, other):
        """The plot, the log and the status of ``other`` (the same page of the window this one replaces), its texts in
        the current language; also those of a computation that are not saved."""
        self.restore(list(zip(other.times, other.values)), other.log.toPlainText().split("\n"), other.status_parts,
                     xmax=other.xmax, marks=list(zip(other.marks, other.mark_keys)), note=other.note_key)


class ProgressView(QWidget):
    """Computation progress: optimization in the patched-conics model or the n-body recomputation - depending on the
    workflow step the main window shows (show_model). ``nbody_log``: the log the n-body page shows (the main window's
    log of the n-body recalculation and the corrections, ``NbodyView.log``); None: a log of its own."""

    def __init__(self, nbody_log=None):
        super().__init__()
        # The patched-conics axis is the number of computation units completed (run_store.ConicUnits) from 0,
        # growing with the data (no point of the random population is drawn, so the first point stays); Y in m/s;
        # the n-body axis goes from iteration 1 (the starting point, iteration 0, is not drawn next to the others)
        # to 5 at least.
        self.conic = _ProgressPage(tr("view.computation_units"), tr("view.best_dv_m_s"), "split_progress_conic", 1,
                                   drop_start=False, clip_top=True)
        self.units = run_store.ConicUnits()
        self.nbody = _ProgressPage(tr("view.multiple_shooting_iteration"), tr("view.n_body_dv_m_s"),
                                   "split_progress_nbody", 5, xmin=1, log=nbody_log)
        self.nbody.show_status((N_("view.no_n_body_recalculation_session"), {}))
        self.pages = QStackedWidget()
        self.pages.addWidget(self.conic)
        self.pages.addWidget(self.nbody)
        layout = QVBoxLayout(self)
        layout.addWidget(self.pages)

    # Patched-conics model (existing API).
    @property
    def log(self):
        return self.conic.log

    @property
    def status(self):
        return self.conic.status

    def show_model(self, nbody):
        """The n-body recomputation's progress and log (nbody True: the N-body and Flight steps) or the
        optimization's."""
        self.pages.setCurrentWidget(self.nbody if nbody else self.conic)

    def reset(self):
        """New optimization."""
        self.conic.xmax = self.conic.min_xmax
        self.conic.reset()
        self.units = run_store.ConicUnits()

    def add(self, p):
        x = self.units(p)
        # Before found, best_dv is only the random population's best; a report with an unchanged point adds nothing.
        page = self.conic
        if p.found and (not page.times or (page.times[-1], page.values[-1]) != (x, p.best_dv)):
            page.point(x, p.best_dv)
        mark = run_store.conic_phase_mark(p)
        if mark is not None:
            page.mark(x, _MARKS[mark])
        status = (_STATUS[p.phase], {"done": p.done, "total": p.total, "dv": p.best_dv / 1000, "s": p.elapsed})
        self.conic.show_status(status, *([(N_("view.interrupted"), {})] if p.stopped else []))
        line = progress_line(p)
        if line:
            self.write(line)

    def write(self, text):
        self.conic.write(text)

    def restore(self, run_dir):
        """Saved progress of the result: optimization (optimize.log, progress.json) and the last n-body
        recomputation (progress.json; nbody.log only into a log of the page's own)."""
        run_dir = Path(run_dir)
        pts = run_store.load_progress(run_dir)
        conic = [(x, dv) for x, dv, _ in pts["conic_units"]]
        lines = run_store.read_log(run_dir / run_store.OPTIMIZE_LOG)
        note = None
        if conic:
            status = (N_("view.saved_optimisation_run_best_dv"),
                      {"dv": conic[-1][1] / 1000, "s": pts["conic_units"][-1][2]})
        elif pts["conic"]:     # a run saved when the chart was drawn against time: no chart
            status = (N_("view.saved_optimisation_run_best_dv"),
                      {"dv": pts["conic"][-1][1] / 1000, "s": pts["conic"][-1][0]})
            note = N_("view.no_unit_progress_chart")
        elif lines:
            status = N_("view.saved_optimisation_log"), {}
        else:
            status = N_("view.result_has_no_saved_optimisation"), {}
        marks = [(x, _MARKS[int(code)]) for x, code in pts["conic_unit_phases"] if int(code) in _MARKS]
        self.conic.restore(conic, lines, [status], marks=marks, note=note)
        nbody = pts["nbody"]
        lines = run_store.read_log(run_dir / run_store.NBODY_FILES["log"])
        if nbody:
            status = N_("view.saved_n_body_run_iteration"), {"it": nbody[-1][0], "dv": nbody[-1][1]}
        elif lines:
            status = N_("view.saved_n_body_recalculation_log"), {}
        else:
            status = N_("view.no_n_body_recalculation_result"), {}
        self.nbody.restore(nbody, lines, [status])

    def take_over(self, other):
        """The pages of ``other``, the Progress tab of the window this one replaces."""
        self.units = other.units
        self.conic.take_over(other.conic)
        self.nbody.take_over(other.nbody)

    # N-body recomputation.
    def reset_nbody(self):
        self.nbody.reset()
        self.nbody.show_status((N_("common.n_body_principia_recalculation"), {}))

    def add_nbody(self, iteration, dv):
        """Multiple-shooting optimization iteration (0 - starting point)."""
        if self.nbody.times and iteration <= self.nbody.times[-1]:
            self.nbody.reset()        # the computation started again (after a crash of its process)
        self.nbody.point(iteration, dv)
        self.nbody.show_status((N_("view.multiple_shooting_iteration_dv_dv"), {"it": iteration, "dv": dv}))

    def nbody_done(self, key):
        """The recalculation ended: the status text of ``key``."""
        self.nbody.show_status((key, {}))
