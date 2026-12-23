"""Workflow bar of the main window: the mission and variant group and the numbered workflow steps (Search, not
available yet, Plan, N-body, Flight) as pills switched like tabs; the selected step decides what the result area shows."""

from enum import Enum

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy, QSpacerItem,
    QStackedWidget, QVBoxLayout, QWidget,
)

from hermes.gui.theme import compact
from hermes.i18n import N_, tr


class WorkflowStep(Enum):
    """A step the main window is organised by (glossary: Workflow step), in the order of the bar."""
    SEARCH = "search"  # the search for transfers: not available yet (_UNAVAILABLE), it has only a pill
    PLAN = "plan"      # the conic phase: the plan of the loaded run
    NBODY = "nbody"    # the n-body recalculation of the loaded run (Principia)
    FLIGHT = "flight"  # the flight in the game: sending the plan, corrections from the game state


# Pill texts of each step: (name, muted text after it or None, tooltip) translation keys, in the order of the bar; the
# pills are numbered from 0 (Search).
_PILLS = {
    WorkflowStep.SEARCH: (N_("workflow.search"), None, N_("workflow.search_tip")),
    WorkflowStep.PLAN: (N_("workflow.plan"), None, N_("workflow.plan_tip")),
    WorkflowStep.NBODY: (N_("workflow.nbody"), None, N_("workflow.nbody_tip")),
    WorkflowStep.FLIGHT: (N_("workflow.flight"), N_("workflow.flight_model"), N_("workflow.flight_tip")),
}
# Steps the application does not have yet: a disabled pill with this state line (translation key), never selected.
_UNAVAILABLE = {WorkflowStep.SEARCH: N_("workflow.search_state")}


def _restyle(widget, **properties):
    """Sets dynamic properties the theme's selectors read and re-applies the style sheet."""
    for name, value in properties.items():
        widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _text_width(button, text):
    """Width the button needs with ``text``."""
    shown = button.text()
    button.setText(text)
    width = button.sizeHint().width()
    button.setText(shown)
    return width


class WorkflowPill(QPushButton):
    """One step: number badge, name with a muted text (``model``) or a toggle (``set_toggle``) after it and a state
    line below the name (``WorkflowPill`` in the theme). Checkable; the bar keeps the pills exclusive. Short of room (a
    narrow window) the pill drops the muted text, so the workflow bar does not widen the window; the bar can reduce it
    to the badge (``set_badge_only``)."""

    def __init__(self, number, name, model, tip):
        super().__init__()
        self.tip = tip
        self.setToolTip(tip)
        self.setCheckable(True)
        # Width from minimumSizeHint up to sizeHint; height of the bar less WorkflowBar.PILL_MARGIN.
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.badge = QLabel(str(number))
        self.badge.setAlignment(Qt.AlignCenter)
        self.name = QLabel(name)
        self.model = QLabel(model)
        self.state = QLabel("")
        for label, role in ((self.badge, "badge"), (self.name, "name"), (self.model, "model"),
                            (self.state, "state")):
            label.setProperty("role", role)
            label.setAttribute(Qt.WA_TransparentForMouseEvents)   # the click goes to the button
        self._toggle = self._slot = None      # set_toggle
        self._badge_only = False
        title = self._title = QHBoxLayout()
        title.setContentsMargins(0, 0, 0, 0)
        title.setSpacing(self.TITLE_SPACING)
        title.addWidget(self.name)
        title.addWidget(self.model)
        title.addStretch(1)
        text = QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(0)
        text.addStretch(1)
        text.addLayout(title)
        text.addWidget(self.state)
        text.addStretch(1)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(8)
        layout.setSizeConstraint(QLayout.SetNoConstraint)   # the size hints below decide (the model text may hide)
        layout.addWidget(self.badge, 0, Qt.AlignVCenter)
        layout.addLayout(text, 1)
        self.toggled.connect(self._selected)
        self._selected(False)

    MIN_WIDTH = 200     # with room, the pills keep their width when the state line changes (up to a long Δv)
    TITLE_SPACING = 6

    def _width(self, model):
        """Width the content needs, with or without the model text (hidden or not: computed from the hints)."""
        margins = self.layout().contentsMargins()
        title = self.name.sizeHint().width()
        if model and self.model.text():
            title += self.TITLE_SPACING + self.model.sizeHint().width()
        if self._slot is not None:
            title += self.TITLE_SPACING + self._slot.width()
        return (margins.left() + margins.right() + self.badge.sizeHint().width() + self.layout().spacing()
                + max(title, self.state.sizeHint().width()))

    def least_width(self, badge_only):
        """Least width of the pill, reduced to the badge or whole (whichever it is now)."""
        if not badge_only:
            return self._width(False)
        margins = self.layout().contentsMargins()
        return margins.left() + self.badge.sizeHint().width() + margins.right()

    def sizeHint(self):
        # The labels are children in a layout, not the button's text: its size comes from the labels.
        hint = self.layout().totalSizeHint().expandedTo(super().sizeHint())
        hint.setWidth(self.least_width(True) if self._badge_only else max(self._width(True), self.MIN_WIDTH))
        return hint

    def minimumSizeHint(self):
        hint = self.sizeHint()
        hint.setWidth(self.least_width(self._badge_only))
        return hint

    @property
    def badge_only(self):
        return self._badge_only

    def set_badge_only(self, on):
        """Only the number badge (the tooltip says the rest), or the whole pill."""
        self._badge_only = on
        self.name.setVisible(not on)
        self.state.setVisible(not on)
        self._fit_model()
        self.updateGeometry()

    def _fit_model(self):
        self.model.setVisible(not self._badge_only and bool(self.model.text()) and self.width() >= self._width(True))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_model()

    def set_toggle(self, toggle):
        """``toggle`` (ToggleButton) after the step's name. It lies over the pill as its sibling, not its child: a click
        or the mouse over it is not the pill's, and it can be used or locked whatever the pill's state."""
        self._toggle = compact(toggle)
        toggle.setParent(self.parentWidget())
        toggle.setFixedSize(toggle.natural_width(), toggle.sizeHint().height())
        slot = self._slot = QLabel()            # its place in the pill's layout (a label: transparent in the theme)
        slot.setFixedSize(toggle.size())
        slot.setAttribute(Qt.WA_TransparentForMouseEvents)
        slot.installEventFilter(self)
        self._title.insertWidget(1, slot, 0, Qt.AlignVCenter)
        QWidget.setTabOrder(self, toggle)
        toggle.show()
        self.updateGeometry()

    def _place_toggle(self):
        if self._toggle is not None:
            self._toggle.move(self.mapToParent(self._slot.mapTo(self, QPoint(0, 0))))
            self._toggle.raise_()

    def moveEvent(self, event):
        super().moveEvent(event)
        self._place_toggle()

    def eventFilter(self, watched, event):
        if watched is self._slot and event.type() in (QEvent.Move, QEvent.Resize):
            self._place_toggle()
        return super().eventFilter(watched, event)

    def _selected(self, on):
        for label in (self.badge, self.name):
            _restyle(label, selected=on)

    def set_state(self, text, done):
        self.state.setText(text)
        _restyle(self.state, done=done)
        self.updateGeometry()         # a longer state line may need a wider pill
        self._fit_model()


class WorkflowBar(QWidget):
    """The framed mission and variant group, the workflow steps as numbered pills joined by arrows (with a toggle of the
    step's computation on them, ``set_toggle``), and at the right end the start and Stop buttons of the selected step's
    computation or the step's other main action (``set_run_controls``; a step without them leaves the end empty).
    ``select`` changes the step without a signal; a click on a pill emits ``step_selected``. In a window too narrow for
    all the pills the one of the step that is not available yet is reduced to its number (``_fit_unavailable``); the
    others stay whole."""

    PILL_MARGIN = 5     # [px] above and below the pills and the run controls: lower than the mission group's frame
    PILL_INDENT = 9     # [px] from the result area's left edge to the first pill (align)
    START_GROWTH = 2    # widest start button, in its least widths: it takes the room the pills leave

    step_selected = Signal(object)    # WorkflowStep chosen by the user

    def __init__(self):
        super().__init__()
        # Framed group the main window fills with the mission row and the variant row (set_group_rows).
        self.mission_group = QFrame()
        self.mission_group.setObjectName("missionGroup")
        grid = self._group_layout = QGridLayout(self.mission_group)
        grid.setContentsMargins(8, 4, 8, 4)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        for row in range(2):
            grid.setRowStretch(row, 1)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._pills = {}
        self._reduced = False       # the pills of the unavailable steps show only their numbers (_fit_unavailable)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 1, 4, 2)
        layout.setSpacing(0)            # explicit spacings: the gap after the group may be narrower than them
        layout.addWidget(self.mission_group)
        # Room between the group and the first pill (align: the pills start over the result area).
        self._gap = QSpacerItem(16, 0, QSizePolicy.Fixed, QSizePolicy.Minimum)
        layout.addItem(self._gap)
        pills = QHBoxLayout()
        pills.setContentsMargins(0, self.PILL_MARGIN, 0, self.PILL_MARGIN)
        pills.setSpacing(0)
        layout.addLayout(pills)
        for number, (step, (name, model, tip)) in enumerate(_PILLS.items()):
            if number > 0:
                arrow = QLabel("→")
                arrow.setObjectName("workflowArrow")
                pills.addItem(QSpacerItem(8, 0, QSizePolicy.Maximum))       # the gaps close in a narrow window
                pills.addWidget(arrow)
                pills.addItem(QSpacerItem(8, 0, QSizePolicy.Maximum))
            pill = self._pills[step] = WorkflowPill(number, tr(name), tr(model) if model else "", tr(tip))
            pill.clicked.connect(lambda _=False, s=step: self.step_selected.emit(s))
            self._group.addButton(pill)
            pills.addWidget(pill)
            if step in _UNAVAILABLE:
                pill.setCheckable(False)
                pill.setEnabled(False)
                pill.set_state(tr(_UNAVAILABLE[step]), done=False)
        # The run controls in the free room at the right end, a page per step (an empty one for a step without them): the
        # room is the same in every step.
        self._run_controls = QStackedWidget()
        self._no_controls = QWidget()
        self._run_controls.addWidget(self._no_controls)
        self._run_pages = {}                        # step -> its page
        self._start_buttons, self._stop_buttons = [], []        # of all the pages: equally wide
        self._start_width = self._stop_width = 0    # least widths for the widest text of all the pages
        layout.addWidget(self._run_controls, 1)
        self.select(WorkflowStep.PLAN)

    def set_group_rows(self, *rows):
        """The group's rows (mission, variant), each (label, field, buttons): the labels, the fields and the buttons
        line up; the fields take the group's free room, the buttons (but those of a fixed width) fill their column."""
        grid = self._group_layout
        grid.setColumnStretch(1, 1)
        for r, (label, field, buttons) in enumerate(rows):
            grid.addWidget(label, r, 0)
            grid.addWidget(field, r, 1)
            line = QHBoxLayout()
            line.setSpacing(4)
            for button in buttons:
                button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                line.addWidget(button, 1)
            grid.addLayout(line, r, 2)

    def set_toggle(self, step, toggle):
        """``toggle`` (ToggleButton), an option of the step's computation, on the step's pill: shown in every step."""
        self._pills[step].set_toggle(toggle)
        for pill in self._pills.values():       # the names of all the pills at one height
            pill.name.setMinimumHeight(max(pill.name.minimumHeight(), toggle.height()))

    def set_run_controls(self, step, start, stop=None):
        """The start and the Stop button of a step's computation at the right end of the bar, as high as the pills and
        shown while the step is selected. The start button is wider when the window has room, Stop is as wide as its
        longest text; Stop ends at the bar's right end. Without ``stop`` the start button (another main action of the
        step then) ends there itself, with the same least and greatest width."""
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(12, self.PILL_MARGIN, 0, self.PILL_MARGIN)       # 12: the gap after the pills
        row.setSpacing(6)
        # Free room goes to the start button (the stretch) up to its maximum width, only the rest to the spacer.
        row.addItem(QSpacerItem(0, 0, QSizePolicy.Expanding, QSizePolicy.Minimum))
        row.addWidget(compact(start), 1)
        start.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._start_width = max(self._start_width, _text_width(start, start.text()))
        self._start_buttons.append(start)
        if stop is not None:
            compact(stop)
            stop.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
            row.addWidget(stop)
            self._stop_buttons.append(stop)
            self._stop_width = max(self._stop_width, *(_text_width(stop, text)
                                                       for text in (stop.text(), tr("window.skip_polishing"))))
        for button in self._start_buttons:
            button.setMinimumWidth(self._start_width)
            button.setMaximumWidth(self.START_GROWTH * self._start_width)
        for button in self._stop_buttons:
            button.setFixedWidth(self._stop_width)
        self._run_pages[step] = page
        self._run_controls.addWidget(page)
        self._show_run_controls()

    def _show_run_controls(self):
        self._run_controls.setCurrentWidget(self._run_pages.get(self.step(), self._no_controls))

    def align(self, group_right, pills_left):
        """The mission group widened to end at ``group_right`` and the first pill moved to start PILL_INDENT
        right of ``pills_left`` (x in this bar's coordinates; the main window passes the left panel's right edge and
        the result area's left edge at the panel's minimum width). Neither is made narrower than its content needs."""
        group, layout = self.mission_group, self.layout()
        group.setMinimumWidth(max(group_right - group.x(), group.minimumSizeHint().width()))
        layout.activate()
        pill = next(iter(self._pills.values()))
        # Spacing of the layout around the gap item, whatever the style adds there.
        extra = pill.x() - group.geometry().right() - 1 - self._gap.sizeHint().width()
        gap = max(0, pills_left + self.PILL_INDENT - group.geometry().right() - 1 - extra)
        if gap != self._gap.sizeHint().width():
            self._gap.changeSize(gap, 0, QSizePolicy.Fixed, QSizePolicy.Minimum)
            layout.invalidate()
            layout.activate()
            self._fit_unavailable()

    def _spare_width(self):
        """What the pills of the unavailable steps give up when they are reduced to their numbers."""
        return sum(p.least_width(False) - p.least_width(True) for p in map(self._pills.get, _UNAVAILABLE))

    def minimumSizeHint(self):
        """With the pills of the unavailable steps reduced, also while they are whole: so the window can shrink."""
        hint = super().minimumSizeHint()
        if not self._reduced:
            hint.setWidth(hint.width() - self._spare_width())
        return hint

    def _fit_unavailable(self):
        """The pills of the unavailable steps whole when the bar has room for all the pills whole, otherwise reduced to
        their numbers. Decided by the bar's width and its contents alone, not by the present look."""
        layout = self.layout()
        layout.activate()
        reduced = self.width() < self.minimumSizeHint().width() + self._spare_width()
        if reduced != self._reduced:
            self._reduced = reduced
            for step in _UNAVAILABLE:
                self._pills[step].set_badge_only(reduced)
            layout.activate()           # before the next painting: no picture in between

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_unavailable()

    def event(self, event):
        done = super().event(event)
        if event.type() == QEvent.LayoutRequest:        # the contents need another width (a state line, the group)
            self._fit_unavailable()
        return done

    def pill(self, step):
        """The button of a step (tests click it)."""
        return self._pills[step]

    def step(self):
        """The selected step."""
        return next(s for s, pill in self._pills.items() if pill.isChecked())

    def select(self, step):
        """Selects a step without emitting ``step_selected`` (one of ``_UNAVAILABLE`` cannot be selected)."""
        self._pills[step].setChecked(True)
        self._show_run_controls()

    def set_state(self, step, text, done=False):
        """State line of a step: green when the step has a result (``done``), muted otherwise."""
        self._pills[step].set_state(text, done)

    def set_enabled(self, step, enabled, hint=""):
        """A disabled step cannot be selected; ``hint`` (its tooltip then) says why."""
        pill = self._pills[step]
        pill.setEnabled(enabled)
        pill.setToolTip(pill.tip if enabled or not hint else hint)
