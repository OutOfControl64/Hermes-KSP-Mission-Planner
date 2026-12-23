"""Generic widgets of the mission form: number and date fields, range rows, hints, collapsible sections, the toggles
shared with the n-body panel and buttons of an action."""

import math

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QAbstractSpinBox, QComboBox, QDateEdit, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QSpinBox, QStyle, QStyleOptionSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from hermes.gui.settings import settings
from hermes.gui.toggle import ToggleButton
from hermes.i18n import tr
from hermes.mission.config import TOF_MAX_DAYS


def dspin(lo, hi, step, decimals, suffix="", special=None):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setDecimals(decimals)
    if suffix:
        w.setSuffix(suffix)
    if special:
        w.setSpecialValueText(special)
    w.setKeyboardTracking(False)
    return w


def tof_spin():
    """Flight time field of the sequence table: without arrow buttons (typing, the wheel and the arrow keys still change
    it), so the day columns stay narrow and still show 5 digits."""
    w = dspin(1, TOF_MAX_DAYS, 10, 0)
    w.setButtonSymbols(QAbstractSpinBox.NoButtons)
    w.setProperty("compact", True)
    return w


def spin_width(spin, text):
    """Spin box width that shows ``text``: the text plus what the style takes for the frame, padding and arrow
    buttons (the edit field's width from the style, not the spin box's sizeHint, which reserves far more)."""
    opt = QStyleOptionSpinBox()
    spin.initStyleOption(opt)
    opt.rect.setWidth(200)
    edit = spin.style().subControlRect(QStyle.CC_SpinBox, opt, QStyle.SC_SpinBoxEditField, spin).width()
    return spin.fontMetrics().horizontalAdvance(text) + 200 - edit + 8   # 8: line edit margins and the cursor


def header_field(label, spin, tip):
    """A labelled spin box in a frame, for the header next to a section's title (visible also when the section is
    collapsed)."""
    spin.setFixedWidth(spin_width(spin, "1000") - 6)     # a little narrower than the widest value needs
    field = QWidget()
    field.setProperty("headerField", True)
    field.setAttribute(Qt.WA_StyledBackground)
    field.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    field.setToolTip(tip)
    row = QHBoxLayout(field)
    row.setContentsMargins(8, 2, 2, 2)
    row.addWidget(QLabel(label))
    row.addWidget(spin)
    return field


class ToleranceSpin(QSpinBox):
    """A tolerance 10^k edited as its exponent (shown as "1e-6"); tolerance() / setTolerance() give the value."""

    def __init__(self, lo=-12, hi=-1):
        super().__init__()
        self.setRange(lo, hi)
        self.setPrefix("1e")
        self.setKeyboardTracking(False)

    def tolerance(self):
        return 10.0 ** self.value()

    def setTolerance(self, value):
        self.setValue(round(math.log10(value)) if value > 0 else self.minimum())


def spin(lo, hi, suffix="", special=None):
    w = QSpinBox()
    w.setRange(lo, hi)
    if suffix:
        w.setSuffix(suffix)
    if special:
        w.setSpecialValueText(special)
    w.setKeyboardTracking(False)
    return w


def date_field(time_of_day):
    """Date field of a window edge; time_of_day ("T00:00:00") completes the date in the configuration."""
    w = QDateEdit()
    w.setCalendarPopup(True)
    w.setDisplayFormat("yyyy-MM-dd")
    w.setDateRange(QDate(1850, 1, 1), QDate(2149, 12, 31))
    w.time_of_day = time_of_day
    return w


def choice_combo(options):
    """Combo box of a fixed set of values: {value: label translation key}."""
    w = QComboBox()
    for key, label in options.items():
        w.addItem(tr(label), key)
    return w


RANGE_SPACING = 6       # [px] between a range field and the separator
HINT_SPACING = 3        # [px] between a field and the hint under it
HINT_BOTTOM = 3         # [px] below the hint, before the next form row


def range_row(a, b, sep="–", below=None):
    """Two fields next to each other, together as wide as a single field of the form: both stretch equally, the
    separator keeps its width. below: optional hints (under a, under b) in a second line."""
    row = QWidget()
    lay = QGridLayout(row)
    lay.setContentsMargins(0, 0, 0, HINT_BOTTOM if below else 0)
    lay.setVerticalSpacing(HINT_SPACING)
    lay.setHorizontalSpacing(RANGE_SPACING)
    lay.addWidget(a, 0, 0)
    label = QLabel(sep)
    label.setAlignment(Qt.AlignCenter)
    lay.addWidget(label, 0, 1)
    lay.addWidget(b, 0, 2)
    for col, label in zip((0, 2), below or ()):
        lay.addWidget(label, 1, col)
    lay.setColumnStretch(0, 1)
    lay.setColumnStretch(2, 1)
    return row


def with_hint(field, hint):
    """A field with a hint under it (e.g. the target orbit under the eccentricity), as one form field."""
    block = QWidget()
    lay = QVBoxLayout(block)
    lay.setContentsMargins(0, 0, 0, HINT_BOTTOM)
    lay.setSpacing(HINT_SPACING)
    lay.addWidget(field)
    lay.addWidget(hint)
    return block


class CollapsibleSection(QWidget):
    """A form section that can be collapsed: a header button with an arrow and the section's title above its
    group box (shown without a title, so without the title's top margin). The state is remembered in the settings
    (``form_sections/<key>``). header: optional widget next to the title, visible also when collapsed."""

    def __init__(self, box, key, header=None, expanded=True):
        super().__init__()
        self.box, self.key, self.header, self.default_expanded = box, key, header, expanded
        self.button = QToolButton()
        self.button.setText(box.title())
        self.button.setCheckable(True)
        self.button.setChecked(True)
        self.button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.button.setAutoRaise(True)
        self.button.setArrowType(Qt.DownArrow)
        self.button.setToolTip(tr("form.section_toggle_tip"))
        font = self.button.font()
        font.setBold(True)
        self.button.setFont(font)
        box.setTitle("")
        box.setProperty("collapsible", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        if header is None:
            layout.addWidget(self.button)
        else:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(self.button)
            row.addSpacing(6)
            row.addWidget(header)
            row.addStretch(1)
            layout.addLayout(row)
        layout.addWidget(box)
        self.button.toggled.connect(self._toggled)

    def set_content_enabled(self, enabled):
        """Locks the section's fields (and its header field) but not the arrow button, so a locked form can still
        be looked through."""
        self.box.setEnabled(enabled)
        if self.header is not None:
            self.header.setEnabled(enabled)

    def _toggled(self, expanded):
        self.box.setVisible(expanded)
        self.button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        settings().setValue(f"form_sections/{self.key}", expanded)

    def restore(self):
        """Expanded or collapsed as last time (at first as given to the constructor)."""
        default = "true" if self.default_expanded else "false"
        expanded = str(settings().value(f"form_sections/{self.key}", default)).lower() != "false"
        self.button.setChecked(expanded)
        self._toggled(expanded)

    @property
    def expanded(self):
        return self.button.isChecked()


class ActionButton(QPushButton):
    """A button of ``action`` (QAction): its text, tooltip and enabled state are the action's, a click triggers it. So
    several buttons of one action cannot differ."""

    def __init__(self, action):
        super().__init__()
        self._action = action
        action.changed.connect(self._update)
        self.clicked.connect(action.trigger)
        self._update()

    def _update(self):
        self.setText(self._action.text())
        self.setToolTip(self._action.toolTip())
        self.setEnabled(self._action.isEnabled())


def hint(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("hint", True)
    return label


def warm_start_button(tip, on_text, off_text):
    """"Start from the previous result" toggle of both models (conic: the optimization, n-body: the shooting).
    Off = from scratch."""
    return ToggleButton(tr("form.warm_start"), tip, on_text, off_text)


def multiple_shooting_button():
    """The n-body method as a toggle."""
    return ToggleButton(tr("form.multiple_shooting"), tr("form.leg_leg_shooting_fast_few"),
                        tr("form.multiple_shooting_on"), tr("form.multiple_shooting_off"),
                        on_value="multiple_shooting", off_value="sequential")
