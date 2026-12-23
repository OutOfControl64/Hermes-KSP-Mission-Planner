"""On/off button of a setting (the mission form, the n-body panel, the run row)."""

from PySide6.QtWidgets import QPushButton, QSizePolicy

from hermes.i18n import tr

ON_MARK, OFF_MARK = "✓", "✕"


class ToggleButton(QPushButton):
    """An on/off setting as a checkable button with a fixed name: blue when on, red when off
    (QPushButton[toggle="true"] in the theme), with ✓ after the name when on and ✕ when off. on_value / off_value
    are the configuration values of the two states (value() / setValue()); the tooltip is the setting's description
    followed by the active state."""

    def __init__(self, text, tip, on_text, off_text, on_value=True, off_value=False):
        super().__init__(text)
        self.on_value, self.off_value = on_value, off_value
        self._name, self._tip, self._on_text, self._off_text = text, tip, on_text, off_text
        self.setCheckable(True)
        self.setProperty("toggle", True)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)     # its natural width, not the form's field width
        self.toggled.connect(self._update)
        self._update(self.isChecked())

    def value(self):
        return self.on_value if self.isChecked() else self.off_value

    def setValue(self, value):
        self.setChecked(value == self.on_value)

    def natural_width(self):
        """The wider of the on and off widths, for a fixed width that fits both states."""
        width = 0
        for mark in (ON_MARK, OFF_MARK):
            self.setText(f"{self._name} {mark}")
            width = max(width, self.sizeHint().width())
        self._update(self.isChecked())
        return width

    def _update(self, on):
        self.setText(f"{self._name} {ON_MARK if on else OFF_MARK}")
        state = tr("common.toggle_on", state=self._on_text) if on else tr("common.toggle_off", state=self._off_text)
        self.setToolTip(f"{self._tip}\n\n{state}")
