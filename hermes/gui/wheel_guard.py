"""Mouse wheel over the input fields: a field changes its value with the wheel only after it was clicked (it has the
keyboard focus); otherwise the wheel scrolls what is under it."""

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QSlider

FIELDS = (QAbstractSpinBox, QComboBox, QSlider)


class WheelGuard(QObject):
    """Application event filter: a wheel event on a field without the focus is left to its parent (the scroll area
    around it scrolls). An inner line edit does not take the wheel, so it comes to the field itself; the list of an open
    combo box is not a field and scrolls as usual."""

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Polish:
            # Before the field is first shown: Qt gives a WheelFocus widget the focus before the filter gets the wheel.
            if isinstance(watched, FIELDS) and watched.focusPolicy() == Qt.WheelFocus:
                watched.setFocusPolicy(Qt.StrongFocus)
        elif kind == QEvent.Wheel and isinstance(watched, FIELDS) and not watched.hasFocus():
            event.ignore()
            return True
        return False


def install(app):
    """The guard on the application, once: called at the start (the first-run dialog) and by the main window."""
    if app.findChild(WheelGuard) is None:
        app.installEventFilter(WheelGuard(app))
