"""A name edited in place: a pen at the end of the field that shows it (the mission name, the variant list) opens an
editor over the field."""

from PySide6.QtCore import QEvent, QRect, Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QComboBox, QLineEdit, QMessageBox, QStyle, QStyleOptionComboBox,
                               QToolButton)

from hermes.gui import APP_NAME


class NameField(QLineEdit):
    """Shows a name (read-only: a NamePen edits it), a long one from its start."""

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)

    def setText(self, text):
        super().setText(text)
        self.setCursorPosition(0)


class _Editor(QLineEdit):
    """Editor over the field; ``ended``: Enter or the focus gone to another widget (True), Esc (False)."""

    ended = Signal(bool)

    def event(self, event):
        if event.type() == QEvent.ShortcutOverride and event.key() == Qt.Key_Escape:
            event.accept()          # not a shortcut of the window (the Runs drawer closes with Esc)
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            self.ended.emit(event.key() != Qt.Key_Escape)
        else:
            super().keyPressEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        popup = QApplication.activePopupWidget()
        own_menu = event.reason() == Qt.PopupFocusReason and popup is not None and popup.parentWidget() is self
        if not own_menu and event.reason() != Qt.ActiveWindowFocusReason:      # another window: the editing goes on
            self.ended.emit(True)


class NamePen(QToolButton):
    """Pen at the right end of ``field`` (a NameField, or a QComboBox: left of its arrow). A click opens the
    editor with the name; Enter or leaving it confirms, Esc cancels. The field shows the confirmed name all the time, so
    everything that reads it during the editing gets that one. ``rename(name)`` is called with a changed name (without
    the spaces around it) and returns the reason why it is refused (shown to the user; the name stays), or None."""

    SIZE = 20       # [px] the button with its 16 px icon

    def __init__(self, field, tip, rename):
        super().__init__(field)
        self.field = field
        self._rename = rename
        self._editing = False
        self.setObjectName("namePen")
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.setCursor(Qt.ArrowCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.clicked.connect(self.start)
        self.editor = _Editor(field)
        self.editor.setObjectName("nameEditor")
        self.editor.hide()
        self.editor.ended.connect(self._end)
        # The room for the pen: the text of the field ends before it.
        if isinstance(field, QComboBox):
            field.setProperty("pen", True)      # (the theme)
        else:
            field.setTextMargins(0, 0, self.SIZE, 0)
        field.installEventFilter(self)

    def name(self):
        return self.field.currentText() if isinstance(self.field, QComboBox) else self.field.text()

    def eventFilter(self, watched, event):
        if watched is self.field and event.type() in (QEvent.Resize, QEvent.Move, QEvent.Show, QEvent.StyleChange):
            self._place()
        elif event.type() == QEvent.Shortcut and self._editing:
            self.finish()           # a shortcut (e.g. Save) does not take the focus: the name first, then its action
        return False

    def _place(self):
        area = self.field.rect()
        if isinstance(self.field, QComboBox):
            option = QStyleOptionComboBox()
            self.field.initStyleOption(option)
            arrow = self.field.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxArrow, self.field)
            area.setRight(arrow.left() - 1)
        self.setGeometry(QRect(area.right() - self.SIZE - 1, (area.height() - self.SIZE) // 2, self.SIZE, self.SIZE))
        self.editor.setGeometry(area.translated(self.field.pos()))

    def start(self):
        """Opens the editor (not in a locked field)."""
        if self._editing or not self.field.isEnabled():
            return
        self._editing = True
        QApplication.instance().installEventFilter(self)
        self.editor.setParent(self.field.parentWidget())        # inside a combo box the theme gives it no frame
        self.setTabOrder(self, self.editor)
        self._place()
        self.editor.setText(self.name())
        self.editor.selectAll()
        self.editor.show()
        self.editor.raise_()
        self.editor.setFocus()

    def finish(self):
        """Confirms the name being edited, if any: before something that reads or locks the names."""
        self._end(True)

    def _end(self, confirm):
        if not self._editing:       # closing the editor takes its focus: ended once
            return
        self._editing = False
        QApplication.instance().removeEventFilter(self)
        name = self.editor.text().strip()
        if self.editor.hasFocus():
            # Not to a combo box: with the focus it takes the mouse wheel, which would change its entry.
            (self if isinstance(self.field, QComboBox) else self.field).setFocus()
        self.editor.hide()
        if confirm and name != self.name():
            refusal = self._rename(name)
            if refusal:
                QTimer.singleShot(0, self, lambda: self._tell(refusal))

    def _tell(self, text):
        """The message box, once the click that took the focus from the editor is over (a button pressed under a modal
        box would stay pressed)."""
        if QApplication.mouseButtons() != Qt.NoButton:
            QTimer.singleShot(50, self, lambda: self._tell(text))
        elif self.isVisible():
            QMessageBox.information(self.window(), APP_NAME, text)
