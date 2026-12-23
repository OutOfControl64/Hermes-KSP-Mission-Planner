"""Runs drawer: the saved runs of the mission (``HistoryView``) in a panel over the right part of the window's
result area, opened by the Runs button in the row of the result tabs; its left edge can be dragged to widen it over
the whole window."""

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from hermes.gui.settings import settings
from hermes.i18n import tr


class RunsDrawer(QFrame):
    """A panel over the right part of ``area`` (the main window's central widget) holding ``history``: a child of the
    window, not a window itself (nothing else is blocked), right-aligned with ``area``, from under the row of
    ``tab_bar`` at its top (the button is in that row) to its bottom. The grip on its left edge changes the width, up to the window's full width (then it also covers the left
    panel); a double click on the grip switches between the full and the default width. The width chosen with the grip
    is remembered in the settings. ``button`` (checkable) opens and closes the drawer and shows whether it is open.
    It closes on its ✕, on Esc in the window, on a click in the window outside it and the button, and when a run is
    chosen in it (the main window connects that). Dialogs it opens (settings of a run, deleting one) leave it open."""

    MIN_WIDTH = 480          # [px] the narrowest the grip makes it
    DEFAULT_MIN = 760        # [px] default width: wide enough for the table's main columns ...
    SHARE = 0.6              # ... or this share of the area's width, when that is more
    WIDTH_KEY = "runs_drawer/width"     # settings: the width chosen with the grip [px], missing: the default width
    FULL_KEY = "runs_drawer/full"       # settings: the full window width chosen by a double click on the grip

    def __init__(self, area, history, button, tab_bar):
        super().__init__(area.window())
        self.setObjectName("runsDrawer")
        self.area, self.history, self.button, self.tab_bar = area, history, button, tab_bar
        s = settings()
        self._width = int(s.value(self.WIDTH_KEY, 0) or 0) or None   # None: the default width
        self._full = str(s.value(self.FULL_KEY, False)).lower() == "true"
        self.grip = DrawerGrip(self)
        title = QLabel(tr("window.runs_title"))
        title.setObjectName("drawerTitle")
        close = QPushButton("✕")
        close.setToolTip(tr("window.runs_close_tip"))
        close.setFixedWidth(34)
        close.clicked.connect(self.close_drawer)
        head = QHBoxLayout()
        head.addWidget(title, 1)
        head.addWidget(close)
        self._column = QVBoxLayout()
        self._column.setContentsMargins(4, 6, 6, 6)
        self._column.addLayout(head)
        self._column.addWidget(history, 1)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.grip)
        layout.addLayout(self._column, 1)
        self.escape = QShortcut(QKeySequence(Qt.Key_Escape), area.window(), self.close_drawer)
        self.escape.setContext(Qt.WindowShortcut)
        self.escape.setEnabled(False)
        self._outside = _OutsideClicks(self)
        button.setCheckable(True)
        button.toggled.connect(self._button_toggled)
        area.installEventFilter(self)       # follows the area's size and place (window resized, left panel widened)
        area.currentChanged.connect(self._stay_on_top)
        self.hide()

    def _stay_on_top(self, _index=None):
        """Over its siblings (the left panel, the result area): an open drawer goes back on top."""
        if not self.isHidden():
            self.raise_()

    def open_drawer(self):
        self._place()
        self.show()
        self.raise_()
        self.escape.setEnabled(True)
        QApplication.instance().installEventFilter(self._outside)
        self.button.setChecked(True)
        row = self.history.loaded_row()
        if row >= 0:
            self.history.table.selectRow(row)
        self.history.table.setFocus()

    def close_drawer(self):
        if self.isHidden():
            return
        self.hide()
        self.escape.setEnabled(False)
        QApplication.instance().removeEventFilter(self._outside)
        self.button.setChecked(False)

    def _button_toggled(self, checked):
        if checked:
            self.open_drawer()
        else:
            self.close_drawer()

    def max_width(self):
        """The full window width: from the window's left edge to the area's right edge."""
        return self.area.mapTo(self.parentWidget(), self.area.rect().topRight()).x() + 1

    def default_width(self):
        """The area's share (at least DEFAULT_MIN, at most the area), but no wider than the runs table needs."""
        area = self.area.width()
        width = min(area, max(self.DEFAULT_MIN, int(self.SHARE * area)))
        return max(min(width, self.needed_width()), min(self.MIN_WIDTH, area))

    def needed_width(self):
        """Width at which the runs table shows all its columns at their present widths (the last one, which
        stretches, at its size hint) without a horizontal scroll bar, with the drawer's grip and margins."""
        table = self.history.table
        header = table.horizontalHeader()
        last = header.logicalIndex(header.count() - 1)
        columns = sum(header.sectionSize(c) for c in range(header.count())
                      if c != last and not header.isSectionHidden(c))
        columns += max(header.sectionSizeHint(last), table.sizeHintForColumn(last))
        if table.verticalHeader().isVisible():
            columns += table.verticalHeader().width()
        history = self.history.layout().contentsMargins()
        table_width = (columns + 2 * table.frameWidth() + table.verticalScrollBar().sizeHint().width()
                       + history.left() + history.right())
        margins = self._column.contentsMargins()
        return (max(table_width, self.history.minimumSizeHint().width()) + DrawerGrip.WIDTH
                + margins.left() + margins.right())

    def current_width(self):
        """The width the drawer takes: chosen with the grip (or full) or the default one, within the window."""
        full = self.max_width()
        width = full if self._full else (self._width or self.default_width())
        return max(min(self.MIN_WIDTH, full), min(width, full))

    def set_width(self, width, save=True):
        """The width chosen with the grip [px], limited to [MIN_WIDTH, the window's width]; ``save``: also remembered
        in the settings (at the end of a drag)."""
        self._full = False
        self._width = max(self.MIN_WIDTH, min(int(width), self.max_width()))
        self._place()
        if save:
            self._save()

    def set_full_width(self, on):
        """The full window width (``on``) or back to the default width (a width chosen with the grip is forgotten)."""
        self._full = on
        self._width = None
        self._place()
        self._save()

    def toggle_full_width(self):
        """The grip's double click: the full width, or the default width when it is full already."""
        self.set_full_width(not (self._full or self.width() >= self.max_width()))

    def _save(self):
        s = settings()
        if self._width is None:
            s.remove(self.WIDTH_KEY)
        else:
            s.setValue(self.WIDTH_KEY, self._width)
        s.setValue(self.FULL_KEY, self._full)

    def _place(self):
        right = self.max_width()
        width = self.current_width()
        row = self.tab_bar.sizeHint().height()      # (the hint: the tab bar is hidden while a step's page is shown)
        top = self.area.mapTo(self.parentWidget(), self.area.rect().topLeft()).y() + row
        self.setGeometry(right - width, top, width, self.area.height() - row)
        self._stay_on_top()

    def mousePressEvent(self, event):
        # A press its children leave (margins, the title, a table's frame) stops here: passed on to the window it
        # would count as a press outside the drawer (_OutsideClicks).
        event.accept()

    def eventFilter(self, watched, event):
        if watched is self.area and event.type() in (QEvent.Resize, QEvent.Move) and not self.isHidden():
            self._place()
        return super().eventFilter(watched, event)


class DrawerGrip(QWidget):
    """Narrow strip on the drawer's left edge: dragging it changes the drawer's width (its right edge stays), a double
    click switches between the full and the default width."""

    WIDTH = 7

    def __init__(self, drawer):
        super().__init__(drawer)
        self.drawer = drawer
        self.setObjectName("drawerGrip")
        self.setAttribute(Qt.WA_StyledBackground)   # the style-sheet background of a QWidget subclass
        self.setFixedWidth(self.WIDTH)
        self.setCursor(Qt.SizeHorCursor)
        self.setToolTip(tr("window.runs_grip_tip"))
        self._drag = None           # (press x [global px], drawer width at the press) while dragging
        self._moved = False         # the drag changed the width: only then it is saved (a click keeps the default)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag = (event.globalPosition().x(), self.drawer.width())
            self._moved = False
        event.accept()

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            x0, width = self._drag
            self.drawer.set_width(width + x0 - event.globalPosition().x(), save=False)
            self._moved = True
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._drag is not None and event.button() == Qt.LeftButton:
            self._drag = None
            if self._moved:
                self.drawer.set_width(self.drawer.width())
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag = None
            self.drawer.toggle_full_width()
        event.accept()


class _OutsideClicks(QObject):
    """Application event filter (installed while the drawer is open): a mouse press in the drawer's window outside the
    drawer and its button closes the drawer; presses in other windows (its dialogs, menus) do not."""

    def __init__(self, drawer):
        super().__init__(drawer)
        self.drawer = drawer

    def eventFilter(self, watched, event):
        if event.type() == QEvent.MouseButtonPress and isinstance(watched, QWidget):
            drawer = self.drawer
            inside = any(w is watched or w.isAncestorOf(watched) for w in (drawer, drawer.button))
            if not inside and watched.window() is drawer.window():
                drawer.close_drawer()
        return False
