"""Load mission: a list of the saved missions (missions folder) and the ready-made ones to choose from."""

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QListWidget, QListWidgetItem, QVBoxLayout

from hermes.i18n import tr


class MissionListDialog(QDialog):
    """``choice`` once accepted: (path, as_preset) of the chosen mission."""

    def __init__(self, missions, presets, current=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("window.load_mission"))
        self.choice = None
        self.list = QListWidget()
        current = Path(current).resolve() if current else None
        for name, path in missions:
            item = self._add(name, path, False)
            if current is not None and Path(path).resolve() == current:
                self.list.setCurrentItem(item)
        if missions and presets:
            separator = QListWidgetItem()
            separator.setFlags(Qt.NoItemFlags)
            separator.setSizeHint(QSize(0, 8))     # a gap between the saved and the ready-made missions
            self.list.addItem(separator)
        for name, path in presets:
            self._add(tr("window.ready_made_name", name=name), path, True)
        if self.list.currentItem() is None and self.list.count():
            self.list.setCurrentRow(0)
        self.list.itemDoubleClicked.connect(lambda _item: self.accept())
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("window.load"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.list, 1)
        layout.addWidget(buttons)
        self.resize(420, 480)

    def _add(self, text, path, as_preset):
        item = QListWidgetItem(text)
        item.setData(Qt.UserRole, (str(path), as_preset))
        item.setToolTip(str(path))
        self.list.addItem(item)
        return item

    def accept(self):
        item = self.list.currentItem()
        data = item.data(Qt.UserRole) if item is not None else None
        if data is None:
            return
        self.choice = data
        super().accept()
