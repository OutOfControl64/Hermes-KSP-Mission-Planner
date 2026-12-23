"""Watching the folder shared with the Talaria mod (talaria.link_dir()) for its requests."""

from PySide6.QtCore import QFileSystemWatcher, QObject, QTimer, Signal

from hermes.game import talaria


class TalariaLink(QObject):
    """Emits ``request`` for each new request_<id>.json of the mod while enabled.

    QFileSystemWatcher reacts at once; the timer polls every POLL_MS as well, because on Windows the watcher
    sometimes misses a file renamed into the folder. The timer also calls ``tick`` subscribers (status updates,
    cancel requests of the running request)."""

    POLL_MS = 1000
    request = Signal(str, object)      # id, request dict or talaria.RequestError
    tick = Signal()

    def __init__(self, parent=None, directory=None):
        super().__init__(parent)
        self.directory = directory
        self._handled = set()
        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(self.poll)
        self._timer = QTimer(self)
        self._timer.setInterval(self.POLL_MS)
        self._timer.timeout.connect(self.poll)
        self._timer.timeout.connect(self.tick)

    def folder(self):
        return self.directory if self.directory is not None else talaria.link_dir()

    def make_folder(self):
        """``folder()``, created; OSError when that is not possible (``talaria.make_link_dir``)."""
        if self.directory is None:
            return talaria.make_link_dir()
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory

    @property
    def enabled(self):
        return self._timer.isActive()

    def set_enabled(self, on):
        if on == self.enabled:
            return
        if on:
            self._watcher.addPath(str(self.make_folder()))
            self._timer.start()
            self.poll()
        else:
            self._timer.stop()
            for watched in self._watcher.directories():     # the previous one, when the KSP folder has changed since
                self._watcher.removePath(watched)

    def take_over(self, other):
        """The requests ``other`` has emitted or ignored are not emitted again."""
        self._handled = set(other._handled)

    def ignore(self, request_id):
        """The request with this id is not emitted (the answer to Hermes' own state query, read by the window)."""
        self._handled.add(request_id)

    def poll(self):
        if not self.enabled:
            return
        try:
            found = talaria.new_requests(self.folder(), self._handled)
        except OSError:
            return
        for request_id, data in found:
            self.request.emit(request_id, data)
