"""Background computations of the main window (optimization, n-body recomputation, kRPC, correction)."""

from PySide6.QtCore import QThread


class TaskRunner:
    """One computation of the window at a time: its QThread, moving the worker to it, connecting
    the signals and cleaning up."""

    def __init__(self, parent):
        self.parent = parent
        self.thread = None
        self.worker = None

    @property
    def busy(self):
        return self.thread is not None

    def start(self, worker, connections):
        """Starts ``worker.run`` in a new thread; connections - [(worker signal, window slot), ...]."""
        self.thread = QThread(self.parent)
        self.worker = worker
        worker.moveToThread(self.thread)
        self.thread.started.connect(worker.run)
        for signal, slot in connections:
            signal.connect(slot)
        self.thread.start()

    def finish(self):
        """After the worker's finished/failed signal: ends the thread."""
        self.thread.quit()
        self.thread.wait()
        self.thread = self.worker = None

    def abort(self, timeout_ms):
        """Closing the window: two Stops (the second skips polishing / aborts the n-body step immediately)
        and waiting for the thread at most timeout_ms."""
        self.worker.stop()
        self.worker.stop()
        self.thread.quit()
        self.thread.wait(timeout_ms)
