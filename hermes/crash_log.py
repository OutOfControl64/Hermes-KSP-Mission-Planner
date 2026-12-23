"""Crash log of the packaged app: hermes_crash.log in the work folder.

In Hermes.exe (PyInstaller, no console) standard error goes nowhere, so the message of a native
library that ends the program via abort() (e.g. "LLVM ERROR: ..." from heyoka) was lost with the
process - only the code 0xc0000409 was left in the Event Viewer. Here we redirect to a file:

- file descriptor 2 and the process's STD_ERROR_HANDLE - native code messages (heyoka/LLVM, TBB, CRT);
- sys.stderr - Python warnings and unhandled exceptions (also in Qt slots, printed by PySide);
- faulthandler - on a crash (abort, access violation) stack traces of all Python threads;
- Qt messages (qWarning, qCritical, qFatal) - install_qt_handler() after importing PySide6.

Costs nothing without a crash: faulthandler acts only at the moment of failure, and the file gets only
what would have been printed to stderr anyway. On every start the previous log is kept as
hermes_crash.prev.log (a crash ends the process and the user usually restarts the app
before looking at the file). When the work folder changes, the log goes on in the new one (``move_to``).
"""

import contextlib
import datetime
import faulthandler
import os
import sys
from pathlib import Path

LOG_NAME = "hermes_crash.log"
PREV_NAME = "hermes_crash.prev.log"

_file = None   # open log; faulthandler writes to its descriptor, so it is closed only after another one took over


def log_path():
    from hermes import runtime_env
    return runtime_env.home() / LOG_NAME


def redirect_native_stderr(f):
    """Point descriptor 2 (CRT: printf/fprintf(stderr), LLVM errs()) and STD_ERROR_HANDLE at the file."""
    os.dup2(f.fileno(), 2)
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        STD_ERROR_HANDLE = -12
        ctypes.windll.kernel32.SetStdHandle(STD_ERROR_HANDLE, msvcrt.get_osfhandle(2))


def _open(path, note=""):
    """Opens the log for appending and writes the header line of this process."""
    f = open(path, "a", encoding="utf-8", errors="backslashreplace", buffering=1)
    f.write(f"=== Hermes {datetime.datetime.now().isoformat(timespec='seconds')}, pid {os.getpid()}, "
            f"Python {sys.version.split()[0]}, {sys.platform}{note} ===\n")
    f.flush()
    return f


def _redirect_to(f):
    """Native and Python stderr and faulthandler write to the open log from now on."""
    with contextlib.suppress(OSError):
        redirect_native_stderr(f)
    sys.stderr = f
    faulthandler.enable(file=f, all_threads=True)


def enable(path=None):
    """Enable the crash log. In the packaged app it also redirects stderr to the file; when
    run from a console (python -m hermes) it leaves stderr on the console and only enables faulthandler.
    Returns the log path or None."""
    global _file
    if _file is not None:
        return Path(_file.name)
    if not getattr(sys, "frozen", False) and path is None:
        if sys.stderr is not None:
            faulthandler.enable(all_threads=True)
        return None
    path = Path(path) if path is not None else log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 0:
            os.replace(path, path.with_name(PREV_NAME))
    except OSError:
        pass   # e.g. log open in a second Hermes window - we append to it
    try:
        _file = _open(path)
    except OSError:
        return None
    _redirect_to(_file)
    return path


def move_to(folder):
    """The work folder changed: the log goes on in ``folder``, after what its log already holds. The previous log is
    closed only when everything writes to the new one; the packaged app whose log could not be opened at the start
    gets one now. OSError when the new log cannot be opened (the previous one stays in use). Does nothing when run
    from a console, without a log."""
    global _file
    old, path = _file, Path(folder) / LOG_NAME
    if old is None and not getattr(sys, "frozen", False):
        return
    new = _open(path, f", continues {old.name}" if old is not None else "")
    write(f"The log goes on in {path}")
    _file = new
    _redirect_to(new)
    if old is None:
        install_qt_handler()        # it did nothing at the start, without a log
        return
    with contextlib.suppress(OSError):
        old.close()


def write(text):
    """Write a timestamped line to the log (when enabled)."""
    if _file is None:
        return
    try:
        _file.write(f"{datetime.datetime.now().strftime('%H:%M:%S')}  {text}\n")
        _file.flush()
    except (OSError, ValueError):
        pass


def install_qt_handler():
    """Route Qt messages to the log. qFatal ends the program right after handling, so the write is
    flushed immediately."""
    if _file is None:
        return
    from PySide6.QtCore import QtMsgType, qInstallMessageHandler

    names = {QtMsgType.QtDebugMsg: "debug", QtMsgType.QtInfoMsg: "info", QtMsgType.QtWarningMsg: "warning",
             QtMsgType.QtCriticalMsg: "critical", QtMsgType.QtFatalMsg: "FATAL"}

    def handler(kind, context, message):
        where = f" ({context.file}:{context.line})" if context.file else ""
        write(f"[Qt {names.get(kind, kind)}] {message}{where}")
        if kind == QtMsgType.QtFatalMsg:
            faulthandler.dump_traceback(file=_file, all_threads=True)

    qInstallMessageHandler(handler)
