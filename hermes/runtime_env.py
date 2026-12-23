"""Environment settings applied before numpy and pykep are imported.

Imported from ``hermes/__init__.py``, so it runs at every entry point
(GUI, CLI, tests) and in every optimizer island process: multiprocessing
starts them with the spawn method, and the first import from the hermes package runs this
module before anyone imports pykep.
"""

import contextlib
import os
import sys
from pathlib import Path

# The OpenMP runtime loaded together with pykep reserves 128 MB of memory per CPU thread
# on Windows already at import (about 4.2 GB per process on 32 threads). Each optimizer
# island is a separate process, so 32 islands exceeded the system memory limit and ended
# with MemoryError. Islands compute single-threaded (parallelism comes from separate
# processes), so a single OpenMP thread slows nothing down. A user-set value takes precedence.
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Work folder of the application (missions, n-body cache, logs): chosen at the first start or in the Settings menu
# and kept in the settings; the window puts it into HERMES_HOME (``set_home``), so child processes (optimizer islands, n-body
# tasks) inherit it with the environment.
HOME_ENV = "HERMES_HOME"


def default_home():
    """Default work folder: Documents/Hermes."""
    return Path.home() / "Documents" / "Hermes"


def home():
    """Current work folder (HERMES_HOME, otherwise the default)."""
    path = os.environ.get(HOME_ENV)
    return Path(path) if path else default_home()


# numba caches the compiled conic-model objective function (conic.fast) and the QT12 step (principia.qt12_fast) so that
# island processes do not compile them (about 3 s per process). The PyInstaller application folder may not be writable.
_OWN_NUMBA_CACHE = getattr(sys, "frozen", False) and "NUMBA_CACHE_DIR" not in os.environ
if _OWN_NUMBA_CACHE:
    os.environ["NUMBA_CACHE_DIR"] = str(home() / "numba_cache")


def check_home(path):
    """Creates the folder when it is missing and writes a test file to it: OSError when it cannot be the work folder.
    A test file that cannot be deleted right away (held by a virus scanner on Windows) does not matter."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    test = path / f".hermes_write_test_{os.getpid()}"
    try:
        test.write_bytes(b"hermes")
    finally:
        with contextlib.suppress(OSError):
            test.unlink(missing_ok=True)


def set_home(path):
    """Sets the work folder for this process and its future child processes."""
    os.environ[HOME_ENV] = str(path)
    if _OWN_NUMBA_CACHE:
        os.environ["NUMBA_CACHE_DIR"] = str(Path(path) / "numba_cache")
        _move_numba_cache()


def _move_numba_cache():
    """numba reads its cache folder when it is imported and keeps it in every cached function: the functions already
    loaded in this process get the current one. Otherwise a function compiled later would be written to the previous
    folder, and its call would fail when that folder is on a drive that is no longer there."""
    numba = sys.modules.get("numba")
    if numba is None:
        return
    numba.config.CACHE_DIR = os.environ["NUMBA_CACHE_DIR"]
    dispatcher = numba.core.registry.CPUDispatcher
    for name, module in list(sys.modules.items()):
        if name.startswith("hermes."):
            for f in list(vars(module).values()):
                if isinstance(f, dispatcher):
                    f.enable_caching()


# pykep imports spiceypy, which in child processes and in the packaged application
# may fail to find cspice.dll. We point to it explicitly;
# the environment variable is inherited by child processes.

if sys.platform == "win32" and "CSPICE_SHARED_LIB" not in os.environ:
    # sys._MEIPASS: the directory with libraries in a PyInstaller application.
    _base = Path(getattr(sys, "_MEIPASS", sys.prefix))
    for _dll in (_base / "cspice.dll",
                 _base / "bin" / "cspice.dll",
                 _base / "Library" / "bin" / "cspice.dll"):
        if _dll.exists():
            os.environ["CSPICE_SHARED_LIB"] = str(_dll)
            break


# Windows lowers the CPU quality of service (EcoQoS: lower clocks, efficiency cores on hybrid CPUs) of an
# application whose window is minimized or covered, and computations slowed down when the window was
# minimized. Each process (window, optimizer islands, n-body tasks) opts out of execution-speed throttling.
_PROCESS_POWER_THROTTLING = 4             # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_POWER_THROTTLING_EXECUTION_SPEED = 0x1   # PROCESS_POWER_THROTTLING_EXECUTION_SPEED


def disable_power_throttling():
    """Opts the current process out of Windows power throttling; returns True on success. Elsewhere
    (and on Windows versions without the setting) does nothing and returns False."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class _State(ctypes.Structure):   # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    # Control bit set, state bit clear: execution speed is never throttled (HighQoS).
    state = _State(1, _POWER_THROTTLING_EXECUTION_SPEED, 0)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        set_info = kernel32.SetProcessInformation
    except AttributeError:   # before Windows 8
        return False
    set_info.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    set_info.restype = wintypes.BOOL
    return bool(set_info(kernel32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING,
                         ctypes.byref(state), ctypes.sizeof(state)))


disable_power_throttling()
