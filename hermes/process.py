"""Long computations (n-body) in a separate process, so a native crash does not close the window (used by every
package that starts one: the window's tasks, the benchmark, the Principia ephemeris tables).

heyoka compiles every integrator with LLVM, and on Windows LLVM's JIT linker sporadically aborts the whole
process ("LLVM ERROR: IMAGE_REL_AMD64_ADDR32NB relocation requires an ordered section layout",
llvm/llvm-project#55386). The error cannot be caught in Python, so the window process must not compile:
``run_in_process`` runs a task in a child process (spawn, like the optimizer's island processes; also in
Hermes.exe) and, when the child dies without a result, starts it once more.

A task is a module-level function ``task(ctx, *args)``; ``ctx`` (``TaskContext``) gives it ``say`` (log line),
``progress`` (plot point) and the two Stop events. The task saves its results to disk itself and returns
only a small picklable value (e.g. a path), so large arrays never cross the pipe. The native stderr of
the child (LLVM messages, faulthandler stack traces) goes to ``stderr_path``.
"""

import contextlib
import faulthandler
import multiprocessing
import os
import sys
import traceback
from pathlib import Path

from hermes.i18n import tr

POLL = 0.1   # s: how often the parent checks the pipe, the child process and the Stop events


class TaskContext:
    """What a task gets in the child process: messages and progress go to the parent over the pipe."""

    def __init__(self, conn, stop, finish):
        self._conn = conn
        self.stop, self.finish = stop, finish   # multiprocessing.Event (is_set() like threading.Event)

    def say(self, text):
        self._conn.send(("say", str(text)))

    def progress(self, *values):
        self._conn.send(("progress", values))


class TaskError(RuntimeError):
    """An exception in the child process that is not passed on as is; the message is its traceback."""


class ProcessCrashed(RuntimeError):
    """The child process ended without a result (native crash) also after the retry."""


def _redirect_stderr(path):
    """Native (fd 2 / STD_ERROR_HANDLE) and Python stderr of the child into a file, faulthandler too."""
    from hermes import crash_log
    f = open(path, "a", encoding="utf-8", errors="backslashreplace", buffering=1)
    with contextlib.suppress(OSError):
        crash_log.redirect_native_stderr(f)
    sys.stderr = f
    faulthandler.enable(file=f, all_threads=True)
    return f


def _child(conn, stop, finish, stderr_path, task, args, passthrough):
    """Child process code: runs the task and sends ("done", value) or ("error", ...)."""
    if stderr_path is not None:
        _redirect_stderr(stderr_path)
    if os.environ.get("HERMES_TEST_PROCESS_ABORT") == "1":   # manual test of the crash handling
        os.abort()
    ctx = TaskContext(conn, stop, finish)
    try:
        conn.send(("done", task(ctx, *args)))
    except passthrough as e:
        try:
            conn.send(("raise", e))
        except Exception:   # not picklable - as text
            conn.send(("error", traceback.format_exc()))
    except BaseException:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def in_daemon():
    """True in a daemon process (a child of ``run_in_process`` or an optimization island): it may not start
    processes of its own, so a computation that would run in a child runs in it."""
    return multiprocessing.current_process().daemon


def stderr_tail(path, lines=3):
    """The last message lines of the child's stderr file (e.g. "LLVM ERROR: ...", Principia's "Check failed: ..."),
    for the crash message."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except (OSError, TypeError):
        return ""
    wanted = [line for line in text.splitlines()
              if "ERROR" in line or "Fatal Python error" in line or "Check failed" in line]
    return "\n".join(wanted[-lines:])


def _run_once(task, args, on_message, on_progress, stop, finish, stderr_path, passthrough):
    """One attempt. Returns ("done", value) or ("crashed", exit code); raises the task's exceptions."""
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    child_stop, child_finish = ctx.Event(), ctx.Event()
    process = ctx.Process(target=_child, daemon=True,
                          args=(child_conn, child_stop, child_finish, stderr_path, task, args, passthrough))
    process.start()
    child_conn.close()
    try:
        while True:
            # Stop from the window (threading.Event) passed on to the child.
            if stop is not None and stop.is_set():
                child_stop.set()
            if finish is not None and finish.is_set():
                child_finish.set()
            if parent_conn.poll(POLL):
                try:
                    kind, *payload = parent_conn.recv()
                except EOFError:   # the child ended (or was killed) without sending a result
                    process.join()
                    return "crashed", process.exitcode
                if kind == "say":
                    on_message(payload[0])
                elif kind == "progress":
                    on_progress(*payload[0])
                elif kind == "done":
                    return "done", payload[0]
                elif kind == "raise":
                    raise payload[0]
                elif kind == "error":
                    raise TaskError(payload[0])
                continue
            # No message: has the child ended? A result sent just before the end is still read above (poll()
            # returns True while there is data in the pipe). With spawn on Windows the child's pipe end is a
            # duplicate that a child killed early never takes over, so EOF may never come - hence this check.
            if not process.is_alive() and not parent_conn.poll(0):
                process.join()
                return "crashed", process.exitcode
    finally:
        parent_conn.close()
        if process.is_alive():   # the parent gave up (exception in a callback): do not leave the child running
            process.terminate()
        process.join()


def run_in_process(task, args=(), on_message=None, on_progress=None, stop=None, finish=None, stderr_path=None,
                   passthrough=(), retries=1):
    """Runs ``task(ctx, *args)`` in a child process and returns its value.

    on_message(text), on_progress(*values) - called in the calling thread for the child's ctx.say / ctx.progress.
    stop, finish - threading.Event of the window, passed on to the child (ctx.stop, ctx.finish).
    passthrough - exception types re-raised as they are (e.g. Cancelled); others become TaskError with the
    child's traceback. After a crash (the child died without a result, e.g. LLVM abort) the task is started
    again up to ``retries`` times, unless Stop was pressed; then ProcessCrashed."""
    try:
        return _run_with_retries(task, args, on_message or (lambda text: None),
                                 on_progress or (lambda *values: None), stop, finish, stderr_path,
                                 tuple(passthrough), retries)
    finally:
        _remove_if_empty(stderr_path)


def _remove_if_empty(path):
    try:
        if path is not None and Path(path).stat().st_size == 0:
            Path(path).unlink()
    except OSError:
        pass


def _run_with_retries(task, args, on_message, on_progress, stop, finish, stderr_path, passthrough, retries):
    for attempt in range(retries + 1):
        kind, value = _run_once(task, args, on_message, on_progress, stop, finish, stderr_path, passthrough)
        if kind == "done":
            return value
        detail = stderr_tail(stderr_path)
        stopped = (stop is not None and stop.is_set()) or (finish is not None and finish.is_set())
        if attempt < retries and not stopped:
            on_message(tr("process.crashed_retrying", code=value, detail=detail).rstrip())
            continue
        raise ProcessCrashed(tr("process.crashed", code=value, detail=detail).rstrip())
    raise AssertionError("unreachable")
