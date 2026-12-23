"""Tasks in a child process (hermes.process): messages, progress, result, errors, Stop and the
restart after a crash of the process (the protection against the LLVM abort in heyoka on Windows)."""

import os
import threading
import time

import pytest

from hermes.cancel import Cancelled
from hermes.process import ProcessCrashed, TaskError, run_in_process


# Tasks run in the child process (spawn), so they are module-level functions.

def talk_task(ctx, n):
    for i in range(n):
        ctx.say(f"krok {i}")
        ctx.progress(i, 100.0 - i)
    return {"n": n}


def raise_task(ctx, kind):
    if kind == "cancel":
        raise Cancelled()
    raise ValueError("zły argument")


def crash_once_task(ctx, marker, abort):
    """Crashes on the first start (marker file missing), succeeds on the second."""
    if not os.path.exists(marker):
        open(marker, "w").close()
        if abort:
            os.abort()          # like LLVM: stderr gets "Fatal Python error: Aborted"
        os._exit(3)
    ctx.say("druga próba")
    return "ok"


def crash_always_task(ctx):
    os._exit(3)


def wait_for_stop_task(ctx, which):
    ctx.say("czekam")
    event = ctx.stop if which == "stop" else ctx.finish
    deadline = time.monotonic() + 60
    while not event.is_set():
        if time.monotonic() > deadline:
            return "no stop"
        time.sleep(0.05)
    if which == "stop":
        raise Cancelled()
    return "finished"


def test_messages_progress_and_result():
    said, points = [], []
    value = run_in_process(talk_task, (3,), on_message=said.append, on_progress=lambda *p: points.append(p))
    assert value == {"n": 3}
    assert said == ["krok 0", "krok 1", "krok 2"]
    assert points == [(0, 100.0), (1, 99.0), (2, 98.0)]


def test_exceptions_from_the_child():
    with pytest.raises(Cancelled):
        run_in_process(raise_task, ("cancel",), passthrough=(Cancelled,))
    with pytest.raises(TaskError, match="ValueError: zły argument"):
        run_in_process(raise_task, ("value",), passthrough=(Cancelled,))


@pytest.mark.parametrize("abort", [False, True])
def test_crash_is_retried_once(tmp_path, abort):
    said = []
    stderr = tmp_path / "process.log"
    value = run_in_process(crash_once_task, (str(tmp_path / "marker"), abort), on_message=said.append,
                           stderr_path=stderr)
    assert value == "ok"
    assert len(said) == 2 and said[1] == "druga próba"
    if abort:   # the crash message quotes the error from the child's stderr, which is kept
        assert "Fatal Python error: Aborted" in said[0] and stderr.exists()
    else:       # nothing written: the empty file is removed
        assert " 3)" in said[0] and not stderr.exists()


def test_crash_twice_raises(tmp_path):
    said = []
    with pytest.raises(ProcessCrashed):
        run_in_process(crash_always_task, on_message=said.append, stderr_path=tmp_path / "process.log")
    assert len(said) == 1          # one restart announced


@pytest.mark.parametrize("which", ["stop", "finish"])
def test_stop_events_reach_the_child(which):
    stop, finish = threading.Event(), threading.Event()
    event = stop if which == "stop" else finish

    def on_message(text):
        if text == "czekam":
            event.set()

    if which == "stop":
        with pytest.raises(Cancelled):
            run_in_process(wait_for_stop_task, (which,), on_message=on_message, stop=stop, finish=finish,
                           passthrough=(Cancelled,))
    else:
        assert run_in_process(wait_for_stop_task, (which,), on_message=on_message, stop=stop,
                              finish=finish) == "finished"


def test_krpc_task_error_reaches_the_window():
    """The real kRPC task in a child process without a server: StateError comes back as it is (user message)."""
    from hermes.principia import config as principia_cfg
    from hermes.game.ksp_state import StateError
    from hermes.app.tasks import krpc_task
    with pytest.raises(StateError):
        run_in_process(krpc_task, (principia_cfg.bundled_dir(), "127.0.0.1", 1, 2, True),
                       passthrough=(StateError, Cancelled))
