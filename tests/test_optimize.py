"""Optimization (hermes.conic.optimize, runtime_env)."""

from pathlib import Path

import numpy as np
import pytest

from reference import merkury_1969

from hermes.conic.model import Mga1dsm


def test_runtime_env_limits_openmp_threads():
    # Without this, each island process on Windows reserves ~128 MB per CPU thread.
    import os
    import subprocess
    import sys
    code = "import os, hermes; print(os.environ.get('OMP_NUM_THREADS'))"
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         cwd=Path(__file__).parent.parent, check=True).stdout.strip()
    assert out == "1"



def test_runtime_env_power_throttling_only_on_windows():
    # Windows: opts out of EcoQoS (minimized window slowed computations); elsewhere a no-op.
    import sys
    from hermes import runtime_env
    assert runtime_env.disable_power_throttling() is (sys.platform == "win32")

def test_optimize_short_run_reports_progress():
    """The whole optimize() path on a short run: progress up to the "end" phase and a result within bounds (Merkury
    1969 has Mercury-Mercury legs: the growth stage runs)."""
    from hermes.mission.config import OptimizerSettings
    from hermes.conic.optimize import optimize
    udp = Mga1dsm(merkury_1969())
    progress = []
    x = optimize(udp, OptimizerSettings(islands=1, pop=10, gen=2, rounds=1), on_progress=progress.append)
    lb, ub = udp.get_bounds()
    assert np.all(np.asarray(x) >= lb) and np.all(np.asarray(x) <= ub)
    last = progress[-1]
    assert last.phase == "end" and last.best_dv == pytest.approx(udp.fitness(x)[0])
    assert [p.phase for p in progress if p.phase_finished] == ["search", "growth", "hops", "end"]


def test_optimize_second_stop_skips_polishing():
    """Stop and a second Stop set immediately: evolution aborted, polishing skipped, result from the
    population."""
    import threading
    from hermes.mission.config import OptimizerSettings
    from hermes.conic.optimize import optimize
    udp = Mga1dsm(merkury_1969())
    progress, stop, stop_polish = [], threading.Event(), threading.Event()
    stop.set()
    stop_polish.set()
    x = optimize(udp, OptimizerSettings(islands=1, pop=10, gen=2, rounds=3), on_progress=progress.append,
                 stop=stop, stop_polish=stop_polish)
    lb, ub = udp.get_bounds()
    assert np.all(np.asarray(x) >= lb) and np.all(np.asarray(x) <= ub)
    assert all(p.phase != "polishing" for p in progress)
    # The interrupted search has its finished report (nothing found yet), the hop stage is skipped.
    finished = [p for p in progress if p.phase_finished]
    assert [p.phase for p in finished] == ["search", "end"]
    assert finished[0].stopped and finished[0].done < finished[0].total and not finished[0].found
    assert progress[-1].phase == "end" and progress[-1].stopped and progress[-1].found
    assert progress[-1].best_dv == pytest.approx(udp.fitness(x)[0])


class _Rastrigin:
    """A fast test problem with many local minima."""

    def __init__(self, n=6):
        self.n = n

    def fitness(self, x):
        x = np.asarray(x)
        return [float(10 * self.n + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))]

    def get_bounds(self):
        return [-5.12] * self.n, [5.12] * self.n


def _settings(**kw):
    from hermes.mission.config import OptimizerSettings
    return OptimizerSettings(**{"islands": 2, "pop": 10, "gen": 2, "rounds": 1, **kw})


def test_optimize_is_reproducible_from_the_seed():
    """An uninterrupted run depends only on the problem and the settings: the same seed gives the same x
    (whichever worker computed which start), another seed another x."""
    from hermes.conic.optimize import optimize
    udp = _Rastrigin()
    a = optimize(udp, _settings())
    b = optimize(udp, _settings())
    c = optimize(udp, _settings(seed=7))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_optimize_reports_the_phases_in_order():
    """Three rounds on two islands: search, hops, polishing, then the end; one phase_finished report per
    phase with every start and hop counted, progress within a phase never goes back."""
    from hermes.conic.optimize import HOPS_PER_ROUND, STARTS_PER_ROUND, optimize
    progress = []
    optimize(_Rastrigin(), _settings(rounds=3), on_progress=progress.append)
    phases = [p.phase for p in progress]
    assert phases == sorted(phases, key=["search", "hops", "polishing", "end"].index)
    finished = [p for p in progress if p.phase_finished]
    assert [p.phase for p in finished] == ["search", "hops", "end"]
    search, hops, end = finished
    assert search.done == search.total == 2 * 3 * STARTS_PER_ROUND and search.prev_best_dv is None
    assert hops.done == hops.total == 2 * 3 * HOPS_PER_ROUND and hops.prev_best_dv == search.best_dv
    assert end.done == end.total == 2 and not end.stopped
    for phase in ("search", "hops", "polishing"):
        done = [p.done for p in progress if p.phase == phase]
        assert done == sorted(done)
    elapsed = [p.elapsed for p in progress]
    assert elapsed == sorted(elapsed)
    assert all(p.found for p in progress if p.phase != "search")


def test_optimize_result_is_not_worse_than_the_best_start():
    """The hop stage and the polish only keep better points: the result is not worse than the best start
    reported when all starts had finished (before the hop stage)."""
    from hermes.conic.optimize import STARTS_PER_ROUND, optimize
    udp, progress = _Rastrigin(), []
    x = optimize(udp, _settings(), on_progress=progress.append)
    before_hops = [p for p in progress if p.phase == "search" and p.phase_finished]
    assert len(before_hops) == 1 and before_hops[0].done == 2 * STARTS_PER_ROUND
    assert udp.fitness(x)[0] <= before_hops[0].best_dv
    assert progress[-1].best_dv == pytest.approx(udp.fitness(x)[0])


def test_optimize_from_a_starting_point_is_not_worse():
    from hermes.conic.optimize import optimize
    udp = _Rastrigin()
    x_prev = optimize(udp, _settings(rounds=2, seed=3))
    progress = []
    x = optimize(udp, _settings(islands=1, seed=4), x_start=x_prev, on_progress=progress.append)
    assert udp.fitness(x)[0] <= udp.fitness(x_prev)[0]
    # The starting point's dv is known from time 0: every report counts as found.
    assert all(p.found for p in progress)
    assert progress[0].best_dv <= udp.fitness(x_prev)[0] + 1e-9


class _TestServer:
    """A task server for the worker tests: ``("sleep", s)`` returns the child's pid after ``s`` seconds,
    ``("fail", 0)`` raises, ``("exit", 0)`` ends the child without an answer."""

    def run(self, task):
        import os
        import time
        name, arg = task
        if name == "fail":
            raise ValueError("test task failed")
        if name == "exit":
            os._exit(3)
        time.sleep(arg)
        return os.getpid()


def _test_workers(n):
    import pickle
    from hermes.conic.optimize import _Worker
    payload = pickle.dumps(_TestServer())
    return [_Worker(payload) for _ in range(n)]


def test_worker_keeps_its_child_between_tasks():
    import time
    from hermes.conic.optimize import WorkerLost
    worker, = _test_workers(1)
    try:
        status, first = worker.run(("sleep", 0.0))
        assert status == "ok" and first == worker.pid
        assert worker.run(("sleep", 0.0)) == ("ok", first)      # the same child runs the next task
        worker.submit(("sleep", 30.0))
        time.sleep(0.5)
        worker.kill()                                           # Stop during a task
        with pytest.raises(WorkerLost):
            worker.poll()                                       # the task ends as interrupted
        assert worker.run(("sleep", 0.0))[1] != first           # a fresh child after the kill
        process = worker._process
        assert process is not None and process.is_alive()
    finally:
        worker.close()
    assert worker._process is None and not process.is_alive()


@pytest.mark.parametrize("bad, error", [(("fail", 0), "test task failed"), (("exit", 0), "exit code 3")])
def test_dispatch_raises_the_error_of_a_failed_task(bad, error):
    """A task that raises, or a worker that dies without Stop: the other workers are terminated and the
    dispatcher raises the error."""
    import threading
    import time
    from hermes.conic.optimize import _close_workers, _dispatch
    workers = _test_workers(2)
    try:
        t = time.perf_counter()
        with pytest.raises(RuntimeError, match=error):
            _dispatch(workers, [("sleep", 0.0), bad, ("sleep", 30.0)], threading.Event(),
                      lambda i, r: None, lambda: None)
        assert time.perf_counter() - t < 20
        assert not any(w._process.is_alive() for w in workers if w.busy)
    finally:
        _close_workers(workers)


def test_dispatch_stop_keeps_the_finished_results():
    """Stop terminates the busy workers at once; the results finished before stay."""
    import threading
    import time
    from hermes.conic.optimize import _close_workers, _dispatch
    workers = _test_workers(2)
    stop, finished = threading.Event(), []

    def on_result(i, pid):
        finished.append(i)
        stop.set()

    try:
        t = time.perf_counter()
        assert not _dispatch(workers, [("sleep", 0.0), ("sleep", 30.0), ("sleep", 30.0)], stop, on_result,
                             lambda: None)
        assert time.perf_counter() - t < 20 and finished == [0]
        assert not any(w._process.is_alive() for w in workers if w.busy)
    finally:
        _close_workers(workers)


def test_dispatch_starts_the_children_in_parallel(monkeypatch):
    """The dispatcher starts the child processes of all free workers at the same time: with a start that
    takes 0.5 s, every start begins before the first one ends."""
    import threading
    import time
    from hermes.conic.optimize import _close_workers, _dispatch, _Worker
    original, spans = _Worker._start, []

    def slow_start(self):
        t0 = time.perf_counter()
        time.sleep(0.5)
        original(self)
        spans.append((t0, time.perf_counter()))

    monkeypatch.setattr(_Worker, "_start", slow_start)
    workers = _test_workers(4)
    try:
        assert _dispatch(workers, [("sleep", 0.0)] * 4, threading.Event(), lambda i, r: None, lambda: None)
        assert len(spans) == 4
        assert max(t0 for t0, _ in spans) < min(t1 for _, t1 in spans)
    finally:
        _close_workers(workers)
