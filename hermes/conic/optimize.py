"""Trajectory optimization: independent seeded starts computed by persistent worker processes.

Scheme (four stages):
  1. Search: ``islands x rounds x STARTS_PER_ROUND`` independent starts, numbered 0 .. N-1, handed out in
     order to ``islands`` worker processes (a worker that is free takes the next number). Start ``k`` is a
     chain: one sade run from a random population, then a local CMA-ES (``CMA_POP`` points around sade's
     champion, step ``CMA_SIGMA`` of the bounds, at most ``CMA_GENERATIONS`` generations) and Subplex
     (nlopt "sbplx", ``SUBPLEX_XTOL``, at most ``SUBPLEX_MAXEVAL`` evaluations) from its best point. The
     local algorithms work in unit-box coordinates ``z = (x - lb) / (ub - lb)``, so that one step size fits
     every variable. With a starting point (the previous best solution) one extra task goes first: the local
     chain from that point.
  2. Growth stage (``conic.growth``), only for a mission with at least two legs and a leg from a body back to
     itself (setting ``growth``, compiled objective available), skipped after a Stop during the search:
     flights built leg by leg with a beam of ``islands x rounds`` prefixes. Seeds (starts on the first leg),
     then one task per prefix of the beam and leg (the next leg's flight-time scan and its valleys); after the
     last leg the ``islands`` best full flights go through the local chain of a start and join the search
     results (numbered after the starts, in rank order). A Stop during this stage drops all of it.
     The candidates are the ``islands`` best results of the search and the growth stage (by Δv, ties by
     number, the chain from the starting point first). If none finished (Stop at once): the best individual
     of a random population (or the starting point if better).
  3. Hop stage: every candidate gets ``rounds x HOPS_PER_ROUND`` hops, one after another: its current point
     kicked by ``HOP_KICK * U(-1, 1)`` in every unit-box coordinate, then the local chain of a start; the
     result replaces the candidate's point when it is better. A candidate has at most one hop in flight, so
     its points do not depend on which worker computes a hop. Skipped after a Stop during the search or the
     growth stage.
  4. Polishing: CMA-ES with step ``POLISH_SIGMA`` from each candidate, then Subplex restarted from its own
     result until a restart gains less than ``POLISH_GAIN`` (at most ``POLISH_RESTARTS`` runs); the result
     is the best of the unpolished candidates and the polished points together (if polishing is skipped or
     interrupted: of the candidates and the polishes finished by then).

Start ``k`` of a run with seed ``S`` uses only the 32-bit seed derived from ``(S, k)`` (``_seed``), so its
result depends only on the problem, the settings and ``k``; hop ``j`` of candidate ``c`` likewise uses the
seed of ``(S, c, j)`` and the candidate's current point. The growth tasks use the seeds of ``(S, level,
rank)`` (seed ``k`` of the first leg: level 1, rank ``k``; the chains of the full flights: level ``legs + 1``)
and their parent's point; the children of a level are collected in the beam's order and every ranking breaks
ties by that order. An uninterrupted run is reproducible from the settings (on the same machine and library
versions; ``islands = 0`` means the number of CPU cores, so the budget differs between machines). A stopped
run depends on the moment of Stop: the starts and hops finished by then are kept, the running ones are lost.

The workers are child processes kept alive between tasks (starting one costs ~2 s: spawn, imports, numba
cache; the dispatcher starts the children of the free workers in parallel); an interruption (``stop.set()``) simply terminates them, a later phase starts fresh ones.
"""

import multiprocessing
import multiprocessing.connection
import pickle
import threading
import time
from dataclasses import dataclass

import numpy as np

import pygmo as pg

from hermes.conic import growth
from hermes.mission.config import OptimizerSettings
from hermes.i18n import tr

POLL_INTERVAL = 0.5        # s, progress reports while no task ends
TASK_POLL_INTERVAL = 0.05  # s, longest wait for an ended task between checks of Stop and of the workers

STARTS_PER_ROUND = 3       # search starts per island in one round
HOPS_PER_ROUND = 4         # hops per candidate in one round (hop stage)
HOP_KICK = 0.01            # hop kick: at most this in every unit-box coordinate (uniform)
CMA_POP = 16              # CMA-ES population: the start point and 15 points around it
CMA_GENERATIONS = 1250     # CMA-ES generation limit
CMA_SIGMA = 0.01           # CMA-ES step of a search start [fraction of the bounds]
CMA_FTOL = 1e-9
CMA_XTOL = 1e-12
POLISH_SIGMA = 0.001       # CMA-ES step of the final polish [fraction of the bounds]
SUBPLEX_XTOL = 1e-10       # Subplex relative tolerance of the decision vector
SUBPLEX_MAXEVAL = 20000    # Subplex evaluation limit of one run
POLISH_GAIN = 0.01         # m/s, the final polish restarts Subplex while one run gains at least this
POLISH_RESTARTS = 10       # at most this many Subplex runs in the final polish

# Keys of the task seeds (_seed): start k -> (_KEY_START, k), the chain from the starting point ->
# (_KEY_CHAIN,), hop j of the candidate of rank c -> (_KEY_HOP, c, j), the polish of the candidate of rank c ->
# (_KEY_POLISH, c), a growth task of level n (legs of the prefix it gives; legs + 1: the chain of a full flight)
# for the prefix of rank r -> (_KEY_GROWTH, n, r).
_KEY_START, _KEY_CHAIN, _KEY_POLISH, _KEY_HOP, _KEY_GROWTH = 0, 1, 2, 3, 4
_X_START_ID = -1           # candidate number of the chain from the starting point (before every start)


@dataclass
class Progress:
    phase: str             # "search" (starts), "growth" (growth stage), "hops" (hop stage), "polishing" (final polish)
                           # or "end"
    elapsed: float         # s since start
    best_dv: float         # best Δv so far [m/s]
    done: int              # finished units of the phase: starts, legs built, hops, polished candidates
    total: int             # planned units of the phase
    phase_finished: bool = False        # last report of the phase, also of an interrupted one (the log line)
    stopped: bool = False
    prev_best_dv: float | None = None   # best Δv when the phase began [m/s] (None in the search)
    phase_elapsed: float = 0.0          # s since the phase began
    found: bool = True     # False while best_dv is only the random population's best (no task finished yet and no starting point)
    next_phase: str | None = None       # last report of the search: "growth" when the growth stage follows


def _seed(seed, *key):
    """32-bit seed of the task ``key`` of a run with ``seed``: the first word of
    ``numpy.random.SeedSequence([seed, *key])``."""
    return int(np.random.SeedSequence([seed, *key]).generate_state(1)[0])


class _UnitBox:
    """The problem in unit-box coordinates ``z = (x - lb) / (ub - lb)`` with bounds ``[0, 1]^n``."""

    def __init__(self, udp):
        self.udp = udp
        lb, ub = udp.get_bounds()
        self.lb, self.ub = np.array(lb, dtype=float), np.array(ub, dtype=float)
        span = self.ub - self.lb
        self.span = np.where(span > 0, span, 1.0)   # a fixed variable stays at lb

    def x(self, z):
        return np.clip(self.lb + np.asarray(z) * self.span, self.lb, self.ub)

    def z(self, x):
        return np.clip((np.asarray(x, dtype=float) - self.lb) / self.span, 0.0, 1.0)

    def fitness(self, z):
        return self.udp.fitness(self.x(z))

    def get_bounds(self):
        n = len(self.lb)
        return [0.0] * n, [1.0] * n


class _Search:
    """The tasks of the search, computed in a worker process: a start, the local chain from a point, a hop
    from a point, the final polish of a point. Each returns ``(x, f)`` in the problem's own coordinates, never
    worse than the point it started from. Also the tasks of the growth stage (``conic.growth.Grower``)."""

    def __init__(self, udp, settings):
        self.udp, self.settings = udp, settings
        self._prob = None
        self._grower = None

    # The pygmo problems are built once in the worker, not pickled.
    def __getstate__(self):
        return {"udp": self.udp, "settings": self.settings}

    def __setstate__(self, state):
        self.__init__(state["udp"], state["settings"])

    def _setup(self):
        if self._prob is None:
            self._unit = _UnitBox(self.udp)
            self._prob = pg.problem(self.udp)
            self._unit_prob = pg.problem(self._unit)
            sbplx = pg.nlopt("sbplx")
            sbplx.xtol_rel = SUBPLEX_XTOL
            sbplx.maxeval = SUBPLEX_MAXEVAL
            self._sbplx = pg.algorithm(sbplx)

    def run(self, task):
        """Computes the task ``(name, *args)``: ``("start", k)``, ``("chain", x, seed)``, ``("hop", x, seed)``,
        ``("polish", x, seed)``, and of the growth stage ``("grow_seed", seed)`` (``Grower.seed``),
        ``("grow_extend", n, x, seed)`` (``Grower.extend``)."""
        self._setup()
        name, *args = task
        if name.startswith("grow_"):
            if self._grower is None:
                self._grower = growth.Grower(self.udp, lambda problem: _Search(problem, self.settings))
            return {"grow_seed": self._grower.seed, "grow_extend": self._grower.extend}[name](*args)
        return {"start": self.start, "chain": self.chain, "hop": self.hop, "polish": self.polish}[name](*args)

    def start(self, k):
        return self.start_seeded(_seed(self.settings.seed, _KEY_START, k))

    def start_seeded(self, seed):
        """A start with the task seed ``seed``: sade from a random population, then the local chain."""
        self._setup()
        s = self.settings
        pop = pg.population(self._prob, s.pop, seed=seed)
        pop = pg.algorithm(pg.sade(gen=s.gen, ftol=s.sade_ftol, xtol=s.sade_xtol, seed=seed)).evolve(pop)
        return self.chain(pop.champion_x, seed)

    def chain(self, x, seed):
        """CMA-ES (step CMA_SIGMA), then Subplex from its best point."""
        self._setup()
        return self._chain_from(x, self._unit.z(x), seed)

    def hop(self, x, seed):
        """The chain from ``x`` kicked by ``HOP_KICK * U(-1, 1)`` in every unit-box coordinate (the kick from
        ``numpy.random.default_rng([seed, 1])``, a stream apart from CMA-ES's); ``x`` if not better."""
        self._setup()
        z = self._unit.z(x)
        kick = HOP_KICK * np.random.default_rng([seed, 1]).uniform(-1.0, 1.0, len(z))
        return self._chain_from(x, np.clip(z + kick, 0.0, 1.0), seed)

    def subplex(self, x):
        """One Subplex run from ``x`` (in unit-box coordinates): ``(x, f)`` of its result."""
        self._setup()
        z, f = self._subplex(self._unit.z(x))
        return self._unit.x(z), f

    def _chain_from(self, x, z, seed):
        z = self._cmaes(z, seed, CMA_SIGMA)
        z, _ = self._subplex(z)
        return self._result(x, z)

    def polish(self, x, seed):
        """CMA-ES (step POLISH_SIGMA), then Subplex restarted until a run gains less than POLISH_GAIN."""
        self._setup()
        z = self._cmaes(self._unit.z(x), seed, POLISH_SIGMA)
        f = self._unit_prob.fitness(z)[0]
        for _ in range(POLISH_RESTARTS):
            z, f_new = self._subplex(z)
            gain, f = f - f_new, f_new
            if gain < POLISH_GAIN:
                break
        return self._result(x, z)

    def _cmaes(self, z0, seed, sigma):
        """Best point of a CMA-ES run from ``z0`` and ``CMA_POP - 1`` points ``z0 + sigma * N(0, 1)`` (not worse
        than ``z0``: the population's champion includes it)."""
        rng = np.random.default_rng(seed)
        pop = pg.population(self._unit_prob)
        pop.push_back(z0)
        for _ in range(CMA_POP - 1):
            pop.push_back(np.clip(z0 + sigma * rng.standard_normal(len(z0)), 0.0, 1.0))
        algo = pg.algorithm(pg.cmaes(gen=CMA_GENERATIONS, sigma0=sigma, ftol=CMA_FTOL, xtol=CMA_XTOL,
                                     force_bounds=True, seed=seed))
        return algo.evolve(pop).champion_x

    def _subplex(self, z0):
        pop = pg.population(self._unit_prob)
        pop.push_back(z0)
        pop = self._sbplx.evolve(pop)
        return pop.champion_x, float(pop.champion_f[0])

    def _result(self, x0, z):
        """``(x, f)`` of the point ``z`` in the problem's coordinates, or the start point ``x0`` (clipped to the
        bounds) if it is not worse (the round trip through unit-box coordinates may change the last bits)."""
        x0 = np.clip(np.asarray(x0, dtype=float), self._unit.lb, self._unit.ub)
        x = self._unit.x(z)
        f0, f = self._prob.fitness(x0)[0], self._prob.fitness(x)[0]
        return (x, float(f)) if f < f0 else (x0, float(f0))


def _serve(task_conn, result_conn, payload):
    """Child process code: computes the tasks from ``task_conn`` until that pipe closes.

    ``payload`` (the pickled task server, an object with ``run(task)``: the problem and the settings, large)
    comes with the process arguments, not through the pipe: on Windows a child killed while starting up
    never takes over its pipe ends, so a large message written to the pipe would block forever. The tasks
    are small. Every task is answered with ``("ok", result)`` or ``("error", text)``."""
    try:
        try:
            server, error = pickle.loads(payload), None
        except Exception as e:  # answered for every task
            server, error = None, repr(e)
        while True:
            task = task_conn.recv()
            if error is None:
                try:
                    answer = ("ok", server.run(task))
                except Exception as e:  # pass the error on to the main process
                    answer = ("error", repr(e))
            else:
                answer = ("error", error)
            result_conn.send(answer)
    except (EOFError, OSError):  # the worker was closed
        pass
    finally:
        task_conn.close()
        result_conn.close()


class WorkerLost(Exception):
    """The worker's child process ended without answering its task (terminated by Stop, or died)."""


class _Worker:
    """A persistent child process that computes tasks of a task server, one at a time.

    The process starts with the first task and is kept for the next ones. ``kill`` terminates it; the task
    it was computing ends with ``WorkerLost`` and the next task starts a fresh process. The main process
    closes the pipe ends that belong to the child, so a killed child is noticed (``poll``) instead of
    being waited for forever."""

    def __init__(self, payload):
        self._payload = payload    # pickled task server
        self._process = None
        self._task_conn = None     # main process -> child: tasks
        self._result_conn = None   # child -> main process: answers
        self.busy = False

    def _start(self):
        ctx = multiprocessing.get_context("spawn")
        task_child, task_conn = ctx.Pipe(duplex=False)
        result_conn, result_child = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_serve, args=(task_child, result_child, self._payload), daemon=True)
        process.start()
        task_child.close()
        result_child.close()
        self._process, self._task_conn, self._result_conn = process, task_conn, result_conn

    def _drop(self):
        """Forgets the child process (killed or dead)."""
        process, task_conn, result_conn = self._process, self._task_conn, self._result_conn
        self._process = self._task_conn = self._result_conn = None
        self.busy = False
        for conn in (task_conn, result_conn):
            if conn is not None:
                conn.close()
        if process is not None:
            process.join(timeout=1.0)

    @property
    def pid(self):
        return None if self._process is None else self._process.pid

    @property
    def connection(self):
        """The result pipe while a task runs (for ``multiprocessing.connection.wait``), else None."""
        return self._result_conn if self.busy else None

    def prepare(self):
        """Makes the worker ready for a task: drops a child that is dead or whose last task was killed.
        Returns True if a child process must be started (``_start``)."""
        if self._process is not None and (self.busy or not self._process.is_alive()):
            self._process.terminate()   # a no-op for an ended process
            self._drop()
        return self._process is None

    def submit(self, task):
        """Starts the task; a fresh child process if there is none, it is dead or its last task was killed."""
        if self.prepare():
            self._start()
        self._task_conn.send(task)   # small: fits in the pipe buffer, never blocks
        self.busy = True

    def poll(self):
        """``None`` while the task runs, else its answer: ``("ok", result)`` or ``("error", text)``.

        Raises WorkerLost when the child ended without answering. Polls ``is_alive()``, not only the pipe:
        with spawn on Windows the child's pipe end is passed as a duplicate handle that the child takes over
        only while starting up. A child killed before that leaves the handle open in this process, so the
        pipe would never report its end."""
        try:
            if not self._result_conn.poll(0):
                if self._process.is_alive():
                    return None
                if not self._result_conn.poll(0):   # the answer may have arrived just before the child ended
                    raise EOFError
            answer = self._result_conn.recv()
        except (EOFError, OSError):
            process = self._process
            self._drop()                      # joins the process, so its exit code is known
            raise WorkerLost(process.exitcode) from None
        self.busy = False
        return answer

    def run(self, task):
        """Computes the task and waits for its answer (``poll``)."""
        self.submit(task)
        while (answer := self.poll()) is None:
            time.sleep(TASK_POLL_INTERVAL)
        return answer

    def kill(self):
        """Terminates the child while it computes a task (on Windows: TerminateProcess): ``poll`` then raises
        WorkerLost and the next task starts a fresh process."""
        if self.busy and self._process is not None:
            self._process.terminate()
            self._process.join(timeout=1.0)

    def close(self):
        """Ends the child process: closing its task pipe ends its loop, a child that does not end in time is
        terminated."""
        process, task_conn, result_conn = self._process, self._task_conn, self._result_conn
        self._process = self._task_conn = self._result_conn = None
        self.busy = False
        if task_conn is not None:
            task_conn.close()
        if process is not None:
            process.join(timeout=1.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        if result_conn is not None:
            result_conn.close()


def _kill_workers(workers):
    for w in workers:
        w.kill()


def _close_workers(workers):
    _kill_workers(workers)   # busy ones would only end on the close timeout
    for w in workers:
        w.close()


def _start_children(workers):
    """Starts the child processes the workers need, all at the same time: one short-lived thread per start
    (``process.start()`` blocks until the child, after its imports, has read its arguments with the large
    pickled task server: ~1.5 s each). Raises the error of a failed start."""
    errors = []

    def start(w):
        try:
            w._start()
        except BaseException as e:  # raised below, in the dispatcher's thread
            errors.append(e)

    threads = [threading.Thread(target=start, args=(w,), daemon=True) for w in workers if w.prepare()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def _dispatch(workers, tasks, stop, on_result, report):
    """Computes ``tasks`` on ``workers``: a free worker takes the next task.

    ``tasks`` - a list (handed out in order, task ``i`` has the key ``i``), or a callable that returns the next
    task ready to start as ``(key, task)``, or None when none is ready until a running task ends (the
    dispatcher ends when nothing runs and none is ready).
    Returns False if interrupted (``stop``): the busy workers are terminated, the results already passed to
    ``on_result`` stay. on_result(key, result) - called for every finished task; report() - called at the
    start, after every finished task and otherwise every POLL_INTERVAL. A task that fails, or a worker that
    dies, terminates the other workers and raises an error."""
    if callable(tasks):
        source = tasks
    else:
        queue = list(enumerate(tasks))[::-1]

        def source():
            return queue.pop() if queue else None
    running = {}   # worker -> task key
    report()
    last_report = time.perf_counter()
    try:
        while True:
            if stop.is_set():
                _kill_workers(workers)
                return False
            assigned = []   # (worker, (key, task)) for the free workers
            for w in workers:
                if w not in running:
                    item = source()
                    if item is None:
                        break
                    assigned.append((w, item))
            _start_children([w for w, _ in assigned])
            for w, (key, task) in assigned:
                w.submit(task)
                running[w] = key
            if not running:
                return True
            multiprocessing.connection.wait([w.connection for w in running], timeout=TASK_POLL_INTERVAL)
            for w in list(running):
                try:
                    answer = w.poll()
                except WorkerLost as e:
                    raise RuntimeError(tr("optimize.error_island_process_error",
                                          error=f"exit code {e.args[0]}")) from None
                if answer is None:
                    continue
                key = running.pop(w)
                status, value = answer
                if status != "ok":
                    raise RuntimeError(tr("optimize.error_island_process_error", error=value))
                on_result(key, value)
                report()
                last_report = time.perf_counter()
            if running and time.perf_counter() - last_report >= POLL_INTERVAL:
                report()
                last_report = time.perf_counter()
    except BaseException:
        _kill_workers(workers)
        raise


def _grow(workers, udp, settings, stop, report):
    """The growth stage (``conic.growth``) on the workers. Returns ``(flights, legs)``: the grown full flights
    ``[(x, f)]`` after the local chain, in rank order (empty if no prefix was left at some leg), and the number of
    legs built; ``(None, legs)`` if stopped. report(legs) - called whenever ``_dispatch`` reports."""
    n_islands = settings.resolved_islands()
    beam = n_islands * settings.rounds
    n_legs = udp.n_legs
    legs = 0

    def run(tasks):
        """Results of the tasks in task order, or None if stopped."""
        out = [None] * len(tasks)

        def on_result(i, value):
            out[i] = value

        return out if _dispatch(workers, tasks, stop, on_result, lambda: report(legs)) else None

    seeds = run([("grow_seed", _seed(settings.seed, _KEY_GROWTH, 1, k)) for k in range(beam)])
    if seeds is None:
        return None, legs
    nodes = [(x, f, None, None) for x, f in seeds if f < growth.CHILD_LIMIT]   # (x, cost, x_finish, finish cost)
    for n in range(2, n_legs + 1):
        if not nodes:
            return [], legs
        legs = n - 1
        parts = run([("grow_extend", n - 1, x, _seed(settings.seed, _KEY_GROWTH, n, r))
                     for r, (x, _, _, _) in enumerate(nodes)])
        if parts is None:
            return None, legs
        nodes = growth.select([c for part in parts for c in part], n, beam, growth.ends_at_target(udp, n))
    if not nodes:
        return [], legs
    legs = n_legs
    flights = run([("chain", x, _seed(settings.seed, _KEY_GROWTH, n_legs + 1, r))
                   for r, (_, _, x, _) in enumerate(nodes[:n_islands])])
    return (None if flights is None else [(np.asarray(x), f) for x, f in flights]), legs


def optimize(udp, settings: OptimizerSettings, x_start=None, on_progress=None, stop=None, stop_polish=None):
    """Returns the best decision vector found.

    on_progress(Progress) - called every ~0.5 s, after every finished task and at the end of each phase
                            (search, growth, hops, polishing: ``phase_finished``; the last report has the phase
                            "end").
    stop                  - threading.Event; setting it interrupts the search, the growth stage or the hop stage
                            (polishing starts anyway).
    stop_polish           - threading.Event; setting it interrupts or skips polishing.
    """
    stop = stop or threading.Event()
    stop_polish = stop_polish or threading.Event()
    on_progress = on_progress or (lambda p: None)
    n_islands = settings.resolved_islands()
    n_starts = n_islands * STARTS_PER_ROUND * settings.rounds
    n_hops = settings.rounds * HOPS_PER_ROUND    # per candidate
    t_start = t_phase = time.perf_counter()
    lb, ub = (np.array(b, dtype=float) for b in udp.get_bounds())

    # The result if no task finishes: a random population's best (or the starting point if better).
    prob = pg.problem(udp)
    pop = pg.population(prob, settings.pop, seed=settings.seed)
    fallback = (float(pop.champion_f[0]), _X_START_ID, np.array(pop.champion_x))
    tasks, ids = [], []    # ids: start number of each task (_X_START_ID: the chain from x_start)
    if x_start is not None:
        x0 = np.clip(np.asarray(x_start, dtype=float), lb, ub)
        fallback = min(fallback, (float(prob.fitness(x0)[0]), _X_START_ID, x0), key=lambda c: c[0])
        tasks.append(("chain", x0, _seed(settings.seed, _KEY_CHAIN)))
        ids.append(_X_START_ID)
    tasks += [("start", k) for k in range(n_starts)]
    ids += list(range(n_starts))

    payload = pickle.dumps(_Search(udp, settings))
    workers = [_Worker(payload) for _ in range(n_islands)]
    try:
        results = []        # (f, start number, x) of the finished search tasks
        candidates = []     # (f, start number, x): current points of the candidates, by rank
        polished = []       # (f, start number, x) of the polished candidates
        starts_done = hops_done = 0   # finished starts (the chain from x_start not counted) and hops

        def best():
            found = [c[0] for c in results + candidates + polished]
            return min(found) if found else fallback[0]

        def emit(phase, done, total, phase_finished=False, **kw):
            """Reports the progress of ``phase``; the last report of a phase restarts the phase clock."""
            nonlocal t_phase
            now = time.perf_counter()
            on_progress(Progress(phase, now - t_start, best(), done, total, phase_finished=phase_finished,
                                 phase_elapsed=now - t_phase, found=x_start is not None or bool(results or candidates or polished), **kw))
            if phase_finished:
                t_phase = now

        # 1. Search: independent starts (and the chain from x_start).
        def on_result(i, value):
            nonlocal starts_done
            x, f = value
            results.append((f, ids[i], np.asarray(x)))
            if ids[i] != _X_START_ID:
                starts_done += 1

        stopped = not _dispatch(workers, tasks, stop, on_result, lambda: emit("search", starts_done, n_starts))
        grow = not stopped and growth.applicable(udp, settings)
        emit("search", starts_done, n_starts, phase_finished=True, stopped=stopped,
             next_phase="growth" if grow else None)

        # 2. Growth stage: its full flights join the search results (numbered after the starts, in rank order).
        if grow:
            search_best = best()
            n_legs = udp.n_legs

            def report_growth(legs):
                emit("growth", legs, n_legs, prev_best_dv=search_best)

            flights, legs = _grow(workers, udp, settings, stop, report_growth)
            stopped = flights is None
            results += [(f, n_starts + r, x) for r, (x, f) in enumerate(flights or [])]
            emit("growth", legs, n_legs, phase_finished=True, stopped=stopped, prev_best_dv=search_best)

        # The best results usually lie in different basins of attraction: each one is a candidate.
        candidates[:] = sorted(results, key=lambda c: (c[0], c[1]))[:n_islands] or [fallback]
        n_cand = len(candidates)

        # 3. Hop stage: chained hops of every candidate, at most one in flight per candidate, so each
        # candidate's sequence of points depends neither on the worker nor on the timing.
        if not stopped:
            hops_started, in_flight = [0] * n_cand, [False] * n_cand
            search_best = best()

            def next_hop():
                ready = [c for c in range(n_cand) if not in_flight[c] and hops_started[c] < n_hops]
                if not ready:
                    return None
                c = min(ready, key=lambda c: (hops_started[c], c))
                j = hops_started[c]
                hops_started[c] += 1
                in_flight[c] = True
                return c, ("hop", candidates[c][2], _seed(settings.seed, _KEY_HOP, c, j))

            def on_hop(c, value):
                nonlocal hops_done
                x, f = value
                in_flight[c] = False
                if f < candidates[c][0]:
                    candidates[c] = (f, candidates[c][1], np.asarray(x))
                hops_done += 1

            n_hops_all = n_cand * n_hops
            stopped = not _dispatch(workers, next_hop, stop, on_hop,
                                    lambda: emit("hops", hops_done, n_hops_all, prev_best_dv=search_best))
            emit("hops", hops_done, n_hops_all, phase_finished=True, stopped=stopped, prev_best_dv=search_best)

        # 4. Final polish of the candidates.
        def on_polished(c, value):
            x, f = value
            polished.append((f, candidates[c][1], np.asarray(x)))

        before_polish = best()
        # A separate event: a second Stop clicked while the search workers are still shutting down is not lost.
        complete = not stop_polish.is_set() and _dispatch(
            workers, [("polish", c[2], _seed(settings.seed, _KEY_POLISH, r)) for r, c in enumerate(candidates)],
            stop_polish, on_polished,
            lambda: emit("polishing", len(polished), n_cand, stopped=stopped, prev_best_dv=before_polish))
        # The finished polishes count also when polishing was interrupted.
        f_best, _, x_best = min(candidates + polished, key=lambda c: (c[0], c[1]))

        now = time.perf_counter()
        on_progress(Progress("end", now - t_start, f_best, len(polished), n_cand, phase_finished=True,
                             stopped=stopped or not complete, prev_best_dv=before_polish,
                             phase_elapsed=now - t_phase, found=True))
        return x_best
    finally:
        _close_workers(workers)
