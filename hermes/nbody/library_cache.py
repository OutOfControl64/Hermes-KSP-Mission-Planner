"""Body motion from Principia's own library (``LibraryCache``), the alternative to Hermes' port (``BodyCache``).

``BodyCache`` integrates the bodies from 1950 like Principia: the planets agree with the game to centimetres, but the
fast moons drift by rounding (Phobos about 4 km by 2000, Miranda 0.9 km). ``LibraryCache`` takes the bodies from
principia.dll / principia.so of the installed mod (``principia.native``): their states every NODE_DAYS from
Principia's initial time, kept on disk. Between two nodes the state is integrated from the node before (at most
NODE_DAYS) as ``BodyCache`` integrates from 1950: the QT12 integrator with Principia's step and the forces of
``EphemerisEngine`` (the geopotential acting on every body), started from the node by ``qt12.startup``.

The library evaluates the bodies from the polynomials Principia fits to its integration, and for the fastest moons
the fit is loose: Phobos is off by 0.6 m rms (4 m at most) and its velocity by tens of mm/s, so an integration
started from that state leaves Principia's Phobos by 5 km a day (Mimas by 5 m, Jupiter by 3 cm). The states at a node
used as a start are therefore fitted to the library (``_refine``): Gauss-Newton on each body's position and velocity
relative to its parent, so that the integration passes through the library's positions at the next REFINE_NODES
nodes; then the whole system moves so that its barycentre stays the library's. A fit step that makes a body's miss
larger (the fit of a fast moon can be badly conditioned) is halved and finally taken back; a body whose library state
is too far off for the fit to reach is fitted again from the node before, moved on to its node.

The library gives each body relative to its parent. The barycentric states of the model follow from the motion of
the barycentre, which Principia's integrator keeps uniform (a linear invariant of a linear multistep method):
Σμᵢxᵢ = M (B₀ + V₀ (t − t₀)), B₀ and V₀ from the initial state. Against ``BodyCache`` the Sun agrees to 0.1 mm.

Beside the nodes the table keeps the library's states every SAMPLE_DAYS, taken in the same pass (``nodes``): the
nodes of the optimization's ephemeris (``model.Ephemeris``), which otherwise integrates the bodies itself over the
whole mission (18 s on Voyager 2, 25 s on Cassini 1997, and drifting from the table: Mimas by 69 722 km at Voyager
2's Saturn flyby). They are the library's raw states, not fitted: the positions are good to metres, but the
velocities of the fastest moons are loose, and a state integrated SAMPLE_DAYS from one is off ``state`` by less than
4 m for every planet and most moons, Mimas by 18 m in RSS (up to 15 km at single samples in Sol), Amalthea by up to
86 km (Sol) and Phobos by up to 26 km (RSS, full system). Good enough for the optimization; the final flight starts
from ``state``. The samples cost about 1.3 s more of a 28 s pass (RSS, 61 years) and make the file about 25 MB
instead of 7 MB.

The library computes the whole interval from 1950 every time (about 30 s for 55 years); a table that does not reach
a requested time is computed again up to AHEAD_DAYS past it, and at least up to the table horizon (``_until``): the
pass of the conic model's planet tables (``ephemeris``) usually stores it up to there first. The library runs in a child
process (it aborts the process on a bad argument): in the window's computations (``hermes.process``) that is the
computation's own process.

The table belongs to the configuration (the system's fingerprint), not to the library file: a new release of the mod
usually computes the same motion bit for bit. Each computed motion gets a generation (``new_generation``), stored in
the table and in the planet tables' year files (``ephemeris``). The acceptance record beside the table
(``record_path``, ``read_record``) lists the library files (``library_key``) known to compute the motion of its
generation. A library file not in it is checked first (``verify``): sampled at the table's first samples (CHECK_DAYS)
and converted as ``store`` does, it either gives the stored values bit for bit (the file joins the record, nothing is
computed) or the tables are computed again with it under a new generation, and the record then holds only that file.
"""

import hashlib
import json
import math
import os
import secrets
import time
from pathlib import Path

import numpy as np

from hermes.i18n import tr
from hermes.nbody.constants import AU, DAY

NODE_DAYS = 5.0                # node spacing of the table [d]
SAMPLE_DAYS = 2.0              # spacing of the library's states kept beside the nodes (``nodes``) [d]
AHEAD_DAYS = 5 * 365.25        # a computed table reaches this far past the requested time [d]
VERSION = 2                    # a change of the table = a new cache file
MODEL = "principia_library"    # ephemeris_info()["model"] of this body motion
REFINE_NODES = 2               # nodes after a start that the fitted moon states aim at
REFINE_ITERATIONS = 6          # at most this many Gauss-Newton iterations of the fit
REFINE_HALVINGS = 4            # a fit step that makes a body's miss larger is halved at most this often
REFINE_RESTART_M = 10.0        # a body missing the next nodes by more after the fit is fitted again from node k − 1
REFINE_DONE_M = 1.0            # the fit ends when no moon's correction moves it by more [m]
CHECK_DAYS = 30.0              # a library file not in the record is checked at the table's samples of these first days


def library_key(path):
    """Key of a library file: its path, size and modification time (a new release replaces the file). Names the file
    in the acceptance record (``read_record``) and in the window's choices (``gui.principia_version``)."""
    st = Path(path).stat()
    text = f"{VERSION}|{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def new_generation():
    """Generation of a newly computed body motion: the n-body table and the planet tables' year files computed from
    it carry it, and the acceptance record names it (``read_record``)."""
    return secrets.token_hex(6)


def record_path(system, directory):
    """Acceptance record of the library files for ``system``'s tables in ``directory`` (``read_record``)."""
    return Path(directory) / f"principia_lib_{system.fingerprint}_libraries.json"


def read_record(system, directory):
    """(generation, {``library_key``: entry}) of the acceptance record: the library files known to compute the motion
    of the tables of that generation (the n-body table and the year files of ``ephemeris``), each entry with the file's
    path, size, modification time and Principia version. (None, {}) when the record is missing or damaged: no library
    file accepted. Cheap (a small file, no process)."""
    try:
        data = json.loads(record_path(system, directory).read_text(encoding="utf-8"))
        generation, files = str(data["generation"]), data["libraries"]
    except (OSError, ValueError, KeyError, TypeError):
        return None, {}
    return (generation, files) if isinstance(files, dict) else (None, {})


def accepted_generation(system, directory, library):
    """Generation of the tables in ``directory`` that the library file is known to compute (the record lists it),
    None when it is not accepted."""
    generation, files = read_record(system, directory)
    return generation if library_key(library) in files else None


def accept(system, directory, library, version, generation):
    """Adds the library file (Principia ``version``) to the record as computing the motion of ``generation``. A
    record of another generation is replaced: its files computed a motion the tables no longer hold. Written to a
    temporary file first and then renamed, as the tables; a file locked elsewhere leaves the record as it was."""
    old, files = read_record(system, directory)
    path = Path(library)
    st = path.stat()
    entry = {"path": str(path.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "version": str(version)}
    files = dict(files) if old == generation else {}
    key = library_key(library)
    if old == generation and files.get(key) == entry:
        return
    files[key] = entry
    target = record_path(system, directory)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.stem + f".{os.getpid()}.tmp.json")
    tmp.write_text(json.dumps({"generation": generation, "libraries": files}, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    try:
        os.replace(tmp, target)
    except OSError:
        tmp.unlink(missing_ok=True)


def version_name(ver):
    """Short name of a Principia version: "Lichnerowicz (2026101016)" of "2026101016-Lichnerowicz-0-g7592..."."""
    parts = str(ver).split("-")
    return f"{parts[1]} ({parts[0]})" if len(parts) >= 2 else str(ver)


def depth(parents, i):
    """Number of parents of body i up to the Sun ({index: parent index}): 0 for the Sun, 1 for a planet, 2 for a
    moon."""
    return 0 if i == 0 else 1 + depth(parents, parents[i])


def relative_to_sun(system, parents, q, p):
    """States (n, bodies, 3) [m, m/s] of ``system``'s bodies relative to the Sun, from their states relative to the
    parents (q, p: (n, bodies − 1, 3), the Sun left out, in system order). parents - index of each body's parent
    ({index: parent index}, as ``principia.config.parents``)."""
    n, N = len(q), len(system.bodies)
    d = np.zeros((n, N, 3))
    w = np.zeros((n, N, 3))

    for i in sorted(range(1, N), key=lambda i: depth(parents, i)):   # each parent before its moons
        j = parents[i]
        d[:, i] = q[:, i - 1] + d[:, j]
        w[:, i] = p[:, i - 1] + w[:, j]
    return d, w


def barycentric(system, parents, q, p, t):
    """Barycentric states (n, bodies, 3) [m, m/s] of ``system``'s bodies from their states relative to the parents
    (see ``relative_to_sun``) at times t (n,) [MJD2000 TT]."""
    mu = np.array([b.mu for b in system.bodies])
    r0 = np.array([b.r0 for b in system.bodies])
    v0 = np.array([b.v0 for b in system.bodies])
    d, w = relative_to_sun(system, parents, q, p)
    M = mu.sum()
    B0, V0 = mu @ r0 / M, mu @ v0 / M
    dt = (np.asarray(t, dtype=float) - system.epoch) * DAY
    sun_q = B0 + V0 * dt[:, None] - np.einsum("i,nij->nj", mu, d) / M
    sun_p = V0 - np.einsum("i,nij->nj", mu, w) / M
    return sun_q[:, None, :] + d, sun_p[:, None, :] + w


class LibraryCache:
    """Body states from Principia's library, with the interface of ``BodyCache`` (``state``)."""

    def __init__(self, system, directory, library=None):
        from hermes.principia import native
        self.system = system
        self.library = Path(library) if library else native.find_library()
        self.directory = Path(directory)
        self.path = self.file_path(system, self.directory)
        mu_unit = system.bodies[0].mu
        self.V = AU / math.sqrt(AU**3 / mu_unit)
        self.version = None        # Principia version of the table
        self.generation = None     # generation of the table's motion (``new_generation``); None: given when stored
        self._t = None             # node times [MJD2000 TT]
        self._x = None             # node states (n, 6N), model units
        self._ts = None            # sample times every SAMPLE_DAYS [MJD2000 TT] (``nodes``)
        self._xs = None            # sample states (m, 6N), model units
        self._step = system.numerics.step
        self._live = None          # (node index, qt12.Integrator, startup History) of the last integration
        self._starts = {}          # node index -> fitted state (q, v) [m, m/s] (``_refine``)
        self._memo = {}
        if self.path.exists():
            try:
                # Read and closed at once: an open file cannot be replaced by _save on Windows (WinError 5).
                with np.load(self.path) as data:
                    t, x, ver = data["t"], data["x"], str(data["version"])
                    ts, xs, generation = data["ts"], data["xs"], str(data["generation"])
                if x.shape[1:] == xs.shape[1:] == (6 * len(system.bodies),):
                    self._t, self._x, self._ts, self._xs, self.version = t, x, ts, xs, ver
                    self.generation = generation
            except (OSError, ValueError, KeyError):
                pass
        listed = accepted_generation(system, self.directory, self.library)
        # Whether the library file is known to compute the stored motion (``verify`` checks it first otherwise).
        # Without a table there is nothing to check: a table computed now continues the generation the file is
        # accepted for, or begins a new one.
        self._accepted = self._t is None or listed == self.generation
        if self._t is None:
            self.generation = listed

    @staticmethod
    def file_path(system, directory):
        """Table file of ``system`` in ``directory``: one per configuration, whichever library file computed it (the
        acceptance record, ``read_record``, says which files compute its motion)."""
        return Path(directory) / f"principia_lib_{system.fingerprint}_v{VERSION}.npz"

    @staticmethod
    def saved_until(system, directory, library):
        """Time of the last node of the stored table [MJD2000 TT], None without a (readable) table file or when the
        record does not accept the library file for its motion (the table is checked or computed first)."""
        try:
            with np.load(LibraryCache.file_path(system, directory)) as data:
                t = data["t"]
                if "ts" not in data:          # a table without the samples is computed again
                    return None
                generation = str(data["generation"])
        except (OSError, ValueError, KeyError):
            return None
        if accepted_generation(system, directory, library) != generation:
            return None
        return float(t[-1]) if len(t) else None

    @property
    def stored_until(self):
        """Time of the last node [MJD2000 TT] (the motion is stored up to it), None without a table."""
        return None if self._t is None else float(self._t[-1])

    def info(self):
        """Body motion model as data to store in the result (``cache.ephemeris_info``)."""
        from hermes.nbody.cache import ephemeris_info
        return {**ephemeris_info(self.system), "model": MODEL, "version": self.version,
                "library": str(self.library), "node_days": NODE_DAYS}

    def _initial(self):
        return np.concatenate([np.concatenate([b.r0 / AU, b.v0 / self.V]) for b in self.system.bodies])

    def grids(self, t_end):
        """(node times, sample times) [MJD2000 TT] of a table from Principia's initial time up to past t_end."""
        s = self.system
        n = math.ceil((t_end - s.epoch) / NODE_DAYS)
        m = math.ceil((t_end - s.epoch) / SAMPLE_DAYS)
        return s.epoch + NODE_DAYS * np.arange(1, n + 1), s.epoch + SAMPLE_DAYS * np.arange(1, m + 1)

    def _rows(self, at, grid, samples):
        """Table rows (len(at), 6N) in model units at the times ``at`` from the library's ``samples`` at the times
        ``grid`` (sorted, holding ``at``)."""
        from hermes.principia.config import parents
        s = self.system
        k = np.searchsorted(grid, at)
        q, p = barycentric(s, parents(s), samples.q[k], samples.p[k], at)
        x = np.concatenate([q / AU, p / self.V], axis=2)        # (len(at), N, 6)
        return x.reshape(len(at), -1)

    def store(self, times, sample_times, grid, samples):
        """Keeps and saves the table of the node and sample times (``grids``) from the library's ``samples`` at the
        times ``grid`` (sorted; it holds both, and may hold other times of the same pass), under the table's
        generation (a new one when it has none); the record then accepts the library file for it (``accept``)."""
        s = self.system

        def states(at):            # (len(at), 6N) at the grid times ``at``, model units, the initial state first
            return np.concatenate([self._initial()[None, :], self._rows(at, grid, samples)])

        self._t, self._x = np.concatenate([[s.epoch], times]), states(times)
        self._ts, self._xs = np.concatenate([[s.epoch], sample_times]), states(sample_times)
        self.version = samples.version
        self.generation = self.generation or new_generation()
        self._accepted = True
        self._memo.clear()
        self._starts.clear()
        self._live = None
        if self._save():
            accept(s, self.directory, self.library, self.version, self.generation)

    def verify(self, on_message=None, stop=None):
        """Whether the stored table may be used with this library file. Yes when the record accepts the file for the
        table's generation, or when the file computes the stored motion bit for bit (``_check``): then it joins the
        record. Otherwise the table is dropped and a new generation begins: the next computation (``state``,
        ``nodes``, the pass of ``ephemeris``) stores this library's motion, and the record then holds only this file.
        Without a table there is nothing to check (True)."""
        if self._accepted:
            return True
        say = on_message or (lambda text: None)
        stored = version_name(self.version)
        say(tr("nbody.library_check_started", library=self.library, stored=stored, days=f"{CHECK_DAYS:g}"))
        version, same, difference, velocity = self._check(stop)
        if same:
            accept(self.system, self.directory, self.library, version, self.generation)
            self._accepted = True
            say(tr("nbody.library_check_same", version=version_name(version), stored=stored))
            return True
        if version is not None:
            say(tr("nbody.library_check_differs", version=version_name(version), stored=stored,
                   difference=f"{difference:.3g}", velocity=f"{velocity:.3g}"))
        self._t = self._x = self._ts = self._xs = None
        self.version = None
        self.generation = new_generation()
        self._accepted = True
        self._memo.clear()
        self._starts.clear()
        self._live = None
        return False

    def _check(self, stop):
        """(Principia version of the library, whether its states equal the stored samples of the first CHECK_DAYS bit
        for bit, the largest position [m] and velocity [m/s] difference among them): the library sampled at those times
        (``native.sample``: a child process outside daemons) and converted as ``store`` converts. (None, False, None,
        None) without such samples. The velocities may differ alone: the x64 and x64_AVX_FMA builds of one release
        give the same positions and velocities different by 1e-11 m/s (Lie, RSS)."""
        from hermes.principia import native
        s = self.system
        first = (self._ts > s.epoch) & (self._ts <= s.epoch + CHECK_DAYS)
        if not first.any():
            return None, False, None, None
        at = self._ts[first]
        spec = native.plugin_spec(s.source)
        if spec.names != [b.name for b in s.bodies]:
            raise native.NativeError(tr("nbody.library_bodies_differ"))
        samples = native.sample(at, spec=spec, library=self.library, stop=stop)
        x, stored = self._rows(at, at, samples), self._xs[first]
        d = (x - stored).reshape(len(at), len(s.bodies), 6)
        difference = float(np.linalg.norm(d[:, :, :3], axis=2).max()) * AU
        velocity = float(np.linalg.norm(d[:, :, 3:], axis=2).max()) * self.V
        return samples.version, bool(np.array_equal(x, stored)), difference, velocity

    def _until(self, t):
        """End [MJD2000 TT] of a table computed because it does not reach t: AHEAD_DAYS past t, and at least the end
        of the n-body table a pass of the planet tables up to the table horizon stores (``ephemeris.HORIZON_YEAR``,
        ``ephemeris.nbody_end``), so a table computed here is never shorter than that one."""
        from hermes.nbody import ephemeris
        end = max(t, self.system.epoch) + AHEAD_DAYS
        horizon = ephemeris.HORIZON_YEAR
        return end if horizon is None else max(end, ephemeris.nbody_end(horizon))

    def _compute(self, t_end, on_message, stop, on_progress):
        """Node table and samples (``nodes``) from Principia's initial time up to past t_end [MJD2000 TT], from one
        call of the library on both grids."""
        from hermes.i18n.fmt import fmt_date, fmt_runtime
        from hermes.nbody.timescales import tt_to_utc
        from hermes.principia import native

        s = self.system
        times, sample_times = self.grids(t_end)
        grid = np.union1d(times, sample_times)     # the common times (whole multiples of both) come out equal
        say = on_message or (lambda text: None)
        say(tr("nbody.library_table_computing", start=fmt_date(tt_to_utc(s.epoch)),
               end=fmt_date(tt_to_utc(times[-1])), library=self.library, path=self.path))
        started = time.perf_counter()
        spec = native.plugin_spec(s.source)
        if spec.names != [b.name for b in s.bodies]:
            raise native.NativeError(tr("nbody.library_bodies_differ"))

        def progress(k):
            if on_progress is not None and (k + 1) % 200 == 0:
                on_progress(float(grid[k]))

        samples = native.sample(grid, spec=spec, library=self.library, stop=stop, on_progress=progress)
        self.store(times, sample_times, grid, samples)
        say(tr("nbody.library_table_computed", version=version_name(self.version),
               time=fmt_runtime(time.perf_counter() - started)))

    def _accel(self, k):
        """Forces of Principia's ephemeris as accel(t, q) of ``qt12`` with t [s] from node k."""
        from hermes.nbody.cache import EphemerisEngine
        engine = EphemerisEngine.get(self.system)
        offset = (float(self._t[k]) - self.system.epoch) * DAY

        def accel(t, q):
            return engine(t + offset, q)
        return accel

    def _flow(self, accel, q, v, steps):
        """Positions (len(steps), 3N) [m] at the step indices ``steps`` (ascending) of QT12 started from (q, v)."""
        from hermes.principia import qt12
        first = qt12.startup(accel, q, v, self._step)
        it = qt12.Integrator(accel, self._step, first)
        out = []
        for j in steps:
            while it.k < j:
                it.step()
            out.append(it.newest()[0] if j > first.k else first.row(j)[0])
        return np.array(out)

    def _refine(self, k):
        """State (q, v) (3N each) [m, m/s] of node k fitted to the library's positions at the next REFINE_NODES nodes
        (see the module docstring). A body still missing them by more than REFINE_RESTART_M (the library's state
        far off, Miranda by 1300 km in 2011) is fitted again from the fitted state of node k − 1 moved on to node k."""
        from hermes.principia.config import parents
        if k in self._starts:
            return self._starts[k]
        system = self.system
        N = len(system.bodies)
        x = self._x[k].reshape(N, 6)
        q, v = x[:, :3].ravel() * AU, x[:, 3:].ravel() * self.V
        if k + 1 < len(self._t):
            parent = parents(system)
            bodies = sorted(range(1, N), key=lambda i: depth(parent, i))     # each parent before its moons
            q, v, miss = self._fit(k, q, v, parent, bodies)
            bad = miss > REFINE_RESTART_M
            if bad.any() and k > 0:
                q2, v2 = self._moved_on(k - 1)
                rel = np.zeros((N, 6))
                for m in np.flatnonzero(bad):
                    i, p = bodies[m], parent[bodies[m]]
                    rel[i, :3] = (q2[3 * i:3 * i + 3] - q2[3 * p:3 * p + 3]) - (q[3 * i:3 * i + 3] - q[3 * p:3 * p + 3])
                    rel[i, 3:] = (v2[3 * i:3 * i + 3] - v2[3 * p:3 * p + 3]) - (v[3 * i:3 * i + 3] - v[3 * p:3 * p + 3])
                for i in bodies:                   # each body's change moves its moons too
                    rel[i] += rel[parent[i]]
                q3, v3, miss3 = self._fit(k, q + rel[:, :3].ravel(), v + rel[:, 3:].ravel(), parent, bodies)
                if miss3[bad].max() < miss[bad].max():
                    q, v = q3, v3
            # The whole system moves so that its barycentre stays where the library's states put it.
            mu = np.array([b.mu for b in system.bodies])
            shift_q = mu @ (q.reshape(N, 3) - x[:, :3] * AU) / mu.sum()
            shift_v = mu @ (v.reshape(N, 3) - x[:, 3:] * self.V) / mu.sum()
            q, v = q - np.tile(shift_q, N), v - np.tile(shift_v, N)
        self._starts[k] = (q, v)
        return q, v

    def _moved_on(self, k):
        """Fitted state of node k (``_refine``) integrated to node k + 1 (q, v) [m, m/s]."""
        from hermes.principia import qt12
        accel = self._accel(k)
        first = qt12.startup(accel, *self._refine(k), self._step)
        it = qt12.Integrator(accel, self._step, first)
        n = round((self._t[k + 1] - self._t[k]) * DAY / self._step)
        while it.k < n:
            it.step()
        return (it.newest() if n > first.k else first.row(n))[:2]

    def _fit(self, k, q, v, parent, bodies):
        """Gauss-Newton of the states (q, v) [m, m/s] at node k relative to the parents on the library's positions at
        the next REFINE_NODES nodes: (q, v, miss of each of ``bodies`` [m])."""
        N = len(self.system.bodies)
        ahead = [k + m for m in range(1, REFINE_NODES + 1) if k + m < len(self._t)]
        accel = self._accel(k)
        steps = [round((self._t[a] - self._t[k]) * DAY / self._step) for a in ahead]

        def relative(pos):         # (m, 3N) -> positions relative to the parents (bodies, 3m)
            pos = np.asarray(pos).reshape(len(pos), N, 3)
            return np.stack([(pos[:, i] - pos[:, parent[i]]).ravel() for i in bodies])

        def absolute(rel):         # (N, 3) changes relative to the parents -> absolute (3N)
            out = np.zeros((N, 3))
            for i in bodies:
                out[i] = rel[i] + out[parent[i]]
            return out.ravel()

        def move(rel):             # (bodies, 6) changes of the relative states
            rel_q, rel_v = np.zeros((N, 3)), np.zeros((N, 3))
            rel_q[bodies], rel_v[bodies] = rel[:, :3], rel[:, 3:]
            return q + absolute(rel_q), v + absolute(rel_v)

        target = relative(self._x[ahead].reshape(len(ahead), N, 6)[:, :, :3] * AU)
        # The fit of a fast moon is badly conditioned (Miranda: 2e9) and a Gauss-Newton step may make its miss
        # larger: such a step is halved (up to REFINE_HALVINGS times), then taken back and the body keeps its best
        # state so far.
        best = np.full(len(bodies), np.inf)
        last = np.zeros((len(bodies), 6))      # the step of each body not yet accepted (relative q, v)
        halved = np.zeros(len(bodies), dtype=int)
        frozen = np.zeros(len(bodies), dtype=bool)
        iterations = 0
        while True:
            base = relative(self._flow(accel, q, v, steps))
            miss = np.linalg.norm(target - base, axis=1)
            worse = (miss > best) & last.any(axis=1)
            if worse.any():
                back = np.where(worse[:, None], last, 0.0)
                give_up = worse & (halved >= REFINE_HALVINGS)
                back[~give_up] /= 2
                q, v = move(-back)
                last -= back
                last[give_up] = 0.0
                frozen |= give_up
                halved[worse] += 1
                best[~worse] = np.minimum(best[~worse], miss[~worse])
                last[~worse] = 0.0
                continue
            best = np.minimum(best, miss)
            last[:], halved[:] = 0.0, 0
            if iterations == REFINE_ITERATIONS or frozen.all():
                break
            iterations += 1
            jac = np.empty((len(bodies), 3 * len(steps), 6))
            for c in range(6):
                # Every body at once, each in its own block (its relative state; the moons move with it).
                eps = 1.0 if c < 3 else 1e-4          # [m], [m/s]
                rel = np.zeros((N, 3))
                rel[bodies, c % 3] = eps
                d = absolute(rel)
                moved = self._flow(accel, q + d, v, steps) if c < 3 else self._flow(accel, q, v + d, steps)
                jac[:, :, c] = (relative(moved) - base) / eps
            for m in np.flatnonzero(~frozen):
                last[m] = np.linalg.lstsq(jac[m], target[m] - base[m], rcond=None)[0]
            q, v = move(last)
            largest = max(np.linalg.norm(last[:, :3], axis=1).max(),
                          np.linalg.norm(last[:, 3:], axis=1).max() * NODE_DAYS * DAY)
            if largest < REFINE_DONE_M:
                break
        return q, v, best

    def _between(self, k, t):
        """State at t [MJD2000 TT] from node k (fitted, ``_refine``): QT12 with ``BodyCache``'s step and forces,
        degree-5 Hermite interpolation between the steps around t."""
        from hermes.principia import qt12

        h = self._step
        s = (t - float(self._t[k])) * DAY / h
        j = math.floor(s)
        live = self._live
        if live is None or live[0] != k or (j + 1 > live[2].k and live[1].k > j + 1):
            accel = self._accel(k)
            first = qt12.startup(accel, *self._refine(k), h)
            live = self._live = (k, qt12.Integrator(accel, h, first), first)
        it = live[1]
        if j + 1 <= live[2].k:
            hist = live[2]
        else:
            while it.k < j + 1:
                it.step()
            hist = it.history()
        q, v = qt12.hermite((s - j) * h, h, *hist.row(j), *hist.row(j + 1))
        return np.concatenate([np.concatenate([q[3 * i:3 * i + 3] / AU, v[3 * i:3 * i + 3] / self.V])
                               for i in range(len(self.system.bodies))])

    def _save(self):
        """Saves the table; False when the file could not be replaced."""
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, t=self._t, x=self._x, ts=self._ts, xs=self._xs, version=np.array(self.version),
                 generation=np.array(self.generation))
        try:
            os.replace(tmp, self.path)
        except OSError:
            # The file is open elsewhere (another process, an antivirus scan): the table stays in memory.
            tmp.unlink(missing_ok=True)
            return False
        return True

    def state(self, t, model=None, on_message=None, stop=None, on_progress=None):
        """Body state at time t [MJD2000 TT] (Model internal units: AU, AU/T), as ``BodyCache.state``.
        model - for compatibility, unused. on_progress(t) - while the table is computed. A library file the record
        does not accept is checked first (``verify``)."""
        t = float(t)
        s = self.system
        if t < s.epoch - 1e-9:
            raise ValueError(tr("nbody.mission_starts_before_principia_initial"))
        if not self._accepted:
            self.verify(on_message, stop)
        if t in self._memo:
            return self._memo[t].copy()
        if self._t is None or t > self._t[-1] - REFINE_NODES * NODE_DAYS:
            self._compute(self._until(t), on_message, stop, on_progress)
        k = int(np.searchsorted(self._t, t, side="right")) - 1
        k = min(max(k, 0), len(self._t) - 1)
        out = self._between(k, t)
        if len(self._memo) > 32:
            self._memo.clear()
        self._memo[t] = out.copy()
        return out

    def nodes(self, t0, t1, on_message=None, stop=None, on_progress=None):
        """The library's states every SAMPLE_DAYS (not fitted, see the module docstring) covering [t0, t1]
        [MJD2000 TT]: (times (n,), states (n, 6N) in Model units as ``state`` gives them), from the last sample at or
        before t0 to the first at or after t1; the arrays are the caller's. The table is computed again when its
        samples do not reach t1. on_progress(t) - while the table is computed. A library file the record does not
        accept is checked first (``verify``)."""
        t0, t1 = float(t0), float(t1)
        s = self.system
        if t0 < s.epoch - 1e-9:
            raise ValueError(tr("nbody.mission_starts_before_principia_initial"))
        if not self._accepted:
            self.verify(on_message, stop)
        if self._ts is None or t1 > self._ts[-1]:
            self._compute(self._until(t1), on_message, stop, on_progress)
        i = max(int(np.searchsorted(self._ts, t0, side="right")) - 1, 0)
        j = min(int(np.searchsorted(self._ts, t1, side="left")), len(self._ts) - 1)
        return self._ts[i:j + 1].copy(), self._xs[i:j + 1].copy()
