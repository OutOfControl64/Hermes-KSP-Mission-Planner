"""Body motion from 1950 like Principia (``BodyCache``: QT12 with the geopotential) and its disk cache."""

import math
import os
import time
from pathlib import Path

import heyoka as hy
import numpy as np

from hermes.i18n import tr
from hermes.principia import geopotential as pg
from hermes.nbody.constants import AU, DAY
from hermes.cancel import Cancelled
from hermes.principia.config import parents


_ENGINES = {}                  # body system key -> EphemerisEngine (compiling the forces takes about 2 s)

# Wall time of computing the body motion on the reference computer (Linux in WSL2, version 0.17.0): the "body_table"
# case of the benchmark (hermes.app.benchmark), from Principia's initial state (1950-01-01) to 2000-01-01.
REFERENCE_CPU = "AMD Ryzen 9 7950X3D"
BODY_TABLE_DAYS = 18262.0      # span of that computation [d]
BODY_TABLE_ESTIMATE_S = 28.0   # its wall time [s]


def body_table_s(days):
    """Expected wall time of computing the Solar System body motion over ``days`` days on the reference computer
    [s], scaled from the benchmark's "body_table" case (BodyCache from 1950 to 2000)."""
    return BODY_TABLE_ESTIMATE_S * max(float(days), 0.0) / BODY_TABLE_DAYS


class EphemerisEngine:
    """Forces acting on bodies as in Principia's ``Ephemeris``: point masses of each on each and the
    damped geopotential of oblate bodies (``principia.geopotential``), compiled into a heyoka function
    (``cfunc``). SI units, time [s] from the system's initial time (TT)."""

    def __init__(self, system):
        self.system = system
        self.names = [b.name for b in system.bodies]
        self.plan = pg.plan(system, parents(system), system.numerics.geopotential_tolerance)
        N = len(system.bodies)
        X = [[hy.expression(f"{c}_{i}") for c in ("x", "y", "z")] for i in range(N)]
        acc = pg.accelerations(system, X, self.plan, time=hy.time, t0=system.epoch)
        self._cf = hy.cfunc([c for a in acc for c in a], [v for row in X for v in row])

    def __call__(self, t, q):
        return self._cf(q, time=t)

    def check(self, q):
        """Body pairs within the distance ranges assumed for the harmonics (otherwise an exception)."""
        self.plan.check(q.reshape(-1, 3), self.names)

    @classmethod
    def get(cls, system):
        key = (system.fingerprint, system.epoch, system.numerics.key(),
               tuple((b.name, b.mu, *b.r0, *b.v0) for b in system.bodies))
        if key not in _ENGINES:
            _ENGINES[key] = cls(system)
        return _ENGINES[key]


def ephemeris_info(system):
    """Body motion model (``BodyCache``) as data to store in the result."""
    n = system.numerics
    return {"model": "qt12", "step_s": float(n.step), "tolerance": float(n.geopotential_tolerance),
            "blueprint": bool(n.found)}


def ephemeris_note(info):
    """Description of the body motion model for the report and log. info - ``ephemeris_info`` or
    ``LibraryCache.info``."""
    if info.get("model") == "principia_library":
        from hermes.nbody.library_cache import version_name
        version = version_name(info["version"]) if info.get("version") else info.get("library", "")
        return tr("nbody.body_motion_principia_library", version=version, days=info.get("node_days", 0.0))
    tol = info["tolerance"]
    exp = math.log2(tol)
    eps = f"2^{exp:.0f}" if exp == round(exp) else f"{tol:.3g}"
    note = tr("nbody.body_motion_since_1950_principia", step=info["step_s"] / 60,
              eps=eps)
    return note if info["blueprint"] else tr("nbody.note_no_sol_numerics_blueprint",
                                             note=note)


class BodyCache:
    """Body motion from Principia's initial time (1950) as in Principia: the QT12 integrator with the step
    from sol_numerics_blueprint.cfg (RSS: 10 min), forces of ``EphemerisEngine``.

    Every ``CHECKPOINT`` days we store the history of the last 12 steps (positions with the compensation
    error, velocities, accelerations) - from it integration continues exactly as in a single
    run. Motion from 1950 to the mission start is computed once (about 1 min), then from disk.
    State between steps: degree-5 Hermite interpolation (position, velocity, acceleration
    at adjacent steps; error ≪ 1 mm - Principia fits Chebyshev polynomials here with a 1 mm tolerance).
    """

    CHECKPOINT = 50.0          # [d]
    VERSION = 2                # a change of physics or integrator = a new cache file
    GUARD_EVERY = 16           # every this many steps we check the pair distance ranges (harmonics)

    def __init__(self, system, directory):
        self.system = system
        self.h = system.numerics.step
        self.every = max(1, round(self.CHECKPOINT * DAY / self.h))
        self.path = self.file_path(system, directory)
        self.checkpoints = []      # [qt12.History], ascending
        self._live = None          # integrator after the last integration (continue without returning to a checkpoint)
        mu_unit = system.bodies[0].mu
        self.V = AU / math.sqrt(AU**3 / mu_unit)
        if self.path.exists():
            try:
                from hermes.principia.qt12 import History
                # Read and closed at once: an open file cannot be replaced by _save on Windows (WinError 5).
                with np.load(self.path) as data:
                    arrays = {n: data[n] for n in ("k", "qv", "qe", "v", "a")}
                self.checkpoints = [History(int(k), *(arrays[n][i] for n in ("qv", "qe", "v", "a")))
                                    for i, k in enumerate(arrays["k"])]
            except (OSError, ValueError, KeyError):
                self.checkpoints = []

    @staticmethod
    def file_path(system, directory):
        """Cache file of the body motion of ``system`` in ``directory``."""
        return Path(directory) / f"principia_{system.fingerprint}_qt12v{BodyCache.VERSION}.npz"

    @staticmethod
    def saved_until(system, directory):
        """Time of the last stored checkpoint [MJD2000 TT] (motion computed up to it), None without a cache file.
        Reads only the checkpoint indices, not the whole table."""
        path = BodyCache.file_path(system, directory)
        try:
            with np.load(path) as data:
                k = data["k"]
        except (OSError, ValueError, KeyError):
            return None
        return system.epoch + float(k[-1]) * system.numerics.step / DAY if len(k) else None

    @property
    def stored_until(self):
        """Time of the last stored checkpoint [MJD2000 TT] (the motion is stored up to it), None without one."""
        times = self.times
        return times[-1] if times else None

    def info(self):
        """Body motion model as data to store in the result (``ephemeris_info``)."""
        return ephemeris_info(self.system)

    @property
    def times(self):
        """Times of the stored checkpoints [MJD2000 TT]."""
        return [self.system.epoch + c.k * self.h / DAY for c in self.checkpoints]

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, k=np.array([c.k for c in self.checkpoints]),
                 **{n: np.array([getattr(c, n) for c in self.checkpoints]) for n in ("qv", "qe", "v", "a")})
        try:
            os.replace(tmp, self.path)
        except OSError:
            # The file is open elsewhere (another process, an antivirus scan): the checkpoints stay in memory
            # and are saved with the next ones.
            tmp.unlink(missing_ok=True)

    def _time(self, k):
        """Time of step k [MJD2000 TT]."""
        return self.system.epoch + k * self.h / DAY

    def _history(self, target, on_message, stop, on_progress=None):
        """History with step ``target`` among the last 12 (integrates from a checkpoint).
        on_progress(t) - at each new checkpoint, its time [MJD2000 TT]."""
        from hermes.principia import qt12
        engine = EphemerisEngine.get(self.system)
        if not self.checkpoints:
            q0 = np.concatenate([b.r0 for b in self.system.bodies])
            v0 = np.concatenate([b.v0 for b in self.system.bodies])
            self.checkpoints = [qt12.startup(engine, q0, v0, self.h)]
            self._save()
        if target <= self.checkpoints[0].k:
            return self.checkpoints[0]
        ck = [c for c in self.checkpoints if c.k <= target][-1]
        it = self._live
        if it is None or not ck.k <= it.k <= target:
            it = qt12.Integrator(engine, self.h, ck)
        # Beyond the stored motion by more than one checkpoint: the long one-off computation (from 1950 at the
        # first use) - the log says what is being computed, for how long and where it is kept.
        started = None
        if on_message and target - it.k > self.every:
            from hermes.i18n.fmt import fmt_date, fmt_runtime
            from hermes.nbody.timescales import tt_to_utc
            t_from, t_to = self._time(it.k), self._time(target)
            on_message(tr("nbody.body_table_computing", start=fmt_date(tt_to_utc(t_from)),
                          end=fmt_date(tt_to_utc(t_to)), estimate=fmt_runtime(body_table_s(t_to - t_from)),
                          cpu=REFERENCE_CPU, path=self.path))
            started = time.perf_counter()
        added = False
        try:
            while it.k < target:
                it.step()
                k = it.k
                if k % self.GUARD_EVERY == 0:
                    engine.check(it.newest()[0])
                if k % self.every == 0 and k > self.checkpoints[-1].k:
                    self.checkpoints.append(it.history())
                    added = True
                    if on_message and len(self.checkpoints) % 20 == 0:
                        year = 2000 + self._time(k) / 365.25
                        on_message(tr("nbody.solar_system_motion_since_1950",
                                      year=year))
                    if on_progress:
                        on_progress(self._time(k))
                if stop is not None and k % 1000 == 0 and stop.is_set():
                    raise Cancelled()
        finally:
            if added:
                self._save()
        if started is not None:
            from hermes.i18n.fmt import fmt_runtime
            on_message(tr("nbody.body_table_computed", time=fmt_runtime(time.perf_counter() - started)))
        self._live = it
        return it.history()

    def state(self, t, model=None, on_message=None, stop=None, on_progress=None):
        """Body state at time t [MJD2000 TT] (Model internal units: AU, AU/T).
        model - for compatibility with the earlier interface, unused. on_progress - see ``_history``."""
        from hermes.principia.qt12 import hermite
        s = (t - self.system.epoch) * DAY / self.h
        if s < -1e-9:
            raise ValueError(tr("nbody.mission_starts_before_principia_initial"))
        k = max(0, math.floor(s))
        hist = self._history(k + 1, on_message, stop, on_progress)
        q, v = hermite(max(0.0, s - k) * self.h, self.h, *hist.row(k), *hist.row(k + 1))
        return np.concatenate([np.concatenate([q[3 * i:3 * i + 3] / AU, v[3 * i:3 * i + 3] / self.V])
                               for i in range(len(self.system.bodies))])


def library_path(ksp_dir=None):
    """principia.dll / principia.so of the installed Principia mod, None when it is not there or the user chose not to
    use its untested version (``native.set_choice``): the body motion then comes from Hermes' port of Principia's
    ephemeris."""
    from hermes.principia import native
    try:
        path = native.find_library(ksp_dir)
    except native.NativeError:
        return None
    return None if native.rejected(path) else path


def body_cache(system, directory=None):
    """Body motion of a computation: Principia's own library of the installed mod (``library_cache.LibraryCache``,
    the moons exactly as in the game), without it Hermes' port of Principia's ephemeris (``BodyCache``)."""
    directory = directory or default_cache_dir()
    library = library_path()
    if library is not None:
        from hermes.nbody.library_cache import LibraryCache
        return LibraryCache(system, directory, library)
    return BodyCache(system, directory)


def saved_until(system, directory, ksp_dir=None):
    """Time up to which the body motion of ``body_cache`` is already stored in ``directory`` [MJD2000 TT], None
    without a stored table (also one the library file is not accepted for yet, ``LibraryCache.saved_until``)."""
    library = library_path(ksp_dir)
    if library is not None:
        from hermes.nbody.library_cache import LibraryCache
        return LibraryCache.saved_until(system, directory, library)
    return BodyCache.saved_until(system, directory)


def cache_info(cache):
    """``ephemeris_info`` of the body motion of ``cache`` (``body_cache``, also wrapped in ``model.ReducedCache``)."""
    return getattr(cache, "cache", cache).info()


def default_cache_dir():
    """<work folder>/nbody_cache (next to the missions folder so that it does not pass for a mission)."""
    from hermes import runtime_env
    return runtime_env.home() / "nbody_cache"


def precompute_span(system, t_end, directory, ksp_dir=None):
    """(start, end) [MJD2000 TT] of the computation ``precompute`` does to store the motion up to t_end: Hermes' port
    continues from what is stored, Principia's library computes the whole interval again (and a few years past
    t_end, which the estimate leaves out)."""
    if library_path(ksp_dir) is not None:
        return system.epoch, t_end
    saved = BodyCache.saved_until(system, directory)
    return (system.epoch if saved is None else saved), t_end


def precompute(system, t_end, directory=None, on_message=None, on_progress=None, stop=None):
    """Body motion from Principia's initial time up to t_end [MJD2000 TT] computed and saved in the cache (the
    first start of the window). Returns the time up to which the motion is stored."""
    cache = body_cache(system, directory)
    cache.state(max(t_end, system.epoch), on_message=on_message, stop=stop, on_progress=on_progress)
    return cache.stored_until
