"""Planet ephemerides from the Principia n-body model, for the conic model.

The conic model computes arcs around the Sun between planet positions. With this source the planets
are exactly where they are in the game: they are sampled from Principia's own library (principia.dll /
principia.so of the installed mod, ``principia.native``) at the table times - the Principia files at 1950, Newton
without GR, QT12 integrator, geopotential with damping, as the game computes them. Only without the library (no
KSP folder with the mod) they come from Hermes' port of Principia's ephemeris (``nbody.BodyCache``), which agrees
with the game for the planets to centimetres. Not from JPL (DE440), which differs from the Principia world
by thousands of km.

The tables hold the states of all planets every ``step`` days (Mercury period / 700, like the DE440 tables) in
``EphemerisTable`` arrays - the optimizer queries them as fast as DE440. Their nodes lie on one grid shared by every
mission, k·step from MJD2000 0 UTC, and are saved to disk (Documents/Hermes/nbody_cache) one file per calendar year,
row group (the planets, or one asteroid target) and source (the library or the port): a mission's table is put together
from the files of its years, so any mission within years already computed needs no computing, and the result is the
same as computing it at once. When a year of a mission is missing, one pass computes every missing year from 1950 up
to the table horizon (``HORIZON_YEAR``, or the mission's last year when later), in a child process (``prepare``), so
the sporadic LLVM abort of heyoka does not close the window; later missions within those years need no pass. Most of
that time is the library's integration from 1950; the same pass also stores the n-body model's body motion
(``LibraryCache``) up to the horizon when it does not reach that far yet, so the first n-body computation does not
integrate from 1950 again.

The library's year files are not tied to the library file: each carries the generation of the motion it was computed
from (``library_cache.new_generation``), and counts only while the acceptance record accepts the current library file
for that generation (``library_cache.accepted_generation``). A library file not in the record is checked against the
stored n-body table before a pass (``_verify_library``): same motion - the files count again, nothing is computed;
another motion (or no n-body table) - the pass computes every year again under a new generation, and the files of the
old motion, though still on disk, no longer count (they are overwritten as their years are computed). A generation
rather than deleting the files: a file locked by another process (Windows) cannot be deleted, and a pass cut short
leaves no mixture of two motions behind.

Frame: heliocentric ecliptic J2000 (planet minus Sun, ICRF rotated to the ecliptic), time MJD2000
in UTC - as returned by pykep, so the rest of Hermes is unchanged. Planets, not the barycenters of
their systems (Principia has the moons separately).

``config_dir`` everywhere: the Principia files directory chosen in the application (None = search, see
``principia.config.find_config_dir``). It travels with the objects that use it (``Body``, ``Mga1dsm``), so the
optimizer's island processes use the same files as the window.
"""

import hashlib
import math
import os
import re
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from hermes.astro import frames
from hermes.astro.osculating import period, semi_major_axis

PROCESS_LOG = "ephemeris_process.log"   # native error output of the child process (in the table folder)
PLANETS = ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto", "ceres"]
_J2000 = datetime(2000, 1, 1)  # MJD2000 0


def system(config_dir=None):
    from hermes.principia import config as principia_cfg
    return principia_cfg.load_system(config_dir)


def mu(key, config_dir=None):
    """Body μ from the Principia file [m³/s²]."""
    from hermes.nbody.constants import principia_name
    return system(config_dir).body(principia_name(key)).mu


def extra_keys(keys):
    """Keys among ``keys`` outside PLANETS (asteroid targets), sorted, without repeats: their table rows are computed
    on their own (``tables``), so the planets' saved tables stay valid."""
    return tuple(sorted({k for k in keys if k not in PLANETS}))


def game_has_body(key):
    """Whether the game's Principia configuration (the KSP folder of this process) has the body."""
    from hermes.nbody.constants import principia_name
    from hermes.principia import config as principia_cfg
    return principia_name(key) in principia_cfg.game_bodies()


def game_pole(key):
    """Rotation axis of the body (unit vector, ICRF) from the game's Principia configuration; KeyError without it."""
    from hermes.nbody.constants import principia_name
    from hermes.principia import config as principia_cfg
    return principia_cfg.game_bodies()[principia_name(key)].pole


def game_radius(key):
    """Radius of the body in the game [m] from the Kopernicus configuration of the KSP install
    (``principia.config.game_radii``), None: the catalogue radius (RSS)."""
    from hermes.nbody.constants import principia_name
    from hermes.principia import config as principia_cfg
    return principia_cfg.game_radii().get(principia_name(key))


def epoch_utc(config_dir=None):
    """Earliest instant of this source [MJD2000 UTC] - the Principia initial state."""
    from hermes.nbody.timescales import tt_to_utc
    return tt_to_utc(system(config_dir).epoch)


PROGRESS_DAYS = 365.25        # stops of the library's integration up to the table (``_from_library``)
GRID = 1                      # version of the table grid and of its files: a change = new files
NBODY_MARGIN_DAYS = 365.25    # the n-body table a pass stores reaches this far past 1 January after its last year
                              # (``nbody_end``)
HORIZON_YEAR = 2035           # table horizon: a pass fills the tables from Principia's first year up to the end of
                              # this year (or of the request's last year, if later); None: only the request's years.
                              # Read by the calling process and handed to the child (``ensure_task``).
PORT_GENERATION = "port"      # ``_Grid.generation`` of the port's tables: they have no acceptance record, and their
                              # year files no generation


def _step(sys_):
    """Table step: Mercury period / 700, at most 1 day (like DE440)."""
    sun, merc = sys_.body("Sun"), sys_.body("Mercury")
    r, v = merc.r0 - sun.r0, merc.v0 - sun.v0
    return min(1.0, period(semi_major_axis(r, v, sun.mu), sun.mu) / 86400.0 / 700.0)


def tables(t0, t1, config_dir=None, on_message=None, stop=None, cache_dir=None, extra=(), on_progress=None):
    """Ephemeris tables of all planets (and of the ``extra`` bodies, ``extra_keys``) covering the interval [t0, t1]
    (MJD2000 UTC), from the yearly files of the common grid (module docstring); the missing years are computed
    first (``prepare``). ``cache_dir``: the table folder (None: ``nbody.cache.default_cache_dir``)."""
    from hermes.nbody.cache import default_cache_dir, library_path
    cache_dir, library = Path(cache_dir or default_cache_dir()), library_path()
    grid = _Grid(config_dir, library, cache_dir)
    groups = _groups(extra)
    _ensure(grid, t0, t1, groups, cache_dir, on_message, stop, on_progress, HORIZON_YEAR)
    return _assemble(grid, t0, t1, groups, cache_dir)


def prepare(t0, t1, config_dir=None, on_message=None, stop=None, cache_dir=None, extra=(), on_progress=None):
    """Computes the tables of the planets and of the ``extra`` bodies over [t0, t1] (MJD2000 UTC) when a year of
    them is missing: then every missing year up to the horizon (``_ensure``), all in one pass. From Principia's
    library of the installed mod, without it from Hermes' port (``nbody.cache.library_path``). Outside a daemon
    process in a child process (``ensure_task``): the port compiles its forces with heyoka, and LLVM sporadically
    aborts the whole process (see ``hermes.process``), which must not close the window. A daemon process (the
    optimizer's islands, the window's child-process tasks) may not spawn and computes them itself.
    ``on_progress(fraction)``: the part of the computation done, 0-1."""
    from hermes.nbody.cache import default_cache_dir, library_path
    cache_dir, library = Path(cache_dir or default_cache_dir()), library_path()
    _ensure(_Grid(config_dir, library, cache_dir), t0, t1, _groups(extra), cache_dir, on_message, stop, on_progress,
            HORIZON_YEAR)


def cached(t0, t1, config_dir=None, cache_dir=None, extra=()):
    """The tables ``tables`` returns when they need no computing: every year in memory or on disk (read now). None
    when some would be computed (from Principia's library or Hermes' port), which takes tens of seconds, and when the
    acceptance record does not accept the library file (it is checked first, ``_ensure``). Starts no process."""
    from hermes.nbody.cache import default_cache_dir, library_path
    cache_dir, library = Path(cache_dir or default_cache_dir()), library_path()
    grid = _Grid(config_dir, library, cache_dir)
    groups = _groups(extra)
    if _missing(grid, t0, t1, groups, cache_dir):
        return None
    return _assemble(grid, t0, t1, groups, cache_dir)


def _mjd2000(year):
    """MJD2000 (UTC) of 1 January 00:00 of ``year``."""
    return float((datetime(year, 1, 1) - _J2000).days)


def _year(t):
    """Calendar year of t [MJD2000 UTC]."""
    return (_J2000 + timedelta(days=float(t))).year


def nbody_end(year):
    """End [MJD2000 TT] of the n-body table (``LibraryCache``) that a pass of the tables up to the end of ``year``
    stores: 1 January after it plus NBODY_MARGIN_DAYS."""
    from hermes.nbody.timescales import utc_to_tt
    return utc_to_tt(_mjd2000(year + 1)) + NBODY_MARGIN_DAYS


def _source_key(library):
    """Part of the table key that names the source: the library (whichever file: the acceptance record says which
    files compute the motion of the year files, ``_Grid.generation``) or the port with its version."""
    from hermes.nbody.cache import BodyCache
    return "library" if library is not None else f"port{BodyCache.VERSION}"


def _groups(extra):
    """Row groups of a request: the planets, then each extra body on its own."""
    return ("planets",) + tuple(extra_keys(extra))


def _group_keys(group):
    return PLANETS if group == "planets" else [group]


class _Grid:
    """The common grid of a source: nodes at k·step [MJD2000 UTC], k > the index of Principia's initial instant;
    the nodes of a calendar year are those in [1 January, next 1 January).

    ``generation``: of the motion whose year files count (``_chunk``), as the acceptance record in ``cache_dir`` gives
    it for the library file (``library_cache.accepted_generation``); None when the record does not accept the file
    (no year file counts until it is checked, ``_ensure``) or without ``cache_dir``. The port: PORT_GENERATION."""

    def __init__(self, config_dir, library, cache_dir=None):
        self.config_dir = config_dir
        self.library = library
        self.system = system(config_dir)
        self.step = _step(self.system)
        self.first_k = math.floor(epoch_utc(config_dir) / self.step) + 1
        key = f"{self.system.fingerprint}_{self.step:.9f}_{_source_key(library)}_g{GRID}"
        self.base = hashlib.sha1(key.encode()).hexdigest()[:12]
        self.generation = PORT_GENERATION if library is None else None
        if cache_dir is not None:
            self.refresh(cache_dir)

    def refresh(self, cache_dir):
        """Reads the generation again from the acceptance record in ``cache_dir`` (another process may have changed
        it)."""
        if self.library is not None:
            from hermes.nbody.library_cache import accepted_generation
            self.generation = accepted_generation(self.system, cache_dir, self.library)

    def years(self, t0, t1):
        """Years whose nodes cover [t0, t1]: a node at or before t0 and one at or after t1."""
        return range(_year(t0 - self.step), _year(t1 + self.step) + 1)

    def pass_years(self, t0, t1, horizon):
        """Years a pass for the request [t0, t1] fills (``_ensure``): from the year of the first node up to the
        ``horizon`` year or the request's last year, whichever is later; ``horizon`` None: the request's years."""
        request = self.years(t0, t1)
        if horizon is None:
            return request
        return range(_year(self.first_k * self.step), max(horizon, request[-1]) + 1)

    def k_range(self, year):
        """(first k, end k) of the nodes of ``year``; empty before Principia's initial instant."""
        lo = max(math.ceil(_mjd2000(year) / self.step), self.first_k)
        return lo, max(lo, math.ceil(_mjd2000(year + 1) / self.step))

    def path(self, cache_dir, group, year):
        name = re.sub(r"[^A-Za-z0-9_-]", "_", group)
        return cache_dir / f"eph_{self.base}_{name}_{year}.npz"


_CHUNKS = {}                   # (file path, generation) -> (r, v) of the nodes of one group and year, read or computed
                               # here
_MEMORY = {}                   # (folder, base, generation, years, groups) -> {body key: EphemerisTable}


def clear_memory():
    """Forgets the tables and yearly nodes kept in this process (they are read from disk again)."""
    _CHUNKS.clear()
    _MEMORY.clear()


def _chunk(grid, cache_dir, group, year, keep=True):
    """(r, v) of a group's nodes in ``year`` from memory or disk; None when not computed, saved by another grid, of
    another generation than the grid's (the library's motion they hold is not the accepted one) or damaged (the year
    is then computed again). ``keep``: a year read from disk is kept in memory."""
    if grid.generation is None:
        return None
    path = grid.path(cache_dir, group, year)
    found = _CHUNKS.get((path, grid.generation))
    if found is not None:
        return found
    if not path.exists():
        return None
    k0, k1 = grid.k_range(year)
    try:
        # Read and closed at once: an open file cannot be replaced on Windows (WinError 5).
        with np.load(path) as data:
            r, v, k = data["r"], data["v"], int(data["k0"])
            generation = str(data["generation"]) if "generation" in data.files else PORT_GENERATION
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    if k != k0 or r.shape != (len(_group_keys(group)), k1 - k0, 3) or v.shape != r.shape:
        return None
    if generation != grid.generation:
        return None
    if keep:
        _CHUNKS[(path, grid.generation)] = (r, v)
    return r, v


def _missing(grid, t0, t1, groups, cache_dir):
    """(group, year) of [t0, t1] with nodes that are neither in memory nor on disk."""
    return _missing_years(grid, grid.years(t0, t1), groups, cache_dir)


def _missing_years(grid, years, groups, cache_dir, keep=True):
    """(group, year) of the ``years`` with nodes that are neither in memory nor on disk (``keep``: ``_chunk``)."""
    return [(g, y) for g in groups for y in years
            if grid.k_range(y)[1] > grid.k_range(y)[0] and _chunk(grid, cache_dir, g, y, keep) is None]


def _assemble(grid, t0, t1, groups, cache_dir):
    """{body key: EphemerisTable} of the groups over [t0, t1] from their yearly nodes (all present)."""
    from hermes.astro.bodies import EphemerisTable
    years = [y for y in grid.years(t0, t1) if grid.k_range(y)[1] > grid.k_range(y)[0]]
    key = (str(cache_dir), grid.base, grid.generation, tuple(years), groups)
    if key in _MEMORY:
        return _MEMORY[key]
    start = grid.k_range(years[0])[0] * grid.step
    out = {}
    for g in groups:
        parts = [_chunk(grid, cache_dir, g, y) for y in years]
        r, v = np.concatenate([a[0] for a in parts], axis=1), np.concatenate([a[1] for a in parts], axis=1)
        for j, k in enumerate(_group_keys(g)):
            out[k] = EphemerisTable.from_arrays(start, grid.step, r[j], v[j])
    _MEMORY[key] = out
    return out


def _ensure(grid, t0, t1, groups, cache_dir, on_message, stop, on_progress, horizon=None):
    """Computes and saves missing years of the groups. Nothing while the years of [t0, t1] are all present; when one
    is missing, every missing year of the groups from Principia's first year up to the ``horizon`` year (or the
    request's last year, if later; ``_Grid.pass_years``) in one pass, so that later missions within those years need
    no computing. No horizon is stored: what is missing is read from the files. In a child process unless this one
    is a daemon, then here what the child could not save of [t0, t1] (a locked file). ``horizon``: decided by the
    calling process (``HORIZON_YEAR``), None: only the years of [t0, t1].

    A library file the acceptance record does not accept is checked first (``_verify_library``): with the same motion
    the year files count again and nothing more is computed while the request's years are there; otherwise the pass
    computes every year again under a new generation."""
    if not _missing(grid, t0, t1, groups, cache_dir):
        return
    from hermes.process import in_daemon
    years = grid.pass_years(t0, t1, horizon)
    request = set(grid.years(t0, t1))
    if in_daemon():
        if grid.generation is None:
            _verify_library(grid, cache_dir, on_message, stop)
            if not _missing(grid, t0, t1, groups, cache_dir):
                return
        # Only the request's years are kept in memory: the others are only saved.
        missing = _missing_years(grid, years, groups, cache_dir, keep=False)
    else:
        _compute_in_child(t0, t1, grid.config_dir, cache_dir, grid.library, groups, on_message, stop, on_progress,
                          horizon)
        grid.refresh(cache_dir)
        if grid.generation is None:            # the child could not write the record (a locked file)
            _verify_library(grid, cache_dir, on_message, stop)
        missing = _missing(grid, t0, t1, groups, cache_dir)
    if missing:
        _compute_chunks(grid, missing, cache_dir, on_message, stop, on_progress, nbody_end(years[-1]), request)


def _verify_library(grid, cache_dir, on_message, stop):
    """Sets the grid's generation for a library file the acceptance record does not accept: the stored n-body table
    checks it (``LibraryCache.verify``). Same motion: the file joins the record and the year files of the table's
    generation count again. Another motion, or no n-body table: a new generation, so that no year file of the old
    motion counts; the pass then computes every year and the n-body table again (``_from_library``)."""
    from hermes.nbody.library_cache import LibraryCache, new_generation
    nbody = LibraryCache(grid.system, cache_dir, grid.library)
    nbody.verify(on_message, stop)
    grid.generation = nbody.generation or new_generation()


def ensure_task(ctx, t0, t1, config_dir, cache_dir, library, groups, horizon=None):
    """Task of the child process (``hermes.process``): computes the missing years up to ``horizon`` (decided by the
    parent, ``_ensure``) and saves them in ``cache_dir``; the parent reads the files, so the arrays do not cross the
    pipe."""
    _ensure(_Grid(config_dir, library, cache_dir), t0, t1, tuple(groups), cache_dir, ctx.say, ctx.stop, ctx.progress,
            horizon)


def _compute_in_child(t0, t1, config_dir, cache_dir, library, groups, on_message, stop, on_progress=None,
                      horizon=None):
    from hermes.process import run_in_process
    from hermes.cancel import Cancelled
    cache_dir.mkdir(parents=True, exist_ok=True)
    run_in_process(ensure_task, (t0, t1, config_dir, cache_dir, library, tuple(groups), horizon),
                   on_message=on_message, on_progress=on_progress, stop=stop, stderr_path=cache_dir / PROCESS_LOG,
                   passthrough=(Cancelled,))


def _compute_chunks(grid, chunks, cache_dir, on_message, stop, on_progress, end=None, keep=None):
    """Computes the (group, year) ``chunks`` in one pass over all their nodes and saves them; keeps in memory those
    of the years ``keep`` (None: all). ``end`` [MJD2000 TT]: the n-body table of the pass reaches it
    (``_from_library``). The library's year files carry the grid's generation."""
    from hermes.i18n import tr
    years = sorted({y for _, y in chunks})
    if on_message:
        on_message(tr("ephemeris.pass_years", first=years[0], last=years[-1], count=len(years)))
    groups = list(dict.fromkeys(g for g, _ in chunks))
    keys = [k for g in groups for k in _group_keys(g)]
    ks = np.unique(np.concatenate([np.arange(*grid.k_range(y)) for _, y in chunks]))
    r_all, v_all = _compute(grid.system, ks * grid.step, cache_dir, grid.library, on_message, stop, keys,
                            on_progress, end, grid.generation)
    for g, y in chunks:
        k0, k1 = grid.k_range(y)
        c0 = int(np.searchsorted(ks, k0))           # the year's nodes are consecutive in ks
        rows = [keys.index(k) for k in _group_keys(g)]
        r, v = r_all[rows, c0:c0 + k1 - k0], v_all[rows, c0:c0 + k1 - k0]
        path = grid.path(cache_dir, g, y)
        if keep is None or y in keep:
            _CHUNKS[(path, grid.generation)] = (r, v)
        _save(path, k0, r, v, None if grid.library is None else grid.generation)


def _save(path, k0, r, v, generation=None):
    """Saves a year file; ``generation``: of the library's motion it holds (``_chunk``), None for the port."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    extra = {} if generation is None else {"generation": np.array(generation)}
    np.savez(tmp, k0=np.array(k0), r=r, v=v, **extra)
    try:
        os.replace(tmp, path)
    except OSError:
        # The old file is still open elsewhere (another process, an antivirus scan): the nodes stay in memory and
        # are saved on a later use.
        tmp.unlink(missing_ok=True)


def _compute(sys_, times, cache_dir, library, on_message, stop, keys=PLANETS, on_progress=None, end=None,
             generation=None):
    """(r, v) of the bodies ``keys`` [m, m/s] at the table times ``times`` (MJD2000 UTC, increasing) in this process:
    from Principia's library, without it from Hermes' port. ``end``, ``generation``: see ``_from_library``."""
    from hermes.i18n import tr
    if library is not None:
        return _from_library(sys_, times, library, cache_dir, on_message, stop, keys, on_progress, end, generation)
    if on_message:
        on_message(tr("ephemeris.port_no_library"))
    return _from_port(sys_, times, cache_dir, on_message, stop, keys, on_progress)


def _progress_reporter(on_progress, start, end):
    """``report(t)`` [MJD2000 TT] calling ``on_progress`` with the part of [start, end] done, at most every 0.5 %
    (the values cross a process pipe); None without ``on_progress``."""
    if on_progress is None:
        return None
    last = [-1.0]

    def report(t):
        fraction = min(max((float(t) - start) / (end - start), 0.0), 1.0) if end > start else 1.0
        if fraction - last[0] >= 0.005 or fraction == 1.0 > last[0]:
            last[0] = fraction
            on_progress(fraction)
    return report


def _tt(times):
    """MJD2000 TT of the UTC times."""
    from hermes.nbody.timescales import utc_to_tt
    return np.array([utc_to_tt(t) for t in times])


def _ecliptic():
    """Rotation matrix ICRF -> heliocentric ecliptic J2000."""
    return np.array([frames.icrf_to_ecliptic(e) for e in np.eye(3)]).T


def _from_library(sys_, times, library, cache_dir, on_message, stop, keys=PLANETS, on_progress=None, end=None,
                  generation=None):
    """The bodies sampled from Principia's library at the table times (UTC). The library integrates from Principia's
    initial time (1950), which takes most of the time, through stops: every PROGRESS_DAYS, so that ``on_progress``
    moves meanwhile, and the nodes and samples of the n-body table (``LibraryCache``) when it ends before ``end``
    [MJD2000 TT] - then that table is stored from the same pass, up to ``end`` (None: not stored). A stop does not
    change the integration (the ephemeris keeps its fixed-step grid): both come out as from passes of their own.
    ``generation``: of the motion this pass computes (``_Grid.generation``); an n-body table of another generation
    holds another motion and is replaced, also when it reaches ``end`` (up to the last table time without ``end``).

    Every body is read only at the nodes and samples of the n-body table; at the other times only the bodies
    ``keys`` and their parents up to the Sun (``native.sample_parts``), so no array of every body at every table
    time exists (it would take hundreds of MB for a pass from 1950)."""
    import time
    from hermes.i18n import tr
    from hermes.i18n.fmt import fmt_date, fmt_runtime
    from hermes.nbody.constants import principia_name
    from hermes.nbody.library_cache import LibraryCache, version_name
    from hermes.nbody.timescales import tt_to_utc
    from hermes.principia.config import parents
    from hermes.principia import native

    tt = _tt(times)
    spec = native.plugin_spec(sys_.source)
    if spec.names != [b.name for b in sys_.bodies]:
        raise native.NativeError(tr("nbody.library_bodies_differ"))
    started = time.perf_counter()
    stops = spec.epoch_tt + PROGRESS_DAYS * np.arange(1, max(int((tt[0] - spec.epoch_tt) / PROGRESS_DAYS), 0) + 1)
    parts = [stops[stops < tt[0] - 1.0], tt]
    nbody = LibraryCache(sys_, cache_dir, library)
    replace = generation is not None and nbody.generation != generation
    if replace and end is None:
        end = tt[-1]
    extend = end is not None and (replace or nbody.stored_until is None or nbody.stored_until < end)
    if extend:
        node_times, sample_times = nbody.grids(end)
        every = np.union1d(node_times, sample_times)
        parts.append(every)
    grid = np.unique(np.concatenate(parts))
    parent = parents(sys_)
    idx = [sys_.index(principia_name(k)) for k in keys]
    chain = set()
    for i in idx:
        while i != 0:
            chain.add(i)
            i = parent[i]
    chain = sorted(chain)
    report = _progress_reporter(on_progress, spec.epoch_tt, grid[-1])
    part, whole = native.sample_parts(grid, [sys_.bodies[i].name for i in chain],
                                      np.searchsorted(grid, every) if extend else [], spec=spec, library=library,
                                      stop=stop, on_progress=None if report is None else lambda k: report(grid[k]))
    at = np.searchsorted(grid, tt)
    col = {sys_.index(name): c for c, name in enumerate(part.names)}     # column of each body read at every time

    def to_sun(a, i):
        # As ``relative_to_sun``: the state relative to the parent plus the parent's relative to the Sun (0 for it).
        return a[at, col[i]] + (0.0 if parent[i] == 0 else to_sun(a, parent[i]))
    rot = _ecliptic()
    r_all = np.stack([to_sun(part.q, i) @ rot.T for i in idx])
    v_all = np.stack([to_sun(part.p, i) @ rot.T for i in idx])
    del part
    if extend:
        nbody.generation = generation or nbody.generation
        nbody.store(node_times, sample_times, whole.t, whole)
    if on_message:
        on_message(tr("ephemeris.tables_from_library", version=version_name(whole.version),
                      start=fmt_date(times[0]), end=fmt_date(times[-1]), time=fmt_runtime(time.perf_counter() - started)))
        if extend:
            on_message(tr("ephemeris.nbody_table_same_pass", end=fmt_date(tt_to_utc(node_times[-1]))))
    return r_all, v_all


def _from_port(sys_, times, cache_dir, on_message, stop, keys=PLANETS, on_progress=None):
    """The bodies from the body motion of Hermes' port (``BodyCache``) at the table times (UTC)."""
    from hermes.nbody.cache import BodyCache
    from hermes.nbody.constants import AU, principia_name

    tt = _tt(times)
    idx = [sys_.index(principia_name(k)) for k in keys]
    cache = BodyCache(sys_, cache_dir)
    r_all = np.empty((len(keys), len(tt), 3))
    v_all = np.empty((len(keys), len(tt), 3))
    rot = _ecliptic()
    report = _progress_reporter(on_progress, sys_.epoch, tt[-1])
    for k, t in enumerate(tt):
        s = cache.state(t, on_message=on_message, stop=stop, on_progress=report).reshape(-1, 6)
        for j, i in enumerate(idx):
            r_all[j, k] = rot @ (s[i, :3] - s[0, :3]) * AU
            v_all[j, k] = rot @ (s[i, 3:] - s[0, 3:]) * cache.V
    return r_all, v_all
