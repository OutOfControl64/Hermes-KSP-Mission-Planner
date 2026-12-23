"""Runs: one folder per computed result, with the result, the logs and the progress points; the names of the files
of a run folder (also those of the n-body recomputation and its corrections, written by ``hermes.mission.nbody_store``).

Mission folder layout (file and folder names are in English regardless of the app language):

    <work folder, by default Documents/Hermes>/missions/<mission name>/
        mission.json    <- {"format": 3, "current": "v1", "variants": [{"id": "v1", "name", "config",
                                                                     "latest_run": "<folder in runs>"}, ...]}
        runs/
            2026-09-23_14-05-12[_with_burn][_loaded]/   <- one run
                result.json  trajectory.png  legs.png
                departure.png  flyby_1_venus.png ...
                optimize.log  progress.json   <- optimization log, progress chart points
                nbody.json  nbody.log   <- N-body recomputation (if any)
                correction_<in-game date>[_next].json  correction.log  <- from the state measured in the game

This module reads and writes the data; the charts rendered from it are written by ``hermes.report.outputs``.
Versions before 0.26.0 also saved HTML reports (report.html, nbody.html, correction_*.html); old folders may
still contain them.
"""

import contextlib
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from hermes.i18n import tr
from hermes.mission.mission_store import (
    FORMAT, READ_FORMATS, check_format, read_json, saved_mission, set_latest, write_json)


RUNS_DIR = "runs"

RUN_FILES = {"result": "result.json",
             "trajectory": "trajectory.png", "legs": "legs.png", "departure": "departure.png"}

# Also flyby_<n>_<body>.png for each flyby (their number depends on the mission).
# The N-body recomputation (Principia model) adds these files to the run folder:
NBODY_FILES = {"data": "nbody.json", "log": "nbody.log"}

LEGACY_NBODY_HTML = "nbody.html"   # n-body report saved by versions before 0.26.0

# Native error output of the n-body computation process (e.g. "LLVM ERROR: ..." and stack traces after a crash);
# removed when it stays empty.
PROCESS_LOG = "nbody_process.log"

CORRECTION_PROCESS_LOG = "correction_process.log"   # the same for a correction from the game state

KRPC_PROCESS_LOG = "krpc_process.log"               # the same for reading the state over kRPC (in the work folder)

BODY_TABLE_PROCESS_LOG = "body_table_process.log"   # the same for computing the body positions at the first start

# Recomputations from the state measured in the game: correction_<in-game date>.json (log: correction.log).
CORRECTION_PREFIX = "correction_"

# Suffix of a correction of only the next maneuver: correction_<in-game date>[_<n>]_next.json.
CORRECTION_NEXT_SUFFIX = "_next"

CORRECTION_LOG = "correction.log"

# The flight of a result in Principia's flight planner, made by Hermes before 0.36.3 and still shown in the result's
# report (``load_check``): principia_<result file>.json.
PRINCIPIA_CHECK_PREFIX = "principia_"

PRINCIPIA_CHECK_FORMAT = "hermes.principia_check"

# Computation progress ("Progress" tab after reloading a result): optimization log and chart points
# {"format": 2, "conic_units": [[units, best Δv m/s, time s], ...], "conic_unit_phases": [[units, code], ...],
#  "nbody": [[iteration, Δv m/s], ...]}: units are ConicUnits of the report, time the seconds since the
#  optimization began at the last report with that point (the last point's time is the computation time); code:
#  CONIC_PHASE_HOPS, CONIC_PHASE_POLISHING, CONIC_PHASE_GROWTH (the phase that began).
# Older runs (the chart drawn against time) have "conic": [[time s, best Δv m/s], ...] and "conic_phases":
# [[time s, code], ...] instead (versions 0.32-0.48: conic points [round, best Δv m/s, time s], which load_progress
# converts): they are kept and still give the computation time (conic_elapsed), but no chart is drawn from them.
OPTIMIZE_LOG = "optimize.log"

PROGRESS_FILE = "progress.json"

PROGRESS_WIDTH = {"conic_units": 3, "conic_unit_phases": 2, "nbody": 2, "conic": 2, "conic_phases": 2}
# "conic_unit_phases" codes: the hop stage / polishing / the growth stage began.
CONIC_PHASE_HOPS, CONIC_PHASE_POLISHING, CONIC_PHASE_GROWTH = 1, 2, 3
# Phases of optimize.Progress in the order they run ("end" is the last report of polishing).
_CONIC_PHASES = ("search", "growth", "hops", "polishing")


def conic_phase_mark(p):
    """The "conic_unit_phases" code (older files: "conic_phases") of the phase that begins after the progress
    report ``p`` (optimize.Progress), or None: the growth stage or the hop stage after a finished search (by
    ``p.next_phase``), the hop stage after a finished growth stage, polishing after a stopped search or growth
    stage or after the hop stage."""
    if not p.phase_finished:
        return None
    if p.phase == "search":
        if p.stopped:
            return CONIC_PHASE_POLISHING
        return CONIC_PHASE_GROWTH if p.next_phase == "growth" else CONIC_PHASE_HOPS
    if p.phase == "growth":
        return CONIC_PHASE_POLISHING if p.stopped else CONIC_PHASE_HOPS
    return CONIC_PHASE_POLISHING if p.phase == "hops" else None


class ConicUnits:
    """X of the optimization's progress chart: the computation units completed so far, cumulated over the
    phases in the order they run (starts of the search, legs of the growth stage, hops, polished candidates).
    Called with every optimize.Progress report, returns the units completed before the report's phase plus its
    ``done``; a phase that ended early (stop, no prefix left) counts what it completed, so X has no gaps and
    never goes back. A report of an earlier phase than the current one begins a new count: a safety net for a
    counter reused without a reset, not something a run produces."""

    def __init__(self):
        self.phase, self.before, self.done = None, 0, 0

    def __call__(self, p):
        phase = "polishing" if p.phase == "end" else p.phase
        if phase != self.phase:
            if self.phase is not None and _CONIC_PHASES.index(phase) < _CONIC_PHASES.index(self.phase):
                self.before = self.done = 0
            self.before += self.done
            self.phase, self.done = phase, 0
        self.done = max(self.done, p.done)
        return self.before + self.done


def runs_dir(mission_dir):
    return Path(mission_dir) / RUNS_DIR


def run_mission_dir(run_dir):
    """Folder of the mission the run folder belongs to."""
    return Path(run_dir).parent.parent


def new_run_dir(mission_dir, udp, loaded):
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if udp.include_departure_burn:
        name += "_with_burn"
    if loaded:
        name += "_loaded"
    root = runs_dir(mission_dir)
    run_dir = root / name
    suffix = 1
    while run_dir.exists():  # two runs in the same second
        suffix += 1
        run_dir = root / f"{name}_{suffix}"
    run_dir.mkdir(parents=True)
    return run_dir


def _nbody_file(name):
    """File of an n-body recomputation or of a correction (not copied by ``copy_run``)."""
    return (name in NBODY_FILES.values() or name == LEGACY_NBODY_HTML
            or name in (PROCESS_LOG, CORRECTION_PROCESS_LOG, CORRECTION_LOG) or name.startswith(CORRECTION_PREFIX)
            or name.startswith(PRINCIPIA_CHECK_PREFIX))


def copy_run(run_dir):
    """New run with the conic result of ``run_dir`` (result, charts, optimization log and progress)
    but without its n-body recomputation and corrections, for a new recomputation that must not overwrite
    the previous one. Marked as the variant's latest result; returns its folder."""
    run_dir = Path(run_dir)
    number = next_run_number(run_mission_dir(run_dir), run_variant(read_result(run_dir)))
    data = read_result(run_dir)      # after numbering: an older result got its number in its file
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_nbody"
    root = runs_dir(run_mission_dir(run_dir))
    new_dir = root / name
    suffix = 1
    while new_dir.exists():
        suffix += 1
        new_dir = root / f"{name}_{suffix}"
    new_dir.mkdir(parents=True)
    for path in run_dir.iterdir():
        if path.is_file() and not _nbody_file(path.name):
            shutil.copy2(path, new_dir / path.name)
    data["run"] = {**data.get("run", {}), "created": datetime.now().isoformat(timespec="seconds"),
                   "copied_from": run_dir.name, "number": number}
    write_json(new_dir / RUN_FILES["result"], data)
    if (new_dir / PROGRESS_FILE).exists():
        save_progress(new_dir, "nbody", [])
    mark_latest(new_dir, run_variant(data))
    return new_dir


def copied_from(data):
    """Name of the run folder the result was copied from for a new n-body recomputation, or None."""
    return data.get("run", {}).get("copied_from")


def mark_latest(run_dir, variant, config=None):
    """Marks the folder as the variant's latest result. Call only after all files are written."""
    run_dir = Path(run_dir)
    set_latest(run_mission_dir(run_dir), variant, run_dir.name, config)


def latest_run(mission_dir, variant=None):
    """Latest result of the variant (None: the current one), or None."""
    mission = saved_mission(mission_dir)
    v = None if mission is None else mission.variant(variant)
    if v is None or not v.latest_run:
        return None
    run_dir = runs_dir(mission_dir) / v.latest_run
    return run_dir if run_dir.is_dir() else None


def run_variant(data):
    """Id of the variant the result was computed in (result.json data)."""
    return data.get("variant", "v1")


def run_number(data):
    """Number of the result within its variant (result.json data), or None - not assigned yet."""
    number = (data.get("run") or {}).get("number")
    return number if isinstance(number, int) and not isinstance(number, bool) else None


def run_label(variant_name, number):
    """ID of a result in History: "<variant name> - <number within the variant>"."""
    return f"{variant_name} - {number}"


def run_created(run_dir, data):
    """When the result was computed: "run"."created" of result.json, for older files the date in the folder
    name or the time of the file."""
    try:
        return datetime.fromisoformat(data["run"]["created"])
    except (KeyError, TypeError, ValueError):
        pass
    try:
        return datetime.strptime(Path(run_dir).name[:19], "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        pass
    try:
        return datetime.fromtimestamp((Path(run_dir) / RUN_FILES["result"]).stat().st_mtime)
    except OSError:
        return datetime.min


def assign_run_numbers(runs):
    """Gives every result without a number the next one of its variant, in the order of their dates, and
    writes it to its result.json. ``runs``: [(folder, result.json data)] as from ``saved_runs`` (the data
    get the numbers too). Returns {variant id: the highest number}."""
    top = {}
    for _, data in runs:
        number = run_number(data)
        if number is not None:
            top[run_variant(data)] = max(top.get(run_variant(data), 0), number)
    missing = sorted((r for r in runs if run_number(r[1]) is None),
                     key=lambda r: (run_created(*r), Path(r[0]).name))
    for run_dir, data in missing:
        variant = run_variant(data)
        top[variant] = top.get(variant, 0) + 1
        data["run"] = {**(data.get("run") or {}), "number": top[variant]}
        with contextlib.suppress(OSError):    # the number stays in the table until the next start, then is assigned again
            write_json(Path(run_dir) / RUN_FILES["result"], data)
    return top


def next_run_number(mission_dir, variant):
    """Number for a new result of the variant: one more than the highest in the mission's folder (older
    results without a number get theirs first, so that the numbers follow the dates)."""
    return assign_run_numbers(saved_runs(mission_dir)).get(variant, 0) + 1


def delete_run(run_dir):
    """Deletes the run folder (irreversibly). If it was the latest result of its variant, the marker
    moves to the newest of the variant's remaining results, or disappears."""
    run_dir = Path(run_dir)
    mission_dir = run_mission_dir(run_dir)
    try:
        variant = run_variant(read_result(run_dir))
    except (OSError, ValueError):
        variant = None
    shutil.rmtree(run_dir)
    if variant is not None and latest_run(mission_dir, variant) is None:
        runs = saved_runs(mission_dir, variant)
        set_latest(mission_dir, variant, runs[-1][0].name if runs else None)


def delete_all_runs(mission_dir, variant=None):
    """Deletes all saved runs of the variant (variant=None: of the whole mission) and the latest-result
    markers. Returns their count."""
    runs = saved_runs(mission_dir, variant)
    for run_dir, _ in runs:
        shutil.rmtree(run_dir)
    mission = saved_mission(mission_dir)
    if mission is not None:
        for v in mission.variants:
            if variant is None or v.id == variant:
                set_latest(mission_dir, v.id, None)
    return len(runs)


def read_result(run_dir):
    """Run's result.json data (FormatError for files from older versions)."""
    path = Path(run_dir) / RUN_FILES["result"]
    return check_format(read_json(path), path)


def saved_runs(mission_dir, variant=None):
    """Saved runs (folder, result.json data), oldest first; variant - only that variant's runs."""
    root = runs_dir(mission_dir)
    if not root.exists():
        return []
    runs = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink()):
        try:
            data = read_result(run_dir)
        except (OSError, ValueError):
            continue
        if variant is None or run_variant(data) == variant:
            runs.append((run_dir, data))
    return runs


def load_start_point(mission_dir, udp, variant=None):
    """Solution from the latest compatible run, used as a starting point.

    Compatible = same body sequence. We search only the variant's results (variant; None - all
    variants), so that comparing variants does not depend on other variants' results: first in the same
    mode (with or without an escape burn), then in the other. Each run starts from the previous one, so
    the latest result of a given mode is also the best. Returns (folder, x) or (None, None) - a new
    variant is computed from scratch the first time.
    """
    lb, ub = udp.get_bounds()
    runs = [r for r in reversed(saved_runs(mission_dir, variant))
            if r[1].get("sequence") == udp.names and len(r[1].get("x", [])) >= udp.base_dim]
    same_mode = [r for r in runs if r[1].get("departure_burn", False) == udp.include_departure_burn]
    for run_dir, data in same_mode + runs:
        return run_dir, list(np.clip(adapt_x(udp, data["x"]), lb, ub))
    return None, None


def adapt_x(udp, x):
    """Adapts a stored vector to the current settings of flybys with a burn at DSM.

    These variables (k = departure v∞ / arrival v∞) are at the end of the vector. If their count
    has changed (someone enabled or disabled the option), we start from k = 1, i.e. from the same
    trajectory without a burn at Pe."""
    x = list(x)
    extra = len(x) - udp.base_dim
    if extra == len(udp.ratio_index):
        return x
    return x[:udp.base_dim] + [1.0] * len(udp.ratio_index)


def _dv_fields(udp, traj):
    """Δv of the probe's own manoeuvres (without the escape burn) and the whole escape burn [m/s], for the history
    list (``conic_dv``)."""
    return {"probe_dv_m_s": traj.total_dv - (traj.departure_dv if udp.include_departure_burn
                                              else traj.launch_excess_dv),
            "escape_dv_m_s": traj.departure_dv}


def keep_conic_dv(run_dir, udp, traj):
    """Adds the probe and escape Δv to the result.json of a result saved without them (older versions), so that the
    history list shows them without recomputing the trajectory. Nothing happens when they are there or the file
    cannot be written."""
    try:
        result = read_result(run_dir)
        if "probe_dv_m_s" not in result or "escape_dv_m_s" not in result:
            write_json(Path(run_dir) / RUN_FILES["result"], {**result, **_dv_fields(udp, traj)})
    except (OSError, ValueError):
        pass


def write_result(run_dir, udp, x, traj, loaded_from=None, command=None, variant="v1"):
    """Writes result.json of a new run (the rendered report and charts: ``outputs.save_run``)."""
    write_json(Path(run_dir) / RUN_FILES["result"], {
        "format": FORMAT,
        "sequence": udp.names,
        "departure_burn": udp.include_departure_burn,
        "departure_alt_m": udp.departure_alt,
        "total_dv_m_s": traj.total_dv,
        **_dv_fields(udp, traj),
        "x": [float(v) for v in x],
        "run": {
            "created": datetime.now().isoformat(timespec="seconds"),
            "number": next_run_number(run_mission_dir(run_dir), variant),
            "command": command,
            "loaded_from": str(loaded_from) if loaded_from else None,
        },
        "config": udp.config.to_dict(),
        "variant": variant,
    })


def load_result(run_dir):
    """(result.json data, configuration used in this run)."""
    from hermes.mission.config import MissionConfig
    data = read_result(run_dir)
    cfg = MissionConfig.from_dict(data["config"])
    cfg.include_departure_burn = data.get("departure_burn", cfg.include_departure_burn)
    return data, cfg


class RunLog:
    """Computation log in the result folder (by default the n-body recomputation, nbody.log; also the
    optimization and correction logs): each line has a timestamp and is appended immediately, so it survives
    an interruption, an error or closing the app."""

    def __init__(self, run_dir, name=NBODY_FILES["log"], title=None, started=None):
        self.path = Path(run_dir) / name
        title = tr("common.n_body_recalculation") if title is None else title
        started = started or datetime.now()
        self.write(f"=== {title}, {started.isoformat(timespec='seconds')} ===", started)

    def write(self, text, when=None):
        """Lines of text with the time ``when`` (default: now)."""
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(stamped(text, when) + "\n")
        except OSError:
            pass   # the log is auxiliary - failing to write it does not interrupt the computation


def load_progress(run_dir):
    """Progress chart points saved in the result folder, by the keys of PROGRESS_WIDTH (see the format above;
    empty lists if there are none - e.g. a result from an older version). Older conic points (round, Δv, time)
    are converted to (time, Δv); those of round 0 (the random population's Δv) are dropped unless there are no
    others."""
    out = {key: [] for key in PROGRESS_WIDTH}
    try:
        data = read_json(Path(run_dir) / PROGRESS_FILE)
        if isinstance(data, dict) and data.get("format") in READ_FORMATS:
            for key in out:
                out[key] = [tuple(float(v) for v in p) for p in data.get(key, [])
                            if len(p) == PROGRESS_WIDTH[key] or (key == "conic" and len(p) == 3)]
            old = [p for p in out["conic"] if len(p) == 3]   # (round, Δv, time)
            if old:
                if any(p[0] != 0 for p in old):
                    old = [p for p in old if p[0] != 0]
                out["conic"] = [(t, dv) for _, dv, t in old]
    except (OSError, ValueError, TypeError):
        pass
    return out


def save_progress(run_dir, key, points):
    """Saves the points of one progress chart (a key of PROGRESS_WIDTH); the others are kept."""
    data = load_progress(run_dir)
    data[key] = [[float(v) for v in p] for p in points]
    with contextlib.suppress(OSError):   # progress is auxiliary - failing to write it does not interrupt the computation
        write_json(Path(run_dir) / PROGRESS_FILE, {"format": FORMAT, **data}, indent=None)


def stamped(text, when=None):
    """Text with the time ``when`` (default: now) as "hh:mm:ss  " before each line - as in the log files."""
    stamp = (when or datetime.now()).strftime("%H:%M:%S")
    return "\n".join(f"{stamp}  {line}" for line in str(text).splitlines() or [""])


def read_log(path):
    """Lines of the last run from the log (from the last "=== … ===" header); [] if there is no file."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    starts = [i for i, line in enumerate(lines) if line.partition("  ")[2].startswith("=== ")]
    return lines[starts[-1]:] if starts else lines


def keep_nbody_settings(run_dir, config):
    """Stores the N-body settings of ``config`` in the run's result.json: they may have been changed in
    the form after loading the result, and after reloading the form will show the ones used. The
    trajectory does not change."""
    try:
        from hermes.mission.config import MissionConfig
        result = read_result(run_dir)
    except (OSError, ValueError):
        return
    cfg = MissionConfig.from_dict(result["config"]).with_nbody_settings(config)
    result["config"] = cfg.to_dict()
    result["format"] = FORMAT
    write_json(Path(run_dir) / RUN_FILES["result"], result)


def conic_dv(data):
    """(Δv of the probe without the escape burn, Δv with it) [m/s] of a conic result (result.json data); None for
    what is unknown. Results of versions before 0.33 do not store them (``keep_conic_dv`` adds them when such a result
    is loaded): the escape burn then follows from the launch v∞ (x[3]) when the first leg has a DSM; without it the
    v∞ comes from a Lambert arc between the ephemerides, which the list does not compute."""
    if "probe_dv_m_s" in data and "escape_dv_m_s" in data:
        return data["probe_dv_m_s"], data["probe_dv_m_s"] + data["escape_dv_m_s"]
    try:
        from hermes.astro.bodies import CATALOG, radius
        from hermes.conic.model import hyperbolic_burn
        from hermes.mission.config import MissionConfig
        cfg = MissionConfig.from_dict(data["config"])
        if not cfg.legs[0].dsm:
            return None, None
        origin = CATALOG[cfg.sequence[0]]
        escape = hyperbolic_burn(data["x"][3], origin.mu, radius(cfg.sequence[0]) + cfg.departure_alt_km * 1000.0)
        probe = data["total_dv_m_s"] - (escape if data.get("departure_burn", cfg.include_departure_burn) else 0.0)
        return probe, probe + escape
    except (KeyError, IndexError, TypeError, ValueError):
        return None, None


def conic_elapsed(run_dir):
    """Computation time [s] of the patched-conics optimization saved with the run (the time of the last
    progress chart point), or None - a result from an older version or one without the optimization log."""
    data = load_progress(run_dir)
    if data["conic_units"]:
        return data["conic_units"][-1][2]
    return data["conic"][-1][0] if data["conic"] else None
