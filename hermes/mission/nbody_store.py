"""The n-body recomputation of a run and its corrections (nbody.json, correction_*.json) and the saved checks of
the result flown in Principia's flight planner (principia_*.json)."""

import contextlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from hermes.mission.run_store import (
    CORRECTION_NEXT_SUFFIX, CORRECTION_PREFIX, NBODY_FILES, PRINCIPIA_CHECK_FORMAT, PRINCIPIA_CHECK_PREFIX)


def _result_data(result):
    data = result.to_dict()
    data["created"] = datetime.now().isoformat(timespec="seconds")
    return data


def write_nbody(run_dir, result):
    """Writes the N-body recomputation (nbody.json) in the run folder, overwriting the previous one."""
    path = Path(run_dir) / NBODY_FILES["data"]
    path.write_text(json.dumps(_result_data(result), ensure_ascii=False), encoding="utf-8")


class NbodySummary(NamedTuple):
    """What the history list shows of an n-body recalculation (``nbody_summary``)."""
    dv: float                  # Δv of the probe's own manoeuvres, without the escape burn [m/s]
    dv_escape: float | None    # Δv with the escape burn [m/s] (None: the result has no escape manoeuvre)
    converged: bool            # all targets were hit
    geopotential: str          # probe flight model (NbodyResult.geopotential)
    elapsed: float | None      # computation time [s] (None: not saved)


def nbody_summary(run_dir):
    """``NbodySummary`` of nbody.json, or None when there is no readable file - without building the whole result
    (for the history list). Δv sums the manoeuvres' impulses as NbodyResult.total_dv does, with the escape burn
    counted separately."""
    path = Path(run_dir) / NBODY_FILES["data"]
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        norms = [(m["kind"], sum(c * c for c in m["dv"]) ** 0.5) for m in data["maneuvers"]]
        probe = sum(dv for kind, dv in norms if kind != "escape")
        escape = sum(dv for kind, dv in norms if kind == "escape")
        has_escape = any(kind == "escape" for kind, _ in norms)
        elapsed = data.get("elapsed") or None      # 0 - not measured (e.g. a result of an older version)
        return NbodySummary(probe, probe + escape if has_escape else None, bool(data.get("converged", True)),
                            data.get("geopotential", "j2"), elapsed)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _read_nbody_result(path):
    """NbodyResult saved in a .json file, or None (no file, unreadable or of an older format)."""
    from hermes.nbody.result import NbodyResult

    path = Path(path)
    if not path.exists():
        return None
    try:
        return NbodyResult.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_nbody(run_dir):
    """N-body recomputation saved in the run folder, or None."""
    return _read_nbody_result(Path(run_dir) / NBODY_FILES["data"])


def correction_stem(result):
    """File name of a correction from the measurement time (in-game date), e.g. correction_1969-02-24_01-02-03."""
    from hermes.i18n.fmt import fmt_game_date
    date = fmt_game_date(result.resumed_from["state"]["t"]).split(" (")[0]
    return CORRECTION_PREFIX + date.replace(" ", "_").replace(":", "-")


def is_next_only(result):
    """The correction recomputed only the next maneuver."""
    return (result.resumed_from or {}).get("scope") == "next"


def write_correction(run_dir, result):
    """Writes a recomputation from the in-game state next to the result (does not overwrite nbody.json).
    Returns the .json path."""
    run_dir = Path(run_dir)
    stem = correction_stem(result)
    suffix = CORRECTION_NEXT_SUFFIX if is_next_only(result) else ""
    path = run_dir / f"{stem}{suffix}.json"
    n = 1
    while path.exists():   # two measurements in the same in-game second (e.g. a different correction delay)
        n += 1
        path = run_dir / f"{stem}_{n}{suffix}.json"
    path.write_text(json.dumps(_result_data(result), ensure_ascii=False), encoding="utf-8")
    return path


def list_corrections(run_dir):
    """Saved corrections of the result (.json paths), from the oldest measurement."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return []
    return sorted(run_dir.glob(f"{CORRECTION_PREFIX}*.json"))


class CorrectionEntry(NamedTuple):
    """What the Corrections list shows of a saved correction (``correction_entries``)."""
    path: Path
    number: int                  # 1, 2 ... in the order the corrections were computed
    date: str                    # in-game measurement date from the file name (``correction_name``)
    next_only: bool              # only the next maneuver was recomputed
    t_measured: float | None     # measurement time [MJD2000 TT] (None: unreadable file)
    created: datetime | None     # when the correction was computed (local time; None: unknown)
    maneuver: dict | None        # name of its first maneuver (labels.maneuver_name; None: unreadable file)
    dv: float | None             # Δv of that maneuver [m/s] (None: unreadable file)


def correction_entries(run_dir):
    """``CorrectionEntry`` of every saved correction of the result, from the oldest measurement. The computation time
    is the ``created`` field of the file, or its modification time when the field is missing; corrections computed in
    the same second are numbered by their file names."""
    entries = []
    for path in list_corrections(run_dir):
        date, next_only = correction_name(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        t_measured = _field(data, float, "resumed_from", "state", "t")
        # Without a time zone (a hand-edited file may have one): the times are compared with each other.
        created = _field(data, lambda text: datetime.fromisoformat(text).replace(tzinfo=None), "created")
        maneuver = _field(data, dict, "maneuvers", 0, "name")
        dv = _field(data, lambda impulse: math.hypot(*impulse), "maneuvers", 0, "dv")
        if created is None:
            with contextlib.suppress(OSError):
                created = datetime.fromtimestamp(path.stat().st_mtime).replace(microsecond=0)
        entries.append(CorrectionEntry(path, 0, date, next_only, t_measured, created, maneuver, dv))
    computed = sorted(entries, key=lambda entry: (entry.created or datetime.max, entry.path.name))
    numbers = {entry.path: number for number, entry in enumerate(computed, 1)}
    return [entry._replace(number=numbers[entry.path]) for entry in entries]


def _field(data, convert, *keys):
    """``convert`` of the value under ``keys`` in a file's data, or None when the data (of an old or damaged file) does
    not have it."""
    try:
        for key in keys:
            data = data[key]
        return convert(data)
    except (ValueError, LookupError, TypeError):
        return None


def delete_corrections(run_dir):
    """Deletes all saved corrections of the result (correction.log stays). Returns their count."""
    paths = list_corrections(run_dir)
    for path in paths:
        path.unlink(missing_ok=True)
        path.with_suffix(".html").unlink(missing_ok=True)   # report saved by versions before 0.26.0
        path.with_name(PRINCIPIA_CHECK_PREFIX + path.name).unlink(missing_ok=True)
    return len(paths)


def correction_name(path):
    """(in-game measurement date as text, only the next maneuver) from the name of a correction file; files of
    versions before 0.23.0 have no suffix and are taken as the whole plan (a later list shows them so)."""
    stem = Path(path).stem[len(CORRECTION_PREFIX):]
    next_only = stem.endswith(CORRECTION_NEXT_SUFFIX)
    if next_only:
        stem = stem[:-len(CORRECTION_NEXT_SUFFIX)]
    m = re.fullmatch(r"(-?\d+-\d\d-\d\d)_(\d\d)-(\d\d)-(\d\d)(?:_(\d+))?", stem)
    if m is None:
        return stem, next_only
    date, hh, mm, ss, n = m.groups()
    return f"{date} {hh}:{mm}:{ss}" + (f" ({n})" if n else ""), next_only


def plan_base(run_dir, t_measured):
    """The plan being flown at ``t_measured`` [MJD2000 TT], which a correction continues (its targets, and the rest
    of a correction of only the next maneuver): (file name, NbodyResult) of the newest correction of the whole plan
    measured not later and already under way (one of its maneuvers begun; before that the probe flies as without
    it - a correction made again from about the same state must not continue the first one, which may be the one
    that failed), otherwise of the n-body recomputation; (None, None) when there is neither."""
    from hermes.nbody.result import under_way
    for path in reversed(list_corrections(run_dir)):
        if correction_name(path)[1]:
            continue
        result = load_correction(path)
        if (result is not None and not is_next_only(result) and result.resumed_from["state"]["t"] <= t_measured
                and under_way(result, t_measured)):
            return path.name, result
    result = load_nbody(run_dir)
    return (NBODY_FILES["data"], result) if result is not None else (None, None)


def load_correction(path):
    """Correction saved in a .json file, or None."""
    return _read_nbody_result(path)


def check_path(result_path):
    """File of the check of the result saved in ``result_path`` (nbody.json, correction_*.json)."""
    p = Path(result_path)
    return p.with_name(PRINCIPIA_CHECK_PREFIX + p.name)


def load_check(result_path):
    """Saved check of the result in ``result_path`` (dict), or None."""
    try:
        data = json.loads(check_path(result_path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) and data.get("format") == PRINCIPIA_CHECK_FORMAT else None


def save_check(result_path, data):
    """Writes the check next to the result; returns its path."""
    path = check_path(result_path)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
