"""Characterization ("golden master") files: results of the current code saved once and compared on every run.

They guard refactoring: a pure refactoring must give the same trajectories and n-body results.
A missing file is created from the current code and the test is skipped with a note; after an intended
change of results the files are recreated with ``HERMES_GOLDEN_UPDATE=1 pytest ...`` and committed
separately, with the reason in the commit message.

N-body results are compared almost bit for bit (``check_nbody``), except the multiple-shooting ones, whose
optimum is only determined to a flat valley: those are compared as a flight within tolerances
(``check_nbody_flight``).
"""

import dataclasses
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).parent / "golden"
UPDATE = os.environ.get("HERMES_GOLDEN_UPDATE") == "1"


def plain(obj):
    """JSON-ready copy: dataclasses and objects with __dict__ as dicts, numpy arrays and tuples as lists."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return plain(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _differences(actual, expected, rel, abs_, path="", out=None):
    out = [] if out is None else out
    if len(out) >= 20:
        return out
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            keys = set(actual) ^ set(expected) if isinstance(actual, dict) else "type"
            out.append(f"{path}: keys differ ({keys})")
            return out
        for k in expected:
            _differences(actual[k], expected[k], rel, abs_, f"{path}.{k}", out)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            out.append(f"{path}: length {len(actual) if isinstance(actual, list) else type(actual)} != {len(expected)}")
            return out
        for i, (a, e) in enumerate(zip(actual, expected)):
            _differences(a, e, rel, abs_, f"{path}[{i}]", out)
    elif isinstance(expected, float) and not isinstance(actual, bool) and isinstance(actual, (int, float)):
        if math.isnan(expected) or math.isnan(actual):
            if not (math.isnan(expected) and math.isnan(actual)):
                out.append(f"{path}: {actual!r} != {expected!r}")
        elif not math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_):
            out.append(f"{path}: {actual!r} != {expected!r}")
    elif actual != expected or type(actual) is not type(expected):
        out.append(f"{path}: {actual!r} != {expected!r}")
    return out


def _golden(name, data):
    """The stored golden data of ``name``, or None after writing ``data`` as it (update mode or a missing file;
    a missing file skips the test with a note)."""
    path = GOLDEN / f"{name}.json"
    if UPDATE or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        if not UPDATE:
            pytest.skip(f"golden file created: {path.relative_to(GOLDEN.parent)}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_json(name, data, rel=1e-9, abs_=1e-6):
    """Compares ``data`` (after ``plain``) with tests/golden/<name>.json within the tolerances."""
    data = json.loads(json.dumps(plain(data)))
    expected = _golden(name, data)
    if expected is None:
        return
    diff = _differences(data, expected, rel, abs_)
    assert not diff, f"{name}: differs from the golden file:\n" + "\n".join(diff)


def nbody_result(res):
    """NbodyResult for comparison: without the computation time and the Principia files path (they differ between
    runs and checkouts)."""
    data = res.to_dict()
    data.pop("elapsed", None)
    data.pop("source", None)
    return data


def check_nbody(name, res):
    """Golden n-body result (slow tests): relative tolerance 1e-10 (about 1e-6 d for times, 10 m for heliocentric
    positions), exact iteration and evaluation counts."""
    check_json(f"nbody/{name}", nbody_result(res), rel=1e-10, abs_=1e-6)


# Tolerances of check_nbody_flight: the multiple-shooting optimum is only determined to about ten m/s, and
# rounding differences (BLAS threads, numpy version, CPU) or a changed optimization path move its stopping point
# along a flat valley of the same flight (e.g. escape 2.5 parking orbits later, ICRF Δv components hundreds of m/s
# apart at the same |Δv|). Merkury 1969 without the cruise nodes (nbody_merged_cruise off) stops 7-16 h earlier
# at every periapsis with the same Δv to 0.1%, hence a day for the periapsis times.
FLIGHT_DV_REL = 0.01             # total Δv, relative
FLIGHT_MANEUVER_DV_REL = 0.01    # |Δv| of each maneuver, relative to the total Δv
FLIGHT_RP = 5e3                  # periapsis radius of each encounter [m]
FLIGHT_T_PE = 1.0                # periapsis time of each encounter [d]


def nbody_from_golden(data):
    """NbodyResult from ``nbody_result`` data (a golden file), with an empty Principia files path."""
    from hermes.nbody.result import NbodyResult

    return NbodyResult.from_dict({"source": "", **data})


def _flight(data):
    """The compared quantities of a golden n-body result (``nbody_result`` data)."""
    res = nbody_from_golden(data)
    return {"converged": res.converged, "method": res.method, "total_dv": res.total_dv,
            "maneuvers": [(m.kind, m.name, m.dv_norm) for m in res.maneuvers],
            "encounters": [(e.number, e.body, e.rp, e.t_pe) for e in res.encounters]}


def check_nbody_flight(name, res):
    """Golden n-body result compared as a flight, within tolerances (multiple-shooting slow tests): the same
    maneuvers and encounters, total Δv within FLIGHT_DV_REL, each maneuver's |Δv| (not its components) within
    FLIGHT_MANEUVER_DV_REL of the total, periapsis radii within FLIGHT_RP and times within FLIGHT_T_PE; no
    iteration or evaluation counts. The file holds the whole result, as for ``check_nbody``."""
    data = json.loads(json.dumps(plain(nbody_result(res))))
    expected = _golden(f"nbody/{name}", data)
    if expected is None:
        return
    a, e = _flight(data), _flight(expected)
    diff = [f"{key}: {a[key]!r} != {e[key]!r}" for key in ("converged", "method") if a[key] != e[key]]
    if not math.isclose(a["total_dv"], e["total_dv"], rel_tol=FLIGHT_DV_REL):
        diff.append(f"total Δv: {a['total_dv']:.3f} != {e['total_dv']:.3f} m/s")
    if [m[:2] for m in a["maneuvers"]] != [m[:2] for m in e["maneuvers"]]:
        diff.append(f"maneuvers: {[m[:2] for m in a['maneuvers']]} != {[m[:2] for m in e['maneuvers']]}")
    else:
        tol = FLIGHT_MANEUVER_DV_REL * e["total_dv"]
        diff += [f"maneuver {i} {ma[1]}: |Δv| {ma[2]:.3f} != {me[2]:.3f} m/s"
                 for i, (ma, me) in enumerate(zip(a["maneuvers"], e["maneuvers"])) if abs(ma[2] - me[2]) > tol]
    if [x[:2] for x in a["encounters"]] != [x[:2] for x in e["encounters"]]:
        diff.append(f"encounters: {[x[:2] for x in a['encounters']]} != {[x[:2] for x in e['encounters']]}")
    else:
        for xa, xe in zip(a["encounters"], e["encounters"]):
            if abs(xa[2] - xe[2]) > FLIGHT_RP:
                diff.append(f"encounter {xa[0]} {xa[1]}: rp {xa[2] / 1e3:.3f} != {xe[2] / 1e3:.3f} km")
            if abs(xa[3] - xe[3]) > FLIGHT_T_PE:
                diff.append(f"encounter {xa[0]} {xa[1]}: t_pe {xa[3]:.5f} != {xe[3]:.5f} d "
                            f"({(xa[3] - xe[3]) * 24:+.2f} h)")
    assert not diff, f"{name}: the flight differs from the golden file:\n" + "\n".join(diff)
