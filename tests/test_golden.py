"""Golden-master tests: the conic model gives exactly the results of the code from before the refactoring
(tests/golden, see tests/golden.py). The n-body golden results are checked in the slow tests of
test_nbody_run.py and test_nbody_resume.py (check_nbody, check_nbody_flight); here only the tolerances of
check_nbody_flight on a stored result."""

import json
from pathlib import Path

import numpy as np
import pytest

from golden import GOLDEN, check_json, check_nbody_flight, nbody_from_golden

from hermes.mission.config import MissionConfig, presets_dir

DATA = Path(__file__).parent / "data"
PRESETS = sorted(p.name for p in presets_dir().glob("*.json"))
TEST_MISSIONS = ("merkury_2x", "merkury_2x_bez_dsm")
RANDOM_POINTS = 4


def _config(name):
    path = presets_dir() / name if name in PRESETS else DATA / f"{name}.json"
    return MissionConfig.load(path)


def _udp(name):
    from hermes.conic.model import Mga1dsm
    return Mga1dsm(_config(name))


def _points(udp, name):
    """Decision vectors of a mission: the reference solution from tests/data (if there is one) and random points
    within the bounds (fixed seed)."""
    points = {}
    stem = {"01_merkury_1969.json": "merkury_1969"}.get(name, name)
    ref = DATA / f"{stem}_reference.json"
    if ref.exists():
        points["reference"] = json.loads(ref.read_text())["x"]
    lb, ub = map(np.asarray, udp.get_bounds())
    rng = np.random.default_rng(20260929)
    for k in range(RANDOM_POINTS):
        points[f"random{k}"] = (lb + rng.random(len(lb)) * (ub - lb)).tolist()
    return points


@pytest.mark.parametrize("name", PRESETS + list(TEST_MISSIONS))
def test_conic_trajectory(name):
    """trajectory(x) and the objective function (conic.fast) for the presets and test missions."""
    udp = _udp(name)
    cases = {}
    for label, x in _points(udp, name).items():
        traj = udp.trajectory(x)
        cases[label] = {"x": x, "total_dv": udp.total_dv(x), "trajectory": traj}
    check_json(f"conic/{name.removesuffix('.json')}", cases)


def test_nbody_flight_tolerances(monkeypatch):
    """check_nbody_flight accepts the stored multiple-shooting result with each maneuver's Δv turned (same |Δv|) and
    periapses moved within the tolerances, and rejects a larger |Δv|, a later periapsis or a missing maneuver."""
    import copy

    import golden

    monkeypatch.setattr(golden, "UPDATE", False)       # HERMES_GOLDEN_UPDATE=1 must not store the changed results

    name = "short_resume_multiple_shooting"
    stored = nbody_from_golden(json.loads((GOLDEN / "nbody" / f"{name}.json").read_text(encoding="utf-8")))
    res = copy.deepcopy(stored)
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for m in res.maneuvers:
        m.dv = turn @ m.dv
        m.t += 0.2
    res.optimization = {**res.optimization, "iterations": 1, "evaluations": 2}
    res.encounters[0].rp += 2e3
    res.encounters[0].t_pe += 20.0 / 24.0
    check_nbody_flight(name, res)

    def fails(change):
        bad = copy.deepcopy(stored)
        change(bad)
        with pytest.raises(AssertionError):
            check_nbody_flight(name, bad)

    fails(lambda r: setattr(r.maneuvers[1], "dv", 1.1 * r.maneuvers[1].dv))
    fails(lambda r: setattr(r.encounters[1], "t_pe", r.encounters[1].t_pe + 1.1))
    fails(lambda r: setattr(r.encounters[1], "rp", r.encounters[1].rp - 6e3))
    fails(lambda r: r.maneuvers.pop(1))
