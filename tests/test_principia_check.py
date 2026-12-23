"""A result's flight in Principia's flight planner, as Hermes saved it before 0.36.3 (``nbody_store.load_check``): the
check file, its report and its tolerance names."""

import json
from pathlib import Path

import pytest

from hermes.mission import nbody_store, run_store
from hermes.nbody.result import NbodyResult
from hermes.report.nbody_events import fmt_tolerance

DATA = Path(__file__).parent / "data"


def test_tolerance_names():
    assert [fmt_tolerance(t) for t in (1e-6, 1e-3, 1.0)] == ["1 µm", "1 mm", "1 m"]


def _check(result):
    """A check of ``result`` as Hermes before 0.36.3 wrote it (Principia's flight planner)."""
    m = result.maneuvers
    e = result.encounters
    return {"format": run_store.PRINCIPIA_CHECK_FORMAT, "version": 1, "source": "nbody.json",
            "principia": "2026101016-Lichnerowicz-0-gtest", "library": "principia.so", "computed_utc": "",
            "elapsed_s": 30.0, "tolerance_m": 1e-6, "max_steps": 1 << 20,
            "start": {"kind": "escape", "t": m[0].t, "ref": "Earth"}, "desired_end": e[-1].t_pe + 1,
            "actual_end": e[-1].t_pe + 1, "complete": True, "status": {"code": 0, "message": ""}, "anomalous": 0,
            "rejected": [],
            "maneuvers": [{"name": x.name, "kind": x.kind, "finite": False, "ref": x.ref, "hermes_t": x.t,
                           "hermes_t_start": None, "hermes_duration": None, "t_start": x.t, "duration": 1.0,
                           "leg_dr": 1234.5 if k else None, "leg_dv": 0.0123 if k else None}
                          for k, x in enumerate(m)],
            "encounters": [{"number": x.number, "body": x.body, "hermes_t_pe": x.t_pe, "hermes_rp": x.rp,
                            "t_pe": x.t_pe + 10.0 / 86400, "rp": x.rp + 2000.0, "leg": True,
                            "leg_t_pe": x.t_pe + 0.5 / 86400, "leg_rp": x.rp + 30.0} for x in e]}


def test_check_file_and_report(tmp_path):
    from nbody_cases import short_mission
    from hermes.report.nbody_plan import build_plan_for
    result = NbodyResult.from_dict(json.loads((DATA / "merkury_2x_nbody.json").read_text()))
    path = tmp_path / run_store.NBODY_FILES["data"]
    assert nbody_store.load_check(path) is None
    nbody_store.save_check(path, _check(result))
    assert nbody_store.check_path(path).name == "principia_nbody.json"
    check = nbody_store.load_check(path)
    assert check["encounters"][0]["leg_rp"] == pytest.approx(result.encounters[0].rp + 30.0)
    assert run_store._nbody_file(nbody_store.check_path(path).name)          # not copied into a new recomputation

    udp, traj = short_mission()
    plan = build_plan_for(udp, traj, result, check)
    rows = [row for ev in plan.events for g in ev.groups for row in g.rows]
    labels = {row.label for row in rows}
    from hermes.i18n import tr
    assert tr("nbody_report.principia_pe_leg") in labels and tr("nbody_report.principia_pe_whole") in labels
    assert tr("nbody_report.principia_leg_state") in labels
    assert any("Lichnerowicz" in line and "1 µm" in line for line in plan.info)
    assert not any(tr("nbody_report.principia_pe_leg") in {r.label for g in ev.groups for r in g.rows}
                   for ev in build_plan_for(udp, traj, result).events)


def test_corrections_take_their_checks(tmp_path):
    corr = tmp_path / f"{run_store.CORRECTION_PREFIX}1979-01-28_04-08-21.json"
    corr.write_text("{}", encoding="utf-8")
    nbody_store.check_path(corr).write_text("{}", encoding="utf-8")
    assert nbody_store.list_corrections(tmp_path) == [corr]           # the check is not a correction
    nbody_store.delete_corrections(tmp_path)
    assert not nbody_store.check_path(corr).exists()
