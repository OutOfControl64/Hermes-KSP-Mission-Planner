"""Correction of only the next maneuver: the rest of the plan it continues (plan_rest, nbody_store.plan_base), its
names, the report section and the export to the Talaria mod."""

import copy
import dataclasses
import json

import numpy as np
import pytest

from nbody_cases import check_since_prev, fake_resume_result, fake_result
from reference import DATA
from report_text import plan_text

from hermes import nbody
from hermes.mission import nbody_store
from hermes.game import talaria
from hermes.report.labels import maneuver_name, plan_base_text, tcm_target
from hermes.nbody.result import plan_rest
from hermes.i18n import tr


def base_plan():
    """fake_result with an arrival: escape, DSM 1, flyby 1 (Venus), zero TCM after it, orbit insertion at Mercury."""
    base = fake_result()
    ins = dataclasses.replace(base.maneuvers[1], kind="arrival", name={"key": "orbit_insertion", "body": "mercury"},
                              t=-10700.0, leg=-1, dv=np.array([0.0, -900.0, 0.0]))
    arr = dataclasses.replace(base.encounters[0], number=0, body="mercury", t_pe=-10700.0, t_pe_plan=-10700.0)
    base.maneuvers.append(ins)
    base.encounters.append(arr)
    return base


def next_only(maneuvers, encounters=()):
    res = dataclasses.replace(base_plan(), maneuvers=list(maneuvers), encounters=list(encounters), method="resume",
                              resumed_from={"scope": "next"})
    return res


def names(maneuvers):
    return [m.name["key"] for m in maneuvers]


def test_plan_rest_after_escape():
    """From the parking orbit: the recomputed escape replaces the planned one, the rest follows (also the zero TCM,
    which the export keeps)."""
    base = base_plan()
    esc = dataclasses.replace(base.maneuvers[0], t=-11000.2, dv=np.array([0.0, 3301.0, 0.0]))
    maneuvers, encounters = plan_rest(next_only([esc]), base)
    assert names(maneuvers) == ["dsm", "tcm", "orbit_insertion"]
    assert [(e.number, e.body) for e in encounters] == [(1, "venus"), (0, "mercury")]


def test_plan_rest_after_tcm_now():
    """A correction from the current state replaces no planned maneuver; the flyby it aims at is its own."""
    base = base_plan()
    tcm = dataclasses.replace(base.maneuvers[2], name={"key": "tcm_now", "target": {"kind": "dsm", "leg": 1}},
                              t=-10990.0, dv=np.array([0.3, 0.0, 0.0]))
    maneuvers, encounters = plan_rest(next_only([tcm]), base)
    assert names(maneuvers) == ["dsm", "tcm", "orbit_insertion"]
    tcm_venus = dataclasses.replace(tcm, name={"key": "tcm_now", "target": {"kind": "flyby", "n": 1, "body": "venus"}},
                                    t=-10960.0)
    dsm_rest = plan_rest(next_only([tcm_venus], [base.encounters[0]]), base)
    assert names(dsm_rest[0]) == ["dsm", "tcm", "orbit_insertion"]
    assert [(e.number, e.body) for e in dsm_rest[1]] == [(0, "mercury")]


def test_plan_rest_replaces_dsm():
    """A TCM skipped below the threshold: the next maneuver recomputed is DSM 1, which replaces the planned one
    (also with an RCS label)."""
    base = base_plan()
    dsm = dataclasses.replace(base.maneuvers[1], t=-10950.3, name={**base.maneuvers[1].name, "rcs": True})
    maneuvers, encounters = plan_rest(next_only([dsm], [base.encounters[0]]), base)
    assert names(maneuvers) == ["tcm", "orbit_insertion"]
    assert [e.number for e in encounters] == [0]


def test_plan_rest_finite_and_scope():
    """A finite burn of the plan that starts before the end of the recomputed one is behind it; nothing for a
    correction of the whole plan."""
    base = base_plan()
    base.maneuvers[1] = dataclasses.replace(base.maneuvers[1], finite=True, t_start=-10950.6, duration=600.0)
    tcm = dataclasses.replace(base.maneuvers[2], name={"key": "tcm_now"}, t=-10950.5)
    assert names(plan_rest(next_only([tcm]), base)[0]) == ["tcm", "orbit_insertion"]
    res = next_only([tcm])
    res.resumed_from = {}
    assert plan_rest(res, base) == ([], [])


def test_rest_stored_and_exported(system):
    """The rest is saved in the correction file (only when there is one) and exported to the mod after the
    recomputed maneuver with "origin": "plan"; summary.plan_rest counts it."""
    res = fake_resume_result(system)
    plain = res.to_dict()
    assert "rest_maneuvers" not in plain and nbody.NbodyResult.from_dict(plain).rest_maneuvers == []
    res.maneuvers = res.maneuvers[:1]
    res.resumed_from.update(scope="next", plan_base="nbody.json")
    base = base_plan()
    res.rest_maneuvers, res.rest_encounters = [base.maneuvers[3]], [base.encounters[1]]
    back = nbody.NbodyResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert names(back.rest_maneuvers) == ["orbit_insertion"] and back.rest_encounters[0].body == "mercury"
    plan = talaria.plan_dict(back)
    assert [(m["kind"], m["origin"]) for m in plan["maneuvers"]] == [("tcm", "recomputed"), ("arrival", "plan")]
    assert [t["body"] for t in plan["targets"]] == ["Venus", "Mercury"] and plan["plan_base"] == "nbody.json"
    summary = talaria.tcm_summary(back)
    assert summary["plan_rest"] == 1 and summary["first_name"] == plan["maneuvers"][0]["name"]


def test_report_shows_rest(system):
    """Report of a correction of only the next maneuver: the rest of the plan after it, marked as not recomputed,
    in the budget and the timeline (time since the previous maneuver across both)."""
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_plan_for

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    res = fake_resume_result(system)
    res.maneuvers = res.maneuvers[:1]
    res.resumed_from.update(scope="next", plan_base="nbody.json")
    base = base_plan()
    res.rest_maneuvers, res.rest_encounters = [base.maneuvers[3]], [base.encounters[1]]
    plan = build_plan_for(udp, traj, res)
    text = plan_text(plan)
    rest_base = plan_base_text("nbody.json")
    assert tr("nbody_report.plan_rest_info", n=1, base=rest_base) in text
    assert tr("nbody_report.from_plan_not_recomputed", base=rest_base) in text
    assert tr("nbody_report.from_plan") in text and tr("nbody_report.total_plan_rest") in text
    check_since_prev(plan, n_min=2)


def test_report_targets_from_correction(system):
    """Report of a correction that continued a correction of the whole plan: the targets name it."""
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_plan import build_plan_for

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    res = fake_resume_result(system)
    name = "correction_1969-03-01_12-00-00.json"
    res.resumed_from["targets_from"] = name
    text = plan_text(build_plan_for(udp, traj, res))
    assert tr("nbody_report.targets_flybys_from_correction", base=plan_base_text(name)) in text
    assert tr("nbody_report.targets_flybys_from_n_body") not in text


def test_correction_files(system, tmp_path):
    """correction_<date>[_n]_next.json; the list item and the plan being flown (the base of the rest and of the
    targets): the newest correction of the whole plan measured not later and under way, otherwise the n-body
    recomputation."""
    from hermes.report import outputs
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm

    res = fake_resume_result(system)
    t = res.resumed_from["state"]["t"]
    assert nbody_store.plan_base(tmp_path, t) == (None, None)
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    outputs.save_nbody(tmp_path, udp, fake_result())
    assert nbody_store.plan_base(tmp_path, t)[0] == "nbody.json"

    full = nbody_store.write_correction(tmp_path, res)
    nxt = copy.deepcopy(res)
    nxt.resumed_from["scope"] = "next"
    first, second = nbody_store.write_correction(tmp_path, nxt), nbody_store.write_correction(tmp_path, nxt)
    assert first.name == full.stem + "_next.json" and second.name == full.stem + "_2_next.json"
    date, is_next = nbody_store.correction_name(second)
    assert is_next and date.endswith(" (2)") and nbody_store.correction_name(full) == (date[:-4], False)
    assert [entry.next_only for entry in nbody_store.correction_entries(tmp_path) if entry.path == first] == [True]
    assert plan_base_text(full.name) == tr("label.correction_date", date=date[:-4])

    # Not under way before its first maneuver (also a correction made again from about the same state).
    assert nbody_store.plan_base(tmp_path, t)[0] == "nbody.json"
    t_first = min(m.t for m in res.maneuvers)
    name, base = nbody_store.plan_base(tmp_path, t_first)
    assert name == full.name and base.resumed_from.get("scope") is None
    later = copy.deepcopy(res)
    later.resumed_from["state"]["t"] = t_first + 1.0
    later.maneuvers = [dataclasses.replace(m, t=m.t + 2.0) for m in res.maneuvers]
    nbody_store.write_correction(tmp_path, later)
    assert nbody_store.plan_base(tmp_path, t_first + 1.0)[0] == full.name     # the newer one is not under way yet
    assert nbody_store.plan_base(tmp_path, t_first + 2.0)[0] != full.name
    assert nbody_store.plan_base(tmp_path, t - 1e-3)[0] == "nbody.json"       # measured after: not a base


def test_plan_with_correction():
    """The plan being flown after a correction of the whole plan: the maneuvers before its measurement (the escape)
    from the n-body recomputation, the rest (with its TCM from the measured state) and the flybys from the
    correction, the track of the recomputation up to the correction's."""
    from hermes.nbody.result import plan_with_correction, under_way
    plan = base_plan()
    plan.track = np.column_stack([np.linspace(-11000.0, -10700.0, 7), np.ones((7, 3))])
    t0 = -10960.0
    tcm_now = dataclasses.replace(plan.maneuvers[2], name={"key": "tcm_now", "target": {"kind": "dsm", "leg": 1}},
                                  t=t0 + 0.1, leg=0)
    corr = dataclasses.replace(
        plan, maneuvers=[tcm_now] + [dataclasses.replace(m, t=m.t - 0.2) for m in plan.maneuvers[1:]],
        encounters=[dataclasses.replace(e, t_pe=e.t_pe - 0.3) for e in plan.encounters],
        track=np.column_stack([np.linspace(t0, -10700.0, 5), 2 * np.ones((5, 3))]), method="resume",
        resumed_from={"state": {"t": t0}})
    merged = plan_with_correction(plan, corr)
    assert names(merged.maneuvers) == ["escape", "tcm_now", "dsm", "tcm", "orbit_insertion"]
    assert merged.maneuvers[0] is plan.maneuvers[0] and merged.maneuvers[2].t == plan.maneuvers[1].t - 0.2
    assert [e.t_pe for e in merged.encounters] == [e.t_pe - 0.3 for e in plan.encounters]
    assert merged.track[:, 0].tolist() == [-11000.0] + np.linspace(t0, -10700.0, 5).tolist()
    assert len(plan.maneuvers) == 4 and plan.track[0, 1] == 1.0                  # the plan unchanged
    assert not under_way(corr, t0) and under_way(corr, t0 + 0.1)


def test_resume_task_continues_flown_plan(system, tmp_path, monkeypatch):
    """The correction aims at the targets of the plan being flown: a correction of the whole plan once it is under
    way (also the base of the rest of a correction of only the next maneuver), otherwise the n-body recomputation."""
    from types import SimpleNamespace
    from hermes.app.tasks import resume_task
    from hermes.game import ksp_state
    from hermes.nbody import resume as nr
    from hermes.report import outputs
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm

    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    outputs.save_nbody(tmp_path, udp, fake_result())
    full = fake_resume_result(system)
    nbody_store.write_correction(tmp_path, full)
    calls = []

    def fake_resume(udp, traj, measured, previous, *args, base=None, next_only=False, **kw):
        calls.append(base)
        res = copy.deepcopy(full)
        res.resumed_from["state"] = measured.to_dict()
        res.maneuvers = res.maneuvers[:1]
        if next_only:
            res.resumed_from["scope"] = "next"
        return res

    monkeypatch.setattr(nr, "resume_nbody", fake_resume)
    ctx = SimpleNamespace(say=lambda text: None, stop=None, finish=None)
    t_first = full.maneuvers[0].t

    def measured(t):
        return ksp_state.MeasuredState(t=t, ut=0.0, ref="sun", r=np.array([1.4e11, 0, 0]), v=np.array([0, 3e4, 0]))

    resume_task(ctx, udp, None, measured(full.resumed_from["state"]["t"] + 1e-3), None, 1.0, None, True, tmp_path)
    assert calls[-1] is None                                    # not under way yet: the n-body recomputation
    path = resume_task(ctx, udp, None, measured(t_first + 1.0), None, 1.0, None, True, tmp_path, next_only=True)
    name, base = calls[-1]
    assert name.startswith("correction_") and not name.endswith("_next.json") and base.maneuvers[0].t == t_first
    assert nbody_store.load_correction(path).resumed_from["plan_base"] == name


@pytest.mark.parametrize("target, key, fields", [
    (None, "label.tcm_from_game_state", {}),
    ({"kind": "flyby", "n": 2, "body": "venus"}, "label.tcm_to_flyby_n_body", {"n": 2}),
    ({"kind": "arrival", "body": "mercury"}, "label.tcm_to_arrival_body", {}),
    ({"kind": "dsm", "leg": 1}, "label.tcm_to_dsm_point_leg", {"leg": 1}),
])
def test_tcm_now_names(target, key, fields):
    from hermes.astro.bodies import body_name
    name = {"key": "tcm_now", **({"target": target} if target else {})}
    if target and "body" in target:
        fields = {**fields, "body": body_name(target["body"])}
    assert maneuver_name(name) == tr(key, **fields)
    assert maneuver_name(name, short=True) == tr(key, **fields).split(" (")[0]


def test_tcm_target():
    from hermes.nbody.shooting import Aim
    assert tcm_target(Aim("position", 0.0), 0) == {"kind": "dsm", "leg": 1}
    assert tcm_target(Aim("flyby", 0.0, 2, "venus", number=1), 0) == {"kind": "flyby", "n": 1, "body": "venus"}
    assert tcm_target(Aim("approach", 0.0, 2, "venus", number=1), 0)["kind"] == "flyby"
    assert tcm_target(Aim("arrival", 0.0, 3, "mercury"), 2) == {"kind": "arrival", "body": "mercury"}
