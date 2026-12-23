"""Export of results to the Talaria mod (hermes.game.talaria): plan.json for a Principia flight plan."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from nbody_cases import fake_result

from hermes.game import talaria
from hermes.nbody.constants import DAY
from hermes.i18n import tr

EPOCH = -17532.0   # game_epoch [MJD2000 TT] (1952-01-01; any value works)


def result():
    res = fake_result()
    res.game_epoch = EPOCH
    return res


def test_plan_dict():
    """All maneuvers of the flight with their first frame, game times, targets. Also the zero TCM hidden in the
    report: the maneuvers after it were computed for the trajectory with it."""
    plan = talaria.plan_dict(result(), mission="Merkury", source="nbody.json")
    assert plan["format"] == "talaria.plan" and plan["version"] == 1
    assert plan["mission"] == "Merkury" and plan["source"] == "nbody.json" and plan["hermes_version"]
    escape, dsm, tcm = plan["maneuvers"]
    assert tcm["kind"] == "tcm" and len(result().shown_maneuvers) == 2
    assert escape["kind"] == "escape" and escape["name"]
    assert escape["time"] == pytest.approx((-11000.0 - EPOCH) * DAY)
    assert escape["frame"] == {"type": "body_centred_non_rotating", "centre": "Earth"}
    assert escape["tnb_m_s"] == [3300.0, 0.0, 0.0]
    assert escape["inertially_fixed"] is False and "finite" not in escape
    # The first (recommended) frame of the DSM is heliocentric.
    assert dsm["frame"] == {"type": "body_centred_non_rotating", "centre": "Sun"}
    assert dsm["tnb_m_s"] == [10.0, 0.0, 0.0]
    # The other frames of the DSM follow in the order of Maneuver.components[1:].
    assert dsm["alternative_frames"] == [{"frame": {"type": "body_centred_body_direction", "primary": "Venus",
                                                    "secondary": "Sun"}, "tnb_m_s": [9.0, 1.0, 0.0]}]
    assert "alternative_frames" not in escape and "alternative_frames" not in tcm
    assert plan["targets"] == [{"body": "Venus", "periapsis_time": pytest.approx((-10900.0 - EPOCH) * DAY),
                                "periapsis_radius_m": 7.0e6, "inclination_deg": 12.0}]
    json.dumps(plan, allow_nan=False)   # plain JSON, no numpy types or NaN


@pytest.mark.parametrize("key, frame", [
    ("helio", {"type": "body_centred_non_rotating", "centre": "Sun"}),
    ("inertial:mars", {"type": "body_centred_non_rotating", "centre": "Mars"}),
    ("sunorbit:venus", {"type": "body_centred_body_direction", "primary": "Venus", "secondary": "Sun"}),
])
def test_frames(key, frame):
    assert talaria._frame(key) == frame


def test_unknown_frame():
    with pytest.raises(talaria.ExportError):
        talaria._frame("barycentric:earth")


def test_finite_burn():
    """A finite burn keeps its start, engine and thrust direction mode."""
    res = result()
    m = res.maneuvers[1]
    m.finite, m.t_start, m.duration, m.thrust, m.isp, m.frenet = True, m.t - 30 / DAY, 60.0, 4000.0, 320.0, False
    dsm = talaria.plan_dict(res)["maneuvers"][1]
    assert dsm["finite"] == {"start_time": pytest.approx((m.t - EPOCH) * DAY - 30, abs=1e-3), "duration_s": 60.0,
                             "thrust_n": 4000.0, "isp_s": 320.0, "engine": "main"}
    assert dsm["inertially_fixed"] is True
    m.engine = "rcs"
    assert talaria.plan_dict(res)["maneuvers"][1]["finite"]["engine"] == "rcs"


def test_errors():
    res = fake_result()
    with pytest.raises(talaria.ExportError, match="game_epoch"):
        talaria.plan_dict(res)
    res = result()
    res.maneuvers[1].components = []
    with pytest.raises(talaria.ExportError):
        talaria.plan_dict(res)
    res = result()
    res.maneuvers[1].t = res.maneuvers[0].t
    with pytest.raises(talaria.ExportError):
        talaria.plan_dict(res)
    res = result()
    res.maneuvers = []
    with pytest.raises(talaria.ExportError):
        talaria.plan_dict(res)


def test_write_plan(tmp_path):
    """plan.json replaced atomically: no temporary files left, the second write replaces the first."""
    path = talaria.write_plan(result(), "A", directory=tmp_path / "link")
    assert path == tmp_path / "link" / "plan.json"
    assert json.loads(path.read_text(encoding="utf-8"))["mission"] == "A"
    talaria.write_plan(result(), "B", directory=tmp_path / "link")
    assert json.loads(path.read_text(encoding="utf-8"))["mission"] == "B"
    assert os.listdir(tmp_path / "link") == ["plan.json"]


def test_matches_talaria_example():
    """Field names and types as in the example of the Talaria repository (docs/plan_json.md)."""
    plan = talaria.plan_dict(result())
    assert set(plan) == {"format", "version", "hermes_version", "mission", "source", "created_utc", "maneuvers",
                         "targets"}
    for m in plan["maneuvers"]:
        assert set(m) <= {"name", "kind", "origin", "time", "frame", "tnb_m_s", "inertially_fixed", "finite",
                          "alternative_frames"}
        assert m["origin"] == "plan"
        assert all(isinstance(x, float) and np.isfinite(x) for x in m["tnb_m_s"]) and len(m["tnb_m_s"]) == 3


def test_send_button(app, tmp_path, monkeypatch):
    """Flight step: "Send to KSP" writes the shown result to the link folder."""
    pytest.importorskip("PySide6.QtWidgets")
    from reference import reference_run
    from hermes.report import outputs
    from hermes.gui.main_window import MainWindow

    link = tmp_path / "link"
    monkeypatch.setattr(talaria, "link_dir", lambda: link)
    udp, traj, run = reference_run(tmp_path)
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    assert not w.nbody.btn_ksp.isEnabled() and not w.nbody.btn_ksp_bar.isEnabled()
    outputs.save_nbody(run, udp, result())
    w.load_run(run)
    assert w.nbody.btn_ksp.isEnabled() and w.nbody.btn_ksp_bar.isEnabled()
    w.nbody.btn_ksp.click()
    plan = json.loads((link / "plan.json").read_text(encoding="utf-8"))
    assert plan["source"] == "nbody.json" and len(plan["maneuvers"]) == 3
    assert "plan.json" in w.nbody.log.toPlainText()
    w.close()


# --- requests of the mod ---------------------------------------------------------------------------------------

REQUEST = Path(__file__).parent / "data" / "talaria_request.json"   # real request: 32 bodies, "Acapello" at Earth


def model_states(system, request):
    """Model body states equal to the request's bodies (barycentric = heliocentric here): the check finds no
    difference, and the test does not integrate the Solar System."""
    _, rel = talaria._game_states(request, system)
    ref = request["state"]["centre"]
    sun = rel[system.bodies[0].name]
    pos, vel = np.zeros((len(system.bodies), 3)), np.zeros((len(system.bodies), 3))
    for i, b in enumerate(system.bodies):
        if b.name == ref:
            pos[i], vel[i] = -sun[0], -sun[1]
        elif b.name in rel:
            pos[i], vel[i] = rel[b.name][0] - sun[0], rel[b.name][1] - sun[1]
    return pos, vel


def chain_request(**changes):
    """Sun → Earth → Moon with the vessel 2000 km from the Moon (bodies relative to their parents)."""
    data = {"format": "talaria.request", "version": 1, "kind": "state", "id": "r1", "created_utc": "2026-09-30T20:00:00Z",
            "time": 86400.0, "vessel": {"name": "Luna", "mass_t": 2.5},
            "state": {"centre": "Moon", "q": [2.0e6, 0.0, 1.0e3], "p": [0.0, 1600.0, 0.0]},
            "bodies": [{"name": "Earth", "centre": "Sun", "q": [1.0e11, 1.1e11, 1.0e8], "p": [-2.2e4, 2.0e4, 1.0]},
                       {"name": "Moon", "centre": "Earth", "q": [3.8e8, 1.0e7, 2.0e7], "p": [-30.0, 1000.0, 50.0]},
                       {"name": "Mars", "centre": "Sun", "q": [-2.0e11, 1.0e11, 3.0e9], "p": [-1.0e4, -2.0e4, 0.0]},
                       {"name": "Venus", "centre": "Sun", "q": [5.0e10, -9.0e10, 1.0e9], "p": [3.0e4, 1.7e4, 0.0]}]}
    data.update(changes)
    return data


def test_state_from_request_chain(system):
    """Bodies relative to the vessel's centre through the parent chain; game time, mass in kg, no velocity fix."""
    req = chain_request()
    ms = talaria.measured_from_request(req, system, states=model_states(system, req))
    earth, moon = np.array([1.0e11, 1.1e11, 1.0e8]), np.array([3.8e8, 1.0e7, 2.0e7])
    assert ms.ref == "moon" and ms.source == "principia" and ms.vessel == "Luna"
    assert ms.t == pytest.approx(system.game_epoch + 1.0) and ms.ut == 86400.0 and ms.mass == pytest.approx(2500.0)
    assert list(ms.r) == [2.0e6, 0.0, 1.0e3] and list(ms.v) == [0.0, 1600.0, 0.0]
    assert ms.v_raw is None and ms.v_fix is None and not ms.velocity_fixed and ms.launch_ut is None
    assert set(ms.bodies) == {"Sun", "Earth", "Mars", "Venus"}
    np.testing.assert_allclose(ms.bodies["Sun"][0], -(earth + moon))
    np.testing.assert_allclose(ms.bodies["Earth"][0], -moon)
    np.testing.assert_allclose(ms.bodies["Earth"][1], [30.0, -1000.0, -50.0])
    np.testing.assert_allclose(ms.bodies["Mars"][0], np.array([-2.0e11, 1.0e11, 3.0e9]) - earth - moon)
    assert all(c.dr < 1e-3 for c in ms.checks)
    from hermes.game.ksp_state import MeasuredState, calibration_summary, velocity_fix_summary
    assert "ICRS" in calibration_summary(ms) and velocity_fix_summary(ms) is None
    assert MeasuredState.from_dict(json.loads(json.dumps(ms.to_dict()))).source == "principia"


def test_state_from_request_met(system):
    """The vessel's mission elapsed time (vessel.met_s, Talaria 0.11+) gives the launch instant for MET in the report."""
    req = chain_request(vessel={"name": "Luna", "mass_t": 2.5, "met_s": 3600.0})
    ms = talaria.measured_from_request(req, system, states=model_states(system, req))
    assert ms.launch_ut == pytest.approx(86400.0 - 3600.0) and ms.met == pytest.approx(3600.0)


def test_state_from_request_propulsion(system):
    """Engines and RCS of the vessel (vessel.engines, vessel.rcs: newer mods) go with the mass into the form fields."""
    req = chain_request(vessel={"name": "Luna", "mass_t": 2.5, "engines": {"thrust_n": 450.0, "isp_s": 320.0},
                                "rcs": {"thrust_n": 0.0, "isp_s": 240.0}})
    ms = talaria.measured_from_request(req, system, states=model_states(system, req))
    assert (ms.thrust, ms.isp, ms.rcs_thrust, ms.rcs_isp) == (450.0, 320.0, None, None)
    assert ms.vessel_config() == {"spacecraft_mass_kg": 2500.0, "engine_thrust_n": 450.0, "engine_isp_s": 320.0}
    old = talaria.measured_from_request(chain_request(), system, states=model_states(system, chain_request()))
    assert old.thrust is None and old.vessel_config() == {"spacecraft_mass_kg": 2500.0}


def test_state_from_real_request(system):
    req = talaria.read_request(REQUEST)
    ms = talaria.measured_from_request(req, system, states=model_states(system, req))
    assert ms.ref == "earth" and ms.vessel == "Acapello" and ms.mass == pytest.approx(18477.535, abs=1e-3)
    assert len(ms.bodies) == 32 and ms.ut == req["time"]
    assert list(ms.r) == req["state"]["q"] and list(ms.v) == req["state"]["p"]


def test_request_rejected(system, tmp_path):
    """Another format, an unknown body and axes other than ICRS are errors for the user."""
    bad = tmp_path / "request_x.json"
    bad.write_text(json.dumps(chain_request(format="talaria.plan")), encoding="utf-8")
    with pytest.raises(talaria.RequestError, match=r"request_x\.json"):
        talaria.read_request(bad)
    bad.write_text(json.dumps(chain_request(version=2)), encoding="utf-8")
    with pytest.raises(talaria.RequestError):
        talaria.read_request(bad)
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(talaria.RequestError):
        talaria.read_request(bad)
    req = chain_request()
    states = model_states(system, req)
    req["bodies"][1]["centre"] = "Tatooine"
    with pytest.raises(talaria.RequestError, match="Tatooine"):
        talaria.measured_from_request(req, system, states=states)
    req = chain_request()
    # Axes swapped y <-> z (a mirror image) and axes rotated by 1′ about z.
    a = np.radians(1 / 60)
    for rot in (np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]),
                np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])):
        bad_req = json.loads(json.dumps(req))
        for b in bad_req["bodies"]:
            b["q"], b["p"] = list(rot @ b["q"]), list(rot @ b["p"])
        with pytest.raises(talaria.RequestError, match="ICRS"):
            talaria.measured_from_request(bad_req, system, states=states)


def test_new_requests(tmp_path):
    """Each request is read once; skipped: temporary files, answered requests and old ones."""
    from datetime import datetime, timezone
    now = datetime(2026, 9, 30, 20, 5, tzinfo=timezone.utc)
    (tmp_path / "request_a.json").write_text(json.dumps(chain_request(id="a")), encoding="utf-8")
    (tmp_path / "request_b.json.tmp").write_text("{", encoding="utf-8")
    (tmp_path / "request_c.json").write_text(json.dumps(chain_request(id="c")), encoding="utf-8")
    talaria.write_status(tmp_path, "c", "done")
    (tmp_path / "request_d.json").write_text(json.dumps(chain_request(id="d", created_utc="2026-09-30T19:00:00Z")),
                                              encoding="utf-8")
    (tmp_path / "request_e.json").write_text(json.dumps({"format": "x"}), encoding="utf-8")
    handled = set()
    found = talaria.new_requests(tmp_path, handled, now)
    assert [i for i, _ in found] == ["a", "e"]
    assert found[0][1]["id"] == "a" and isinstance(found[1][1], talaria.RequestError)
    assert talaria.new_requests(tmp_path, handled, now) == []
    assert handled == {"a", "c", "d", "e"}


def test_locked_request_read_later(tmp_path, monkeypatch):
    """On Windows the request can be locked right after the mod renamed it into the folder (Permission denied):
    it is read on a later call instead of being answered with an error; it stays an error only when it remains
    unreadable longer than REQUEST_MAX_AGE_S."""
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    path = tmp_path / "request_a.json"
    path.write_text(json.dumps(chain_request(id="a", created_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"))),
                    encoding="utf-8")
    read_text = Path.read_text
    locked = {path}

    def read(self, *args, **kw):
        if self in locked:
            raise PermissionError(13, "Permission denied", str(self))
        return read_text(self, *args, **kw)

    monkeypatch.setattr(Path, "read_text", read)
    handled = set()
    assert talaria.new_requests(tmp_path, handled, now) == [] and handled == set()
    locked.clear()
    found = talaria.new_requests(tmp_path, handled, now)
    assert [i for i, _ in found] == ["a"] and found[0][1]["id"] == "a" and handled == {"a"}
    locked.add(path)
    handled.clear()
    later = now + timedelta(seconds=talaria.REQUEST_MAX_AGE_S + 60)
    found = talaria.new_requests(tmp_path, handled, later)
    assert [i for i, _ in found] == ["a"] and isinstance(found[0][1], talaria.RequestError)


def test_status_replace_retried(tmp_path, monkeypatch):
    """Replacing a status the mod is reading fails on Windows for a moment: the write is retried."""
    monkeypatch.setattr(talaria, "REPLACE_PAUSE_S", 0.0)
    replace, calls = os.replace, []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) < 3:
            raise PermissionError(13, "Permission denied", str(dst))
        replace(src, dst)

    monkeypatch.setattr(talaria.os, "replace", flaky)
    talaria.write_status(tmp_path, "r1", "done")
    assert len(calls) == 3 and json.loads((tmp_path / "status_r1.json").read_text(encoding="utf-8"))["state"] == "done"
    calls.clear()
    monkeypatch.setattr(talaria, "REPLACE_TRIES", 2)
    with pytest.raises(PermissionError):
        talaria.write_status(tmp_path, "r2", "done")
    assert sorted(os.listdir(tmp_path)) == ["status_r1.json"]      # no temporary file left


def test_write_status(tmp_path):
    talaria.write_status(tmp_path, "r1", "running", message="TCM", progress=0.25)
    data = json.loads((tmp_path / "status_r1.json").read_text(encoding="utf-8"))
    assert data["format"] == "talaria.status" and data["version"] == 1 and data["id"] == "r1"
    assert data["state"] == "running" and data["message"] == "TCM" and data["progress"] == 0.25
    assert data["updated_utc"].endswith("Z") and "result" not in data
    talaria.write_status(tmp_path, "r1", "done", result="result_r1.json")
    data = json.loads((tmp_path / "status_r1.json").read_text(encoding="utf-8"))
    assert data["state"] == "done" and data["result"] == "result_r1.json" and "message" not in data
    assert sorted(os.listdir(tmp_path)) == ["status_r1.json"]


def test_state_request_in_window(app, tmp_path, monkeypatch, _talaria_link_dir):
    """A "state" request in the link folder: the state goes to the N-body tab (like a kRPC reading) and the
    status is "done"; with the link off the request waits."""
    from datetime import datetime, timezone
    from PySide6.QtCore import QThread
    from hermes.gui.main_window import MainWindow
    from test_main_window_nbody import inline_process

    real = talaria.measured_from_request
    monkeypatch.setattr(talaria, "measured_from_request",
                        lambda data, system_, **kw: real(data, system_, states=model_states(system_, data)))
    monkeypatch.setattr("hermes.gui.worker.run_in_process", inline_process)
    link = _talaria_link_dir
    w = MainWindow(missions_root=tmp_path)
    w.corrections.start_link()
    w.nbody.talaria_link.setChecked(False)
    assert not w.corrections.talaria.enabled
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (link / "request_r1.json").write_text(json.dumps(chain_request(id="r1", created_utc=now)), encoding="utf-8")
    (link / "request_r2.json").write_text(json.dumps(chain_request(id="r2", created_utc=now, kind="launch")),
                                          encoding="utf-8")
    app.processEvents()
    assert w.nbody.measured is None
    w.nbody.talaria_link.setChecked(True)             # polls the folder at once
    for _ in range(500):
        app.processEvents()
        if not w.tasks.busy and w.nbody.measured is not None:
            break
        QThread.msleep(10)
    ms = w.nbody.measured
    assert ms is not None and ms.source == "principia" and ms.ref == "moon"
    assert "Principia (Talaria)" in w.nbody.state_label.text() and "ICRS" in w.nbody.state_label.text()
    assert json.loads((link / "status_r1.json").read_text(encoding="utf-8"))["state"] == "done"
    status = json.loads((link / "status_r2.json").read_text(encoding="utf-8"))
    assert status["state"] == "error" and "launch" in status["message"]
    w.close()


# --- "Recompute TCM" requests (stage 3) -------------------------------------------------------------------------

def test_tcm_summary_and_result(system, tmp_path):
    """result_<id>.json: the plan with request_id and a summary (TCM time and Δv, the target and its miss)."""
    from nbody_cases import fake_resume_result
    res = fake_resume_result(system)
    s = talaria.tcm_summary(res)
    tcm = sorted(res.maneuvers, key=lambda m: m.t)[0]
    assert s["phase"] == "cruise" and s["tcm_time"] == pytest.approx((tcm.t - system.game_epoch) * DAY)
    assert s["tcm_dv_m_s"] == pytest.approx(tcm.dv_norm)
    assert s["target"] == "Venus" and s["miss_before_m"] == 1.234e6 and s["miss_after_m"] == 500.0
    assert s["scope"] == "all" and s["first_name"] == "TCM od stanu z gry" and "plan_rest" not in s
    name = talaria.write_result(tmp_path, "r1", res, "Merkury", "correction.json")
    data = json.loads((tmp_path / name).read_text(encoding="utf-8"))
    assert name == "result_r1.json" and data["request_id"] == "r1" and data["summary"] == json.loads(json.dumps(s))
    assert data["format"] == "talaria.plan" and data["source"] == "correction.json" and data["maneuvers"]
    assert {m["origin"] for m in data["maneuvers"]} == {"recomputed"} and "plan_base" not in data
    res.resumed_from["uncorrected"] = None
    assert set(talaria.tcm_summary(res)) == {"scope", "phase", "first_name", "tcm_time", "tcm_dv_m_s"}
    res.resumed_from["scope"] = "next"
    assert talaria.tcm_summary(res)["scope"] == "next" and talaria.tcm_summary(res)["plan_rest"] == 0
    # The corrected rest of the plan (resume_nbody's check): converged, its Δv over the plan's and the cost warning.
    res.resumed_from["check"] = {"converged": False, "cost_extra": 123.4, "cost_warning": True}
    s = talaria.tcm_summary(res)
    assert s["converged"] is False and s["cost_extra_m_s"] == 123.4 and s["cost_warning"] is True
    res.resumed_from["check"] = {"converged": True}                        # a cold correction: no plan to compare
    assert talaria.tcm_summary(res)["converged"] is True and not {"cost_extra_m_s", "cost_warning"} & set(
        talaria.tcm_summary(res))
    assert not talaria.cancel_requested(tmp_path, "r1")
    (tmp_path / "cancel_r1.json").write_text('{"id": "r1"}', encoding="utf-8")
    assert talaria.cancel_requested(tmp_path, "r1")


@pytest.mark.parametrize("tcm, scope", [(None, "all"), ({"delay_h": 1}, "all"), ({"scope": "all"}, "all"),
                                        ({"delay_h": 1, "scope": "next"}, "next")])
def test_request_scope(tcm, scope):
    """tcm.scope of a request: "all" when missing (Talaria < 0.7.0), "all" or "next"."""
    data = {"kind": "tcm"} if tcm is None else {"kind": "tcm", "tcm": tcm}
    assert talaria.request_scope(data) == scope


@pytest.mark.parametrize("scope", ["leg", "", None, 1])
def test_request_scope_unknown(scope):
    with pytest.raises(talaria.RequestError, match=r"tcm\.scope"):
        talaria.request_scope({"kind": "tcm", "tcm": {"delay_h": 1, "scope": scope}})


def _tcm_window(app, tmp_path, monkeypatch, fake_resume, load=True):
    """Window with the Mercury 1969 result and its n-body recomputation; state requests and the correction
    computed in the thread without a child process (fake_resume instead of resume_nbody)."""
    from hermes.report import outputs
    from hermes.nbody import resume as nbody_resume
    from hermes.gui.main_window import MainWindow
    from nbody_cases import fake_result
    from reference import reference_run
    from test_main_window_nbody import inline_process

    real = talaria.measured_from_request
    monkeypatch.setattr(talaria, "measured_from_request",
                        lambda data, system_, **kw: real(data, system_, states=model_states(system_, data)))
    monkeypatch.setattr("hermes.gui.worker.run_in_process", inline_process)
    monkeypatch.setattr(nbody_resume, "resume_nbody", fake_resume)
    udp, traj, run = reference_run(tmp_path)
    outputs.save_nbody(run, udp, fake_result())
    w = MainWindow(missions_root=tmp_path)
    if load:
        w.load_run(run)
    else:
        w.clear_results("")               # also the session restored from an earlier test
    w.corrections.start_link()
    return w


def _send(link, request_id, **changes):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data = chain_request(id=request_id, created_utc=now, kind="tcm", tcm={"delay_h": 2.5})
    data.update(changes)
    (link / f"request_{request_id}.json").write_text(json.dumps(data), encoding="utf-8")


def _status(link, request_id):
    path = link / f"status_{request_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _wait(app, cond, timeout_ms=10000):
    from PySide6.QtCore import QThread
    for _ in range(timeout_ms // 10):
        app.processEvents()
        if cond():
            return True
        QThread.msleep(10)
    return cond()


def test_tcm_request(app, tmp_path, monkeypatch, _talaria_link_dir, system):
    """"tcm": queued, running with the worker's messages, then result_<id>.json and "done"; the correction is
    computed from the request's state with its delay and shown in the Flight step, which the request selects."""
    from nbody_cases import fake_resume_result
    link, calls, states = _talaria_link_dir, {}, []
    fake = fake_resume_result(system)

    def fake_resume(udp_, traj_, measured, previous, delay_h, config_dir, on_message=None, stop=None,
                    sync_bodies=True, finish=None, next_only=False, base=None):
        calls.update(measured=measured, previous=previous, delay=delay_h, next_only=next_only)
        states.append(_status(link, "t1"))
        on_message("TCM: shooting leg 1\nsecond line")
        return fake

    w = _tcm_window(app, tmp_path, monkeypatch, fake_resume)
    from hermes.gui.workflow_bar import WorkflowStep
    assert w.workflow.step() is WorkflowStep.PLAN
    _send(link, "t1")
    w.corrections.talaria.poll()
    assert _wait(app, lambda: (_status(link, "t1") or {}).get("state") == "done")
    status = _status(link, "t1")
    assert status["result"] == "result_t1.json"
    result = json.loads((link / "result_t1.json").read_text(encoding="utf-8"))
    assert result["request_id"] == "t1" and result["summary"]["target"] == "Venus"
    assert result["mission"] == "Merkury_1969" and result["source"].startswith("correction_")
    assert calls["delay"] == 2.5 and calls["measured"].source == "principia" and calls["previous"] is w.nbody_result
    assert calls["next_only"] is False and result["summary"]["scope"] == "all"
    assert states[0]["state"] == "running"                  # "queued" was replaced when computing started
    assert w.nbody.measured is calls["measured"] and w.nbody.current_correction() is not None
    assert "result_t1.json" in w.nbody.log.toPlainText()
    # The request selected the Flight step (from Plan), which shows the new correction, selected in the list.
    from hermes.gui.workflow_bar import WorkflowStep
    assert w.step is WorkflowStep.FLIGHT and w.workflow.step() is WorkflowStep.FLIGHT
    assert w.nbody.corrections_list.currentRow() == 1 and w.view_result() is w.correction is not None
    w.close()


def test_tcm_request_next_only(app, tmp_path, monkeypatch, _talaria_link_dir, system):
    """tcm.scope "next": only the next maneuver is corrected (as "Next manoeuvre only") and the result says so
    in summary.scope; the plan has that maneuver and, after it, the rest of the n-body recomputation (not
    recomputed, "origin": "plan")."""
    from nbody_cases import fake_resume_result
    link, calls = _talaria_link_dir, {}
    fake = fake_resume_result(system)
    fake.maneuvers = fake.maneuvers[:1]
    fake.resumed_from["scope"] = "next"

    def fake_resume(udp_, traj_, measured, previous, delay_h, config_dir, on_message=None, stop=None,
                    sync_bodies=True, finish=None, next_only=False, base=None):
        calls.update(delay=delay_h, next_only=next_only)
        return fake

    w = _tcm_window(app, tmp_path, monkeypatch, fake_resume)
    written = []
    monkeypatch.setattr(w.nbody, "write", written.append)
    _send(link, "t2", tcm={"delay_h": 2.5, "scope": "next"})
    w.corrections.talaria.poll()
    assert _wait(app, lambda: (_status(link, "t2") or {}).get("state") == "done")
    result = json.loads((link / "result_t2.json").read_text(encoding="utf-8"))
    assert calls == {"delay": 2.5, "next_only": True}
    assert result["summary"]["scope"] == "next" and result["summary"]["plan_rest"] == 1
    assert [(m["kind"], m["origin"]) for m in result["maneuvers"]] == [("tcm", "recomputed"), ("tcm", "plan")]
    assert result["plan_base"] == "nbody.json" and result["summary"]["first_name"] == result["maneuvers"][0]["name"]
    assert tr("talaria.tcm_request_next", vessel="Luna", id="t2") in written
    w.close()


def test_tcm_request_errors(app, tmp_path, monkeypatch, _talaria_link_dir, system):
    """No mission result: "error" with a message for the mod; a bad delay; a failed correction."""
    from hermes.nbody.resume import ResumeError
    link = _talaria_link_dir

    def failing(*args, **kw):
        raise ResumeError("All mission manoeuvres are already behind.")

    w = _tcm_window(app, tmp_path, monkeypatch, failing, load=False)
    _send(link, "e1")
    _send(link, "e2", tcm={"delay_h": "soon"})
    _send(link, "e4", tcm={"delay_h": 1, "scope": "leg"})
    w.corrections.talaria.poll()
    assert _wait(app, lambda: _status(link, "e1") is not None and _status(link, "e1")["state"] == "error")
    assert "wynik misji" in _status(link, "e1")["message"] or "mission result" in _status(link, "e1")["message"]
    assert _status(link, "e2")["state"] == "error" and "soon" in _status(link, "e2")["message"]
    assert _status(link, "e4") == {**_status(link, "e4"), "state": "error",
                                    "message": tr("talaria.request_scope", scope="leg")}
    w.close()

    w = _tcm_window(app, tmp_path / "b", monkeypatch, failing)
    _send(link, "e3")
    w.corrections.talaria.poll()
    assert _wait(app, lambda: (_status(link, "e3") or {}).get("state") == "error")
    assert _status(link, "e3")["message"] == "All mission manoeuvres are already behind."
    assert not (link / "result_e3.json").exists()
    w.close()


def test_tcm_request_cancel(app, tmp_path, monkeypatch, _talaria_link_dir, system):
    """cancel_<id>.json stops the correction (as Stop) and the status becomes "cancelled"; a queued request
    is cancelled without computing."""
    import threading
    from hermes.cancel import Cancelled
    link, started = _talaria_link_dir, threading.Event()

    def slow(udp_, traj_, measured, previous, delay_h, config_dir, on_message=None, stop=None,
             sync_bodies=True, finish=None, next_only=False, base=None):
        started.set()
        for _ in range(1000):
            if stop.is_set():
                raise Cancelled()
            threading.Event().wait(0.01)
        raise AssertionError("not cancelled")

    w = _tcm_window(app, tmp_path, monkeypatch, slow)
    _send(link, "c1")
    _send(link, "c2")
    w.corrections.talaria.poll()
    assert _wait(app, started.is_set)
    assert _status(link, "c2")["state"] == "queued"
    for request_id in ("c1", "c2"):
        (link / f"cancel_{request_id}.json").write_text(json.dumps({"id": request_id}), encoding="utf-8")
    w.corrections._talaria_tick()
    assert _wait(app, lambda: (_status(link, "c1") or {}).get("state") == "cancelled")
    assert _status(link, "c2")["state"] == "cancelled" and not w.tasks.busy and not w.corrections._talaria_queue
    assert not (link / "result_c1.json").exists()
    w.close()


def test_load_latest_request(app, tmp_path, monkeypatch, _talaria_link_dir):
    """The newest saved state (offered when the mod does not answer "Load from Talaria"): the state of the newest
    request, even one answered with an error and with the link off; no status is written; without requests or
    for a bad file - a message."""
    from hermes.gui import main_window
    link = _talaria_link_dir
    w = _tcm_window(app, tmp_path, monkeypatch, None, load=False)
    w.nbody.talaria_link.setChecked(False)
    shown = []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *a: shown.append(a[2]))
    monkeypatch.setattr(main_window.QMessageBox, "warning", lambda *a: shown.append(a[2]))
    w.corrections.load_talaria_latest()
    assert shown and "request_" in shown[-1] and w.nbody.measured is None
    (link / "request_20260930T100000Z-aaaaaa.json").write_text(
        json.dumps(chain_request(vessel={"name": "Old", "mass_t": 1.0})), encoding="utf-8")
    (link / "request_20260930T221616Z-1767c0.json").write_text(
        json.dumps(chain_request(vessel={"name": "New", "mass_t": 2.0})), encoding="utf-8")
    talaria.write_status(link, "20260930T221616Z-1767c0", "error", "Permission denied")
    before = (link / "status_20260930T221616Z-1767c0.json").read_text(encoding="utf-8")
    w.corrections.load_talaria_latest()
    assert _wait(app, lambda: not w.tasks.busy and w.nbody.measured is not None)
    assert w.nbody.measured.vessel == "New" and w.nbody.measured.source == "principia" and w.corrections._talaria_active is None
    assert (link / "status_20260930T221616Z-1767c0.json").read_text(encoding="utf-8") == before
    assert not (link / "status_20260930T100000Z-aaaaaa.json").exists()
    (link / "request_20260930T230000Z-bbbbbb.json").write_text(json.dumps(chain_request(version=7)), encoding="utf-8")
    n = len(shown)
    w.corrections.load_talaria_latest()
    assert len(shown) == n + 1 and "talaria.request" in shown[-1] and not w.tasks.busy
    w.close()


def test_state_query_files(tmp_path):
    """Hermes' state query: query_<id>.json for the mod, its answer as request_<id>.json (the state) or
    reply_<id>.json (an error); end_query removes the query and the error reply, not the state."""
    query_id = talaria.write_state_query(tmp_path)
    data = json.loads(talaria.query_path(tmp_path, query_id).read_text(encoding="utf-8"))
    assert data["format"] == "hermes.query" and data["version"] == 1 and data["kind"] == "state"
    assert data["id"] == query_id and data["created_utc"].endswith("Z") and data["hermes_version"]
    assert len(query_id) == len("20261005T101500Z-1a2b3c") and query_id[8] == "T" and query_id[16] == "-"
    assert talaria.query_answer(tmp_path, query_id) is None
    (tmp_path / f"reply_{query_id}.json").write_text(json.dumps(
        {"format": "talaria.reply", "version": 1, "id": query_id, "state": "error",
         "message": "No active vessel known to Principia."}), encoding="utf-8")
    error = talaria.query_answer(tmp_path, query_id)
    assert isinstance(error, talaria.RequestError) and "No active vessel" in str(error)
    (tmp_path / f"request_{query_id}.json").write_text(json.dumps(chain_request(id=query_id)), encoding="utf-8")
    answer = talaria.query_answer(tmp_path, query_id)
    assert isinstance(answer, dict) and answer["id"] == query_id
    talaria.end_query(tmp_path, query_id)
    assert sorted(os.listdir(tmp_path)) == [f"request_{query_id}.json"]
    (tmp_path / "request_x.json").write_text(json.dumps(chain_request(id="x", kind="tcm")), encoding="utf-8")
    assert isinstance(talaria.query_answer(tmp_path, "x"), talaria.RequestError)


def test_state_query_in_window(app, tmp_path, monkeypatch, _talaria_link_dir):
    """"Load from Talaria" asks the mod: the button waits, the mod's answer loads the state (not handled again by
    the link, no status); an error reply is shown; without an answer the query is withdrawn and the newest saved
    state is offered."""
    from hermes.gui import main_window
    link = _talaria_link_dir
    w = _tcm_window(app, tmp_path, monkeypatch, None, load=False)
    shown, asked = [], []
    monkeypatch.setattr(main_window.QMessageBox, "warning", lambda *a: shown.append(a[2]))
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *a: shown.append(a[2]))
    w.nbody.btn_talaria_load.click()
    queries = list(link.glob("query_*.json"))
    assert len(queries) == 1 and not w.nbody.btn_talaria_load.isEnabled()
    query_id = queries[0].stem[len("query_"):]
    (link / f"request_{query_id}.json").write_text(
        json.dumps(chain_request(id=query_id, vessel={"name": "Asked", "mass_t": 1.0})), encoding="utf-8")
    assert _wait(app, lambda: not w.tasks.busy and w.nbody.measured is not None)
    assert w.nbody.measured.vessel == "Asked" and w.nbody.btn_talaria_load.isEnabled()
    assert not list(link.glob("query_*.json")) and not list(link.glob("status_*.json")) and not shown

    w.nbody.btn_talaria_load.click()
    query_id = next(link.glob("query_*.json")).stem[len("query_"):]
    (link / f"reply_{query_id}.json").write_text(json.dumps(
        {"format": "talaria.reply", "version": 1, "id": query_id, "state": "error", "message": "Not in flight."}),
        encoding="utf-8")
    assert _wait(app, lambda: bool(shown))
    assert "Not in flight." in shown[-1] and not list(link.glob("query_*.json")) and not list(link.glob("reply_*"))

    monkeypatch.setattr(talaria, "QUERY_TIMEOUT_S", 0.05)
    monkeypatch.setattr(main_window.QMessageBox, "question",
                        lambda *a: asked.append(a[2]) or main_window.QMessageBox.Yes)
    w.nbody.measured = None
    w.nbody.btn_talaria_load.click()
    assert _wait(app, lambda: not w.tasks.busy and w.nbody.measured is not None)
    assert len(asked) == 1 and "0.11" in asked[0] and not list(link.glob("query_*.json"))
    assert w.nbody.measured.vessel == "Asked"              # the newest saved state
    w.close()

