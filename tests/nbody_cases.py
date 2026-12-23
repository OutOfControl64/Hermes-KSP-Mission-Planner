"""Shared cases of the n-body tests: short missions, fake results, simple systems."""

import json
import math
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from report_text import plan_text
from reference import DATA

from hermes import nbody
from hermes.mission.config import MissionConfig
from hermes.principia import config as principia_cfg


def mission_config(**fields):
    """A real MissionConfig with the given fields (the production code reads them directly, no defaults of its own)."""
    return MissionConfig(**fields)


def remove_stale_tables(parent, keep, max_age_days=3.0, now=None):
    """Deletes the body tables ``hermes_nbody_<key>`` in ``parent`` other than ``keep`` that nothing has touched for
    ``max_age_days`` (the key changes with the physics code, the old ones are dead weight of 14 MB each). Younger ones
    stay: another checkout or a parallel session shares the cache folder and may be using its own key."""
    now = time.time() if now is None else now
    removed = []
    for path in Path(parent).glob("hermes_nbody_*"):
        if path == Path(keep) or not path.is_dir():
            continue
        newest = max((f.stat().st_mtime for f in (path, *path.rglob("*"))), default=0.0)
        if now - newest > max_age_days * 86400:
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path.name)
    return removed


def fake_udp(**fields):
    """The part of the problem object that the flights read: a real config (fields as above) and the revolution limit."""
    return SimpleNamespace(config=mission_config(**fields), max_revs=5)


def fake_result():
    m = nbody.Maneuver(kind="escape", name={"key": "escape", "body": "earth"}, t=-11000.0, ref="earth",
                       dv=np.array([0.0, 3300.0, 0.0]), r_rel=np.array([6.578e6, 0, 0]),
                       v_rel=np.array([0, 7784.0, 0]), mu_ref=3.986e14, dv_pc=3010.0, leg=0, miss=12.0,
                       converged=True,
                       components=[{"frame": "inertial:earth", "tangent": 3300.0, "normal": 0.0,
                                    "binormal": 0.0, "distance_m": 6.578e6, "speed_m_s": 7784.0}])
    d = nbody.Maneuver(kind="dsm", name={"key": "dsm", "n": 1, "leg": 1, "from": "earth", "to": "venus"}, t=-10950.0, ref="sun",
                       dv=np.array([10.0, 0, 0]), r_rel=np.array([1.4e11, 0, 0]), v_rel=np.array([0, 3e4, 0]),
                       mu_ref=1.327e20, dv_pc=12.0, leg=0, miss=500.0, converged=True,
                       components=[{"frame": "helio", "tangent": 10.0, "normal": 0.0, "binormal": 0.0,
                                    "ksp": [10.0, 0.0, 0.0], "speed_m_s": 3e4},
                                   {"frame": "sunorbit:venus", "tangent": 9.0, "normal": 1.0, "binormal": 0.0,
                                    "distance_m": 4.2e10, "speed_m_s": 2e3}])
    e = nbody.Encounter(number=1, body="venus", t_pe=-10900.0, t_pe_plan=-10900.001, rp=7.0e6, rp_plan=7.1e6,
                        vinf=4000.0, inclination=12.0, r_rel=np.array([7e6, 0, 0]), v_rel=np.array([0, 1e4, 0]),
                        hit=True, miss=500.0, converged=True, b_plane=9e6)
    # A TCM correction with zero burn - does not go into the report.
    tcm = nbody.Maneuver(kind="tcm", name={"key": "tcm", "n": 1, "body": "venus"}, t=-10895.0, ref="sun",
                         dv=np.array([0.0, 0.01, 0.0]), r_rel=np.array([1.1e11, 0, 0]), v_rel=np.array([0, 3.5e4, 0]),
                         mu_ref=1.327e20, dv_pc=None, leg=1, miss=0.1, converged=True,
                         components=[{"frame": "helio", "tangent": 0.01, "normal": 0.0, "binormal": 0.0}])
    return nbody.NbodyResult(maneuvers=[m, d, tcm], encounters=[e], uncorrected=[e], track=np.zeros((3, 4)),
                             converged=True, source="x", fingerprint="f", n_bodies=34, total_dv_pc=20.0,
                             departure_dv_pc=3010.0, include_departure_burn=False, elapsed=1.0)


def check_since_prev(plan, n_min=2):
    """Timeline: every maneuver except the first has the time since the previous maneuver (a column in
    HTML and a row in the text), equal to the difference of the instants."""
    from hermes.i18n.fmt import fmt_duration
    from hermes.report.html_report import render_html

    man = [ev for ev in plan.events if ev.dv is not None and ev.t is not None]
    assert len(man) >= n_min
    assert man[0].since_prev is None
    html, text = render_html(plan), plan_text(plan)
    for prev, ev in zip(man, man[1:]):
        assert ev.since_prev == (pytest.approx(ev.t - prev.t), prev.title.split(" (")[0])
        assert fmt_duration(ev.since_prev[0]) in html
        assert f"Od poprzedniego manewru ({ev.since_prev[1]})" in text


def sun_planet(system, name):
    """Sun + one planet on a circular 1 AU orbit (fast burn tests)."""
    sun, pla = system.body("Sun"), system.body(name)
    r = np.array([1.496e11, 0.0, 0.0])
    v = np.array([0.0, math.sqrt(sun.mu / 1.496e11), 0.0])
    bodies = [principia_cfg.PrincipiaBody("Sun", sun.mu, 0, math.pi / 2, None, 0.0, np.zeros(3), np.zeros(3)),
              principia_cfg.PrincipiaBody(name, pla.mu, 0, math.pi / 2, pla.reference_radius, pla.j2, r, v)]
    return principia_cfg.PrincipiaSystem(bodies, 0.0, system.source, f"test-{name}"), pla


def parking(s, pla, alt=200e3):
    rb, vb = s.bodies[1].r0, s.bodies[1].v0
    rp = pla.reference_radius + alt
    return rb + np.array([rp, 0, 0]), vb + np.array([0, math.sqrt(pla.mu / rp), 0]), rp


def short_mission(**changes):
    """Short mission for the slow tests: Earth → Venus → Mercury → Mercury, the last leg a 2:3 resonance
    (2 probe orbits per 3 Mercury orbits) with a DSM. Reference solution from a development script.
    Returns (udp, traj).

    The variant with a resonant leg without a DSM (flyby replanning and TCM instant selection) is checked by
    test_short_no_dsm."""
    from hermes.mission.config import MissionConfig
    from hermes.conic.model import Mga1dsm
    ref = json.loads((DATA / "merkury_2x_reference.json").read_text())
    cfg = MissionConfig.load(DATA / "merkury_2x.json")
    for k, v in changes.items():
        setattr(cfg, k, v)
    udp = Mga1dsm(cfg)
    return udp, udp.trajectory(ref["x"])


def earth_full(system):
    """Sun + Earth with the full geopotential from the Principia file (fast escape tests)."""
    return planet_full(system, "Earth")


def planet_full(system, name):
    """Sun + one planet on a circular 1 AU orbit with the planet's full geopotential and rotation from the
    Principia file."""
    from dataclasses import replace as dc_replace
    s, _ = sun_planet(system, name)
    real = system.body(name)
    s.bodies[1] = dc_replace(s.bodies[1], axis_ra=real.axis_ra, axis_dec=real.axis_dec,
                             geopotential=real.geopotential, reference_angle=real.reference_angle,
                             angular_frequency=real.angular_frequency, reference_instant=real.reference_instant)
    return s


def fake_resume_result(system):
    from hermes.game import ksp_state
    res = fake_result()
    res.maneuvers = [m for m in res.maneuvers if m.kind != "escape"]
    res.maneuvers[0].kind, res.maneuvers[0].name = "tcm", {"key": "tcm_now"}
    t = res.maneuvers[0].t - 0.1
    ms = ksp_state.MeasuredState(t=t, ut=nbody.tt_to_ut(t, system), ref="sun", r=np.array([1.4e11, 0, 1e9]),
                                 v=np.array([0, 3e4, 100.0]), mass=900.0, launch_ut=nbody.tt_to_ut(t - 10, system),
                                 vessel="Mariner", source="krpc", calib_deg=2e-6,
                                 checks=[ksp_state.BodyCheck("Moon", 1.5e11, 25000.0, 0.01),
                                         ksp_state.BodyCheck("Venus", 5e10, 30.0, 0.001),
                                         ksp_state.BodyCheck("Io", 6e11, 1.0, 0.001)],
                                 rotations=[ksp_state.RotationCheck("Earth", 0.25, 60.0, 1.5)])
    res.method = "resume"
    res.game_epoch = system.game_epoch
    res.resumed_from = {"state": ms.to_dict(), "phase": "cruise", "tcm_delay_h": 1.0, "warm": True,
                        "uncorrected": {"target": {"kind": "flyby", "n": 1, "body": "venus"}, "miss": 1.234e6}}
    return res


def cruise_correction(base, t0, system):
    """Correction measured after escape at t0 [MJD2000 TT], made from ``base``: maneuvers, encounters and
    path after t0 (as resume_nbody returns in the cruise phase)."""
    import dataclasses
    from hermes.game import ksp_state
    ms = ksp_state.MeasuredState(t=t0, ut=nbody.tt_to_ut(t0, system), ref="sun", r=np.array([1.4e11, 0, 1e9]),
                                 v=np.array([0, 3e4, 100.0]), source="krpc")
    return dataclasses.replace(
        base, maneuvers=[m for m in base.maneuvers if m.t > t0], encounters=[e for e in base.encounters if e.t_pe > t0],
        track=base.track[base.track[:, 0] >= t0], method="resume", game_epoch=system.game_epoch,
        resumed_from={"state": ms.to_dict(), "phase": "cruise", "tcm_delay_h": 1.0, "warm": True, "uncorrected": None})
