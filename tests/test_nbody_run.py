"""Whole-mission n-body recomputation (hermes.nbody.run), compared with the golden results (tests/golden/nbody).

Tests marked ``slow`` (Solar System motion since 1950, full mission recomputation) take minutes:
``pytest -m slow``, in parallel ``pytest -m slow -n auto`` (pytest-xdist). They share the body-state table
through ``nbody_cache_dir`` (tests/conftest.py).
"""

import json

import pytest

from golden import check_nbody, check_nbody_flight
from reference import DATA
from nbody_cases import short_mission

from hermes import nbody
from hermes.principia import config as principia_cfg


@pytest.mark.slow
def test_short_corrected(nbody_cache_dir):
    """Short mission (2:3 resonance): without correction Venus is missed, after correction all targets
    are hit, delta-v close to the patched-conics model."""
    udp, traj = short_mission()
    assert [leg.resonance for leg in traj.legs] == [None, None, (2, 3)] and traj.legs[2].resonance_ok
    res = nbody.run_nbody(udp, traj, principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir,
                          method="sequential")
    # Without correction the probe clearly misses Venus.
    first = res.uncorrected[0]
    assert first.body == "venus" and first.miss > 100e3
    # After correction all targets are hit.
    assert res.converged and res.geopotential == "principia"
    for e in res.encounters:
        assert e.miss < 1000.0
        assert abs(e.rp - e.rp_plan) < 5e3
        assert abs(e.t_pe - e.t_pe_plan) * 86400 < 5.0
    assert [e.body for e in res.encounters] == udp.names[1:]
    assert [m.kind for m in res.maneuvers] == ["escape", "dsm", "dsm", "dsm", "arrival"]
    # Delta-v with corrections close to the patched-conics objective.
    assert res.total_dv == pytest.approx(res.total_dv_pc, rel=0.25)
    check_nbody("short_sequential", res)


# (nodes, variables) of the multiple-shooting problem of Merkury 1969: no cruise nodes (no planet with fast moons).
MERKURY_1969_PROBLEM = (21, 160)


@pytest.mark.slow
def test_merkury_1969_multiple_shooting(nbody_cache_dir):
    """Multiple-shooting optimization gives a continuous flight with delta-v no larger than the sequential one; the
    flight compared with the golden file within tolerances (``check_nbody_flight``), the problem size exactly."""
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm

    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    traj = udp.trajectory(ref["x"])
    res = nbody.run_nbody(udp, traj, principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir,
                          method="multiple_shooting")
    assert res.converged
    assert res.optimization is not None
    assert res.total_dv <= res.dv_sequential + 1e-6
    for e in res.encounters:
        assert e.miss < 1000.0
    back = nbody.NbodyResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.method == res.method and back.optimization == res.optimization
    check_nbody_flight("merkury_1969_multiple_shooting", res)
    # Performance guard: the size of the multiple-shooting problem. Counted, not timed; a change either way (e.g.
    # more cruise nodes) is a deliberate update of these numbers.
    size = (res.optimization["nodes"], res.optimization["variables"])
    assert size == MERKURY_1969_PROBLEM, f"multiple-shooting problem of Merkury 1969: (nodes, variables) = {size}"
    # Every step from the subproblem in the null space of the junctions (the one over all variables is 8-10 times
    # slower and only takes over when that one fails), but for the first one: the sequential flight fails on this plan
    # (test_merkury_1969_principia), so the optimization starts from the conic plan, 710 000 km off continuity, where
    # the explicit constraints have no solution inside the first box.
    assert res.optimization["full_subproblems"] <= 1


# Place of DSM 2 of Merkury 1969 on leg 2 (Venus -> Mercury) as a fraction of the leg: the index in x of the reference
# solution, and a value with which the leg-by-leg flight hits every target.
MERKURY_1969_DSM2, MERKURY_1969_DSM2_EARLY = 8, 0.17


@pytest.mark.slow
@pytest.mark.parametrize("dsm2, method", [(None, "multiple_shooting"), (MERKURY_1969_DSM2_EARLY, "sequential")])
def test_merkury_1969_principia(nbody_cache_dir, dsm2, method):
    """Merkury 1969 in the Principia flight model, leg-by-leg shooting asked for: every target is hit close to the
    conic Δv.

    In the reference solution DSM 2 lies 362° before Mercury. Near a whole revolution a burn hardly moves the arrival
    point sideways, so the cheapest one from the state after the Venus flyby costs over 5 km/s; leg-by-leg shooting
    misses there and multiple shooting from the conic plan takes over. With DSM 2 earlier on the leg the leg-by-leg
    flight converges by itself."""
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm

    x = json.loads((DATA / "merkury_1969_reference.json").read_text())["x"]
    if dsm2 is not None:
        x[MERKURY_1969_DSM2] = dsm2
    udp = Mga1dsm(MissionConfig.load(presets_dir() / "01_merkury_1969.json"))
    res = nbody.run_nbody(udp, udp.trajectory(x), principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir,
                          method="sequential")
    assert res.converged and res.geopotential == "principia"
    assert res.method == method
    assert [e.body for e in res.encounters] == udp.names[1:]
    for e in res.encounters:
        assert e.miss < 1000.0
    assert res.total_dv == pytest.approx(res.total_dv_pc, rel=0.1)


@pytest.mark.slow
def test_short_finite_burns(nbody_cache_dir):
    """Finite burns (default probe and escape stage), short mission: all targets hit,
    mass decreases, delta-v no smaller than with impulsive burns (gravity losses)."""
    udp, traj = short_mission(nbody_burns="finite")
    res = nbody.run_nbody(udp, traj, principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir,
                          method="sequential")
    assert res.converged and res.burns == "finite"
    finite = [m for m in res.maneuvers if m.finite]
    assert len(finite) == len(res.maneuvers)
    masses = [m.mass_after for m in finite if m.kind != "escape"]
    assert all(b < a for a, b in zip(masses, masses[1:]))
    assert all(m.dv_norm >= m.dv_impulse - 1.0 for m in finite if m.kind in ("escape", "arrival"))
    check_nbody("short_finite_burns", res)


@pytest.mark.slow
def test_short_no_dsm(nbody_cache_dir):
    """A 2:3 resonant leg without a DSM: the Mercury flyby replanned with the arrival v∞ from the n-body run, the
    TCM moved to where it is cheap - all targets hit, delta-v close to the patched-conics model (previously
    TCM about 1.6 km/s and delta-v about 3 times larger)."""
    from hermes.mission.config import MissionConfig
    from hermes.conic.model import Mga1dsm
    ref = json.loads((DATA / "merkury_2x_bez_dsm_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(DATA / "merkury_2x_bez_dsm.json"))
    traj = udp.trajectory(ref["x"])
    assert not traj.legs[2].dsm and traj.legs[2].resonance == (2, 3)
    msgs = []
    res = nbody.run_nbody(udp, traj, principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir,
                          method="sequential", on_message=msgs.append)
    assert res.converged and res.method == "sequential"
    assert [m.kind for m in res.maneuvers] == ["escape", "dsm", "dsm", "pe_burn", "tcm", "arrival"]
    tcm = res.maneuvers[4]
    assert tcm.dv_norm < 10.0
    assert any("przeplanowany pod odcinek bez DSM" in m for m in msgs)
    for e in res.encounters:
        assert e.miss < 1000.0
    assert res.encounters[1].rp > 2440e3 + 10e3                  # flyby above Mercury's surface
    assert res.total_dv == pytest.approx(res.total_dv_pc, rel=0.05)
    check_nbody("short_no_dsm", res)


@pytest.mark.slow
def test_plan_start_hermes_one(nbody_cache_dir, monkeypatch):
    """Hermes One v12 (Earth → Venus → 4 x Mercury, finite burns, conic 2317 m/s): its DSMs stand k x 180° from their
    targets, so sequential shooting cannot steer them and ends tens of km/s above the conic Δv; multiple shooting
    started from that flight stopped at its iteration limit at 9512 m/s (0.49.0). Started from the conic plan (plan
    start, ``multishoot.plan_flight``) it converges near the conic Δv."""
    from hermes.mission.config import MissionConfig
    from hermes.conic.model import Mga1dsm
    from hermes.nbody import cache

    # The conic model's Principia ephemerides: computed by Hermes' port next to the body table, in this process.
    monkeypatch.setattr(cache, "default_cache_dir", lambda: nbody_cache_dir)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)
    data = json.loads((DATA / "hermes_one_v12.json").read_text(encoding="utf-8"))
    cfg = MissionConfig.from_dict(data["config"])
    cfg.include_departure_burn = data["departure_burn"]
    assert cfg.ephemeris == "principia" and cfg.nbody_burns == "finite"
    udp = Mga1dsm(cfg, principia_cfg.bundled_dir())
    udp.prepare_ephemerides()
    traj = udp.trajectory(data["x"])
    msgs = []
    res = nbody.run_nbody(udp, traj, principia_cfg.bundled_dir(), cache_dir=nbody_cache_dir, on_message=msgs.append)
    print(f"conic {traj.total_dv:.1f} m/s, sequential {res.dv_sequential:.1f} m/s, result {res.total_dv:.1f} m/s, "
          f"converged {res.converged}, method {res.method}, {res.elapsed:.0f} s")
    assert res.converged
    assert res.total_dv < 1.10 * traj.total_dv
