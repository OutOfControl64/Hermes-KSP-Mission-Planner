"""Saving missions, variants and results (hermes.mission.mission_store, run_store, nbody_store, hermes.report.outputs)."""

import json

import numpy as np
import pytest

from reference import REFERENCE, REFERENCE_DV, merkury_1969, powered_merkury

from hermes.report import outputs
from hermes.mission import mission_store, run_store
from hermes.conic.model import Mga1dsm


def test_storage(tmp_path):
    udp = Mga1dsm(merkury_1969())
    x = REFERENCE["x"]
    run_a = outputs.save_run(tmp_path, udp, x)
    assert run_a.parent == tmp_path / "runs" and run_store.latest_run(tmp_path) == run_a
    names = {p.name for p in run_a.iterdir()}
    assert set(run_store.RUN_FILES.values()) <= names
    assert {n for n in names if n.startswith("flyby_")} == {
        "flyby_1_venus.png", "flyby_2_mercury.png", "flyby_3_mercury.png", "flyby_4_mercury.png"}
    data, cfg = run_store.load_result(run_a)
    assert data["format"] == 3 and data["x"] == x and cfg == udp.config
    # The first run of a new mission creates its file: config and latest result, no other files.
    mission = json.loads((tmp_path / "mission.json").read_text(encoding="utf-8"))
    assert mission == {"format": 3, "current": "v1", "variants": [
        {"id": "v1", "name": "Podstawowy", "config": udp.config.to_dict(), "latest_run": run_a.name}]}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mission.json", "runs"]
    read = mission_store.read_mission(tmp_path)
    assert read.dir == tmp_path and read.config == udp.config and data["variant"] == "v1"

    udp.config.include_departure_burn = True
    burn = Mga1dsm(udp.config)
    run_b = outputs.save_run(tmp_path, burn, x, loaded_from=run_a)
    assert run_b.name.endswith("_with_burn_loaded")
    assert run_store.latest_run(tmp_path) == run_b

    # Starting point: the same mode first.
    start_dir, x0 = run_store.load_start_point(tmp_path, burn)
    assert start_dir == run_b
    udp.config.include_departure_burn = False
    start_dir, x0 = run_store.load_start_point(tmp_path, Mga1dsm(udp.config))
    assert start_dir == run_a
    assert np.allclose(x0, x)

    # Saving a mission does not touch the latest-result marker; old files (without "format") are rejected.
    mission_store.write_mission(mission_store.Mission.single(merkury_1969(), tmp_path))
    assert run_store.latest_run(tmp_path) == run_b
    (run_a / "result.json").write_text(json.dumps({"x": x}), encoding="utf-8")
    with pytest.raises(mission_store.FormatError):
        run_store.load_result(run_a)
    assert [r for r, _ in run_store.saved_runs(tmp_path)] == [run_b]


def _bare_run(root, name, variant, created=None, number=None):
    """A result folder with a minimal result.json (without the rendered files)."""
    run = {} if created is None else {"created": created}
    if number is not None:
        run["number"] = number
    run_dir = root / "runs" / name
    run_dir.mkdir(parents=True)
    (run_dir / run_store.RUN_FILES["result"]).write_text(
        json.dumps({"format": 3, "variant": variant, "run": run}), encoding="utf-8")
    return run_dir


def test_run_numbers(tmp_path):
    """Results get a number within their variant: older results without one, by their dates (from the file,
    else from the folder name), after the highest existing one; new results and copies continue the series."""
    a = _bare_run(tmp_path, "2026-01-02_10-00-00", "v1", "2026-01-02T10:00:00")
    b = _bare_run(tmp_path, "2026-01-01_09-00-00_with_burn", "v1")          # no date in the file: the folder's
    c = _bare_run(tmp_path, "2026-01-03_08-00-00", "v2", "2026-01-03T08:00:00")
    d = _bare_run(tmp_path, "2026-01-04_08-00-00", "v1", "2026-01-04T08:00:00", number=7)
    top = run_store.assign_run_numbers(run_store.saved_runs(tmp_path))
    assert top == {"v1": 9, "v2": 1}
    numbers = {p: run_store.run_number(run_store.read_result(p)) for p in (a, b, c, d)}
    assert numbers == {b: 8, a: 9, c: 1, d: 7}
    assert run_store.assign_run_numbers(run_store.saved_runs(tmp_path)) == top      # nothing changes the second time
    assert run_store.next_run_number(tmp_path, "v1") == 10 and run_store.next_run_number(tmp_path, "v3") == 1
    copy = run_store.copy_run(c)
    assert run_store.run_number(run_store.read_result(copy)) == 2 and run_store.copied_from(run_store.read_result(copy)) == c.name
    # A mission whose results all come from older versions: numbered from 1 in the order of the dates.
    root = tmp_path / "old"
    late = _bare_run(root, "2026-02-02_00-00-00", "v1")
    early = _bare_run(root, "2026-02-01_00-00-00", "v1")
    run_store.assign_run_numbers(run_store.saved_runs(root))
    assert [run_store.run_number(run_store.read_result(p)) for p in (early, late)] == [1, 2]
    assert run_store.run_label("Base", 3) == "Base - 3"


def test_progress_conic_points_and_phases(tmp_path):
    """progress.json: conic points (units, Δv, time) and phase marks survive a save of another chart, the last
    point's time is the computation time; the time-based points of older runs are kept and still give it (those of
    versions 0.32-0.48, (round, Δv, time), load as (time, Δv) without those of round 0, the random population,
    unless there are no others)."""
    run_store.save_progress(tmp_path, "conic_units", [(1, 9000.0, 1.5), (7, 8000.0, 4.0)])
    run_store.save_progress(tmp_path, "conic_unit_phases", [(6, run_store.CONIC_PHASE_HOPS),
                                                            (7, run_store.CONIC_PHASE_POLISHING)])
    run_store.save_progress(tmp_path, "nbody", [(0, 5000.0)])
    saved = run_store.load_progress(tmp_path)
    assert saved["conic_units"] == [(1.0, 9000.0, 1.5), (7.0, 8000.0, 4.0)] and saved["nbody"] == [(0.0, 5000.0)]
    assert saved["conic_unit_phases"] == [(6.0, 1.0), (7.0, 2.0)] and saved["conic"] == []
    assert run_store.conic_elapsed(tmp_path) == 4.0

    def old(points):
        (tmp_path / run_store.PROGRESS_FILE).write_text(json.dumps({"format": 3, "conic": points}), encoding="utf-8")
        return run_store.load_progress(tmp_path)

    loaded = old([[1.5, 9000.0], [40.0, 8000.0]])
    assert loaded["conic"] == [(1.5, 9000.0), (40.0, 8000.0)] and loaded["conic_units"] == []
    assert run_store.conic_elapsed(tmp_path) == 40.0
    run_store.save_progress(tmp_path, "nbody", [(0, 5000.0)])    # a recalculation keeps the old points
    assert run_store.load_progress(tmp_path)["conic"] == [(1.5, 9000.0), (40.0, 8000.0)]
    loaded = old([[0.0, 1e7, 0.4], [0.5, 9000.0, 1.0], [1.0, 8000.0, 125.0]])
    assert loaded["conic"] == [(1.0, 9000.0), (125.0, 8000.0)] and loaded["conic_phases"] == []
    assert run_store.conic_elapsed(tmp_path) == 125.0
    assert old([[0.0, 1e7, 0.4], [0.0, 1e6, 0.9]])["conic"] == [(0.4, 1e7), (0.9, 1e6)]
    (tmp_path / run_store.PROGRESS_FILE).unlink()
    assert run_store.conic_elapsed(tmp_path) is None


def test_conic_units_counter():
    """ConicUnits: units of the earlier phases plus done; growth and a stop counted by what was completed, the "end"
    report belongs to polishing, an earlier phase begins a new count."""
    from hermes.conic.optimize import Progress
    units = run_store.ConicUnits()
    xs = [units(Progress(phase, 0.0, 1.0, done, 9)) for phase, done in
          [("search", 0), ("search", 3), ("search", 2), ("growth", 1), ("growth", 2), ("hops", 0), ("hops", 5),
           ("polishing", 1), ("end", 2), ("search", 1)]]
    assert xs == [0, 3, 3, 4, 5, 5, 10, 11, 12, 1]


def test_storage_delete_runs(tmp_path):
    udp = Mga1dsm(merkury_1969())
    mission = tmp_path / "m"
    runs = [outputs.save_run(mission, udp, REFERENCE["x"]) for _ in range(3)]
    assert run_store.latest_run(mission) == runs[-1]
    run_store.delete_run(runs[0])                        # not the latest: marker unchanged
    assert run_store.latest_run(mission) == runs[-1]
    run_store.delete_run(runs[-1])                       # the latest: marker reverts to the previous one
    assert run_store.latest_run(mission) == runs[1]
    assert run_store.delete_all_runs(mission) == 1
    assert run_store.latest_run(mission) is None and run_store.saved_runs(mission) == []
    assert run_store.load_start_point(mission, udp) == (None, None)


def test_storage_variants(tmp_path):
    """Mission variants: each has its own config, its own results and its own latest result."""
    base = merkury_1969()
    mission = mission_store.Mission.single(base, tmp_path)
    mission_store.write_mission(mission)
    run_a = outputs.save_run(tmp_path, Mga1dsm(base), REFERENCE["x"])       # current variant: v1
    other = merkury_1969()
    other.include_departure_burn = True
    v2 = mission.add_variant("Z impulsem", other)
    assert v2.id == "v2" and mission.current == "v2"
    mission_store.write_mission(mission)
    assert mission_store.current_variant(tmp_path) == "v2"
    assert run_store.latest_run(tmp_path) is None                             # v2 not computed yet
    run_b = outputs.save_run(tmp_path, Mga1dsm(other), REFERENCE["x"])
    assert run_store.read_result(run_b)["variant"] == "v2"
    assert run_store.latest_run(tmp_path, "v1") == run_a and run_store.latest_run(tmp_path, "v2") == run_b
    assert [r for r, _ in run_store.saved_runs(tmp_path, "v1")] == [run_a]
    assert len(run_store.saved_runs(tmp_path)) == 2
    # Saving a mission from memory does not roll back latest-result markers written during optimization.
    stale = mission_store.Mission.from_dict(mission.to_dict(), tmp_path)
    for v in stale.variants:
        v.latest_run = None
    mission_store.write_mission(stale)
    assert run_store.latest_run(tmp_path, "v2") == run_b
    read = mission_store.read_mission(tmp_path)
    assert [v.name for v in read.variants] == ["Podstawowy", "Z impulsem"] and read.config == other
    # Starting point from the same variant; deleting one variant's results does not touch the other's.
    assert run_store.load_start_point(tmp_path, Mga1dsm(base), "v1")[0] == run_a
    # A new variant without its own results starts from scratch (not from other variants' results).
    mission.add_variant("Nowy", merkury_1969())
    mission_store.write_mission(mission)
    assert run_store.load_start_point(tmp_path, Mga1dsm(base), "v3") == (None, None)
    assert run_store.delete_all_runs(tmp_path, "v2") == 1
    assert run_store.latest_run(tmp_path, "v1") == run_a and run_store.latest_run(tmp_path, "v2") is None
    # A ready-made mission (config only) opens as single-variant, without a folder.
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps(base.to_dict()), encoding="utf-8")
    m = mission_store.read_mission(preset)
    assert m.dir is None and m.config == base and len(m.variants) == 1


def test_start_point_adapts_to_powered_flybys(tmp_path):
    udp_plain = Mga1dsm(merkury_1969())
    outputs.save_run(tmp_path, udp_plain, REFERENCE["x"])
    udp = Mga1dsm(powered_merkury())
    _, x0 = run_store.load_start_point(tmp_path, udp)
    assert len(x0) == udp.base_dim + 4 and udp.fitness(x0)[0] == pytest.approx(REFERENCE_DV, rel=1e-9)
    # And conversely: a result with the option as the start for a mission without it.
    x = list(x0)
    x[udp.base_dim] = 1.1
    outputs.save_run(tmp_path, udp, x)
    _, x1 = run_store.load_start_point(tmp_path, udp_plain)
    assert len(x1) == udp_plain.base_dim


def test_correction_entries(tmp_path):
    """Measurement time and scope from the file, computation time from ``created`` or the file time."""
    from datetime import datetime
    from hermes.mission import nbody_store
    from hermes.mission.run_store import CORRECTION_PREFIX
    (tmp_path / f"{CORRECTION_PREFIX}1977-09-10_02-42-36_next.json").write_text(json.dumps(
        {"resumed_from": {"state": {"t": -8000.5}}, "created": "2026-10-15T21:25:34"}), encoding="utf-8")
    (tmp_path / f"{CORRECTION_PREFIX}1979-01-28_03-59-03.json").write_text("{}", encoding="utf-8")
    first, second = nbody_store.correction_entries(tmp_path)
    assert first.date == "1977-09-10 02:42:36" and first.next_only and first.t_measured == -8000.5
    assert first.created == datetime(2026, 10, 15, 21, 25, 34)
    assert not second.next_only and second.t_measured is None and second.created is not None


def test_correction_entries_time_zone(tmp_path):
    """A ``created`` with a time zone (a hand-edited file) sorts with those without one."""
    from datetime import datetime
    from hermes.mission import nbody_store
    from hermes.mission.run_store import CORRECTION_PREFIX
    for day, created in (("01", "2026-05-02T10:00:00"), ("02", "2026-05-01T10:00:00+02:00")):
        (tmp_path / f"{CORRECTION_PREFIX}2000-01-{day}_00-00-00.json").write_text(
            json.dumps({"created": created}), encoding="utf-8")
    first, second = nbody_store.correction_entries(tmp_path)
    assert (first.number, second.number) == (2, 1) and second.created == datetime(2026, 5, 1, 10)


def test_correction_numbers(tmp_path):
    """Corrections are numbered in the order they were computed, whatever their measurement: equal computation times by
    the file name, a file without the time by its modification time. An unreadable file gives only what its name says,
    a readable one its first manoeuvre and that one's Δv."""
    import os
    from datetime import datetime
    from hermes.mission import nbody_store
    from hermes.report.labels import correction_text

    def write(name, **data):
        path = tmp_path / f"correction_{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    dsm = {"key": "dsm", "n": 1, "leg": 2, "from": "venus", "to": "venus"}
    names = ["2000-01-01_00-00-00", "2000-01-02_00-00-00_next", "2000-01-03_00-00-00", "2000-01-04_00-00-00"]
    paths = [write(names[0], created="2026-05-01T10:00:00", maneuvers=[{"name": dsm, "dv": [3.0, 0.0, 4.0]}]),
             write(names[1], created="2026-04-01T10:00:00"), write(names[2], created="2026-04-01T10:00:00"),
             tmp_path / f"correction_{names[3]}.json"]
    paths[3].write_text("{ not json", encoding="utf-8")
    when = datetime(2026, 4, 15).timestamp()
    os.utime(paths[3], (when, when))
    entries = nbody_store.correction_entries(tmp_path)
    assert [entry.path for entry in entries] == paths and [entry.number for entry in entries] == [4, 1, 2, 3]
    assert entries[0].maneuver == dsm and entries[0].dv == 5.0 and entries[0].t_measured is None
    assert correction_text(entries[0]).startswith("#4 · DSM 1 (") and "→" not in correction_text(entries[0])
    assert entries[3].maneuver is None and entries[3].dv is None and correction_text(entries[3]) == "#3 · —"
    # The next correction gets the next number, the others keep theirs.
    write("1999-01-01_00-00-00", created="2026-06-01T10:00:00")
    assert [entry.number for entry in nbody_store.correction_entries(tmp_path)] == [5, 4, 1, 2, 3]
