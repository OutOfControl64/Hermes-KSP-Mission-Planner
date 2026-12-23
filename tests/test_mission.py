"""Mission configuration (hermes.mission.config): saving, validation, conversion of older files."""

import json

import pytest

from reference import merkury_1969

from hermes.mission import mission_store
from hermes.mission.config import Leg, MissionConfig, OptimizerSettings, list_presets


def test_config_roundtrip(tmp_path):
    cfg = merkury_1969()
    cfg.optimizer.rounds = 7
    cfg.save(tmp_path / "m.json")
    loaded = MissionConfig.load(tmp_path / "m.json")
    assert loaded == cfg


def test_presets_valid():
    presets = list_presets()
    assert len(presets) >= 5
    for name, path in presets:
        assert MissionConfig.load(path).validate() == [], name


@pytest.mark.parametrize("change, fragment", [
    (dict(legs=[], target="earth"), "co najmniej dwa"),
    (dict(legs=[Leg("earth", [100, 50])]), "0 < min < max"),
    (dict(launch_window=["2030-12-01T00:00:00", "2030-01-01T00:00:00"]), "przed końcową"),
    (dict(ephemeris="de440", launch_window=["2149-01-01T00:00:00", "2149-06-01T00:00:00"]), "1850-2149"),
    (dict(target_e=1.2), "mimośród"),
    (dict(target_inclination_deg=181.0), "inklinacja"),
    (dict(rcs_enabled=True, rcs_thrust_n=0.0), "RCS: ciąg i Isp"),
    (dict(rcs_enabled=True, rcs_total_dv_ms=-1.0), "nie mogą być ujemne"),
    (dict(rcs_enabled=True, rcs_maneuvers=["tcm", "foo"]), "nieznane rodzaje manewrów: foo"),
    (dict(min_tcm_dv_ms=-0.1), "korekta TCM nie może być ujemna"),
    (dict(legs=[Leg("earth", [100, 400]), Leg("venus", [100, 400], resonance=[3, 2, 10.0])], target="venus",
          max_revs=2), "rezonans 3:2 wymaga co najmniej 3 obrotów"),
    # n Uranus revolutions: centuries of flight (and of body motion since 1950 to compute).
    (dict(legs=[Leg("earth", [100, 4000]), Leg("uranus", [1240, 1370], resonance=[1, 2, 10.0])], target="uranus",
          max_revs=1), "longer than the 50,000 day limit"),
    (dict(optimizer=OptimizerSettings(sade_xtol=0.0)), "sade tolerances must be positive"),
])
def test_validation_errors(change, fragment):
    cfg = MissionConfig(**change)
    assert any(fragment in e for e in cfg.validate())


def test_with_nbody_settings():
    from dataclasses import fields
    from hermes.mission.config import NBODY_FIELDS
    # All n-body settings are carried over from the form.
    names = {f.name for f in fields(MissionConfig)}
    expected = {n for n in names if n.startswith(("nbody_", "rcs_", "engine_", "escape_", "spacecraft_"))
                or n in ("tcm_delay_days", "min_tcm_dv_ms", "max_tcm_skip_increase_ms", "target_inclination_deg",
                                 "departure_min_inclination_deg")}
    assert set(NBODY_FIELDS) == expected
    run, form = merkury_1969(), MissionConfig(name="inna", nbody_method="multiple_shooting", nbody_stall_dv=9.0)
    cfg = run.with_nbody_settings(form)
    assert cfg.name == run.name and cfg.sequence == run.sequence
    assert cfg.nbody_method == "multiple_shooting" and cfg.nbody_stall_dv == 9.0


def test_old_leg_lists_converted(tmp_path):
    """Configurations from before version 0.4.0 (parallel lists sequence, tof_bounds, dsm_legs, powered_flybys,
    free_flybys, resonances) are read as legs with the same meaning, also from format 2 mission files."""
    old = {"name": "stara", "sequence": ["earth", "venus", "venus", "mercury"],
           "tof_bounds": [[100, 400], [200, 250], [80, 300]], "dsm_legs": [True, False, True],
           "powered_flybys": [True, True], "free_flybys": [True, False], "resonances": [None, [1, 1, 10.0], None]}
    cfg = MissionConfig.from_dict(old)
    assert cfg.sequence == old["sequence"] and cfg.target == "mercury"
    assert cfg.legs == [Leg("earth", [100, 400], True, False),
                        Leg("venus", [200, 250], False, False, [1, 1, 10.0]),   # free flyby (no DSM after it)
                        Leg("venus", [80, 300], True, True)]                    # powered flyby with DSM
    assert cfg.validate() == [] and MissionConfig.from_dict(cfg.to_dict()) == cfg
    # Missing lists: DSM on every leg, no burn at Pe; a leg without DSM keeps the burn at Pe (not free).
    bare = MissionConfig.from_dict({k: old[k] for k in ("sequence", "tof_bounds")})
    assert [(leg.dsm, leg.pe_burn, leg.resonance) for leg in bare.legs] == [(True, False, None)] * 3
    no_dsm = MissionConfig.from_dict({**{k: old[k] for k in ("sequence", "tof_bounds")}, "dsm_legs": [True, False, False]})
    assert [leg.pe_burn for leg in no_dsm.legs] == [False, True, True]
    # A format 2 mission file: read, and written back as format 3 with the legs.
    (tmp_path / "mission.json").write_text(json.dumps(
        {"format": 2, "current": "v1", "variants": [{"id": "v1", "name": "A", "config": old, "latest_run": None}]}),
        encoding="utf-8")
    mission = mission_store.read_mission(tmp_path)
    assert mission.config == cfg
    mission_store.write_mission(mission)
    data = json.loads((tmp_path / "mission.json").read_text(encoding="utf-8"))
    assert data["format"] == 3 and "sequence" not in data["variants"][0]["config"]
    assert data["variants"][0]["config"]["legs"][1] == {"body": "venus", "tof_days": [200, 250], "dsm": False,
                                                       "pe_burn": False, "resonance": [1, 1, 10.0]}


def test_rcs_escape_dropped_from_old_files():
    # Older files: RCS could also perform the escape; the option is gone, the file still loads.
    old = MissionConfig.from_dict({"rcs_enabled": True, "rcs_maneuvers": ["tcm", "escape", "dsm"]})
    assert old.rcs_maneuvers == ["tcm", "dsm"] and old.validate() == []


def test_removed_choices_converted_from_old_files(tmp_path):
    # Files before 0.51.0: the approximate JPL ephemerides load as DE440; the file is then saved with the current
    # values.
    data = {**MissionConfig().to_dict(), "ephemeris": "jpl_lp"}
    cfg = MissionConfig.from_dict(data)
    assert cfg.ephemeris == "de440" and cfg.validate() == []
    cfg.save(tmp_path / "m.json")
    saved = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert saved["ephemeris"] == "de440"
    assert MissionConfig().ephemeris == "principia"
    assert any("jpl_lp" in e for e in MissionConfig(ephemeris="jpl_lp").validate())


@pytest.mark.parametrize("center", ["sun", "mixed", "barycenter"])
def test_arc_centre_dropped_from_old_files(tmp_path, center):
    # Files before 0.52.0: the arc centre setting is dropped on load (no message) and not saved again.
    cfg = MissionConfig.from_dict({**MissionConfig().to_dict(), "conic_center": center})
    assert not hasattr(cfg, "conic_center") and cfg.validate() == []
    cfg.save(tmp_path / "m.json")
    assert "conic_center" not in json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))


def test_basin_hopping_settings_dropped_from_old_files(tmp_path):
    # Files before 0.49.0: the optimizer had basin hopping settings; they are dropped on load and save.
    data = {**MissionConfig().to_dict(), "optimizer": {"rounds": 7, "perturb_pct": 12.0, "mbh_stop": 8}}
    cfg = MissionConfig.from_dict(data)
    assert cfg.optimizer == OptimizerSettings(rounds=7)
    cfg.save(tmp_path / "m.json")
    saved = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["optimizer"]
    assert saved["rounds"] == 7 and "perturb_pct" not in saved and "mbh_stop" not in saved


def test_escape_mass_includes_spacecraft():
    # Older file: stage mass only - after loading, the mass at escape includes the probe.
    old = MissionConfig.from_dict({"spacecraft_mass_kg": 800.0, "escape_stage_mass_kg": 20000.0})
    assert old.escape_mass_kg == 20800.0
    assert MissionConfig.from_dict(old.to_dict()).escape_mass_kg == 20800.0
    bad = MissionConfig(nbody_burns="finite", include_departure_burn=False, spacecraft_mass_kg=5000.0,
                        escape_mass_kg=4000.0)
    assert any("Masa przy ucieczce" in e for e in bad.validate())
    assert not any("Masa przy ucieczce" in e for e in MissionConfig(nbody_burns="finite").validate())


def test_vinf_ratio_validation():
    cfg = merkury_1969()
    cfg.flyby_vinf_ratio_bounds = [1.1, 1.4]
    assert any("Zmiana v∞" in e for e in cfg.validate())


def test_target_inclination_setting():
    """Target orbit inclination: a negative setting (the default, also in older mission files) is the smallest one,
    as before; only for an orbit at the target."""
    cfg = MissionConfig()
    assert cfg.target_inclination_deg < 0 and cfg.target_inclination is None
    cfg.target_inclination_deg = 0.0
    assert cfg.target_inclination == 0.0 and not any("inklinacja" in e for e in cfg.validate())
    cfg.target_type = "flyby"
    assert cfg.target_inclination is None
    assert MissionConfig.from_dict({**MissionConfig().to_dict(), "target_inclination_deg": 82.5}).target_inclination \
        == 82.5
