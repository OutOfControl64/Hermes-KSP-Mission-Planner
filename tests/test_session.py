"""MissionSession (hermes.mission.session): the open mission and its variants, without the window."""

import copy

from hermes.mission import mission_store
from hermes.mission.config import MissionConfig, presets_dir, with_default_simulation
from hermes.mission.session import MissionSession


def _config(name="Test"):
    cfg = MissionConfig.load(presets_dir() / "01_merkury_1969.json")
    cfg.name = name
    return cfg


def test_save_and_unique_name(tmp_path):
    s = MissionSession(tmp_path)
    assert s.dir is None and s.path is None
    assert s.save(_config("Misja")) is True                 # the first save creates the folder
    assert s.path == s.dir / mission_store.MISSION_FILE and s.path.exists()
    assert s.save(_config("Misja")) is False
    assert s.unique_name("Misja") == "Misja (2)" and s.unique_name("Inna") == "Inna"
    assert s.ensure_dir(_config("Misja")) is False


def test_variants(tmp_path):
    s = MissionSession(tmp_path)
    s.save(_config())
    cfg = _config()
    s.add_variant(cfg, "Drugi")
    assert [v.name for v in s.mission.variants][1:] == ["Drugi"]
    assert s.mission.current == "v2" and s.mission.config is not cfg
    assert mission_store.saved_mission(s.dir).current == "v2"
    other = _config("Nowa nazwa")                           # the mission name is shared by the variants
    s.rename_variant(other, "Zmieniony")
    assert s.mission.variant().name == "Zmieniony"
    assert all(v.config.name == "Nowa nazwa" for v in s.mission.variants)
    assert not s.can_select("v2") and s.can_select("v1") and not s.can_select("v9")
    s.select_variant(copy.deepcopy(s.mission.config), "v1")
    assert mission_store.saved_mission(s.dir).current == "v1"
    s.delete_variant()
    assert [v.id for v in s.mission.variants] == ["v2"] and s.mission.current == "v2"
    s.delete_variant()                                      # the last variant stays
    assert len(s.mission.variants) == 1


def test_preset_and_renamed_copy(tmp_path):
    s = MissionSession(tmp_path)
    s.save(_config())
    s.mission.variant().latest_run = "2026-01-01_00-00-00"
    preset = MissionSession.read(s.dir, as_preset=True)
    assert preset.dir is None and all(v.latest_run is None for v in preset.variants)
    # A template gets the default simulation settings, opened normally it keeps its own.
    assert preset.config == with_default_simulation(_config()) != _config() == MissionSession.read(s.dir).config
    copy_ = s.renamed_copy(_config(), "Kopia")
    assert copy_.dir is None and copy_.config.name == "Kopia" and copy_.variant().latest_run is None
    assert s.mission.config.name == "Test"                  # the open mission does not change


def test_restored(tmp_path):
    s = MissionSession(tmp_path)
    s.save(_config())
    s.add_variant(_config(), "Drugi")
    unsaved = _config("Niezapisana zmiana")
    mission = MissionSession.restored(str(s.path), "v1", unsaved)
    assert mission.current == "v1" and mission.config is unsaved and mission.dir == s.dir
    fresh = MissionSession.restored(str(tmp_path / "brak.json"), "v1", unsaved)
    assert fresh.dir is None and fresh.config is unsaved
