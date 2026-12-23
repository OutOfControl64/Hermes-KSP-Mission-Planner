"""Open mission and its variants, without Qt: synchronisation with the form's configuration, saving, unique
names and variant operations. The main window is a view over it (hermes.gui.main_window)."""

import copy
from pathlib import Path

from hermes.mission import mission_store, run_store
from hermes.mission.config import MissionConfig, with_default_simulation


class MissionSession:
    def __init__(self, missions_root, mission=None):
        self.missions_root = Path(missions_root)
        # dir None - the mission is not saved yet.
        self.mission = mission or mission_store.Mission.single(MissionConfig())

    @property
    def dir(self):
        """Mission folder (with the mission file and results) or None if the mission is not saved yet."""
        return self.mission.dir

    @property
    def path(self):
        """Mission file (mission.json in the mission folder) or None if the mission is not saved yet."""
        return self.mission.dir / mission_store.MISSION_FILE if self.mission.dir else None

    def sync(self, cfg):
        """Config from the form into the current variant (in memory). The mission name is shared by
        all variants."""
        self.mission.variant().config = cfg
        for v in self.mission.variants:
            v.config.name = cfg.name

    def _write_if_saved(self):
        if self.mission.dir is not None:
            mission_store.write_mission(self.mission)

    def save_new(self):
        """Saves the mission in a new folder in the missions folder."""
        self.mission.dir = mission_store.new_mission_dir(self.missions_root, self.mission.config.name)
        mission_store.write_mission(self.mission)

    def save(self, cfg):
        """Saves the mission with the form's config; returns True if its folder was just created."""
        self.sync(cfg)
        if self.mission.dir is None:
            self.save_new()
            return True
        mission_store.write_mission(self.mission)
        return False

    def ensure_dir(self, cfg):
        """A new mission gets its folder on the first optimization (as on save); a variant not yet in the
        mission file is appended to it. Returns True if the folder was just created."""
        self.sync(cfg)
        if self.mission.dir is None:
            self.save_new()
            return True
        on_disk = mission_store.saved_mission(self.mission.dir)
        if on_disk is None or on_disk.variant(self.mission.current) is None:
            mission_store.write_mission(self.mission)
        return False

    def unique_name(self, name):
        """A name for which no mission folder exists yet (so mission results do not get mixed)."""
        candidate, k = name, 1
        while (self.missions_root / mission_store.mission_slug(candidate)).exists():
            k += 1
            candidate = f"{name} ({k})"
        return candidate

    @staticmethod
    def read(path, as_preset=False):
        """Mission from a mission file or its folder. A ready-made mission opens as a template: without a
        folder and results (the folder is created on the first save or optimization), with the default simulation
        settings (the files in hermes/presets keep their own: the tests and the benchmark load them directly)."""
        mission = mission_store.read_mission(path)
        if as_preset:
            mission.dir = None
            for v in mission.variants:
                v.config, v.latest_run = with_default_simulation(v.config), None
        return mission

    def rename(self, name):
        """New name of the mission (shared by all variants) in the same folder. In the mission file only the name
        changes: other unsaved changes stay unsaved. Returns True if it was written there."""
        saved = mission_store.saved_mission(self.mission.dir) if self.mission.dir else None
        for mission in filter(None, (self.mission, saved)):
            for v in mission.variants:
                v.config.name = name
        if saved is not None:
            mission_store.write_mission(saved)
        return saved is not None

    def renamed_copy(self, cfg, name):
        """"Save as": a copy of the mission (all variants) under a new name, without a folder and results."""
        self.sync(cfg)
        mission = copy.deepcopy(self.mission)
        mission.dir = None
        for v in mission.variants:
            v.config.name, v.latest_run = name, None
        return mission

    def latest_run(self):
        """Latest result of the current variant, or None."""
        return run_store.latest_run(self.mission.dir) if self.mission.dir else None

    # --- variants ------------------------------------------------------------------

    def can_select(self, vid):
        return vid != self.mission.current and self.mission.variant(vid) is not None

    def select_variant(self, cfg, vid):
        """Switches to a variant; the form settings stay in the previous one."""
        self.sync(cfg)
        self.mission.current = vid
        self._write_if_saved()

    def add_variant(self, cfg, name):
        """New variant with the form's settings, without results; becomes the current one."""
        self.sync(cfg)
        self.mission.add_variant(name, copy.deepcopy(cfg))
        self._write_if_saved()

    def rename_variant(self, cfg, name):
        self.mission.variant().name = name
        if self.mission.dir is not None:
            self.sync(cfg)
            mission_store.write_mission(self.mission)

    def variant_runs(self):
        """Saved results of the current variant."""
        return run_store.saved_runs(self.mission.dir, self.mission.current) if self.mission.dir else []

    def delete_variant(self):
        """Deletes the current variant with its results (never the last one); the first one becomes current."""
        if len(self.mission.variants) < 2:
            return
        v = self.mission.variant()
        if self.mission.dir is not None:
            run_store.delete_all_runs(self.mission.dir, v.id)
        self.mission.variants.remove(v)
        self.mission.current = self.mission.variants[0].id
        self._write_if_saved()

    # --- results and the last session ------------------------------------------------------

    def adopt_run(self, run_dir, data, form_config):
        """The result belongs to the mission in its folder: that mission becomes the open one and the result's
        variant the current one. form_config() - the form's config (synchronised before switching the variant
        of the same mission). Returns None if the result is not in a saved mission, otherwise whether the
        mission or variant changed (the form must then be reset)."""
        mission_dir = run_store.run_mission_dir(run_dir)
        if not (mission_dir / mission_store.MISSION_FILE).exists():
            return None
        changed = False
        if self.mission.dir != mission_dir:
            mission = mission_store.saved_mission(mission_dir)
            if mission is None:
                return None
            self.mission, changed = mission, True
        vid = run_store.run_variant(data)
        if vid != self.mission.current and self.mission.variant(vid) is not None:
            if not changed:
                self.sync(form_config())
            self.mission.current, changed = vid, True
            mission_store.write_mission(self.mission)
        return changed

    @staticmethod
    def restored(path, variant, cfg):
        """Mission of the last session: from the mission file (if it still reads) or a new one, with the
        variant then open and the form's unsaved config."""
        mission = None
        if path and Path(path).is_file():
            try:
                mission = mission_store.read_mission(path)
            except (OSError, ValueError, KeyError):
                mission = None
        if mission is None:
            mission = mission_store.Mission.single(cfg)
        if mission.variant(variant) is not None:
            mission.current = variant
        mission.variant().config = cfg      # unsaved changes from the form
        return mission
