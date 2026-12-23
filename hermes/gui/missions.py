"""Mission and variant operations of the main window: new, open, load, save, copy, the variants, the unsaved-changes
state and the mission restored at the start. ``MissionSession`` is the Qt-free model under it; the window shows the
results of the open mission."""

import copy
import json
from pathlib import Path

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from hermes.gui import APP_NAME
from hermes.gui.compare_dialog import SettingsDialog
from hermes.gui.mission_list_dialog import MissionListDialog
from hermes.gui.settings import settings
from hermes.i18n import tr
from hermes.mission import mission_store, run_store
from hermes.mission.config import MissionConfig, list_presets, with_default_simulation
from hermes.mission.session import MissionSession


class MissionController(QObject):
    """Opens, saves and copies missions and manages their variants for the window (``window.missions``)."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._clean_state = None       # mission state when last opened or saved (_mission_state); "" - changed

    @property
    def session(self):
        return self.window.session

    @property
    def mission(self):
        return self.window.session.mission

    def _config(self):
        return self.window.form.get_config()

    def _status(self, text, timeout=0):
        self.window.statusBar().showMessage(text, timeout)

    # --- mission ---------------------------------------------------------------

    def take_over(self, other):
        """The open mission of ``other`` (the controller of the window this one replaces, with the same session): the
        form as it is, also with values not saved yet, the variants and whether there is something to save."""
        self.window.form.take_over(other.window.form)
        self.refresh_variants()
        self._clean_state = other._clean_state

    def ensure_mission_dir(self):
        """Mission folder; a new mission gets it on the first optimization (as on save)."""
        if self.session.ensure_dir(self._config()):
            self._dir_created()
        return self.mission.dir

    def refresh_variants(self):
        """Variant list of the workflow bar in the header (without triggering a switch)."""
        w = self.window
        w.variant_box.blockSignals(True)
        w.variant_box.clear()
        for v in self.mission.variants:
            w.variant_box.addItem(v.name, v.id)
        w.variant_box.setCurrentIndex(w.variant_box.findData(self.mission.current))
        w.variant_box.blockSignals(False)
        w.btn_variant_delete.setEnabled(len(self.mission.variants) > 1 and not w.tasks.busy)

    def _set_mission(self, mission):
        other = mission is not self.session.mission
        self.session.mission = mission
        self.window.form.set_config(copy.deepcopy(mission.config))
        self.refresh_variants()
        self.window.mission_changed()
        # Another mission, or variant changes written to the mission file; an unsaved mission stays changed.
        if other or mission.dir is not None:
            self.mark_clean()

    def _mission_state(self):
        """Settings of all variants (the current one from the form) and their names, without the results."""
        # The name as typed: an empty one is "New mission" in the settings, in the language in use at the moment.
        cfg = {**self._config().to_dict(), "name": self.window.form.name.text().strip()}
        return json.dumps([[v.id, v.name, cfg if v.id == self.mission.current else v.config.to_dict()]
                           for v in self.mission.variants], sort_keys=True, default=str)

    def mark_clean(self):
        self._clean_state = self._mission_state()

    def has_unsaved_changes(self):
        return self._clean_state != self._mission_state()

    def confirm_unsaved(self):
        """Before another mission replaces the open one: asks to save its unsaved changes. Returns False if the
        user cancelled (or the save did not happen)."""
        if not self.has_unsaved_changes():
            return True
        answer = QMessageBox.question(
            self.window, APP_NAME, tr("window.save_unsaved_changes", name=self.window.form.name.text().strip()),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if answer == QMessageBox.Save:
            return self.save_mission_named()
        return answer == QMessageBox.Discard

    def show_latest(self):
        """Latest result of the current variant (without changing the form settings), if any."""
        run_dir = self.session.latest_run()
        if run_dir is not None:
            self.window.load_run(run_dir, set_form=False)

    def new_mission(self):
        self._set_mission(mission_store.Mission.single(with_default_simulation(MissionConfig())))

    def copy_mission_dialog(self):
        cfg = self._config()
        name, ok = QInputDialog.getText(self.window, APP_NAME, tr("window.name_new_mission_configuration_will"),
                                        text=tr("window.name_copy", name=cfg.name))
        if ok and name.strip():
            self.copy_mission(name.strip())

    def unique_mission_name(self, name):
        """A name for which no mission folder exists yet (so mission results do not get mixed)."""
        return self.session.unique_name(name)

    def copy_mission(self, name):
        """New mission (new folder) with the current variant's config, without results."""
        cfg = self._config()
        cfg.name = self.unique_mission_name(name)
        self._set_mission(mission_store.Mission.single(cfg))
        self._save_new()
        self._status(tr("window.new_mission_name_based_previous", name=cfg.name, path=self.window.mission_dir()),
                     8000)
        return cfg.name

    def open_mission(self, path, as_preset=False):
        """Opens a mission from a mission file or its folder. A ready-made mission opens as a template:
        the folder is created on the first save or optimization."""
        try:
            mission = MissionSession.read(path, as_preset)
        except Exception as e:
            QMessageBox.warning(self.window, APP_NAME, tr("window.failed_load_mission_error", error=e))
            return
        self._set_mission(mission)
        # If this variant was already computed, we show its latest result right away.
        self.show_latest()

    def open_mission_dialog(self):
        root = self.window.missions_root
        root.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(self.window, tr("window.open_mission"), str(root),
                                              tr("window.mission_json"))
        if path and self.confirm_unsaved():
            self.open_mission(path)

    def load_mission_dialog(self):
        """Load: a list of the saved and the ready-made missions; the chosen one replaces the open mission."""
        dialog = MissionListDialog(mission_store.list_missions(self.window.missions_root), list_presets(), self.mission.dir,
                                   self.window)
        if dialog.exec() and dialog.choice is not None and self.confirm_unsaved():
            path, as_preset = dialog.choice
            self.open_mission(path, as_preset=as_preset)

    def _name_refusal(self, name):
        """Why the open mission cannot have this name (it is empty or another saved mission has it), or None."""
        if not name:
            return tr("window.mission_name_empty")
        here = Path(self.mission.dir).resolve() if self.mission.dir else None
        if any(n.lower() == name.lower() and p.resolve() != here
               for n, p in mission_store.list_missions(self.window.missions_root)):
            return tr("window.mission_name_exists", name=name)
        return None

    def rename_mission(self, name):
        """The mission under another name in the same folder, with its results (the pen of the name field). Only the name
        is written to the mission file: other unsaved changes stay unsaved; a mission not saved yet just gets the name.
        Returns why the name is refused, or None."""
        refusal = self._name_refusal(name)
        if refusal is not None:
            return refusal
        written = self.session.rename(name)
        self.window.form.name.setText(name)
        if written and self._clean_state:
            state = json.loads(self._clean_state)
            for _id, _variant, cfg in state:
                cfg["name"] = name
            self._clean_state = json.dumps(state, sort_keys=True)
        self.window.set_title()
        return None

    def save_mission_named(self):
        """Save: the mission under the name in the name field; no name and the name of another saved mission (e.g. a
        ready-made mission saved before) are refused. Returns True if the mission was saved."""
        refusal = self._name_refusal(self.window.form.name.text().strip())
        if refusal is not None:
            QMessageBox.information(self.window, APP_NAME, refusal)
            return False
        self.save_mission()
        return True

    def save_mission(self):
        if self.session.save(self._config()):
            self._dir_created()
        self._saved()

    def save_mission_as(self):
        """Save under a new name: new mission folder (all variants), without results."""
        name, ok = QInputDialog.getText(self.window, APP_NAME, tr("window.mission_name_new_folder_without"),
                                        text=self._config().name)
        if ok and name.strip():
            self._set_mission(self.session.renamed_copy(self._config(), name.strip()))
            self._save_new()
            self._saved()

    def _save_new(self):
        self.session.save_new()
        self._dir_created()

    def _dir_created(self):
        self.mark_clean()          # a new folder gets the whole mission
        self.window.update_history_dir()
        self.window.set_title()

    def _saved(self):
        self.mark_clean()
        self.window.set_title()
        self._status(tr("window.mission_saved_path", path=self.window.mission_path), 5000)

    # --- variants --------------------------------------------------------------

    def select_variant(self, vid):
        """Switches to a variant: the form settings stay in the previous variant (saved when the mission
        is saved), the form gets the selected variant's settings, and the window its latest result."""
        if not self.session.can_select(vid) or self.window.tasks.busy:
            self.refresh_variants()
            return
        self.session.select_variant(self._config(), vid)
        self._set_mission(self.mission)
        self.show_latest()

    def variant_chosen(self, index):
        self.select_variant(self.window.variant_box.itemData(index))

    def _variants_locked(self):
        """Variants cannot be created, switched or deleted while computations are running."""
        if self.window.tasks.busy:
            QMessageBox.information(self.window, APP_NAME, tr("window.variants_cannot_changed_while"))
            return True
        return False

    def new_variant_dialog(self):
        if self._variants_locked():
            return
        name, ok = QInputDialog.getText(self.window, APP_NAME, tr("window.name_new_variant_settings_will"),
                                        text=tr("window.variant_n", n=len(self.mission.variants) + 1))
        if ok and name.strip():
            self.new_variant(name.strip())

    def new_variant(self, name):
        """New variant with the current settings (from the form), without results; becomes the current one."""
        if self.window.tasks.busy:
            return
        self.session.add_variant(self._config(), name)
        self._set_mission(self.mission)
        self._status(tr("window.new_variant_name_change_settings", name=name), 8000)

    def edit_variant_name(self):
        """Menu: the name of the current variant edited in the variant field, as with its pen."""
        if not self._variants_locked():
            self.window.variant_pen.start()

    def rename_variant(self, name):
        """New name of the current variant (an empty one: no change); a saved mission is written with it."""
        if not name:
            return
        self.session.rename_variant(self._config(), name)
        if self.mission.dir is not None:      # written to the mission file
            self.mark_clean()
        self.refresh_variants()
        self.window.update_history_dir()
        self.window.refresh_run_label()
        self.window.set_title()

    def delete_variant(self):
        """Deletes the current variant with its results (after confirmation); never deletes the last variant."""
        if self._variants_locked():
            return
        if len(self.mission.variants) < 2:
            QMessageBox.information(self.window, APP_NAME, tr("window.mission_has_only_one_variant"))
            return
        v = self.mission.variant()
        runs = self.session.variant_runs()
        if not self.window.confirm_delete(tr("window.delete_variant_name_its_results", name=v.name, n=len(runs))):
            return
        self.session.delete_variant()
        self._set_mission(self.mission)
        self.show_latest()

    def compare_variants(self):
        """Settings of all variants side by side (the current one - from the form)."""
        self.session.sync(self._config())
        columns = [(v.name + (tr("window.current") if v.id == self.mission.current else ""), v.config)
                   for v in self.mission.variants]
        active = next((i for i, v in enumerate(self.mission.variants) if v.id == self.mission.current), 0)
        SettingsDialog(self.window, tr("window.variant_settings"), columns, active).exec()

    # --- last mission --------------------------------------------------------------

    def save_last(self):
        """Remembers the open mission: file (if saved), config from the form
        (including unsaved changes) and the folder of the viewed result (or of the one waiting for its planet
        tables)."""
        w = self.window
        s = settings()
        s.setValue("last_mission_path", str(w.mission_path) if w.mission_path else "")
        s.setValue("last_variant", self.mission.current)
        s.setValue("last_mission_config", json.dumps(self._config().to_dict(), ensure_ascii=False))
        pending = w.jobs.pending_load
        run_dir = pending[0] if pending is not None else w.run_dir
        s.setValue("last_run_dir", str(run_dir) if run_dir else "")

    def restore_last(self):
        """Opens the last closed mission. Returns False if there is nothing to restore."""
        s = settings()
        text = s.value("last_mission_config") or ""
        if not text:
            return False
        try:
            cfg = MissionConfig.from_dict(json.loads(text))
        except (ValueError, TypeError):
            return False
        self._set_mission(MissionSession.restored(s.value("last_mission_path") or "", s.value("last_variant") or "",
                                                  cfg))
        # Unsaved changes of the last session stay unsaved.
        saved = mission_store.saved_mission(self.mission.dir) if self.mission.dir else None
        on_disk = saved.variant(self.mission.current) if saved is not None else None
        if on_disk is not None and on_disk.config.to_dict() != cfg.to_dict():
            self._clean_state = ""
        run = s.value("last_run_dir") or ""
        if run and (Path(run) / run_store.RUN_FILES["result"]).exists():
            self.window.load_run(Path(run), set_form=False)
        else:
            self.show_latest()
        return True

    def open_start_mission(self):
        """At the start: the last closed mission (and viewed result); on first launch - the first ready-made
        mission."""
        if not self.restore_last():
            presets = list_presets()
            if presets:
                self.open_mission(presets[0][1], as_preset=True)
        if self._clean_state is None:
            self.mark_clean()
