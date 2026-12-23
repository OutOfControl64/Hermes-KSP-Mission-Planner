"""First start of the window: the work folder (HERMES_HOME) and the body motion of the Principia model computed in
advance (``nbody.cache.precompute``, ``gui.first_run``)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hermes.app import benchmark
from hermes import runtime_env
from hermes.mission import mission_store
from hermes.game import install, talaria
from hermes.nbody.cache import (BODY_TABLE_DAYS, REFERENCE_CPU, BodyCache, body_table_s, default_cache_dir,
                               precompute)
from hermes.nbody.constants import DAY
from hermes.i18n import tr


def test_work_folder_from_environment(tmp_path, monkeypatch):
    monkeypatch.delenv(runtime_env.HOME_ENV, raising=False)
    assert runtime_env.home() == runtime_env.default_home()
    monkeypatch.setenv(runtime_env.HOME_ENV, str(tmp_path))
    assert runtime_env.home() == tmp_path
    assert mission_store.app_missions_root() == tmp_path / "missions"
    assert default_cache_dir() == tmp_path / "nbody_cache"
    # The folder shared with the Talaria mod stays where the mod looks for it (undo: the original link_dir, which
    # the conftest fixture replaced).
    monkeypatch.undo()
    monkeypatch.setenv(runtime_env.HOME_ENV, str(tmp_path))
    monkeypatch.delenv(install.KSP_ENV, raising=False)
    assert talaria.link_dir() == runtime_env.default_home() / "link"
    # With a KSP folder: next to the mod's settings in GameData/Talaria/PluginData.
    monkeypatch.setenv(install.KSP_ENV, str(tmp_path / "KSP"))
    assert talaria.link_dir() == tmp_path / "KSP" / "GameData" / "Talaria" / "PluginData" / "link"


def test_check_home(tmp_path, monkeypatch):
    """A folder is good when a file can be written to it, also when the test file cannot be deleted right away (held by
    a virus scanner); an error of writing makes it unusable."""
    folder = tmp_path / "home"
    runtime_env.check_home(folder)
    assert folder.is_dir() and list(folder.iterdir()) == []

    def refuse(*args, **kwargs):
        raise PermissionError("in use")
    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", refuse)
        runtime_env.check_home(folder)
        m.setattr(Path, "write_bytes", refuse)
        with pytest.raises(PermissionError):
            runtime_env.check_home(folder)


def test_numba_cache_follows_the_work_folder(tmp_path):
    """The packaged app: a function compiled after the work folder changed goes to the numba cache of the new folder,
    and nothing appears again in the old one, deleted meanwhile."""
    old, new = tmp_path / "old", tmp_path / "new"
    code = f"""
import shutil
from hermes import runtime_env
runtime_env._OWN_NUMBA_CACHE = True
runtime_env.set_home({str(old)!r})
from hermes.conic import fast
runtime_env.set_home({str(new)!r})
shutil.rmtree({str(old)!r}, ignore_errors=True)
assert fast._dot((1.0, 2.0, 3.0), (1.0, 2.0, 3.0)) == 14.0
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True, timeout=120)
    assert not old.exists() and any((new / "numba_cache").rglob("fast._dot*.nbi"))


def test_ksp_folder(app, tmp_path, monkeypatch):
    """The KSP root is found from any folder inside it; the saved setting, then the install around the Principia
    files chosen before 0.27 (saved as the KSP folder)."""
    from hermes.gui import settings
    settings.settings().clear()                   # the app fixture redirected the settings to a test entry
    ksp = tmp_path / "KSP"
    principia = ksp / "GameData" / "Principia" / "real_solar_system"
    principia.mkdir(parents=True)
    assert install.ksp_root(principia) == ksp and install.ksp_root(ksp) == ksp
    assert install.ksp_root(tmp_path) is None
    # A stray GameData/GameData does not make GameData an install of its own.
    (ksp / "GameData" / "GameData").mkdir()
    cache = ksp / "GameData" / "ModuleManager.ConfigCache"
    assert install.ksp_root(cache) == ksp and install.ksp_root(ksp / "GameData") == ksp
    assert install.ksp_root(principia) == ksp
    monkeypatch.setattr(install, "KSP_DIRS", [tmp_path / "none"])
    assert settings.saved_ksp_dir() is None
    settings.settings().setValue(settings.PRINCIPIA_DIR, str(principia))
    assert settings.saved_ksp_dir() == str(ksp) and settings.settings().value(settings.KSP_DIR) == str(ksp)
    monkeypatch.setenv(install.KSP_ENV, "")
    monkeypatch.setenv(runtime_env.HOME_ENV, str(tmp_path / "work"))
    assert settings.apply_ksp_dir(tmp_path / "other") is None
    assert settings.saved_ksp_dir() == str(tmp_path / "other") and install.ksp_dir() == tmp_path / "other"
    settings.settings().clear()


@pytest.fixture
def start(app, tmp_path, monkeypatch):
    """A start with the work folder tmp_path/work and the KSP folder tmp_path/A in the settings; two installs, A and B.
    Yields (work folder, A, B, lines of the log)."""
    from hermes import crash_log
    from hermes.gui import settings
    work, a, b = (tmp_path / name for name in ("work", "A", "B"))
    work.mkdir()
    for ksp in (a, b):
        (ksp / "GameData").mkdir(parents=True)
    monkeypatch.setenv(runtime_env.HOME_ENV, str(work))
    monkeypatch.setenv(install.KSP_ENV, "")          # the code under test sets it: put back after the test
    monkeypatch.setattr(runtime_env, "default_home", lambda: tmp_path / "default")
    monkeypatch.setattr(install, "KSP_DIRS", [tmp_path / "none"])
    logged = []
    monkeypatch.setattr(crash_log, "write", logged.append)
    settings.settings().clear()
    settings.settings().setValue(settings.WORK_DIR, str(work))
    settings.settings().setValue(settings.KSP_DIR, str(a))
    yield work, a, b, logged
    settings.settings().clear()


def test_ksp_folder_of_the_work_folder_at_the_start(start):
    """The file in the work folder wins over the settings; without one the KSP folder of the settings is used and
    written there, but not before a work folder is chosen (the first start)."""
    from hermes.gui import settings
    work, a, b, logged = start
    file = work / settings.FOLDER_FILE
    settings.settings().remove(settings.WORK_DIR)
    assert settings.start_ksp_dir() == str(a) and not file.exists()
    settings.settings().setValue(settings.WORK_DIR, str(work))
    assert settings.start_ksp_dir() == str(a) and settings.work_folder_ksp_dir(work) == a
    file.write_text(json.dumps({"ksp_dir": str(b)}), encoding="utf-8")
    assert settings.start_ksp_dir() == str(b) == settings.settings().value(settings.KSP_DIR)
    assert settings.work_folder_ksp_dir(work) == b and not logged


def test_work_folder_remembers_the_install_itself(start):
    """Only the install or its GameData counts, not a folder inside it (e.g. a deleted copy) or a relative path."""
    from hermes.gui import settings
    work, a, _, logged = start
    file = work / settings.FOLDER_FILE
    for path in (a, a / "GameData"):
        file.write_text(json.dumps({"ksp_dir": str(path)}), encoding="utf-8")
        assert settings.work_folder_ksp_dir(work) == a and not logged
    for k, path in enumerate((a / "old_copy", a / "GameData" / "Principia", "A", ".")):
        file.write_text(json.dumps({"ksp_dir": str(path)}), encoding="utf-8")
        with pytest.raises(FileNotFoundError):
            settings.work_folder_ksp_dir(work)
        assert len(logged) == k + 1


def test_only_an_install_is_written_at_the_start(start, tmp_path, monkeypatch):
    """The KSP folder of the settings is used in any case, but written to the work folder only when it is there, as an
    absolute path."""
    from hermes.gui import settings
    work, a, _, _ = start
    file = work / settings.FOLDER_FILE
    settings.settings().setValue(settings.KSP_DIR, str(tmp_path / "gone"))
    assert settings.start_ksp_dir() == str(tmp_path / "gone") and not file.exists()
    monkeypatch.chdir(tmp_path)
    settings.settings().setValue(settings.KSP_DIR, "A")
    assert settings.start_ksp_dir() == "A" and json.loads(file.read_text(encoding="utf-8")) == {"ksp_dir": str(a)}


def test_ksp_folder_written_atomically(start, monkeypatch):
    """A write that fails leaves the previous file and no temporary one."""
    from hermes.gui import settings
    work, a, b, _ = start
    assert settings.remember_ksp_dir(a) is None

    def full(self, *args, **kwargs):
        self.write_bytes(b"{")
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", full)
        assert isinstance(settings.remember_ksp_dir(b), OSError)
    assert settings.work_folder_ksp_dir(work) == a and [p.name for p in work.iterdir()] == [settings.FOLDER_FILE]


@pytest.mark.parametrize("content", ['{"ksp_dir": ', "[]", "{}", '{"ksp_dir": 5}', '{"ksp_dir": ""}', b"\xff\xfe\x00",
                                     pytest.param("[" * 200_000, id="nested")])
def test_broken_file_of_the_work_folder(start, content):
    """A file that holds no path: the settings, a line in the log and a good file for the next start."""
    from hermes.gui import settings
    work, a, _, logged = start
    file = work / settings.FOLDER_FILE
    file.write_bytes(content if isinstance(content, bytes) else content.encode())
    assert settings.start_ksp_dir() == str(a) and len(logged) == 1 and str(file) in logged[0]
    assert settings.start_ksp_dir() == str(a) and len(logged) == 1 and settings.work_folder_ksp_dir(work) == a


def test_unusable_file_of_the_work_folder(start, tmp_path):
    """A file naming a folder without a KSP install, or one that cannot be read: the settings, a line in the log, and
    the file stays. A work folder that cannot be written to does not stop the start either."""
    from hermes.gui import settings
    work, a, _, logged = start
    file = work / settings.FOLDER_FILE
    text = json.dumps({"ksp_dir": str(tmp_path / "gone")})
    file.write_text(text, encoding="utf-8")
    assert settings.start_ksp_dir() == str(a) and file.read_text(encoding="utf-8") == text
    assert len(logged) == 1 and str(tmp_path / "gone") in logged[0]
    file.unlink()
    file.mkdir()                                  # reading and writing fail
    assert settings.start_ksp_dir() == str(a) and len(logged) == 2 and file.is_dir()
    assert isinstance(settings.apply_ksp_dir(a), OSError) and len(logged) == 3
    (tmp_path / "file").write_text("")
    runtime_env.set_home(tmp_path / "file" / "work")
    assert isinstance(settings.remember_ksp_dir(a), OSError) and len(logged) == 4


def test_first_run_writes_the_ksp_folder(start, tmp_path, monkeypatch):
    """The first start writes the chosen KSP folder to the chosen work folder; a work folder used before puts the one it
    remembers into the dialog, unless it is gone."""
    from hermes import __main__
    from hermes.gui import first_run, settings
    work, a, b, _ = start
    settings.settings().clear()
    monkeypatch.setenv(install.KSP_ENV, str(a))
    used, gone = tmp_path / "used", tmp_path / "gone"
    for folder, ksp in ((used, b), (gone, tmp_path / "none")):
        folder.mkdir()
        (folder / settings.FOLDER_FILE).write_text(json.dumps({"ksp_dir": str(ksp)}), encoding="utf-8")
    seen = []

    def choose(dialog):
        for folder in (gone, used, work):
            dialog.folder.setText(str(folder))
            dialog.folder.editingFinished.emit()
            seen.append(dialog.ksp_dir())
        dialog.compute.setChecked(False)
        return type(dialog).Accepted
    monkeypatch.setattr(first_run.FirstRunDialog, "exec", choose)
    assert __main__.first_run() is None
    assert seen == [a, b, b] and runtime_env.home() == work and install.ksp_dir() == b
    assert settings.work_folder_ksp_dir(work) == b and settings.settings().value(settings.KSP_DIR) == str(b)


@pytest.mark.parametrize("default", [False, True])
def test_first_run_ksp_folder_of_the_work_folder_gone(start, tmp_path, monkeypatch, default):
    """A chosen work folder, or the default one, that remembers a KSP install that is gone: the dialog says so, and OK
    writes the folder of the field."""
    from hermes import __main__
    from hermes.gui import first_run, settings
    work, a, _, _ = start
    settings.settings().clear()
    install.set_ksp_dir(a)
    folder = tmp_path / ("default" if default else "gone")
    folder.mkdir()
    (folder / settings.FOLDER_FILE).write_text(json.dumps({"ksp_dir": str(tmp_path / "none")}), encoding="utf-8")
    seen = []

    def choose(dialog):
        if not default:
            seen.append(dialog.ksp_status.text())
            dialog.folder.setText(str(folder))
            dialog.folder.editingFinished.emit()
        dialog.compute.setChecked(False)
        seen.append(dialog.ksp_status.text())
        return type(dialog).Accepted
    monkeypatch.setattr(first_run.FirstRunDialog, "exec", choose)
    __main__.first_run()
    assert str(tmp_path / "none") in seen[-1] and tr("first_run.ksp_found") in seen[-1]
    assert default or seen[0] == tr("first_run.ksp_found")
    assert settings.work_folder_ksp_dir(folder) == a == install.ksp_dir()


@pytest.mark.parametrize("browsed", [False, True])
def test_first_run_keeps_the_chosen_ksp_folder(start, tmp_path, monkeypatch, browsed):
    """A KSP folder typed or chosen in the dialog, also the one already in the field, stays when a work folder that
    remembers another install is chosen after it."""
    from hermes.gui import first_run, settings
    _, a, b, _ = start
    used, c = tmp_path / "used", tmp_path / "C"
    used.mkdir()
    (c / "GameData").mkdir(parents=True)
    (used / settings.FOLDER_FILE).write_text(json.dumps({"ksp_dir": str(b)}), encoding="utf-8")
    dialog = first_run.FirstRunDialog(ksp_dir=a)
    if browsed:
        monkeypatch.setattr(first_run.QFileDialog, "getExistingDirectory", lambda *args: str(a))
        dialog._browse_ksp()
    else:
        dialog.ksp.setText(str(c))
        dialog.ksp.editingFinished.emit()
    dialog.folder.setText(str(used))
    dialog.folder.editingFinished.emit()
    assert dialog.ksp_dir() == (a if browsed else c)
    dialog.deleteLater()


def test_radii_source_setting(app, monkeypatch, tmp_path):
    """Settings > Body radii: the game by default; the window menu saves the choice, which applies after a restart
    (the source of this process stays)."""
    from hermes.gui import settings
    from hermes.gui.main_window import MainWindow
    settings.settings().clear()
    assert settings.saved_radii_source() == "game"
    settings.settings().setValue(settings.BODY_RADII, "nonsense")
    assert settings.saved_radii_source() == "game"
    monkeypatch.setenv(install.RADII_ENV, "nonsense")
    assert install.radii_source() == "game"
    install.set_radii_source("catalog")
    assert install.radii_source() == "catalog"
    messages = []
    monkeypatch.setattr("hermes.gui.main_window.QMessageBox.information", lambda *a: messages.append(a[2]))
    window = MainWindow(missions_root=tmp_path / "missions")
    try:
        assert window.radii_actions["catalog"].isChecked() is False     # the saved setting, not the process
        window.radii_actions["catalog"].trigger()
        assert settings.saved_radii_source() == "catalog" and messages == []    # this process already has it
        window.radii_actions["game"].trigger()
        assert settings.saved_radii_source() == "game" and messages == [tr("window.body_radii_change_restart")]
        assert install.radii_source() == "catalog"
        window._radii_tips()
        assert window.radii_actions["catalog"].toolTip()
    finally:
        window.close()
        window.deleteLater()
    settings.settings().clear()


def test_body_table_estimate():
    case = next(c for c in benchmark.CASES if c.id == "body_table")
    assert body_table_s(BODY_TABLE_DAYS) == pytest.approx(case.estimate_s)
    assert body_table_s(2 * BODY_TABLE_DAYS) == pytest.approx(2 * case.estimate_s)
    assert body_table_s(-5.0) == 0.0


def test_saved_until(system, tmp_path):
    assert BodyCache.saved_until(system, tmp_path) is None
    path = BodyCache.file_path(system, tmp_path)
    np.savez(path, k=np.array([0, 7200]))
    assert BodyCache.saved_until(system, tmp_path) == pytest.approx(system.epoch + 7200 * system.numerics.step / DAY)


def test_precompute_reports_and_saves(system, tmp_path):
    messages, progress = [], []
    t_end = system.epoch + 120.0
    saved = precompute(system, t_end, tmp_path, on_message=messages.append, on_progress=progress.append)
    assert saved == pytest.approx(system.epoch + 100.0)          # checkpoints every 50 days
    assert BodyCache.saved_until(system, tmp_path) == pytest.approx(saved)
    assert progress == pytest.approx([system.epoch + 50.0, system.epoch + 100.0])
    assert "1950-01-01" in messages[0] and "1950-05-01" in messages[0] and str(tmp_path) in messages[0]
    assert len(messages) == 2
    # Already stored: no long computation and no message about it.
    messages.clear()
    precompute(system, t_end - 30.0, tmp_path, on_message=messages.append)
    assert messages == []


def test_first_run_dialog(app, system, tmp_path, monkeypatch):
    from hermes.gui import first_run
    from hermes.gui.first_run import FirstRunDialog
    monkeypatch.setattr("hermes.principia.config.load_system", lambda preferred=None: system)
    monkeypatch.setattr(runtime_env, "default_home", lambda: tmp_path / "default")
    ksp = tmp_path / "KSP"
    (ksp / "GameData").mkdir(parents=True)
    dialog = FirstRunDialog(ksp_dir=ksp / "GameData")
    assert dialog.folder.text() == str(runtime_env.default_home())
    assert dialog.ksp_dir() == ksp and dialog.ksp_status.text() == tr("first_run.ksp_found")
    dialog.ksp.setText(str(tmp_path))
    dialog._ksp_changed()
    assert dialog.ksp_dir() is None and dialog.ksp_status.text() == tr("first_run.ksp_not_found")
    dialog.folder.setText(str(tmp_path / "work"))
    assert dialog.slider.value() == first_run.default_year() == 2033   # default mission: 2030 + 400 days of flight
    assert dialog.compute.isChecked()
    t_end = dialog.compute_until()
    assert t_end == pytest.approx(dialog.t_end())
    assert REFERENCE_CPU in dialog.estimate.text()
    assert dialog.later.isHidden()
    dialog.compute.setChecked(False)
    assert dialog.compute_until() is None and not dialog.later.isHidden()
    dialog.compute.setChecked(True)
    # Motion already stored past the chosen end: nothing to compute.
    cache = tmp_path / "work" / "nbody_cache"
    cache.mkdir(parents=True)
    np.savez(BodyCache.file_path(system, cache), k=np.array([0, int((t_end - system.epoch + 10.0) * DAY / 600.0)]))
    dialog._refresh()
    assert dialog.compute_until() is None
    assert dialog.saved_until() > t_end
    dialog.accept()
    assert dialog.result() == FirstRunDialog.Accepted


def test_body_table_in_window(app, tmp_path, monkeypatch):
    from hermes.gui.main_window import MainWindow
    monkeypatch.setenv(runtime_env.HOME_ENV, str(tmp_path))
    calls = []

    def fake(task, args=(), on_message=None, on_progress=None, stop=None, **_):
        calls.append(args)
        on_progress(5.0)
        on_progress(10.0)
        return 10.0

    monkeypatch.setattr("hermes.process.run_in_process", fake)
    w = MainWindow(missions_root=tmp_path / "missions")
    w.jobs.start_body_table(10.0, 0.0, 30.0)
    dialog = w.jobs.body_table_dialog
    for _ in range(200):
        app.processEvents()
        if not w.tasks.busy:
            break
    assert not w.tasks.busy and w.jobs.body_table_dialog is None
    assert dialog.bar.value() == dialog.bar.maximum()
    assert calls[0][1] == 10.0 and calls[0][2] == str(tmp_path / "nbody_cache")
    w.close()
