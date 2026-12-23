"""Persistent application settings (QSettings): work folder, KSP folder, body radii, last opened mission.

One place with the organization name, so tests can redirect settings to a separate entry
and neither read nor overwrite the user's settings. The KSP folder is also kept in the work folder (``FOLDER_FILE``):
each game install has a work folder of its own, so the two change together.
"""

import json
from pathlib import Path

from PySide6.QtCore import QSettings

from hermes import crash_log, runtime_env
from hermes.i18n import tr

ORG = "Hermes"
APP = "Hermes"

WORK_DIR = "work_dir"            # work folder chosen at the first start (missing: the first start)
KSP_DIR = "ksp_dir"              # KSP install folder (Principia files, Talaria link folder)
BODY_RADII = "body_radii"        # source of the body radii (install.RADII_SOURCES)
PRINCIPIA_DIR = "principia_dir"  # before 0.27: Principia files chosen in the N-body tab (read once as the KSP folder)

FOLDER_FILE = "hermes_folder.json"      # i18n: ok (file name); in the work folder: {"ksp_dir": KSP install folder}


def settings():
    return QSettings(ORG, APP)


def saved_ksp_dir():
    """KSP folder from the settings: the saved one, the KSP install around the Principia files chosen before 0.27
    (then saved as the KSP folder), or a typical install that exists; None when there is none."""
    from hermes.game import install
    s = settings()
    saved = s.value(KSP_DIR)
    if saved:
        return str(saved)
    legacy = s.value(PRINCIPIA_DIR)
    root = install.ksp_root(legacy) if legacy else None
    if root is not None:
        s.setValue(KSP_DIR, str(root))
        return str(root)
    found = install.default_ksp_dir()
    return str(found) if install.ksp_root(found) == found else None


def work_folder_ksp_dir(folder):
    """KSP install that the work folder ``folder`` remembers, None when it remembers none (no file, or one that holds
    no path: it may be written anew). OSError when the file cannot be read or names a folder that is no KSP install (the
    install itself or its GameData, not a folder inside it): it stays as it is, the drive may be back later. Everything
    but a missing file is logged."""
    from hermes.game import install
    file = Path(folder) / FOLDER_FILE
    try:
        saved = json.loads(file.read_text(encoding="utf-8-sig"))["ksp_dir"]
        if not isinstance(saved, str) or not saved:
            raise ValueError(f"ksp_dir: {saved!r}")
    except FileNotFoundError:
        return None
    except OSError as e:
        crash_log.write(f"{file} not read: {e}")
        raise
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        crash_log.write(f"{file} is not usable: {e!r}")
        return None
    path = Path(saved)
    root = install.ksp_root(path) if path.is_absolute() else None
    if root is None or path not in (root, root / "GameData"):
        crash_log.write(f"{file} not used: no KSP install in {saved}")
        raise FileNotFoundError(tr("window.ksp_folder_gone", path=saved))
    return root


def remember_ksp_dir(path):
    """Writes the KSP folder to the current work folder. Returns the error (also logged) when that is not possible."""
    from hermes.game.talaria import write_json
    file = runtime_env.home() / FOLDER_FILE
    try:
        write_json(file.parent, file.name, {"ksp_dir": str(Path(path).absolute())})
    except OSError as e:
        crash_log.write(f"{file} not written: {e}")
        return e
    return None


def start_ksp_dir():
    """KSP folder at the start of the window: the one the work folder remembers, otherwise the one from the settings
    (``saved_ksp_dir``), which is then written to a chosen work folder without one when it is a KSP install."""
    from hermes.game import install
    saved = saved_ksp_dir()
    try:
        root = work_folder_ksp_dir(runtime_env.home())
    except OSError:
        return saved
    if root is not None:
        settings().setValue(KSP_DIR, str(root))
        return str(root)
    if saved and settings().value(WORK_DIR) and install.is_install(saved):
        remember_ksp_dir(saved)
    return saved


def apply_ksp_dir(path):
    """Saves the KSP folder, in the settings and in the work folder, and sets it for this process and its child
    processes. Returns the error when it could not be written to the work folder (``remember_ksp_dir``)."""
    from hermes.game import install
    settings().setValue(KSP_DIR, str(path))
    install.set_ksp_dir(path)
    return remember_ksp_dir(path)


def saved_radii_source():
    """Source of the body radii from the settings (``install.RADII_SOURCES``; default: the game)."""
    from hermes.game import install
    saved = str(settings().value(BODY_RADII) or "")
    return saved if saved in install.RADII_SOURCES else "game"
