"""KSP install folder: where Hermes finds the Principia files and the folder shared with the Talaria mod.

Chosen at the first start (or in Settings > KSP folder), kept in the settings and in the work folder
(``gui.settings``); the window puts it into HERMES_KSP_DIR (``set_ksp_dir``), so child processes (n-body tasks)
inherit it with the environment, like the work folder (``runtime_env.HOME_ENV``).
"""

import os
import sys
from pathlib import Path

KSP_ENV = "HERMES_KSP_DIR"
# Where the body radii come from (Settings > Body radii), passed to child processes like the KSP folder:
# "game" - the Kopernicus configuration of the KSP install (Module Manager's cache), "catalog" - Hermes' RSS catalogue.
RADII_ENV = "HERMES_BODY_RADII"
RADII_SOURCES = ("game", "catalog")

# Typical install locations (Windows and the same drive as seen from WSL).
KSP_DIRS = [
    Path(r"C:\Program Files (x86)\Steam\steamapps\common\Kerbal Space Program"),
    Path(r"C:\Program Files\Steam\steamapps\common\Kerbal Space Program"),
    Path("/mnt/c/Program Files (x86)/Steam/steamapps/common/Kerbal Space Program"),
    Path("/mnt/c/Program Files/Steam/steamapps/common/Kerbal Space Program"),
]


def is_install(path):
    """Whether ``path`` itself is a KSP install (it has a GameData folder)."""
    try:
        return (Path(path) / "GameData").is_dir()
    except OSError:
        return False


def ksp_root(path):
    """KSP install folder for a path inside it (the folder itself, GameData, GameData/Principia/...), or None.

    A GameData folder inside an install is not an install of its own even when it holds a GameData folder (a stray,
    often empty GameData/GameData, e.g. from a mod unpacked one level too deep): otherwise every path inside GameData
    would resolve to GameData, and Module Manager's cache, GameData/ModuleManager.ConfigCache, would not be found."""
    path = Path(path)
    for d in (path, *path.parents):
        if d.name.lower() == "gamedata" and is_install(d.parent):
            continue
        if is_install(d):
            return d
    return None


def default_ksp_dir():
    """Default KSP folder: the first typical Steam location that exists, otherwise the Steam default of this
    system (shown at the first start, to be corrected by the user)."""
    found = next((d for d in KSP_DIRS if is_install(d)), None)
    if found is not None:
        return found
    posix = [d for d in KSP_DIRS if str(d).startswith("/")]
    return posix[0] if posix and sys.platform != "win32" else KSP_DIRS[0]


def ksp_dir():
    """KSP folder of this process (HERMES_KSP_DIR), or None when not set."""
    path = os.environ.get(KSP_ENV)
    return Path(path) if path else None


def set_ksp_dir(path):
    """Sets the KSP folder for this process and its future child processes (None: not set)."""
    if path:
        os.environ[KSP_ENV] = str(path)
    else:
        os.environ.pop(KSP_ENV, None)


def radii_source():
    """Source of the body radii of this process (``RADII_SOURCES``; default "game")."""
    source = os.environ.get(RADII_ENV)
    return source if source in RADII_SOURCES else "game"


def set_radii_source(source):
    """Sets the source of the body radii for this process and its future child processes."""
    os.environ[RADII_ENV] = source if source in RADII_SOURCES else "game"


def talaria_link_dir(ksp):
    """Folder shared with the Talaria mod inside a KSP install: next to the mod's settings
    (GameData/Talaria/PluginData)."""
    return Path(ksp) / "GameData" / "Talaria" / "PluginData" / "link"
