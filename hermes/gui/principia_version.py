"""The installed Principia library whose version has not been checked with Hermes (not in
``native.TESTED_VERSIONS``): the window asks once per version whether to use it anyway or Hermes' port of Principia's
ephemeris, remembers the answer in the settings and passes it to the computations (``native.set_choice``)."""

import json

from PySide6.QtWidgets import QMessageBox

from hermes.gui import APP_NAME
from hermes.gui.settings import settings
from hermes.i18n import tr

CHOICES = "principia_versions"   # JSON {"choices": {version: "library" | "port"}, "files": {library_key: version}}
LIBRARY, PORT = "library", "port"


def _load():
    try:
        data = json.loads(str(settings().value(CHOICES) or "{}"))
    except ValueError:
        data = {}
    return {"choices": dict(data.get("choices") or {}), "files": dict(data.get("files") or {})}


def _save(data):
    settings().setValue(CHOICES, json.dumps(data))


def installed_version(path, data):
    """Version of the library at ``path``: remembered for this file (path, size, date), otherwise read in a child
    process (a second or two) and remembered in ``data``."""
    from hermes.nbody.library_cache import library_key
    from hermes.principia import native
    key = library_key(path)
    ver = data["files"].get(key)
    if ver is None:
        ver = data["files"][key] = native.library_version(path)
    return ver


def check(parent, ask_again=False, report=False):
    """Applies the choice for the installed library; asks when its version is untested and there is no choice yet
    (``ask_again``: always). ``report``: also tells when there is nothing to choose (Settings menu)."""
    from hermes.nbody.library_cache import version_name
    from hermes.principia import native
    native.set_choice()
    try:
        path = native.find_library()
    except native.NativeError:
        if report:
            QMessageBox.information(parent, APP_NAME, tr("principia_choice.no_library"))
        return
    data = _load()
    try:
        ver = installed_version(path, data)
    except native.NativeError as e:
        if report:
            QMessageBox.warning(parent, APP_NAME, tr("principia_choice.version_failed", path=path, error=e))
        return
    if ver in native.TESTED_VERSIONS:
        _save(data)
        if report:
            QMessageBox.information(parent, APP_NAME, tr("principia_choice.tested", version=version_name(ver)))
        return
    choice = data["choices"].get(ver)
    if choice not in (LIBRARY, PORT) or ask_again:
        choice = data["choices"][ver] = ask(parent, ver, path, data["choices"].get(ver))
    _save(data)
    if choice == LIBRARY:
        native.set_choice(approved=ver)
    else:
        native.set_choice(rejected=path)


def ask(parent, ver, path, current=None):
    """The user's choice for the untested version ``ver``: ``LIBRARY`` or ``PORT`` (also when the window is closed)."""
    from hermes.nbody.library_cache import version_name
    box = QMessageBox(QMessageBox.Warning, APP_NAME,
                      tr("principia_choice.question", version=version_name(ver)), parent=parent)
    box.setInformativeText(tr("principia_choice.details", version=ver, path=path))
    use = box.addButton(tr("principia_choice.use_library"), QMessageBox.AcceptRole)
    port = box.addButton(tr("principia_choice.use_port"), QMessageBox.RejectRole)
    box.setDefaultButton(use if current == LIBRARY else port)
    box.setEscapeButton(port)
    box.exec()
    return LIBRARY if box.clickedButton() is use else PORT
