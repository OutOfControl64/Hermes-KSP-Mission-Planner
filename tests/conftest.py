# Before any test module imports numpy: hermes.runtime_env sets OMP_NUM_THREADS=1, which OpenBLAS reads
# only when it is loaded. Otherwise OpenBLAS starts one thread per core, and its threads spinning on small
# matrices (SLSQP, Jacobians) next to the multiple-shooting worker threads made the slow tests about twice
# as slow and their results vary from run to run.
import hermes  # noqa: F401

import hashlib
import inspect
import os
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from nbody_cases import remove_stale_tables

WARM_UNTIL = 0.0          # body-state table precomputed up to 2000-01-01 (MJD2000 = 0)
STALE_LOCK = 1800.0       # [s] a lock older than this is left over from an interrupted run


@contextmanager
def _lock(path):
    """Simple inter-process lock (pytest -n): the file is created by exactly one process."""
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > STALE_LOCK:
                    path.unlink()
            except FileNotFoundError:
                pass
            time.sleep(0.5)
    try:
        yield
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)


@pytest.fixture(scope="module")
def app():
    """QApplication of the GUI tests (offscreen)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    # Test settings live in a separate entry - we neither read nor overwrite the user's settings.
    from hermes.gui import settings
    # With parallel tests (pytest -n) each process has its own entry so they don't wipe each other's
    # settings.
    settings.ORG = "HermesTest" + os.environ.get("PYTEST_XDIST_WORKER", "")
    settings.settings().clear()
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _no_principia_library(monkeypatch):
    """Without Principia's library of an installed mod on the machine: the n-body computations of the tests take the
    body motion from Hermes' port (``BodyCache``, the shared warm table), as on the machines without KSP."""
    monkeypatch.setattr("hermes.nbody.cache.library_path", lambda ksp_dir=None: None)


@pytest.fixture(autouse=True)
def _tables_to_request(monkeypatch):
    """The Principia planet tables of a test are computed for its request's years only, not from 1950 up to the table
    horizon (decades on Hermes' port), and the n-body table to its request's end; the tests of the horizon set
    ``HORIZON_YEAR`` themselves."""
    monkeypatch.setattr("hermes.nbody.ephemeris.HORIZON_YEAR", None)


@pytest.fixture(autouse=True)
def _catalogue_radii(monkeypatch):
    """Catalogue body radii (Settings > Body radii): the tests do not read the Kopernicus radii of a KSP install that
    happens to be on the machine (the giant planets of RSS are oblate there). The tests of the game radii choose
    "game" themselves."""
    from hermes.game import install
    monkeypatch.setenv(install.RADII_ENV, "catalog")


@pytest.fixture(autouse=True)
def _talaria_link_dir(monkeypatch, tmp_path_factory):
    """Folder shared with the Talaria mod in a temporary directory: the window watches it, and tests must neither
    answer nor write the user's real requests (talaria.link_dir())."""
    from hermes.game import talaria
    link = tmp_path_factory.mktemp("link")
    monkeypatch.setattr(talaria, "link_dir", lambda: link)
    return link


@pytest.fixture(scope="module")
def system():
    """Solar System from the bundled Principia files."""
    from hermes.principia import config as principia_cfg
    return principia_cfg.load_system(principia_cfg.bundled_dir())


@pytest.fixture(scope="session")
def nbody_cache_dir(request):
    """Shared body-state cache (Solar System motion since 1950) for the slow tests.

    Stored in .pytest_cache, so it is computed once rather than in every test and on every run.
    Tables of other keys that have not been touched for 3 days are deleted (``remove_stale_tables``).
    The key is the physics and integration code (equations, Model, BodyCache with QT12 and the damped
    geopotential, Principia file reading): after a model change the table is recomputed instead of
    handing the tests states from the old physics. The Principia files are part of the table's own key
    (fingerprint).

    With parallel tests (pytest -n) the first process computes the table up to 2000 under the lock,
    while the others wait and load it from disk instead of computing the same thing simultaneously.
    """
    from hermes.principia import config as principia_cfg, geopotential as principia_geopotential, qt12, qt12_fast
    from hermes.nbody import cache, model, physics
    code = "".join(inspect.getsource(obj) for obj in (physics.equations, physics._j2_acceleration,
                                                      model.Model, cache.EphemerisEngine, cache.BodyCache,
                                                      principia_cfg, principia_geopotential, qt12, qt12_fast))
    key = hashlib.sha1(code.encode()).hexdigest()[:12]
    d = Path(request.config.cache.mkdir(f"hermes_nbody_{key}"))
    with _lock(d / "tabela.lock"):
        remove_stale_tables(d.parent, d)
        system = principia_cfg.load_system(principia_cfg.bundled_dir())
        cache.BodyCache(system, d).state(WARM_UNTIL)
    return d
