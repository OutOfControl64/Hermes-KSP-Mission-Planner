# -*- mode: python -*-
# PyInstaller: the Hermes application as a folder with Hermes.exe (onedir mode).
#
# Onedir, not onefile: every optimiser island process is another copy of
# Hermes.exe, and onefile would unpack hundreds of MB on every start.
# Building: build\build_exe.bat in the hermes_build environment (OpenBLAS; sets PATH as after "conda activate",
# without it PyInstaller will not find the native pygmo/pykep DLLs).

from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent


def _no_tests(name):
    """Leave the packages' test suites out (fewer modules to analyse, faster build). pygmo.test is still
    bundled: pygmo imports it on start, so the analysis finds it anyway."""
    return not any(part in ("test", "tests") or part.startswith("_test") or part.endswith("_test")
                   for part in name.split("."))


datas, binaries, hiddenimports = [], [], []
for pkg in ("pykep", "pygmo", "spiceypy", "heyoka"):
    d, b, h = collect_all(pkg, filter_submodules=_no_tests)
    datas += d
    binaries += b
    hiddenimports += h
# pyqtgraph + PyOpenGL: in-window 3D views (OpenGL); without them the application draws with slower matplotlib.
# No collect_all here: it pulled in ~1400 modules (all of OpenGL.raw for every platform, pyqtgraph.examples)
# and doubled the analysis time. The modules Hermes imports are found by the analysis, and the contrib hooks
# (hook-OpenGL, hook-pyqtgraph) add the dynamically loaded ones (OpenGL.platform.win32, OpenGL.arrays, templates).
hiddenimports += ["pyqtgraph.opengl", "OpenGL.GL"]
try:   # reading the vessel state from the game (kRPC mod) - optional, the application works without the package
    d, b, h = collect_all("krpc", filter_submodules=_no_tests)
    datas += d
    binaries += b
    hiddenimports += h
except Exception:
    print("Warning: the krpc package is missing - reading the state from the game will not be available in Hermes.exe")
datas += [(str(ROOT / "hermes" / "VERSION"), "hermes"),           # version number (window title)
          (str(ROOT / "hermes" / "presets"), "hermes/presets"),
          (str(ROOT / "hermes" / "i18n" / "locales"), "hermes/i18n/locales"),   # texts of the languages
          (str(ROOT / "hermes" / "data"), "hermes/data"),     # Principia (RSS) files for the n-body model
          (str(ROOT / "hermes" / "gui" / "icons"), "hermes/gui/icons")]

a = Analysis(
    [str(ROOT / "hermes" / "__main__.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + ["matplotlib.backends.backend_qtagg", "PySide6.QtOpenGL",
                                   "PySide6.QtOpenGLWidgets"],
    # The numba cache needs the source file on disk (not only in the PYZ archive).
    module_collection_mode={"hermes.conic.fast": "py", "hermes.principia.qt12_fast": "py"},
    # Besides unused GUI toolkits: optional dependencies imported only inside functions or under try, which
    # Hermes never calls - heyoka's sympy conversion (sympy, mpmath: ~600 modules), pygmo's networkx topologies and
    # ipyparallel islands (with the Jupyter stack), numba's pygments highlighting and AOT compiler (setuptools).
    # They made up most of the analysis time.
    excludes=["tkinter", "PyQt5", "PyQt6", "IPython", "jupyter", "notebook", "pytest",
              "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore",
              "sympy", "mpmath", "networkx", "ipyparallel", "ipykernel", "jupyter_client", "zmq", "tornado",
              "traitlets", "comm", "pygments", "setuptools", "numba.pycc", "pyglet", "pandas", "dask"],
)
# PyOpenGL's freeglut and GLE libraries (OpenGL.GLUT, OpenGL.GLE: not used here) and the old MSVC runtime that only they
# need, which PyInstaller would take from the Windows folder of the building computer.
def _unused_dll(name):
    name = name.replace("\\", "/").lower()
    return name == "msvcr100.dll" or name.startswith("opengl/dlls/")


a.binaries = [x for x in a.binaries if not _unused_dll(x[0])]
a.datas = [x for x in a.datas if not _unused_dll(x[0])]
pyz = PYZ(a.pure)
# Icon from tools/make_icon.py (hermes/gui/icons/hermes.svg and hermes_small.svg).
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Hermes", console=False,
          icon=str(ROOT / "hermes" / "gui" / "icons" / "hermes.ico"))
coll = COLLECT(exe, a.binaries, a.datas, name="Hermes")
