"""Hermes: interplanetary MGA-1DSM trajectory design."""

# Must come first: sets OMP_NUM_THREADS and CSPICE_SHARED_LIB before pykep is imported.
from hermes import runtime_env  # noqa: F401

from pathlib import Path as _Path

# Version number lives in the VERSION file (bumped on every commit; shown in the window title).
__version__ = (_Path(__file__).resolve().parent / "VERSION").read_text(encoding="utf-8").strip()
