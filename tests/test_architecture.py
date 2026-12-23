"""Layering of the hermes packages: every import between packages must be allowed by ``ALLOWED`` or ``LEAKS``.

The imports are read from the source (AST), both at module level and inside functions, so the test needs no
heavy import. ``ALLOWED`` follows the package docstrings (``hermes/<package>/__init__.py``): a new dependency
between packages changes both, together. ``LEAKS`` lists today's imports against the layering, each with its
reason; a removed leak must leave the list too.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "hermes"
PACKAGES = sorted(p.name for p in ROOT.iterdir() if (p / "__init__.py").exists())

# Top-level modules that every package may use: the version, the interruption, child processes, the process
# environment, the crash log.
BASE = {"hermes", "hermes.cancel", "hermes.process", "hermes.runtime_env", "hermes.crash_log"}

# Package -> what it may import from the other packages: a whole package ("astro") or a module ("report.labels").
ALLOWED = {
    "i18n": set(),
    "astro": {"i18n", "nbody.ephemeris"},                   # the "principia" ephemeris source, loaded on demand
    "principia": {"astro.formulas", "astro.osculating", "i18n", "nbody.constants", "game.install"},  # n-body units; the KSP folder
    "game": {"astro", "i18n", "nbody", "report.labels"},
    "mission": {"astro", "conic", "i18n", "nbody"},           # the stores read the saved conic and n-body results
    "conic": {"astro", "i18n", "mission", "nbody.ephemeris"},
    "nbody": {"astro", "conic", "i18n", "mission.config", "principia", "report.labels"},  # labels: log messages
    "report": {"astro", "conic", "game.ksp_state", "i18n", "mission", "nbody", "principia"},
    "app": {"astro", "conic", "game", "i18n", "mission", "nbody", "principia", "report"},
    "gui": {"app", "astro", "conic", "game", "i18n", "mission", "nbody", "principia", "report"},
}

# (importing module, imported module) against the layering -> reason, to be removed by refactoring. None now.
LEAKS = {}


def _module_name(path):
    parts = list(path.relative_to(ROOT.parent).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_module(name):
    rel = Path(*name.split("."))
    return (ROOT.parent / rel).with_suffix(".py").exists() or (ROOT.parent / rel / "__init__.py").exists()


def _imports(path):
    """Names of the hermes modules imported by the file (``from hermes.x import y`` gives hermes.x.y when y is a
    module)."""
    here = _module_name(path)
    package = here.split(".") if path.name == "__init__.py" else here.split(".")[:-1]
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            for alias in node.names:
                sub = f"{module}.{alias.name}"
                out.add(sub if _is_module(sub) else module)
    return {m for m in out if m == "hermes" or m.startswith("hermes.")}


def _package(module):
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[1] in PACKAGES else None


def _allowed(source, target):
    pkg = _package(source)
    if target in BASE or _package(target) == pkg or pkg is None:   # top-level modules (__main__) may import anything
        return True
    rel = target.removeprefix("hermes.")
    return any(rel == a or rel.startswith(a + ".") for a in ALLOWED[pkg])


def _edges():
    return {(_module_name(p), t) for p in sorted(ROOT.rglob("*.py")) for t in _imports(p)}


def test_every_package_in_table():
    assert set(ALLOWED) == set(PACKAGES)


def test_imports_follow_layering():
    bad = sorted(e for e in _edges() if not _allowed(*e) and e not in LEAKS)
    assert not bad, ("imports against the package layering (allow them in ALLOWED together with the package "
                     "docstring, or remove them):\n" + "\n".join(f"{s} -> {t}" for s, t in bad))


def test_leaks_still_exist():
    edges = _edges()
    gone = sorted(e for e in LEAKS if e not in edges or _allowed(*e))
    assert not gone, "leaks no longer present, remove them from LEAKS:\n" + "\n".join(f"{s} -> {t}" for s, t in gone)
