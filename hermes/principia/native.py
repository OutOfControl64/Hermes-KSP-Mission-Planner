"""Body motion from Principia's own library (principia.dll / principia.so of the released mod).

Hermes' port of Principia's ephemeris (``nbody.BodyCache``) agrees with the game to millimetres for the planets, but
the fast moons drift by rounding (Phobos about 1.4 km by 1977). The released mod ships its native library, and the
C functions the KSP adapter calls (``principia__<Method>``, one per message of serialization/journal.proto) are
exported from it, so the game's own numbers can be computed without KSP and without compiling Principia.

The plugin is built from the configuration files like the adapter does for a new game
(``PrincipiaPluginAdapter.ResetPlugin``): ``NewPlugin``, the integrator parameters from sol_numerics_blueprint.cfg,
``InsertCelestialAbsoluteCartesian`` for every body, ``EndInitialization``. Then ``AdvanceTime`` (forward only)
and ``CelestialFromParent`` give each body's state relative to its parent at the plugin's current time, in
Principia's ``AliceSun`` axes, turned into ICRS with ``CelestialSphereRotation`` (as Talaria's Frames.cs does).

Facts this relies on (Principia 2026091103-Lévy, 2026101016-Lichnerowicz and 2026110907-Lie):

- ``SolarSystem`` keeps the bodies in a map keyed by name and builds the ephemeris in that order, so the insertion
  order and the indices do not change the motion (physics/solar_system_body.hpp);
- a body is identified by KSP's ``flightGlobalsIndex`` (int) up to Lichnerowicz and since Lie by the CityHash64
  of its name (64-bit, ``principia__CityHash64``, as the adapter's ``FillCelestialCities``); the plugin only uses it
  as a key, so here the position in the files stands for the index (``celestial_ids``);
- the radii, atmosphere and ocean the adapter takes from KSP only feed the collision checks of vessels
  (``min_radius`` in ``Ephemeris::ComputeGravitationalAccelerationByMassiveBodyOnMasslessBodies``), not the motion of
  the bodies, so the files are enough;
- every bad argument is a CHECK that aborts the process, so the library only ever runs in a child process, never
  in the window's process: ``sample`` spawns one, or, called in a daemon process (the window's computations,
  ``hermes.process``, which may not spawn: ``process.in_daemon``), runs there.

The C structs mirror the declarations generated from journal.proto (tools/journal_proto_processor.cpp): fields in
declaration order, strings as ``char const*`` (null when an optional value is absent), ``bool`` as one byte,
repeated messages as a null-terminated array of pointers.

The Linux principia.so is built with clang and links libc++ dynamically: Lichnerowicz and Lie need libc++ 21
(``std::__1::__hash_memory``), which older distributions do not ship; point ``LD_LIBRARY_PATH`` at a newer one
(e.g. conda-forge ``libcxx``) before starting Hermes. The Windows principia.dll has no such dependency.
"""

import ctypes
import multiprocessing
import os
import sys
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hermes.i18n import tr
from hermes.process import in_daemon

DAY = 86400.0

# Versions whose interface this module was checked against (``GetVersion``). Others are refused unless the caller
# allows them: a changed signature makes the library CHECK-fail or, worse, compute something else.
TESTED_VERSIONS = (
    "2026091103-Lévy-0-gc6db14e961191ce8fd931d3302bfa7f7e80d0ecd",
    "2026101016-Lichnerowicz-0-g759238feafbefab3c5382215ed19322048cf8467",
    "2026110907-Lie-0-g242a88d95867b9d39557ed1a40269f51d979cdea",
)

LIBRARY_ENV = "HERMES_PRINCIPIA_LIBRARY"   # explicit path to principia.dll / principia.so
# The user's choice about an untested library (the window asks once per version, ``hermes.gui.principia_version``),
# for this process and its child processes: the version used anyway, or the library file not used (Hermes' port).
APPROVED_ENV = "HERMES_PRINCIPIA_APPROVED"
REJECTED_ENV = "HERMES_PRINCIPIA_REJECTED"
VARIANTS = ("x64_AVX_FMA", "x64")
_PLATFORMS = {"win32": ("Windows", "principia.dll"), "linux": ("Linux", "principia.so"),
              "darwin": ("macOS", "principia.so")}
_STDERR_ERROR = 2                          # absl::LogSeverity::kError: keep INFO and WARNING out of the log
_LOG_WARNING = 1                           # absl::LogSeverity::kWarning: INFO messages are not even formatted


class NativeError(RuntimeError):
    """The library could not be found, loaded or run."""


class UntestedVersion(NativeError):
    """The library's version is not in TESTED_VERSIONS."""

    def __init__(self, ver):
        super().__init__(tr("principia.native_untested_version", version=ver))
        self.version = ver


# --- C structs (serialization/journal.proto) ---------------------------------------------------------------

class XYZ(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class QP(ctypes.Structure):
    _fields_ = [("q", XYZ), ("p", XYZ)]


class WXYZ(ctypes.Structure):
    _fields_ = [("w", ctypes.c_double), ("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class BodyGeopotentialElement(ctypes.Structure):
    _fields_ = [("degree", ctypes.c_char_p), ("order", ctypes.c_char_p), ("cos", ctypes.c_char_p),
                ("j", ctypes.c_char_p), ("sin", ctypes.c_char_p)]


BODY_STRING_FIELDS = ("name", "gravitational_parameter", "reference_instant", "min_radius", "mean_radius",
                      "max_radius", "atmosphere_depth")
BODY_OPTIONAL_FIELDS = ("axis_right_ascension", "axis_declination", "reference_angle", "angular_frequency",
                        "reference_radius", "j2")


class BodyParameters(ctypes.Structure):
    _fields_ = ([(f, ctypes.c_char_p) for f in BODY_STRING_FIELDS]
                + [("has_ocean", ctypes.c_bool)]
                + [(f, ctypes.c_char_p) for f in BODY_OPTIONAL_FIELDS]
                + [("geopotential", ctypes.POINTER(ctypes.POINTER(BodyGeopotentialElement)))])


class ConfigurationAccuracyParameters(ctypes.Structure):
    _fields_ = [("fitting_tolerance", ctypes.c_char_p), ("geopotential_tolerance", ctypes.c_char_p)]


class ConfigurationDownsamplingParameters(ctypes.Structure):
    _fields_ = [("tolerance", ctypes.c_char_p)]


class ConfigurationFixedStepParameters(ctypes.Structure):
    _fields_ = [("fixed_step_size_integrator", ctypes.c_char_p), ("integration_step_size", ctypes.c_char_p)]


class ConfigurationAdaptiveStepParameters(ctypes.Structure):
    _fields_ = [("adaptive_step_size_integrator", ctypes.c_char_p),
                ("length_integration_tolerance", ctypes.c_char_p),
                ("speed_integration_tolerance", ctypes.c_char_p)]


# Vessels and flight plans (``flight``).

_P = ctypes.c_void_p
_S = ctypes.c_char_p
_SIGNATURES = {
    "GetVersion": (None, [ctypes.POINTER(ctypes.c_char_p)] * 3),
    "GetCPUIDFeatureFlags": (None, [ctypes.POINTER(ctypes.c_bool)] * 2),
    "SetStderrLogging": (None, [ctypes.c_int]),
    "SetSuppressedLogging": (None, [ctypes.c_int]),
    "NewPlugin": (_P, [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double]),
    "InitializeDownsamplingParameters": (None, [_P, ctypes.POINTER(ConfigurationDownsamplingParameters)]),
    "InitializeEphemerisParameters": (None, [_P, ctypes.POINTER(ConfigurationAccuracyParameters),
                                             ctypes.POINTER(ConfigurationFixedStepParameters)]),
    "InitializeHistoryParameters": (None, [_P, ctypes.POINTER(ConfigurationFixedStepParameters)]),
    "InitializePsychohistoryParameters": (None, [_P, ctypes.POINTER(ConfigurationAdaptiveStepParameters)]),
    "InsertCelestialAbsoluteCartesian": (None, [_P, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                                ctypes.POINTER(BodyParameters)] + [ctypes.c_char_p] * 6),
    "EndInitialization": (None, [_P]),
    "AdvanceTime": (None, [_P, ctypes.c_double, ctypes.c_double]),
    "CurrentTime": (ctypes.c_double, [_P]),
    "CelestialFromParent": (QP, [_P, ctypes.c_int]),
    "CelestialSphereRotation": (WXYZ, [_P]),
    "DeletePlugin": (None, [ctypes.POINTER(_P)]),
}
# Since Lie the bodies are identified by the CityHash64 of their names instead of an int index.
_CITY_SIGNATURES = {
    "CityHash64": (ctypes.c_uint64, [ctypes.c_char_p]),
    "InsertCelestialAbsoluteCartesian": (None, [_P, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
                                                ctypes.POINTER(BodyParameters)] + [ctypes.c_char_p] * 6),
    "CelestialFromParent": (QP, [_P, ctypes.c_uint64]),
}


_LOADED = {}                   # path -> library loaded in this process


def load(path):
    """The library at ``path`` with the functions used here declared (``lib.principia__<Method>``), loaded once per
    process. Only in a child process: the library starts threads and aborts on any CHECK."""
    path = str(path)
    lib = _LOADED.get(path)
    if lib is None:
        lib = ctypes.CDLL(path)
        lib.hermes_cities = hasattr(lib, "principia__CityHash64")
        signatures = {**_SIGNATURES, **_CITY_SIGNATURES} if lib.hermes_cities else _SIGNATURES
        for name, (restype, argtypes) in signatures.items():
            f = getattr(lib, "principia__" + name)
            f.restype, f.argtypes = restype, argtypes
        lib.principia__SetStderrLogging(_STDERR_ERROR)
        lib.principia__SetSuppressedLogging(_LOG_WARNING)
        _LOADED[path] = lib
    return lib


def load_tested(path, allow_untested=False):
    """(library, version) of ``path``; UntestedVersion unless its version is in TESTED_VERSIONS, approved by the user
    (``set_choice``) or allowed."""
    lib = load(path)
    _build_date, ver, _platform = version(lib)
    if ver not in TESTED_VERSIONS and ver != os.environ.get(APPROVED_ENV) and not allow_untested:
        raise UntestedVersion(ver)
    return lib, ver


def set_choice(approved=None, rejected=None):
    """The user's choice for this process and its future child processes: ``approved`` - an untested version used
    anyway, ``rejected`` - the path of a library not used (the body motion then comes from Hermes' port)."""
    for env, value in ((APPROVED_ENV, approved), (REJECTED_ENV, rejected)):
        if value:
            os.environ[env] = str(value)
        else:
            os.environ.pop(env, None)


def rejected(path):
    """Whether the user chose not to use the library at ``path`` (``set_choice``)."""
    chosen = os.environ.get(REJECTED_ENV)
    return bool(chosen) and Path(chosen) == Path(path)


def version(lib):
    """(build date, version, platform) from ``GetVersion``."""
    out = [ctypes.c_char_p() for _ in range(3)]
    lib.principia__GetVersion(*(ctypes.byref(c) for c in out))
    return tuple(c.value.decode("utf-8", errors="replace") for c in out)


# --- plugin from the configuration files -------------------------------------------------------------------

@dataclass
class BodySpec:
    """One ``InsertCelestialAbsoluteCartesian`` call: strings exactly as in the files (the adapter passes the
    ConfigNode values verbatim and Principia parses the units)."""
    index: int
    parent: int | None
    params: dict               # BODY_STRING_FIELDS + BODY_OPTIONAL_FIELDS -> str or None
    geopotential: list         # [{degree, order, cos, j, sin}] in file order
    state: tuple               # x, y, z, vx, vy, vz


@dataclass
class PluginSpec:
    """Everything the library needs to build the plugin, as plain data (picklable for the child process)."""
    game_epoch: str
    solar_system_epoch: str
    game_epoch_tt: float       # [MJD2000 TT]
    epoch_tt: float            # solar_system_epoch [MJD2000 TT]
    numerics: dict             # block name -> {key: str} of sol_numerics_blueprint.cfg (missing blocks absent)
    bodies: list = field(default_factory=list)   # [BodySpec], the Sun first
    source: str = ""           # directory of the files

    @property
    def names(self):
        return [b.params["name"] for b in self.bodies]

    def game_time(self, t):
        """Game time [s] (``AdvanceTime``) of t [MJD2000 TT]."""
        return (np.asarray(t, dtype=float) - self.game_epoch_tt) * DAY


_NUMERICS_KEYS = {
    "downsampling": ("tolerance",),
    "ephemeris": ("fixed_step_size_integrator", "integration_step_size", "fitting_tolerance",
                  "geopotential_tolerance"),
    "history": ("fixed_step_size_integrator", "integration_step_size"),
    "psychohistory": ("adaptive_step_size_integrator", "length_integration_tolerance",
                      "speed_integration_tolerance"),
}


def plugin_spec(config_dir=None):
    """``PluginSpec`` of the Principia configuration at ``config_dir`` (a folder with the files or Module Manager's cache;
    None: as ``config.find_config_dir``).

    Bodies: those of the initial state that the RSS game has (``config.ABSENT_FROM_GAME`` left out, as Principia
    only inserts KSP's bodies), parents as in Hermes (``config.parents``, the same tree as the game's).
    The KSP-only values: mean radius = the geopotential reference radius (1 m without one), no atmosphere, no ocean;
    they only matter for vessels (see the module docstring)."""
    from hermes.principia.config import parents
    from hermes.principia import config as cfg

    d = cfg.find_config_dir(config_dir)
    system = cfg.load_system(d)
    texts = cfg.config_texts(d)
    gravity = cfg.find_node(cfg.parse_config(texts.gravity), cfg.GRAVITY_NODE)
    state = cfg.find_node(cfg.parse_config(texts.state), cfg.STATE_NODE)
    numerics = {}
    if texts.numerics is not None:
        blueprint = cfg.find_node(cfg.parse_config(texts.numerics), cfg.NUMERICS_NODE)
        for block, keys in _NUMERICS_KEYS.items():
            nodes = cfg.nodes(blueprint, block)
            if nodes:
                values = {k: cfg.value(nodes[0], k) for k in keys}
                missing = [k for k, v in values.items() if v is None]
                if missing:
                    raise ValueError(tr("principia.native_numerics_missing", block=block, keys=", ".join(missing)))
                numerics[block] = values

    gravity_nodes = {cfg.value(g, "name"): g for g in cfg.nodes(gravity, "body")}
    state_nodes = {cfg.value(s, "name"): s for s in cfg.nodes(state, "body")}
    parent_of = parents(system)
    bodies = []
    for i, body in enumerate(system.bodies):
        g = gravity_nodes[body.name]
        s = state_nodes[body.name]
        params = {k: cfg.value(g, k) for k in ("gravitational_parameter", "reference_instant",
                                               *BODY_OPTIONAL_FIELDS)}
        params["name"] = body.name
        # Principia wants a mean radius exactly when there is a reference instant (SolarSystem::Check).
        radius = (params["reference_radius"] or "1 m") if params["reference_instant"] else None
        params["min_radius"] = params["mean_radius"] = params["max_radius"] = radius
        params["atmosphere_depth"] = "0 m"
        geopotential = []
        for row in cfg.nodes(g, "geopotential_row"):
            for col in cfg.nodes(row, "geopotential_column"):
                geopotential.append({"degree": cfg.value(row, "degree"), "order": cfg.value(col, "order"),
                                     "cos": cfg.value(col, "cos"), "j": cfg.value(col, "j"),
                                     "sin": cfg.value(col, "sin")})
        bodies.append(BodySpec(index=i, parent=None if i == 0 else parent_of[i], params=params,
                               geopotential=geopotential,
                               state=tuple(cfg.value(s, k) for k in ("x", "y", "z", "vx", "vy", "vz"))))
    return PluginSpec(game_epoch=cfg.value(state, "game_epoch"),
                      solar_system_epoch=cfg.value(state, "solar_system_epoch"),
                      game_epoch_tt=system.game_epoch, epoch_tt=system.epoch, numerics=numerics, bodies=bodies,
                      source=str(d))


def _b(text):
    return None if text is None else text.encode("utf-8")


def celestial_ids(lib, spec):
    """{``BodySpec.index``: the identifier ``lib`` knows the body by}: the CityHash64 of its name where the library
    has ``CityHash64`` (since Lie), the index itself before."""
    if not lib.hermes_cities:
        return {b.index: b.index for b in spec.bodies}
    ids = {b.index: lib.principia__CityHash64(_b(b.params["name"])) for b in spec.bodies}
    if len(set(ids.values())) != len(ids):       # the plugin would CHECK-fail on the second insertion
        raise NativeError(tr("principia.native_city_collision"))
    return ids


def build_plugin(lib, spec, planetarium_rotation_deg=0.0):
    """Plugin pointer built from ``spec`` like ``ResetPlugin`` does for a new game."""
    plugin = lib.principia__NewPlugin(_b(spec.game_epoch), _b(spec.solar_system_epoch), planetarium_rotation_deg)
    n = spec.numerics
    if "downsampling" in n:
        lib.principia__InitializeDownsamplingParameters(plugin, ctypes.byref(
            ConfigurationDownsamplingParameters(_b(n["downsampling"]["tolerance"]))))
    if "ephemeris" in n:
        e = n["ephemeris"]
        lib.principia__InitializeEphemerisParameters(
            plugin,
            ctypes.byref(ConfigurationAccuracyParameters(_b(e["fitting_tolerance"]),
                                                         _b(e["geopotential_tolerance"]))),
            ctypes.byref(ConfigurationFixedStepParameters(_b(e["fixed_step_size_integrator"]),
                                                          _b(e["integration_step_size"]))))
    if "history" in n:
        h = n["history"]
        lib.principia__InitializeHistoryParameters(plugin, ctypes.byref(
            ConfigurationFixedStepParameters(_b(h["fixed_step_size_integrator"]), _b(h["integration_step_size"]))))
    if "psychohistory" in n:
        p = n["psychohistory"]
        lib.principia__InitializePsychohistoryParameters(plugin, ctypes.byref(ConfigurationAdaptiveStepParameters(
            _b(p["adaptive_step_size_integrator"]), _b(p["length_integration_tolerance"]),
            _b(p["speed_integration_tolerance"]))))
    ids = celestial_ids(lib, spec)
    id_type = ctypes.c_uint64 if lib.hermes_cities else ctypes.c_int
    for body in spec.bodies:
        elements = [BodyGeopotentialElement(*(_b(e[k]) for k in ("degree", "order", "cos", "j", "sin")))
                    for e in body.geopotential]
        # Null-terminated array of pointers, as the adapter's RepeatedMarshaler (also when empty).
        array = (ctypes.POINTER(BodyGeopotentialElement) * (len(elements) + 1))(
            *(ctypes.pointer(e) for e in elements), None)
        params = BodyParameters(
            *(_b(body.params[f]) for f in BODY_STRING_FIELDS), False,
            *(_b(body.params[f]) for f in BODY_OPTIONAL_FIELDS),
            ctypes.cast(array, ctypes.POINTER(ctypes.POINTER(BodyGeopotentialElement))))
        parent = None if body.parent is None else ctypes.byref(id_type(ids[body.parent]))
        lib.principia__InsertCelestialAbsoluteCartesian(plugin, ids[body.index], parent, ctypes.byref(params),
                                                        *(_b(v) for v in body.state))
    lib.principia__EndInitialization(plugin)
    return plugin


# --- axes ----------------------------------------------------------------------------------------------------

def alice_sun_to_icrs(wxyz, v):
    """``AliceSun`` vector(s) v (..., 3) to ICRS with ``CelestialSphereRotation`` (w, x, y, z).

    ``CelestialSphereRotation`` = sun_looking_glass⁻¹ ∘ PlanetariumRotation ∘ celestial_mirror (ksp_plugin/plugin.cpp),
    both mirrors swapping y and z, so PlanetariumRotation⁻¹ = S ∘ R⁻¹ ∘ S (Talaria, src/Talaria/Frames.cs)."""
    q = np.asarray(wxyz, dtype=float)
    q = q / np.linalg.norm(q)
    w, u = q[0], -q[1:]                        # conjugate: R⁻¹
    s = np.asarray(v, dtype=float)[..., [0, 2, 1]]
    t = 2.0 * np.cross(u, s)
    r = s + w * t + np.cross(u, t)
    return r[..., [0, 2, 1]]


# --- child process -----------------------------------------------------------------------------------------

@dataclass
class Samples:
    """Body states from the library: relative to the parent, ICRS axes [m, m/s]."""
    version: str
    library: str
    names: list                # bodies (not the Sun), in spec order
    parents: list              # their parents' names
    t: np.ndarray              # (n,) [MJD2000 TT]
    q: np.ndarray              # (n, bodies, 3)
    p: np.ndarray              # (n, bodies, 3)

    def state(self, name, k):
        """(q, p) of body ``name`` relative to its parent at sample k."""
        i = self.names.index(name)
        return self.q[k, i], self.p[k, i]


def _stderr_to(log_path):
    """Sends file descriptor 2 (Principia's CHECK messages, Python's traceback) to ``log_path``. Binary on Windows:
    a text-mode descriptor would turn the "\r\n" Python already writes into "\r\r\n" (blank lines in the log)."""
    log = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o644)
    os.dup2(log, 2)


def compute_states(library, spec, game_times, allow_untested=False, stop=None, on_progress=None, bodies=None,
                   full=()):
    """In this process (a child: see the module docstring): build the plugin, advance through ``game_times`` [s] and
    return {q, p (n, bodies, 3) relative to the parent in ICRS axes, version}. stop - threading.Event (checked
    between the times: Cancelled), on_progress(k) - after time k.

    ``bodies``: indices (among the bodies without the Sun, in spec order) of the bodies read at every time; q and p
    then hold only them, and every body is read only at the times ``full`` (indices, increasing), returned as
    "full_q", "full_p" (len(full), all bodies, 3). So a long pass that needs a few bodies at most times holds no
    array of every body at every time. Only ``AdvanceTime`` moves the plugin's integration: reading fewer bodies
    gives the same values as reading all."""
    from hermes.cancel import Cancelled
    lib, ver = load_tested(library, allow_untested)
    plugin = ctypes.c_void_p(build_plugin(lib, spec))
    out = {"version": np.array(ver)}
    try:
        everybody = [b for b in spec.bodies if b.parent is not None]
        ids = celestial_ids(lib, spec)
        read = list(range(len(everybody))) if bodies is None else [int(i) for i in bodies]
        q = np.empty((len(game_times), len(read), 3))
        p = np.empty_like(q)
        raw = np.empty((len(everybody), 6))
        raw_read = np.empty((len(read), 6))
        slot = None                # time index -> row of full_q / full_p, -1: only the bodies ``read``
        if bodies is not None:
            full = np.asarray(full, dtype=int)
            full_q = np.empty((len(full), len(everybody), 3))
            full_p = np.empty_like(full_q)
            slot = np.full(len(game_times), -1)
            slot[full] = np.arange(len(full))
        for k, t in enumerate(game_times):
            if stop is not None and stop.is_set():
                raise Cancelled()
            lib.principia__AdvanceTime(plugin, float(t), 0.0)
            rot = lib.principia__CelestialSphereRotation(plugin)
            wxyz = (rot.w, rot.x, rot.y, rot.z)
            if slot is None or slot[k] >= 0:
                for i, b in enumerate(everybody):
                    s = lib.principia__CelestialFromParent(plugin, ids[b.index])
                    raw[i] = (s.q.x, s.q.y, s.q.z, s.p.x, s.p.y, s.p.z)
                all_q = alice_sun_to_icrs(wxyz, raw[:, :3])
                all_p = alice_sun_to_icrs(wxyz, raw[:, 3:])
                if slot is None:
                    q[k], p[k] = all_q, all_p
                else:
                    full_q[slot[k]], full_p[slot[k]] = all_q, all_p
                    q[k], p[k] = all_q[read], all_p[read]
            else:
                for j, i in enumerate(read):
                    s = lib.principia__CelestialFromParent(plugin, ids[everybody[i].index])
                    raw_read[j] = (s.q.x, s.q.y, s.q.z, s.p.x, s.p.y, s.p.z)
                q[k] = alice_sun_to_icrs(wxyz, raw_read[:, :3])
                p[k] = alice_sun_to_icrs(wxyz, raw_read[:, 3:])
            if on_progress is not None:
                on_progress(k)
    finally:
        lib.principia__DeletePlugin(ctypes.byref(plugin))
    out.update(q=q, p=p)
    if slot is not None:
        out.update(full_q=full_q, full_p=full_p)
    return out


def _worker(library, spec, game_times, allow_untested, bodies, full, out_path, log_path):
    """Child process: ``compute_states`` written to ``out_path``."""
    _stderr_to(log_path)
    try:
        np.savez(out_path, **compute_states(library, spec, game_times, allow_untested, bodies=bodies, full=full))
    except UntestedVersion as e:
        np.savez(out_path, untested=np.array(e.version))
    except Exception:
        os.write(2, traceback.format_exc().encode("utf-8", errors="replace"))
        raise


def _log_tail(path, lines=20):
    """The last ``lines`` lines of the child's stderr without the frames of a CHECK stack trace ("@ <address> ..."):
    on Windows they have no symbols and would push the CHECK message itself out of the tail."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    kept = [line for line in text.strip().splitlines() if not line.lstrip().startswith("@ ")]
    return "\n".join(kept[-lines:])


def run_child(target, args, timeout=None):
    """Runs ``target(*args, out_path, log_path)`` in a spawned process; returns the npz it wrote (dict).
    NativeError with the end of the child's stderr when it crashed, timed out or wrote nothing."""
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="hermes_principia_") as tmp:
        out_path, log_path = os.path.join(tmp, "out.npz"), os.path.join(tmp, "stderr.log")
        proc = ctx.Process(target=target, args=(*args, out_path, log_path), daemon=True)
        proc.start()
        proc.join(timeout)
        if proc.is_alive():
            proc.kill()
            proc.join()
            raise NativeError(tr("principia.native_timeout", seconds=timeout, log=_log_tail(log_path)))
        if proc.exitcode != 0 or not os.path.exists(out_path):
            raise NativeError(tr("principia.native_crashed", code=proc.exitcode, log=_log_tail(log_path)))
        with np.load(out_path) as data:
            return {k: data[k] for k in data.files}


def sample(times, config_dir=None, library=None, spec=None, allow_untested=False, timeout=None, game_times=None,
           stop=None, on_progress=None):
    """``Samples`` at ``times`` [MJD2000 TT, increasing, after Principia's initial time] from the library
    (``find_library()`` when None), the plugin built from the files in ``config_dir`` (or ``spec``). In a spawned
    process, or in this one when it is a daemon (``in_daemon``); only then do ``stop`` and ``on_progress(k)``
    (``compute_states``) work and ``timeout`` [s] does not.

    ``game_times`` [s]: the same instants as game times, when they are known exactly (e.g. Talaria requests); the
    library then advances to them instead of to ``times`` converted back, which MJD2000 days round by up to ~0.15 µs
    (millimetres for the inner planets)."""
    spec, library, t, data = _states(times, config_dir, library, spec, allow_untested, timeout, game_times, stop,
                                     on_progress)
    bodies = [b for b in spec.bodies if b.parent is not None]
    return _samples(spec, library, data, bodies, t, data["q"], data["p"])


def sample_parts(times, bodies, full, config_dir=None, library=None, spec=None, allow_untested=False, timeout=None,
                 stop=None, on_progress=None):
    """``sample`` that reads only the ``bodies`` (names, not the Sun) at every time and every body only at the times
    ``full`` (indices into ``times``, increasing): (``Samples`` of the ``bodies`` at ``times``, ``Samples`` of every
    body at those times). The values are those ``sample`` gives (``compute_states``)."""
    spec = spec or plugin_spec(config_dir)
    everybody = [b for b in spec.bodies if b.parent is not None]
    names = [b.params["name"] for b in everybody]
    read = sorted(names.index(name) for name in bodies)
    full = np.asarray(full, dtype=int)
    spec, library, t, data = _states(times, config_dir, library, spec, allow_untested, timeout, None, stop,
                                     on_progress, read, full)
    return (_samples(spec, library, data, [everybody[i] for i in read], t, data["q"], data["p"]),
            _samples(spec, library, data, everybody, t[full], data["full_q"], data["full_p"]))


def _states(times, config_dir, library, spec, allow_untested, timeout, game_times, stop, on_progress, bodies=None,
            full=()):
    """(spec, library path, times, ``compute_states`` of the library) for ``sample`` and ``sample_parts``."""
    spec = spec or plugin_spec(config_dir)
    library = Path(library or find_library())
    t = np.asarray(times, dtype=float).ravel()
    if len(t) == 0 or t[0] <= spec.epoch_tt or np.any(np.diff(t) <= 0):
        raise ValueError(tr("principia.native_times_increasing"))
    game = spec.game_time(t) if game_times is None else np.asarray(game_times, dtype=float).ravel()
    if game.shape != t.shape or np.any(np.diff(game) <= 0):
        raise ValueError(tr("principia.native_times_increasing"))
    if in_daemon():
        data = compute_states(str(library), spec, game, allow_untested, stop=stop, on_progress=on_progress,
                              bodies=bodies, full=full)
    else:
        data = run_child(_worker, (str(library), spec, game, allow_untested, bodies, full), timeout)
    if "untested" in data:
        raise UntestedVersion(str(data["untested"]))
    return spec, library, t, data


def _samples(spec, library, data, bodies, t, q, p):
    return Samples(version=str(data["version"]), library=str(library),
                   names=[b.params["name"] for b in bodies],
                   parents=[spec.bodies[b.parent].params["name"] for b in bodies], t=t, q=q, p=p)


# --- finding the library -----------------------------------------------------------------------------------

def library_dir(ksp_dir=None):
    """GameData/Principia/<platform> of the KSP folder (None: the folder from the settings, or outside the app - e.g.
    tools/principia_native_check.py - the typical install, as ``config.find_config_dir``)."""
    from hermes.game import install
    platform_dir, _ = _PLATFORMS.get(sys.platform, _PLATFORMS["linux"])
    ksp = ksp_dir or install.ksp_dir() or install.default_ksp_dir()
    return Path(ksp) / "GameData" / "Principia" / platform_dir


def _cpu_flags(library, out_path, log_path):
    _stderr_to(log_path)
    lib = load(library)
    avx, fma = ctypes.c_bool(), ctypes.c_bool()
    lib.principia__GetCPUIDFeatureFlags(ctypes.byref(avx), ctypes.byref(fma))
    np.savez(out_path, avx=avx.value, fma=fma.value)


def _version_worker(library, out_path, log_path):
    _stderr_to(log_path)
    np.savez(out_path, version=np.array(version(load(library))[1]))


def library_version(path):
    """Version (``GetVersion``) of the library at ``path``, read in a child process."""
    return str(run_child(_version_worker, (str(path),), timeout=60)["version"])


def has_fma(x64_library):
    """Whether the processor has FMA, as Principia's loader asks the ``x64`` library (``GetCPUIDFeatureFlags``).
    numpy's own CPUID reading when it has one (no process to spawn: also in a daemon process), otherwise the library
    in a child process."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__
        return bool(__cpu_features__["FMA3"])
    except (ImportError, KeyError):
        pass
    if in_daemon():
        return False
    return bool(run_child(_cpu_flags, (str(x64_library),), timeout=60)["fma"])


def find_library(ksp_dir=None, variant=None):
    """Path of principia.dll / principia.so: ``HERMES_PRINCIPIA_LIBRARY``, else the variant the game loads from the
    KSP folder - like ksp_plugin_adapter/loader.cs, ``x64_AVX_FMA`` when the processor has FMA (``has_fma``; FMA
    changes the rounding of polynomial evaluations), ``x64`` otherwise. ``variant`` forces one of ``VARIANTS``."""
    explicit = os.environ.get(LIBRARY_ENV)
    if explicit and variant is None:
        if not Path(explicit).is_file():
            raise NativeError(tr("principia.native_library_not_found", path=explicit))
        return Path(explicit)
    base = library_dir(ksp_dir)
    name = _PLATFORMS.get(sys.platform, _PLATFORMS["linux"])[1]
    paths = {v: base / v / name for v in VARIANTS}
    if variant is not None:
        if not paths[variant].is_file():
            raise NativeError(tr("principia.native_library_not_found", path=paths[variant]))
        return paths[variant]
    if not paths["x64"].is_file():
        raise NativeError(tr("principia.native_library_not_found", path=paths["x64"]))
    if paths["x64_AVX_FMA"].is_file() and has_fma(paths["x64"]):
        return paths["x64_AVX_FMA"]
    return paths["x64"]
