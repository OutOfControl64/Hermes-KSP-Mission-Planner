"""Solar System model from Principia's configuration files (Real Solar System).

Principia describes the game world with files in GameData/Principia/real_solar_system/:

  * gravity_model.cfg            - μ, rotation axis and oblateness (geopotential) of each body,
  * initial_state_jd_*.cfg       - body positions and velocities at the initial instant
                                   (barycentric equatorial ICRF, JD in the TT scale) and
                                   game_epoch - the instant from which the game counts UT time,
  * sol_numerics_blueprint.cfg   - body-motion integrator, its step and the geopotential
                                   damping tolerance (no file = RSS defaults).

From this state Principia integrates the bodies' motion itself, so to compute "as in the game"
we start from the same data rather than from the DE440 ephemerides.

The game reads these files only when Module Manager loads them: their nodes carry ``:NEEDS[RealSolarSystem]``. A
planet pack other than RSS (e.g. Sol) brings its own Principia nodes as Module Manager patches instead, and Principia's
files stay inactive. Hermes then reads the nodes the game really loaded from Module Manager's cache
(GameData/ModuleManager.ConfigCache, written at the game start). An RSS install keeps its files (the same texts, so the
same caches as before). The bodies' radii come from the Kopernicus configuration in the same cache with any planet pack,
RSS too (``game_radii``).

The files use the KSP ConfigNode format: blocks ``name { ... }`` and lines ``key = value``,
with values carrying units (``km``, ``km^3/s^2``, ``deg``, ``JD2451545.0``).
"""

import hashlib
import math
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from hermes.astro.formulas import soi_radius
from hermes.game import install
from hermes.i18n import tr

JD_MJD2000 = 2451544.5   # JD for MJD2000 = 0 (2000-01-01 00:00)

GRAVITY_FILE = "gravity_model.cfg"
INITIAL_STATE_GLOB = "initial_state_jd_*.cfg"
NUMERICS_FILE = "sol_numerics_blueprint.cfg"
CONFIG_CACHE = "ModuleManager.ConfigCache"
GRAVITY_NODE = "principia_gravity_model"
STATE_NODE = "principia_initial_state"
NUMERICS_NODE = "principia_numerics_blueprint"
# Module Manager's cache older than a file it was built from by more than this [s]: the game has not been started
# since the file changed, so the cache does not hold what the next game will load.
CACHE_STALE_S = 2.0
# Bodies of the Principia files that the RSS game does not have. Principia integrates only the bodies that exist in
# KSP, so Hermes leaves them out too: Eris's tidal pull alone moved Neptune 400 m from the game by 1969.
ABSENT_FROM_GAME = frozenset({"Eris"})

_SUBDIRS = ["", "real_solar_system", "Principia/real_solar_system", "GameData/Principia/real_solar_system"]

# Units -> multiplier to SI (m, s, rad).
_UNITS = {
    "": 1.0,
    "m": 1.0,
    "km": 1e3,
    "m/s": 1.0,
    "km/s": 1e3,
    "m^3/s^2": 1.0,
    "km^3/s^2": 1e9,
    "deg": math.pi / 180.0,
    "rad": 1.0,
    "deg/d": math.pi / 180.0 / 86400.0,
    "rad/s": 1.0,
    "s": 1.0,
    "min": 60.0,
    "h": 3600.0,
    "d": 86400.0,
    "mm": 1e-3,
    "mm/s": 1e-3,
}
_NEEDS = re.compile(r":NEEDS\[([^\]]*)\]", re.IGNORECASE)
_NUMBER = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*$")


class ConfigError(FileNotFoundError):
    """The Principia configuration of a KSP install that Hermes cannot use (the message says why and what to do)."""


@dataclass
class PrincipiaBody:
    name: str
    mu: float                  # [m^3/s^2]
    axis_ra: float             # right ascension of the north pole [rad], ICRF
    axis_dec: float            # declination of the pole [rad]
    reference_radius: float | None   # geopotential reference radius [m]
    j2: float                  # J2 oblateness (0 = spherical body)
    r0: np.ndarray             # position at the initial instant [m], barycentric equatorial ICRF
    v0: np.ndarray             # velocity [m/s]
    # Full geopotential: ((n, m, C̄nm, S̄nm), ...) - normalized coefficients (like "cos"/"sin"
    # in the file; "j" converted to C̄n0 = −J/√(2n+1)), degrees n ≥ 2.
    geopotential: tuple = ()
    # Rotation: prime meridian angle W = reference_angle + angular_frequency · (t − reference_instant),
    # measured along the body's equator from its ascending node on the ICRF equator (IAU convention).
    reference_angle: float = 0.0       # [rad]
    angular_frequency: float = 0.0     # [rad/s]
    reference_instant: float = 0.0     # [MJD2000 TT]

    @property
    def pole(self):
        """Unit vector of the rotation axis in ICRF."""
        c = math.cos(self.axis_dec)
        return np.array([c * math.cos(self.axis_ra), c * math.sin(self.axis_ra), math.sin(self.axis_dec)])

    def equator_axes(self):
        """(Q, Y, P): ascending node of the body's equator on the ICRF equator (pole RA + 90°, as in IAU),
        the axis in the equatorial plane 90° further on, and the pole - all in ICRF. The prime
        meridian at time t lies in the direction cos W·Q + sin W·Y."""
        q = np.array([-math.sin(self.axis_ra), math.cos(self.axis_ra), 0.0])
        p = self.pole
        return q, np.cross(p, q), p


@dataclass
class Numerics:
    """Body-motion integration in Principia (the "ephemeris" block of sol_numerics_blueprint.cfg)."""
    integrator: str = "QUINLAN_TREMAINE_1990_ORDER_12"
    step: float = 600.0                        # step [s]
    geopotential_tolerance: float = 2.0 ** -24  # ε for damping geopotential harmonics
    fitting_tolerance: float = 1e-3            # [m] Chebyshev polynomial fit (description only)
    found: bool = False                        # False: no file, RSS defaults

    def key(self):
        return f"{self.integrator}|{self.step!r}|{self.geopotential_tolerance!r}"


@dataclass
class PrincipiaSystem:
    bodies: list               # [PrincipiaBody], Sun first
    epoch: float               # instant of the initial state [MJD2000, TT]
    source: Path               # directory with the files
    fingerprint: str           # hash of the file contents (cache key)
    game_epoch: float | None = None   # instant UT = 0 in the game [MJD2000, TT] ("game_epoch")
    numerics: Numerics = field(default_factory=Numerics)
    # Probe flight physics (nbody.FlightPhysics, set by ``nbody.principia_flight``): geopotential with damping as in
    # Principia. None = the bodies alone (point masses and J2: the body model of ``nbody.Ephemeris``; no flight flies
    # there since 0.43.0). Does not affect body motion from 1950 (BodyCache).
    flight: object = None
    # Body radii in the game (Kopernicus) {Principia name: [m]}, read with a configuration from Module Manager's cache;
    # empty for Principia's files (RSS: the radii of ``astro.bodies.CATALOG``).
    radii: dict = field(default_factory=dict)

    def index(self, name):
        for i, b in enumerate(self.bodies):
            if b.name.lower() == name.lower():
                return i
        raise KeyError(name)

    def body(self, name):
        return self.bodies[self.index(name)]


# --- ConfigNode parser -----------------------------------------------------------

def parse_config(text):
    """ConfigNode text -> node {"values": [(key, text)], "nodes": [(name, node)]}."""
    root = {"values": [], "nodes": []}
    stack = [root]
    pending = None             # name of the block whose "{" is on the next line
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].strip()
        while line:
            if line.startswith("}"):
                if len(stack) == 1:
                    raise ValueError(tr("principia.unmatched_closing_brace_principia"))
                stack.pop()
                line = line[1:].strip()
                continue
            if line.startswith("{"):
                node = {"values": [], "nodes": []}
                stack[-1]["nodes"].append((pending or "", node))
                stack.append(node)
                pending = None
                line = line[1:].strip()
                continue
            if "=" in line and ("{" not in line or line.index("=") < line.index("{")):
                key, value = line.split("=", 1)
                stack[-1]["values"].append((key.strip(), value.strip()))
                line = ""
                continue
            if "{" in line:
                name, rest = line.split("{", 1)
                node = {"values": [], "nodes": []}
                stack[-1]["nodes"].append((name.strip(), node))
                stack.append(node)
                line = rest.strip()
                continue
            pending = line
            line = ""
    if len(stack) != 1:
        raise ValueError(tr("principia.unclosed_block_principia_configuration"))
    return root


def _base_name(name):
    """\"principia_gravity_model:NEEDS[RealSolarSystem]\" -> \"principia_gravity_model\"."""
    return name.split(":", 1)[0].strip()


def find_node(node, name):
    for n, child in node["nodes"]:
        if _base_name(n) == name:
            return child
    raise KeyError(name)


def parents(system):
    """For each body, the index of the body it orbits (0 = Sun).

    The parent is the more massive body whose sphere of influence (Laplace) contains the given body
    at the initial time. A body's sphere of influence is computed relative to its own parent (a moon's -
    relative to the planet, not the Sun): otherwise Rhea would "capture" Tethys, and Ariel Miranda.
    """
    bodies = system.bodies
    out, soi = {}, {0: math.inf}
    for j in sorted(range(1, len(bodies)), key=lambda k: -bodies[k].mu):
        b = bodies[j]
        best, best_d = 0, math.inf
        for i in out:
            d = np.linalg.norm(b.r0 - bodies[i].r0)
            if bodies[i].mu > b.mu and d < soi[i] and d < best_d:
                best, best_d = i, d
        out[j] = best
        p = bodies[best]
        soi[j] = soi_radius(np.linalg.norm(b.r0 - p.r0), b.mu, p.mu)
    return dict(sorted(out.items()))


def nodes(node, name):
    return [child for n, child in node["nodes"] if _base_name(n) == name]


def value(node, key, default=None):
    for k, v in node["values"]:
        if k == key:
            return v
    return default


def quantity(text):
    """\"6378.1363 km\" -> 6378136.3 (SI); \"360.98 deg / d\" -> rad/s."""
    m = _NUMBER.match(text)
    if not m:
        raise ValueError(tr("principia.unreadable_value_text", text=repr(text)))
    unit = m.group(2).replace(" ", "")
    if unit not in _UNITS:
        raise ValueError(tr("principia.unknown_unit_principia_file_unit", unit=repr(m.group(2))))
    return float(m.group(1)) * _UNITS[unit]


def number(text):
    """Number from a Principia file, including hexadecimal (\"0x1.0p-24\")."""
    text = text.strip()
    if text.lower().lstrip("+-").startswith("0x"):
        return float.fromhex(text)
    return float(text)


def instant(text):
    """\"JD2433282.500000000\" -> MJD2000."""
    text = text.strip()
    if not text.startswith("JD"):
        raise ValueError(tr("principia.time_unsupported_format_text", text=repr(text)))
    return float(text[2:]) - JD_MJD2000


def _geopotential(body_node):
    """Normalized coefficients (n, m, C̄nm, S̄nm) from geopotential_row / geopotential_column blocks."""
    out = []
    for row in nodes(body_node, "geopotential_row"):
        n = int(value(row, "degree", "0"))
        for col in nodes(row, "geopotential_column"):
            m = int(value(col, "order", "0"))
            if value(col, "j") is not None:
                c, s = -quantity(value(col, "j")) / math.sqrt(2 * n + 1), 0.0
            else:
                c, s = quantity(value(col, "cos", "0")), quantity(value(col, "sin", "0"))
            if n >= 2:
                out.append((n, m, c, s))
    return tuple(sorted(out))


def _j2(body_node):
    """J2 from a body block: "j2 = …" or the degree-2, order-0 geopotential.

    In the geopotential "j" is the unnormalized J2 and "cos" is the normalized C̄20,
    so J2 = −√5·C̄20.
    """
    j2 = value(body_node, "j2")
    if j2 is not None:
        return quantity(j2)
    for row in nodes(body_node, "geopotential_row"):
        if int(value(row, "degree", "0")) != 2:
            continue
        for col in nodes(row, "geopotential_column"):
            if int(value(col, "order", "-1")) != 0:
                continue
            if value(col, "j") is not None:
                return quantity(value(col, "j"))
            if value(col, "cos") is not None:
                return -math.sqrt(5.0) * quantity(value(col, "cos"))
    return 0.0


def parse_numerics(text):
    """The "ephemeris" block of sol_numerics_blueprint.cfg -> Numerics."""
    eph = find_node(find_node(parse_config(text), NUMERICS_NODE), "ephemeris")
    d = Numerics()
    return Numerics(integrator=value(eph, "fixed_step_size_integrator", d.integrator).strip(),
                    step=quantity(value(eph, "integration_step_size", "600 s")),
                    geopotential_tolerance=number(value(eph, "geopotential_tolerance",
                                                        d.geopotential_tolerance.hex())),
                    fitting_tolerance=quantity(value(eph, "fitting_tolerance", "1 mm")),
                    found=True)


# --- reading files ---------------------------------------------------------------

def bundled_dir():
    """Copy of the RSS files bundled with the application (also works in the packaged .exe)."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent.parent))
    return base / "hermes" / "data" / "principia_rss"


def _game_data(path):
    """The GameData folder that contains ``path``, or None (a folder outside a KSP install)."""
    for d in (path, *path.parents):
        if d.name.lower() == "gamedata":
            return d
    return None


def needs_met(node_name, game_data):
    """Whether Module Manager loads a node named ``node_name`` (e.g. "principia_gravity_model:NEEDS[RealSolarSystem]")
    in the install with ``game_data``: every clause of NEEDS ("," or "&": all of them; "|": any; "!": not) names a mod
    folder in GameData ("A/B" - a subfolder). Module Manager also accepts plugin assembly names; Principia's nodes only
    name the RealSolarSystem folder. Always true outside a KSP install."""
    m = _NEEDS.search(node_name)
    if not m or game_data is None:
        return True
    present = {p.name.lower() for p in game_data.iterdir() if p.is_dir()}

    def has(name):
        return (game_data / name).is_dir() if "/" in name else name.lower() in present

    for clause in re.split(r"[,&]", m.group(1)):
        names = [n.strip() for n in clause.split("|") if n.strip()]
        if names and not any(not has(n[1:].strip()) if n.startswith("!") else has(n) for n in names):
            return False
    return True


_NEEDS_CHECKED = {}            # (folder, file and GameData dates) -> _inactive_needs


def _inactive_needs(d):
    """NEEDS of the Principia files in folder ``d`` that the install does not meet ("" - the game loads them). Kept
    while neither the files nor the GameData folder (a mod added or removed) change."""
    game_data = _game_data(d.resolve())
    if game_data is None:
        return ""
    files = (d / GRAVITY_FILE, sorted(d.glob(INITIAL_STATE_GLOB))[0])
    key = (str(d), *(f.stat().st_mtime_ns for f in files), game_data.stat().st_mtime_ns)
    if key not in _NEEDS_CHECKED:
        found = ""
        for path in files:
            root = parse_config(path.read_text(encoding="utf-8", errors="replace"))
            for name, _ in root["nodes"]:
                if _base_name(name) in (GRAVITY_NODE, STATE_NODE) and not needs_met(name, game_data):
                    found = found or _NEEDS.search(name).group(1)
        _NEEDS_CHECKED[key] = found
    return _NEEDS_CHECKED[key]


@dataclass
class CacheScan:
    """What Hermes takes from Module Manager's cache: Principia's nodes and the Kopernicus radii."""
    nodes: dict                # node name -> [(ConfigNode text of the node, parentUrl - its file in GameData)]
    radii: dict                # Kopernicus body name -> radius [m]


_SCANS = {}                    # (path, size, mtime) -> CacheScan


def scan_config_cache(path):
    """Principia's nodes and the Kopernicus body radii from Module Manager's cache (``CacheScan``).

    The cache (tens of MB) holds every node of the game after the patches, each in a ``UrlConfig`` block with the file
    it came from (``parentUrl``). One pass over its lines copies the Principia nodes as text (parsed later like the
    files) and picks ``Kopernicus/Body/Properties/radius``; the result is kept for the same file."""
    path = Path(path)
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key in _SCANS:
        return _SCANS[key]
    wanted = (GRAVITY_NODE, STATE_NODE, NUMERICS_NODE)
    nodes, radii = {}, {}
    stack, pending, url = [], None, None
    copy = None                # lines of the Principia node being copied
    body = None                # {"name", "cbNameLater", "radius"} of the Kopernicus body being read
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.split("//", 1)[0].strip()
            if not line:
                continue
            if "=" in line and ("{" not in line or line.index("=") < line.index("{")):
                k, v = (x.strip() for x in line.split("=", 1))
                depth = len(stack)
                if depth == 1 and k == "parentUrl":
                    url = v
                elif body is not None and depth == 3 and k in ("name", "cbNameLater"):
                    body[k] = v
                elif body is not None and depth == 4 and stack[3] == "Properties" and k == "radius":
                    body["radius"] = v
            elif line.endswith("{"):
                stack.append(line[:-1].strip() or pending or "")
                pending = None
                if len(stack) == 2 and stack[1] in wanted:
                    copy = [stack[1], "{"]
                    continue
                if len(stack) == 3 and stack[1] == "Kopernicus" and stack[2] == "Body":
                    body = {}
            elif line.startswith("}"):
                if copy is not None:
                    copy.append("}")
                    if len(stack) == 2:
                        nodes.setdefault(stack[1], []).append(("\n".join(copy), url))
                        copy = None
                if body is not None and len(stack) == 3:
                    name = body.get("cbNameLater") or body.get("name")
                    try:
                        if name and "radius" in body:
                            radii[name] = float(body["radius"])
                    except ValueError:
                        pass
                    body = None
                if stack:
                    stack.pop()
                if not stack:
                    url = None
                continue
            else:
                pending = line
            if copy is not None:
                copy.append(raw.rstrip("\r\n"))
    scan = CacheScan(nodes=nodes, radii=radii)
    _SCANS[key] = scan
    return scan


def _cache_node(scan, name):
    """(text, parentUrl) of a Principia node in the cache, None when there is none; several - an error (the game
    would not know which one to take)."""
    found = scan.nodes.get(name, [])
    if len(found) > 1:
        raise ConfigError(tr("principia.config_cache_duplicate_node", node=name,
                             files=", ".join(str(u) for _, u in found)))
    return found[0] if found else None


def _check_fresh(cache, scan):
    """Raises ``ConfigError`` when a file of a Principia node is newer than Module Manager's cache."""
    game_data = cache.parent
    built = cache.stat().st_mtime
    for name in (GRAVITY_NODE, STATE_NODE, NUMERICS_NODE):
        found = _cache_node(scan, name)
        if found is None or not found[1]:
            continue
        source = game_data / found[1]
        try:
            changed = source.stat().st_mtime
        except OSError:
            continue
        if changed > built + CACHE_STALE_S:
            raise ConfigError(tr("principia.config_cache_stale", file=found[1]))


def config_location(path):
    """Where the Principia configuration for ``path`` (KSP install, its GameData, the Principia folder or a folder with
    the files) is, or None when there is none:

      * the folder with Principia's files, when the game loads them (their NEEDS are met; always outside a KSP install),
      * otherwise Module Manager's cache of the install, when it holds Principia's nodes (a planet pack such as Sol),
      * otherwise ``ConfigError``: the files are there but the game does not load them.

    ``ConfigError`` also when the cache is older than a file of its Principia nodes."""
    path = Path(path)
    inactive = None
    for sub in _SUBDIRS:
        d = path / sub if sub else path
        if (d / GRAVITY_FILE).is_file() and any(d.glob(INITIAL_STATE_GLOB)):
            needs = _inactive_needs(d)
            if not needs:
                return d
            inactive = (d, needs)
            break
    root = install.ksp_root(path)
    cache = root / "GameData" / CONFIG_CACHE if root is not None else None
    if cache is not None and cache.is_file():
        scan = scan_config_cache(cache)
        if _cache_node(scan, GRAVITY_NODE) and _cache_node(scan, STATE_NODE):
            _check_fresh(cache, scan)
            return cache
    if inactive is not None:
        raise ConfigError(tr("principia.files_not_loaded_by_game", folder=inactive[0], needs=inactive[1]))
    return None


def rss_dir(path):
    """``config_location`` without the errors: None also when the configuration of the install is not usable."""
    try:
        return config_location(path)
    except ConfigError:
        return None


def find_config_dir(preferred=None):
    """Where the Principia configuration is (``config_location``: a folder with the files or Module Manager's cache):
    for the given path (None: the KSP folder from the settings), a typical KSP install, or the bundled copy.

    A configuration of the given path that the game would not use is an error (``ConfigError``), not a reason to take
    another install's files."""
    preferred = preferred or install.ksp_dir()
    candidates = ([Path(preferred)] if preferred else []) + install.KSP_DIRS + [bundled_dir()]
    for k, c in enumerate(candidates):
        try:
            d = config_location(c)
        except ConfigError:
            if preferred and k == 0:
                raise
            d = None
        except OSError:
            d = None
        if d is not None:
            return d
    raise FileNotFoundError(tr("principia.principia_files_not_found_gravity"))


@dataclass
class ConfigTexts:
    """Texts of Principia's configuration nodes and where they come from."""
    gravity: str               # ConfigNode text with principia_gravity_model
    state: str                 # ... principia_initial_state
    numerics: str | None       # ... principia_numerics_blueprint (None: none, RSS defaults)
    source: Path               # folder with the files or Module Manager's cache
    radii: dict                # Kopernicus radii {body name: m} (cache only)


def config_texts(location):
    """``ConfigTexts`` of a ``config_location`` result."""
    location = Path(location)
    if location.is_file():
        scan = scan_config_cache(location)
        numerics = _cache_node(scan, NUMERICS_NODE)
        return ConfigTexts(gravity=_cache_node(scan, GRAVITY_NODE)[0], state=_cache_node(scan, STATE_NODE)[0],
                           numerics=numerics[0] if numerics else None, source=location, radii=dict(scan.radii))
    numerics_path = location / NUMERICS_FILE
    return ConfigTexts(
        gravity=(location / GRAVITY_FILE).read_text(encoding="utf-8", errors="replace"),
        state=sorted(location.glob(INITIAL_STATE_GLOB))[0].read_text(encoding="utf-8", errors="replace"),
        numerics=numerics_path.read_text(encoding="utf-8", errors="replace") if numerics_path.is_file() else None,
        source=location, radii={})


_RADII = {}                    # (KSP folder of the process, radii source) -> game_radii()


def game_radii():
    """Body radii in the game {Kopernicus name: [m]}: ``Properties/radius`` of the bodies in Module Manager's cache of
    the KSP install whose Principia configuration Hermes reads (``find_config_dir`` for the KSP folder of this process,
    ``install.ksp_dir``). KSP measures altitudes from this radius and Principia takes it as the body's mean radius
    (``body.Radius``), so with any planet pack: Sol, and RSS too, whose giant planets are oblate with their equatorial
    radius (Jupiter 70 942 km instead of the 69 373 km of the 1000 atm level). Empty: no install (the bundled copy),
    no cache, an unusable configuration, or the catalogue radii chosen in the settings (``install.radii_source``).
    Kept per folder and source for the process."""
    key = (str(install.ksp_dir()), install.radii_source())
    if key not in _RADII:
        _RADII[key] = {}
        if install.radii_source() == "game":
            try:
                cache = game_cache(find_config_dir())
                if cache is not None:
                    _RADII[key] = dict(scan_config_cache(cache).radii)
            except (OSError, ValueError):
                pass
    return _RADII[key]


def game_cache(location):
    """Module Manager's cache of the KSP install of a ``config_location`` result (the cache itself, or the cache of the
    install around Principia's files), None outside an install."""
    location = Path(location)
    if location.is_file():
        return location
    root = install.ksp_root(location)
    cache = root / "GameData" / CONFIG_CACHE if root is not None else None
    return cache if cache is not None and cache.is_file() else None


_SYSTEMS = {}                  # KSP folder of the process -> game_system()


def game_system():
    """The game's Principia configuration for the KSP folder of this process (``load_system``: RSS files or a planet
    pack such as Sol from Module Manager's cache; without a KSP install the bundled RSS copy), None when the folder's
    configuration is not usable. Kept per folder."""
    key = str(install.ksp_dir())
    if key not in _SYSTEMS:
        try:
            _SYSTEMS[key] = load_system()
        except (OSError, ValueError):
            _SYSTEMS[key] = None
    return _SYSTEMS[key]


def game_bodies():
    """The bodies of the game's Principia configuration (``game_system``), {name: PrincipiaBody}; empty when the
    folder's configuration is not usable."""
    system = game_system()
    return {b.name: b for b in system.bodies} if system is not None else {}


_LOADED = {}                   # (configuration location, its files with size and mtime) -> PrincipiaSystem


def _files_key(location):
    """Key of a ``config_location`` result for ``load_system``: the location and the size and modification time of
    every file it reads (a changed or replaced file gives another key)."""
    location = Path(location)
    files = [location] if location.is_file() else \
        [location / GRAVITY_FILE, *sorted(location.glob(INITIAL_STATE_GLOB)), location / NUMERICS_FILE]
    key = [str(location)]
    for f in files:
        try:
            st = f.stat()
            key.append((f.name, st.st_size, st.st_mtime_ns))
        except FileNotFoundError:
            key.append((f.name, None))
    return tuple(key)


def load_system(preferred=None):
    """Loads Principia's gravity model and initial state (``find_config_dir``: RSS files or Module Manager's cache).
    Parsed once per configuration (``_files_key``); every call returns its own copy of the system and body lists.
    OSError when there is no usable configuration, ValueError when it is damaged."""
    location = find_config_dir(preferred)
    key = _files_key(location)
    if key not in _LOADED:
        try:
            _LOADED[key] = _parse_system(config_texts(location))
        except (LookupError, TypeError, AttributeError) as e:      # a node or a value is missing
            raise ValueError(tr("principia.damaged_configuration", path=location)) from e
    system = _LOADED[key]
    return replace(system, bodies=list(system.bodies), radii=dict(system.radii))


def _parse_system(texts):
    """``PrincipiaSystem`` of the configuration texts (``config_texts``)."""
    gravity_text, state_text = texts.gravity, texts.state

    gravity = find_node(parse_config(gravity_text), GRAVITY_NODE)
    state = find_node(parse_config(state_text), STATE_NODE)
    epoch = instant(value(state, "solar_system_epoch"))
    game = value(state, "game_epoch")

    states = {}
    for b in nodes(state, "body"):
        if value(b, "name") in ABSENT_FROM_GAME:
            continue
        r = np.array([quantity(value(b, k)) for k in ("x", "y", "z")])
        v = np.array([quantity(value(b, k)) for k in ("vx", "vy", "vz")])
        states[value(b, "name")] = (r, v)

    bodies = []
    for g in nodes(gravity, "body"):
        name = value(g, "name")
        if name not in states:
            continue
        radius = value(g, "reference_radius")
        r0, v0 = states[name]
        bodies.append(PrincipiaBody(
            name=name,
            mu=quantity(value(g, "gravitational_parameter")),
            axis_ra=quantity(value(g, "axis_right_ascension", "0 deg")),
            axis_dec=quantity(value(g, "axis_declination", "90 deg")),
            reference_radius=quantity(radius) if radius else None,
            j2=_j2(g),
            r0=r0, v0=v0,
            geopotential=_geopotential(g),
            reference_angle=quantity(value(g, "reference_angle", "0 deg")),
            angular_frequency=quantity(value(g, "angular_frequency", "0 rad/s")),
            reference_instant=instant(value(g, "reference_instant", "JD2451545.0")),
        ))
    missing = set(states) - {b.name for b in bodies}
    if missing:
        raise ValueError(tr("principia.no_gravity_model_bodies", bodies=', '.join(sorted(missing))))
    bodies.sort(key=lambda b: (b.name != "Sun", -b.mu))

    numerics = Numerics()
    if texts.numerics is not None:
        numerics = parse_numerics(texts.numerics)
    if numerics.integrator != Numerics.integrator:
        raise ValueError(tr("principia.unsupported_body_motion_integrator_file",
                            file=NUMERICS_FILE, name=numerics.integrator, ours=Numerics.integrator))

    digest = hashlib.sha1(gravity_text.encode() + b"\0" + state_text.encode() + b"\0"
                          + numerics.key().encode() + b"\0"
                          + ",".join(sorted(ABSENT_FROM_GAME)).encode()).hexdigest()[:16]
    return PrincipiaSystem(bodies=bodies, epoch=epoch, source=texts.source, fingerprint=digest,
                           game_epoch=instant(game) if game else None, numerics=numerics, radii=texts.radii)
