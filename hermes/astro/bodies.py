"""Catalogue of celestial bodies and their ephemerides.

Two ephemeris sources:
  * "de440"     - accurate JPL DE440s ephemerides bundled with pykep (1849-2150),
  * "principia" - planet motion from Principia's n-body model (as in the game, from 1950;
                  hermes.nbody.ephemeris), planet μ from the Principia files.

For DE440 pykep does not know a body's radius or gravitational parameter
(it returns -1), so the physical constants are kept here, in a single table. The radii are the
RSS ones, not the JPL ones. ``radius`` gives the game's own radii instead (the surface KSP and Principia measure
altitudes from: the Kopernicus configuration of the KSP install, e.g. Sol, or the oblate giant planets of RSS with their
equatorial radius), unless the settings choose the catalogue.

Both sources give positions relative to the Sun (heliocentric ecliptic J2000), because the model
computes Kepler arcs around the Sun with μ☉, and the Principia views used to compare results are
heliocentric too. By default pykep computes DE440 relative to the Solar System barycentre
(obs="SSB"), which shifted all planets by the Sun-barycentre vector (0.7-1.5 million km).

Centre of the Kepler arcs (``leg_centers``): a leg to or from Jupiter or a farther planet (``OUTER_PLANETS``) is
computed around the Solar System barycentre with μ = μ☉ + planet μ (from far away the Sun and Jupiter attract like
a single mass), every other leg around the Sun. Plans computed this way are closer to the n-body flight than plans
with every leg around the Sun: the Sun is a poor centre on the legs to the outer planets, the barycentre on the
legs between inner planets. The barycentre is computed from the planets of the same ephemeris
source (``Barycentre``), and the model queries bodies relative to it (``BarycentricBody``); results (Leg,
Trajectory) return to the heliocentric frame, so reports, plots and the n-body module are unchanged. Each
leg is computed in its own frame; at the junction between frames the arrival velocity is converted to the
next leg's frame (v∞ relative to the planet does not change).
"""

from dataclasses import dataclass

import numpy as np

import pykep as pk

from hermes.astro.formulas import refine_curve
from hermes.astro.osculating import period, semi_major_axis

from hermes.i18n import N_, tr

# The descriptions are translation keys - passed through tr() for the window and the report.
EPHEMERIDES = {"de440": N_("body.accurate_jpl_de440"), "principia": N_("body.principia_game_n_body")}

# Frame of a single leg's arcs (``leg_centers``).
LEG_FRAMES = {"sun": N_("common.sun"), "barycenter": N_("body.solar_system_barycentre_planets")}

# A leg to or from one of these planets is computed around the barycentre (``leg_centers``).
OUTER_PLANETS = frozenset({"jupiter", "saturn", "uranus", "neptune", "pluto"})


def leg_centers(names):
    """Frame of the Kepler arc of each leg of the sequence ``names``: "barycenter" (around the Solar System
    barycentre) for a leg to or from an ``OUTER_PLANETS`` planet, "sun" (around the Sun) for any other."""
    return ["barycenter" if a in OUTER_PLANETS or b in OUTER_PLANETS else "sun" for a, b in zip(names, names[1:])]

# Time span of the de440s.bsp file [MJD2000].
DE440_RANGE = (pk.epoch("1850-01-01T00:00:00").mjd2000, pk.epoch("2149-12-31T00:00:00").mjd2000)


@dataclass(frozen=True)
class BodyInfo:
    key: str            # identifier used in the mission configuration
    name_key: str       # translation key of the name (body_name() gives the text)
    spice: str | None   # body name in DE440 (None = unavailable: Principia ephemerides only)
    radius: float       # radius of the RSS body [m] (GameData/RealSolarSystem/RSSKopernicus)
    mu: float           # gravitational parameter [m^3/s^2]


# μ of pykep's JPL planet models (pykep's DE440 has none). Radii from the RSS configs (KSP
# altitude 0): the RSS datum for the rocky bodies, the 1000 atm level for the giant planets (JPL radii are at 1 bar,
# up to 3100 km higher).
CATALOG = {b.key: b for b in [
    BodyInfo("mercury", N_("body.mercury"), "MERCURY", 2439.7e3, 2.2032e13),
    BodyInfo("venus", N_("body.venus"), "VENUS", 6049e3, 3.24859e14),
    BodyInfo("earth", N_("body.earth"), "EARTH", 6371e3, 3.986004418e14),
    BodyInfo("mars", N_("body.mars"), "MARS BARYCENTER", 3375.8e3, 4.2828e13),
    BodyInfo("jupiter", N_("body.jupiter"), "JUPITER BARYCENTER", 69373e3, 1.26686534e17),
    BodyInfo("saturn", N_("body.saturn"), "SATURN BARYCENTER", 57216e3, 3.7931187e16),
    BodyInfo("uranus", N_("body.uranus"), "URANUS BARYCENTER", 24702e3, 5.793939e15),
    BodyInfo("neptune", N_("body.neptune"), "NEPTUNE BARYCENTER", 24085e3, 6.836529e15),
    BodyInfo("pluto", N_("body.pluto"), "PLUTO BARYCENTER", 1187e3, 8.696e11),
    # Dwarf planet absent from DE440 (de440s has only the planets): Principia ephemerides only.
    # μ from the Principia files.
    BodyInfo("ceres", N_("body.ceres"), None, 473e3, 6.26325e10),
    # Asteroids (``ASTEROIDS``): Principia ephemerides only, and only when the game has them. μ from the Principia
    # files, radii from Kopernicus (Vesta: RSS; the others: the Sol planet pack, whose own radii ``radius`` reads).
    BodyInfo("vesta", N_("body.vesta"), None, 262.7e3, 1.728824497e10),
    BodyInfo("pallas", N_("body.pallas"), None, 198.59e3, 1.375194823e10),
    BodyInfo("psyche", N_("body.psyche"), None, 73.03e3, 1.52836503e9),
    BodyInfo("ida", N_("body.ida"), None, 3337.0, 2.803114902e6),
    BodyInfo("eros", N_("body.eros"), None, 3020.0, 4.46275e5),
    BodyInfo("ryugu", N_("body.ryugu"), None, 415.0, 30.03337395),
    BodyInfo("arrokoth", N_("body.arrokoth"), None, 3612.0, 4.9955512e4),
]}

# Asteroid targets: offered only when the Principia configuration of the game has them (RSS: Vesta; Sol: all).
ASTEROIDS = ("vesta", "pallas", "psyche", "ida", "eros", "ryugu", "arrokoth")
# Bodies whose barycentre is the arc centre of the barycentric legs (``Barycentre``, ``center_mu``): the planets,
# Pluto and Ceres, without the asteroid targets, so their addition changes no arc.
BARYCENTRE_KEYS = ("mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto", "ceres")


# Sidereal orbital periods around the Sun [days] - for the flight time of resonant legs
# (n planet revolutions).
SIDEREAL_DAYS = {"mercury": 87.969, "venus": 224.701, "earth": 365.256, "mars": 686.980, "jupiter": 4332.59,
                 "saturn": 10759.22, "uranus": 30688.5, "neptune": 60182.0, "pluto": 90560.0,
                 "ceres": 1680.2, "vesta": 1325.9, "pallas": 1683.3, "psyche": 1825.0, "ida": 1767.0, "eros": 643.2,
                 "ryugu": 475.7, "arrokoth": 107652.0}

_NAME_KEYS = {"sun": N_("common.sun"), "moon": N_("body.moon")}   # bodies outside the mission catalogue (e.g. read from the game)


def body_name(key):
    """Body name in the application language (key ``body.<key>``, other bodies: the key capitalized)."""
    info = CATALOG.get(key)
    return tr(info.name_key) if info else tr(_NAME_KEYS.get(key, key.capitalize()))


def radius(key):
    """Radius of the body in the game [m] (KSP altitude 0): the Kopernicus radius of the KSP install from Module Manager's
    cache (any planet pack, RSS too, ``principia.config.game_radii``), otherwise - no install or cache, a body the pack
    does not have, or the catalogue chosen in the settings (Settings > Body radii) - the RSS radius of the catalogue."""
    from hermes.nbody import ephemeris as principia_ephemeris
    r = principia_ephemeris.game_radius(key)
    return CATALOG[key].radius if r is None else r


def in_game(key):
    """Whether the game's Principia configuration (the KSP folder of this process) has the body: always for the
    planets, Pluto and Ceres, for an asteroid (``ASTEROIDS``) when the planet pack has it."""
    if key not in ASTEROIDS:
        return True
    from hermes.nbody import ephemeris as principia_ephemeris
    return principia_ephemeris.game_has_body(key)


def selectable():
    """Keys of the bodies a mission may use in this game (``in_game``), in catalogue order."""
    return [k for k in CATALOG if in_game(k)]


def available(ephemeris):
    """Keys of the bodies available for the given ephemeris source (DE440: the planets; Principia: also Pluto, Ceres
    and the asteroids, when in the game)."""
    return [k for k, b in CATALOG.items() if (ephemeris == "principia" or b.spice) and in_game(k)]


class EphemerisTable:
    """Tabulated body positions and velocities with Hermite interpolation.

    A DE440 query through SPICE takes about 6 µs, and the optimizer's objective function
    makes hundreds of thousands of them. A table built once per mission time span
    answers in about 0.8 µs. The nodes every ``step`` days hold r and v, and the cubic
    Hermite interpolation matches both, so position and velocity are
    consistent. With a step of period/700 the error is a few metres and mm/s
    (test_ephemeris_table_accuracy).
    """

    @classmethod
    def from_arrays(cls, t0, step, r, v):
        """Table from ready-made nodes r[k], v[k] at times t0 + k·step."""
        table = cls.__new__(cls)
        table.t0, table.step = float(t0), float(step)
        table.t_end = table.t0 + (len(r) - 1) * table.step
        table._arrays = (np.asarray(r, dtype=float), np.asarray(v, dtype=float))
        table._rows = None
        return table

    def __init__(self, eph_mjd, t0, t1, step):
        n = int(np.ceil((t1 - t0) / step)) + 1
        self.t0 = float(t0)
        self.step = float(step)
        self.t_end = self.t0 + (n - 1) * self.step
        r = np.empty((n, 3))
        v = np.empty((n, 3))
        for k in range(n):
            r[k], v[k] = eph_mjd(self.t0 + k * self.step)
        self._arrays = (r, v)
        self._rows = None

    # We send numpy arrays (compact) to the island processes; the lists of tuples
    # (fast for interpolation) are rebuilt after unpacking.
    def __getstate__(self):
        return {"t0": self.t0, "step": self.step, "t_end": self.t_end, "_arrays": self._arrays}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._rows = None

    def covers(self, t):
        return self.t0 <= t <= self.t_end

    def eph_mjd(self, t):
        if self._rows is None:
            r, v = self._arrays
            self._rows = ([tuple(row) for row in r.tolist()], [tuple(row) for row in v.tolist()])
        rs, vs = self._rows
        s = (t - self.t0) / self.step
        k = min(int(s), len(rs) - 2)
        u = s - k
        r0, r1, v0, v1 = rs[k], rs[k + 1], vs[k], vs[k + 1]
        hs = self.step * pk.DAY2SEC
        u2 = u * u
        u3 = u2 * u
        # Hermite basis polynomials and their time derivatives.
        h00, h10, h01, h11 = 2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2
        d00, d10, d01, d11 = (6 * u2 - 6 * u) / hs, 3 * u2 - 4 * u + 1, (6 * u - 6 * u2) / hs, 3 * u2 - 2 * u
        h10 *= hs
        h11 *= hs
        # Written out without a loop: this is the most frequently called code in the optimization.
        return ((h00 * r0[0] + h10 * v0[0] + h01 * r1[0] + h11 * v1[0],
                 h00 * r0[1] + h10 * v0[1] + h01 * r1[1] + h11 * v1[1],
                 h00 * r0[2] + h10 * v0[2] + h01 * r1[2] + h11 * v1[2]),
                (d00 * r0[0] + d10 * v0[0] + d01 * r1[0] + d11 * v1[0],
                 d00 * r0[1] + d10 * v0[1] + d01 * r1[1] + d11 * v1[1],
                 d00 * r0[2] + d10 * v0[2] + d01 * r1[2] + d11 * v1[2]))


class Body:
    """Body with ephemerides and physical constants.

    Interface matching what the model uses: .name, .radius, .mu_self,
    .eph_mjd(t) -> (r, v) for t in MJD2000 and .eph(pk.epoch).
    """

    def __init__(self, key, ephemeris="de440", principia_dir=None):
        if key not in CATALOG:
            raise ValueError(tr("common.unknown_body_key", key=key))
        info = CATALOG[key]
        if ephemeris not in EPHEMERIDES:
            raise ValueError(tr("body.unknown_ephemerides_name", name=ephemeris))
        if ephemeris == "de440" and info.spice is None:
            raise ValueError(tr("body.body_principia_ephemerides_only", body=body_name(key)))
        self.key = key
        self.name = key
        self.ephemeris = ephemeris
        self.principia_dir = principia_dir     # Principia files for ephemeris="principia" (None = search)
        self.radius = radius(key)
        self.mu_self = info.mu
        if ephemeris == "principia":
            from hermes.nbody import ephemeris as principia_ephemeris
            self.mu_self = principia_ephemeris.mu(key, principia_dir)
        self.table = None
        self._planet = self._make_planet()

    def _make_planet(self):
        info = CATALOG[self.key]
        if self.ephemeris == "principia":
            return None          # only the table from tabulate()
        return pk.planet(pk.udpla.de440s(info.spice, obs="SUN"))

    # The SPICE object is not sent to the island processes; the table is enough for them.
    # We recreate it only when someone asks for a time outside the table.
    def __getstate__(self):
        state = self.__dict__.copy()
        if self.table is not None:
            state["_planet"] = None
        return state

    def eph_mjd(self, t):
        table = self.table
        if table is not None and table.t0 <= t <= table.t_end:
            return table.eph_mjd(t)
        if self.ephemeris == "principia":
            return self._kepler_outside(t)
        if self._planet is None:
            self._planet = self._make_planet()
        if self.ephemeris == "de440" and not DE440_RANGE[0] <= t <= DE440_RANGE[1]:
            # Beyond the de440s.bsp span (e.g. a full orbit of Pluto or Neptune for a plot): Kepler motion from
            # the nearest edge of the span.
            edge = min(max(t, DE440_RANGE[0]), DE440_RANGE[1])
            r, v = self._planet.eph(pk.epoch(edge))
            return pk.propagate_lagrangian([r, v], (t - edge) * pk.DAY2SEC, pk.MU_SUN)
        return self._planet.eph(pk.epoch(t))

    def eph(self, when):
        return self.eph_mjd(when.mjd2000)

    def _kepler_outside(self, t):
        """Principia outside the table span (e.g. a full orbit for a plot): Kepler motion from
        the nearest edge of the table."""
        if self.table is None:
            raise ValueError(tr("body.principia_ephemerides_call_tabulate"))
        edge = self.table.t0 if t < self.table.t0 else self.table.t_end
        r, v = self.table.eph_mjd(edge)
        return pk.propagate_lagrangian([r, v], (t - edge) * pk.DAY2SEC, pk.MU_SUN)

    def tabulate(self, t0, t1):
        """Tabulates DE440 or Principia over [t0, t1] (MJD2000)."""
        if self.ephemeris == "principia":
            from hermes.nbody import ephemeris as principia_ephemeris
            self.table = principia_ephemeris.tables(t0, t1, self.principia_dir,
                                                    extra=principia_ephemeris.extra_keys([self.key]))[self.key]
            return
        r, v = (np.array(a) for a in self._planet.eph(pk.epoch(t0)))
        step = min(1.0, _period_days(r, v) / 700.0)
        self.table = EphemerisTable(lambda t: self._planet.eph(pk.epoch(t)), t0, t1, step)

    def period(self, t_mjd2000):
        """Orbital period around the Sun [days] from the instantaneous orbital elements (two-body)."""
        return _period_days(*(np.array(a) for a in self.eph_mjd(t_mjd2000)))

    def orbit_points(self, t_mjd2000, n=200, max_turn_deg=None):
        """One full orbit around the Sun [m], for drawing: n points evenly in time, with points added where the line
        turns by more than ``max_turn_deg`` [°] between segments (None: none added). Past the span of the
        ephemerides (DE440's file or the Principia table) the orbit goes on as Kepler motion from its edge
        (``eph_mjd``)."""
        times = t_mjd2000 + np.linspace(0, self.period(t_mjd2000), n)
        if max_turn_deg is not None:
            return refine_curve(self._orbit_positions, times, max_turn_deg)[1]
        return self._orbit_positions(times)

    def _orbit_positions(self, times):
        """Positions [m] at times [MJD2000] for orbit_points."""
        return np.array([self.eph_mjd(t)[0] for t in times])


def _period_days(r, v):
    return period(semi_major_axis(r, v, pk.MU_SUN), pk.MU_SUN) / pk.DAY2SEC


def center_mu(center, ephemeris="de440", principia_dir=None):
    """μ of the Kepler arc centre of a leg (``leg_centers``: "sun" / "barycenter") [m³/s²]: μ☉ or μ☉ + μ of the
    ephemeris planets."""
    if center == "sun":
        return pk.MU_SUN
    if center != "barycenter":
        raise ValueError(tr("body.unknown_patched_conics_centre_name", name=center))
    if ephemeris == "principia":
        from hermes.nbody import ephemeris as principia_ephemeris
        return pk.MU_SUN + sum(principia_ephemeris.mu(k, principia_dir) for k in barycentre_keys(ephemeris))
    return pk.MU_SUN + sum(CATALOG[k].mu for k in barycentre_keys(ephemeris))


def barycentre_keys(ephemeris):
    """Keys of the bodies of the barycentre for the given ephemeris source (``BARYCENTRE_KEYS``)."""
    return [k for k, b in CATALOG.items() if k in BARYCENTRE_KEYS and (ephemeris == "principia" or b.spice)]


class Barycentre:
    """Solar System barycentre relative to the Sun: (r, v) = Σ μᵢ·(r, v)ᵢ / (μ☉ + Σ μᵢ).

    Computed from the planets (for DE440 the barycentres of their systems) of the same ephemeris
    source, so it is consistent with the positions between which the model computes arcs. The
    barycentre's motion is determined mainly by Jupiter and Saturn; a table every ``STEP`` days
    reproduces it to better than a metre.
    """

    STEP = 1.0   # [days]

    def __init__(self, ephemeris, principia_dir=None):
        self.ephemeris = ephemeris
        self.principia_dir = principia_dir
        self.keys = barycentre_keys(ephemeris)
        self.mu = center_mu("barycenter", ephemeris, principia_dir)
        self.table = None
        self._span = None
        self._bodies = None

    # Only the table goes to the island processes, without the planet ephemeris objects.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_bodies"] = None
        return state

    def _planets(self):
        if self._bodies is None:
            self._bodies = [Body(k, self.ephemeris, self.principia_dir) for k in self.keys]
            if self.ephemeris == "principia" and self._span is not None:
                for b in self._bodies:
                    b.tabulate(*self._span)
        return self._bodies

    def _direct(self, t):
        r = np.zeros(3)
        v = np.zeros(3)
        for b in self._planets():
            rb, vb = b.eph_mjd(t)
            r += b.mu_self * np.asarray(rb)
            v += b.mu_self * np.asarray(vb)
        return tuple(r / self.mu), tuple(v / self.mu)

    def tabulate(self, t0, t1):
        self._span = (t0, t1)
        self._bodies = None
        self.table = EphemerisTable(self._direct, t0, t1, self.STEP)

    def eph_mjd(self, t):
        table = self.table
        if table is not None and table.t0 <= t <= table.t_end:
            return table.eph_mjd(t)
        return self._direct(t)


class BarycentricBody:
    """Body relative to the Solar System barycentre: the heliocentric state of ``body`` minus
    ``Barycentre``. Interface like Body in the conic model (.eph_mjd, .table, .mu_self, .radius),
    with a table at the same step as the heliocentric one, so the objective function queries it
    just as fast."""

    def __init__(self, body, ssb):
        self.key, self.name, self.ephemeris = body.key, body.name, body.ephemeris
        self.radius, self.mu_self = body.radius, body.mu_self
        self.helio = body
        self.ssb = ssb
        self.table = None

    def _direct(self, t):
        (r, v), (rs, vs) = self.helio.eph_mjd(t), self.ssb.eph_mjd(t)
        return ((r[0] - rs[0], r[1] - rs[1], r[2] - rs[2]),
                (v[0] - vs[0], v[1] - vs[1], v[2] - vs[2]))

    def tabulate(self, t0, t1):
        """Table over [t0, t1] at the nodes of the heliocentric table; ``body`` and ``ssb`` must already
        be tabulated."""
        helio = self.helio
        if helio.table is None:
            return
        self.table = EphemerisTable(self._direct, helio.table.t0, max(t1, helio.table.t_end), helio.table.step)

    def eph_mjd(self, t):
        table = self.table
        if table is not None and table.t0 <= t <= table.t_end:
            return table.eph_mjd(t)
        return self._direct(t)

    def eph(self, when):
        return self.eph_mjd(when.mjd2000)
