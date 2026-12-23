"""Reference frames and their counterparts in KSP + Principia.

The model computes everything in the heliocentric ecliptic J2000 frame. For in-game
comparisons the planetary equatorial frames are needed too: in Principia, orbits
around a planet (orbit analysis, non-rotating planet-fixed view) are referred to
its equator, defined by the rotation pole. The pole directions are the IAU/WGCCRE
values for the J2000 epoch (RA, DEC of the north pole in ICRF);
Principia uses the same data for Real Solar System.
"""

import math
from dataclasses import dataclass

import numpy as np

from hermes.astro.formulas import unit
from hermes.astro.osculating import ecc_vector, period, semi_major_axis
from hermes.i18n import N_

OBLIQUITY = math.radians(23.4392911)  # obliquity of the ecliptic to the ICRF equator (J2000)

# IAU north pole: (RA, DEC) in degrees, ICRF, J2000. Retrograde-rotating planets
# (Venus, Uranus, Pluto) rotate against the sense of motion about this pole.
IAU_POLES = {
    "sun": (286.13, 63.87),
    "mercury": (281.0103, 61.4155),
    "venus": (272.76, 67.16),
    "earth": (0.0, 90.0),
    "mars": (317.269202, 54.432516),
    "jupiter": (268.056595, 64.495303),
    "saturn": (40.589, 83.537),
    "uranus": (257.311, -15.175),
    "neptune": (299.36, 43.46),
    "pluto": (132.993, -6.163),
    # Dwarf planet as in the Principia files (gravity_model.cfg).
    "ceres": (291.418, 66.764),
}
RETROGRADE_ROTATION = {"venus", "uranus", "pluto"}

# Frame names as we describe them in the report, with the Principia counterpart.
# The texts are translation keys - used in the report via hermes.report.frame_text (frame_info, frame_name).
FRAMES = {
    "helio": (N_("frame.heliocentric_ecliptic_j2000"),
              N_("frame.principia_flight_planner_trajectory")),
    "icrf": (N_("frame.equatorial_icrf_j2000_ra_dec"),
             N_("frame.principia_earth_centred_non_rotating")),
    "body": (N_("frame.planet_equatorial_iau_north_pole"),
             N_("frame.principia_planet_centred_non_rotating")),
    "frenet": (N_("frame.trajectory_frenet_frame_prograde_normal"),
               N_("frame.principia_burn_components_flight_planner")),
    "sun_orbit": (N_("frame.orbit_around_sun_after_point"),
                  N_("frame.principia_heliocentric_orbit_analysis")),
}


def ecliptic_to_icrf(v):
    c, s = math.cos(OBLIQUITY), math.sin(OBLIQUITY)
    return np.array([v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]])


def icrf_to_ecliptic(v):
    c, s = math.cos(OBLIQUITY), math.sin(OBLIQUITY)
    return np.array([v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]])


def pole_icrf(body):
    if body not in IAU_POLES:
        # Asteroid targets (``bodies.ASTEROIDS``): the axis from the game's Principia configuration.
        from hermes.nbody import ephemeris as principia_ephemeris
        return np.asarray(principia_ephemeris.game_pole(body), dtype=float)
    ra, dec = (math.radians(a) for a in IAU_POLES[body])
    return np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])


def body_equatorial_basis(body):
    """3x3 matrix: rows are the x, y, z axes of the planet's equatorial frame in ICRF.

    z = IAU north pole, x = ascending node of the planet's equator on the ICRF
    equator (point Q in the IAU convention); for Earth simply the ICRF axes.
    """
    return equatorial_basis(pole_icrf(body))


def equatorial_basis(pole):
    """Like body_equatorial_basis, for a rotation axis given as a vector in ICRF."""
    z = np.asarray(pole, dtype=float)
    x = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(x) < 1e-9:
        return np.eye(3)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def to_body_frame(body, v_ecliptic):
    """Vector from the J2000 ecliptic to the planet's equatorial frame."""
    return body_equatorial_basis(body) @ ecliptic_to_icrf(v_ecliptic)


@dataclass
class HelioOrbit:
    pe: float                  # periapsis [m]
    ap: float | None           # apoapsis [m] (None for an open orbit)
    period: float | None       # period [s]
    i_sun: float               # inclination to the Sun's equator [°]
    i_ecliptic: float          # inclination to the J2000 ecliptic [°]


def helio_orbit(r, v, mu=1.32712440018e20):
    """Heliocentric orbit from state (r, v) in the J2000 ecliptic [m, m/s]."""
    r, v = np.asarray(r, dtype=float), np.asarray(v, dtype=float)
    h = np.cross(r, v)
    e = np.linalg.norm(ecc_vector(r, v, mu, h))
    a = semi_major_axis(r, v, mu)
    pe = a * (1 - e)
    closed = e < 1
    h_unit = h / np.linalg.norm(h)
    h_sun = to_body_frame("sun", h_unit)
    return HelioOrbit(
        pe=pe, ap=a * (1 + e) if closed else None,
        period=period(a, mu) if closed else None,
        i_sun=math.degrees(math.acos(np.clip(h_sun[2], -1, 1))),
        i_ecliptic=math.degrees(math.acos(np.clip(h_unit[2], -1, 1))),
    )


# --- burn components -------------------------------------------------------------------

def ksp_components(r, v, dv):
    """Decomposition of a burn into the KSP navigation axes relative to the orbit before the burn.

    prograde - along the velocity, normal - along the angular momentum (r × v),
    radial   - outward, perpendicular to the velocity in the orbital plane.
    """
    t = unit(v)
    n = unit(np.cross(r, v))
    radial = np.cross(t, n)
    return float(dv @ t), float(dv @ n), float(dv @ radial)


def frenet_components(v, a, dv):
    """Burn components in the trajectory's Frenet basis, as in the Principia planner.

    tangent  - along the velocity v (in the given reference frame),
    normal   - toward the curvature of the path: the component of acceleration a perpendicular to v,
    binormal - tangent × normal.
    Returns (tangent, normal, binormal) [m/s].
    """
    t = unit(np.asarray(v, dtype=float))
    a = np.asarray(a, dtype=float)
    n = unit(a - (a @ t) * t)
    b = np.cross(t, n)
    dv = np.asarray(dv, dtype=float)
    return float(dv @ t), float(dv @ n), float(dv @ b)
