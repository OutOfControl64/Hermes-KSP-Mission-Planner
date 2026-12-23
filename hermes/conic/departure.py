"""Escape geometry from a parking orbit around the departure body.

Patched-conics model: a probe in a circular parking orbit performs a single
burn at periapsis and enters a hyperbola whose outgoing asymptote points in
the v∞ direction from the optimization. The parking orbit has the smallest
inclination for which its plane contains the asymptote (for Earth: |DEC| of the
asymptote), but not below the minimum from the settings (e.g. the launch site latitude), and the
motion is prograde (eastward), as in a typical launch.

Reference frame: for Earth the J2000 equatorial frame (the same as RA/DEC in the report),
for other bodies the J2000 ecliptic (the catalog has no rotation axis data).
"""

import math
from dataclasses import dataclass

import numpy as np
import pykep as pk

from hermes.conic.model import hyperbolic_burn
from hermes.astro import frames
from hermes.astro.formulas import hyperbola_time, inclined_normals, soi_radius, unit
from hermes.i18n import N_

ZHAT = np.array([0.0, 0.0, 1.0])


@dataclass
class Departure:
    body: str                  # key of the departure body
    frame: str                 # reference frame description (Polish translation key, used in the report via tr)
    radius: float              # body radius [m]
    mu: float
    rp: float                  # parking orbit radius = hyperbola periapsis [m]
    vinf: float                # [m/s]
    v_circular: float          # speed on the parking orbit [m/s]
    v_periapsis: float         # speed at the hyperbola periapsis [m/s]
    burn_dv: float             # escape burn [m/s]
    e: float                   # hyperbola eccentricity
    nu_inf: float              # true anomaly of the asymptote [rad]
    inclination: float         # parking orbit inclination [°]
    asymptote: np.ndarray      # v∞ direction (unit)
    normal: np.ndarray         # orbit plane normal (unit)
    periapsis: np.ndarray      # direction to the burn point (unit)
    sun_dir: np.ndarray        # direction from the body to the Sun (unit)
    body_velocity_dir: np.ndarray  # direction of the body's motion around the Sun (unit)
    r_soi: float               # SOI radius [m]
    t_to_soi: float            # time from the burn to the SOI boundary [s]
    angle_label: str           # "RA/DEC" or "longitude/latitude" (translation key)
    angle_a: float             # RA or ecliptic longitude of the asymptote [°]
    angle_b: float             # DEC or ecliptic latitude of the asymptote [°]
    lan: float                 # longitude of the ascending node of the parking orbit [°]
    u_burn: float              # argument of latitude of the burn point (angle from the node) [°]
    t_departure: float         # SOI exit = start of the interplanetary flight [MJD2000]
    t_burn: float              # time of the escape burn (a finite burn: its start) [MJD2000]
    helio: object = None       # heliocentric orbit after escape (frames.HelioOrbit)
    source: str = ""           # "" = conic model, otherwise where the data come from (e.g. n-body recomputation)
    # Minimum inclination from the settings that raised the plane above the smallest one containing the
    # asymptote [°]; None when the smallest one was used.
    min_inclination: float | None = None
    # Finite escape burn (n-body recomputation): periapsis direction (unit) and radius [m] of the hyperbola
    # osculating at the burn end. The thrust lasts along an arc of the parking orbit, so they differ from the
    # burn start point (periapsis) and the parking orbit radius (rp); None = an impulse at the burn point.
    hyperbola_periapsis: np.ndarray | None = None
    hyperbola_rp: float | None = None

    @property
    def a_hyperbola(self):
        """Semi-major axis of the hyperbola (negative) [m]."""
        return -self.mu / self.vinf**2

    @property
    def rp_hyperbola(self):
        """Periapsis radius of the escape hyperbola [m]."""
        return self.rp if self.hyperbola_rp is None else self.hyperbola_rp

    @property
    def turn_angle(self):
        """Angle by which the hyperbola turns the direction of motion (between asymptotes) [°]."""
        return math.degrees(2 * math.asin(1 / self.e))

    @property
    def parking_period(self):
        return 2 * math.pi * math.sqrt(self.rp**3 / self.mu)  # [s]

    @property
    def prograde_in_plane(self):
        """Direction of the body's motion around the Sun projected onto the parking orbit plane (unit)."""
        v = self.body_velocity_dir
        return unit(v - (v @ self.normal) * self.normal)

    @property
    def angle_to_prograde(self):
        """Angle to prograde (like "Angle to Prograde" in KER / MechJeb) [°]: from the burn point to the
        direction of the body's motion around the Sun (projected onto the orbit plane), measured in
        the direction of the probe's motion. A point past prograde (already beyond it) has
        360° − the angle by which it has passed it."""
        q, p = self.prograde_in_plane, self.periapsis
        return math.degrees(math.atan2(np.cross(p, q) @ self.normal, p @ q)) % 360.0

    @property
    def ascending_node(self):
        """Direction to the ascending node of the parking orbit relative to the body's equator (unit)."""
        node = np.cross(ZHAT, self.normal)
        return unit(node) if np.linalg.norm(node) > 1e-12 else np.array([1.0, 0.0, 0.0])

    def orbit_basis(self):
        """Orbit plane basis vectors: periapsis and the direction of motion at it."""
        return self.periapsis, np.cross(self.normal, self.periapsis)

    def parking_orbit(self, n=240):
        p, w = self.orbit_basis()
        t = np.linspace(0, 2 * np.pi, n)
        return self.rp * (np.outer(np.cos(t), p) + np.outer(np.sin(t), w))

    def hyperbola(self, r_max, n=300):
        """Outgoing branch of the hyperbola from periapsis to radius r_max [m]."""
        p = self.periapsis if self.hyperbola_periapsis is None else self.hyperbola_periapsis
        w = np.cross(self.normal, p)
        slr = self.rp_hyperbola * (1 + self.e)  # semi-latus rectum
        nu_max = math.acos(min(1.0, (slr / r_max - 1) / self.e))
        nu = np.linspace(0, nu_max, n)
        r = slr / (1 + self.e * np.cos(nu))
        return r[:, None] * (np.outer(np.cos(nu), p) + np.outer(np.sin(nu), w))


def soi_exit(mu, vinf, e, a_body):
    """SOI (Laplace, r = a·(m/M☉)^(2/5)) and the hyperbolic flight time from Pe to it [m, s]."""
    r_soi = soi_radius(a_body, mu, pk.MU_SUN)
    return r_soi, hyperbola_time(mu / vinf**2, e, mu, r_soi)


def departure(udp, traj):
    """Escape geometry for the optimized trajectory."""
    body = udp.planets[0]
    leg = traj.legs[0]
    mu, radius = body.mu_self, body.radius
    rp = radius + udp.departure_alt
    vinf_vec = leg.v_out - leg.v_planet_start
    vinf = float(np.linalg.norm(vinf_vec))
    sun_dir = -np.asarray(leg.r_start, dtype=float)
    vel_dir = np.asarray(leg.v_planet_start, dtype=float)

    # Equatorial frame of the departure body (for Earth = ICRF/J2000, like RA/DEC in the report):
    # Principia shows the parking orbit in it (non-rotating planet-fixed view).
    body_key = udp.names[0]
    frame = frames.FRAMES["icrf" if body_key == "earth" else "body"][0]
    angle_label = "RA / DEC" if body_key == "earth" else N_("common.longitude_latitude_planet_s_equator")

    def to_frame(v):
        return frames.to_body_frame(body_key, v)

    s = unit(to_frame(vinf_vec))
    sun_dir, vel_dir = unit(to_frame(sun_dir)), unit(to_frame(vel_dir))
    angle_a = math.degrees(math.atan2(s[1], s[0])) % 360.0
    angle_b = math.degrees(math.asin(np.clip(s[2], -1, 1)))

    # Plane of the smallest inclination containing the asymptote, prograde motion.
    h = ZHAT - (ZHAT @ s) * s
    h = unit(h) if np.linalg.norm(h) > 1e-9 else unit(np.cross(s, [1.0, 0.0, 0.0]))
    inclination = math.degrees(math.acos(np.clip(h[2], -1, 1)))
    i_min = getattr(getattr(udp, "config", None), "departure_min_inclination_deg", 0.0) or 0.0
    min_applied = inclination < i_min - 1e-9
    if min_applied:
        h, inclination = minimum_inclination_plane(s, i_min)

    e = 1 + rp * vinf**2 / mu
    nu_inf = math.acos(-1 / e)
    # Periapsis lies nu_inf "behind" the asymptote: cos(nu_inf)*p + sin(nu_inf)*(h×p) = s.
    periapsis = math.cos(nu_inf) * s - math.sin(nu_inf) * np.cross(h, s)

    r_soi, t_to_soi = soi_exit(mu, vinf, e, np.linalg.norm(leg.r_start))

    # Ascending node and burn point position on the orbit (angle from the node along the motion).
    node = np.cross(ZHAT, h)
    if np.linalg.norm(node) < 1e-12:  # equatorial orbit: node undefined, measure from the x axis
        node = np.array([1.0, 0.0, 0.0])
    node = unit(node)
    lan = math.degrees(math.atan2(node[1], node[0])) % 360.0
    u_burn = math.degrees(math.atan2(np.cross(node, periapsis) @ h, node @ periapsis)) % 360.0

    t_departure = leg.t_start
    return Departure(
        body=udp.names[0], frame=frame, radius=radius, mu=mu, rp=rp, vinf=vinf,
        v_circular=math.sqrt(mu / rp), v_periapsis=math.sqrt(vinf**2 + 2 * mu / rp),
        burn_dv=hyperbolic_burn(vinf, mu, rp), e=e, nu_inf=nu_inf, inclination=inclination,
        asymptote=s, normal=h, periapsis=periapsis, sun_dir=sun_dir, body_velocity_dir=vel_dir,
        r_soi=r_soi, t_to_soi=t_to_soi, angle_label=angle_label, angle_a=angle_a, angle_b=angle_b,
        lan=lan, u_burn=u_burn, t_departure=t_departure,
        t_burn=t_departure - t_to_soi / pk.DAY2SEC,
        helio=frames.helio_orbit(leg.r_start, leg.v_out),
        min_inclination=i_min if min_applied else None,
    )


def minimum_inclination_plane(s, i_min):
    """(normal, inclination [°]) of the prograde plane containing the asymptote ``s`` with inclination ``i_min`` to the
    equator: of the two such planes the one in which the asymptote lies on the ascending half of the orbit
    (within 90° after the ascending node)."""
    normals, inclination = inclined_normals(s, ZHAT, i_min)
    return max(normals, key=lambda n: unit(np.cross(ZHAT, n)) @ s), inclination
