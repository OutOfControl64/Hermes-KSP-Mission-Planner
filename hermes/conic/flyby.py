"""Geometry of flybys past planets (gravity assists) in the planet frame.

A flyby is a hyperbola around the planet: arrival with v∞ in, periapsis (Pe), departure
with v∞ out. For an unpowered flyby |v∞ in| = |v∞ out|; for a powered flyby
(leg without DSM) a burn is performed at Pe, so the arrival and departure
hyperbolas have different eccentricities.

All angles are measured in the planet's equatorial frame (IAU pole), the same way
Principia shows orbits around a planet. The argument of periapsis and the equator
crossing times do not depend on the conventional longitude reference axis, so they can be
compared in the game without knowing the LAN convention.
"""

import math
from dataclasses import dataclass

import numpy as np
import pykep as pk

from hermes.astro import frames
from hermes.astro.formulas import inclined_normals, soi_radius, unit


@dataclass
class Flyby:
    number: int                # flyby number (1, 2, ...)
    leg_index: int             # index of the leg that starts with this flyby
    body: str
    radius: float
    mu: float
    t_pe: float                # periapsis time [MJD2000]
    rp: float                  # periapsis radius [m]
    vinf_in: float
    vinf_out: float
    powered: bool
    burn_dv: float             # burn at Pe [m/s] (0 if unpowered)
    turn_dv: float             # extra burn to rotate the v∞ direction outside the SOI [m/s]
    v_in_dir: np.ndarray       # v∞ in direction (planet frame)
    v_out_dir: np.ndarray      # v∞ out direction (planet frame)
    normal: np.ndarray         # flyby plane normal (angular momentum)
    periapsis: np.ndarray      # direction to Pe
    sun_dir: np.ndarray
    body_velocity_dir: np.ndarray
    inclination: float         # relative to the planet's equator [°]
    arg_periapsis: float       # ω: angle from the ascending node to Pe along the motion [°]
    pe_latitude: float         # planetocentric latitude of Pe [°]
    r_soi: float
    helio: object = None       # heliocentric orbit after the flyby, with the burn at Pe (frames.HelioOrbit)
    # Powered flyby: heliocentric orbit after the flyby alone, without the burn at Pe (arrival v∞
    # turned as by the arrival hyperbola). None for an unpowered flyby (then helio).
    helio_free: object = None
    t_mission_start: float | None = None   # escape burn [MJD2000], for the "mission day"
    source: str = ""           # "" = conic model, otherwise where the data come from (e.g. n-body recomputation)
    # Orbit plane of the planet around the Sun ("<planet>–Sun orbit" frame in Principia): normal
    # in the planet's equatorial frame and the angular rate of rotation of that frame [rad/s].
    orbit_normal: np.ndarray | None = None
    orbit_rate: float = 0.0
    # Arrival at the target (Arrival tab, number 0): target orbit eccentricity after the capture burn
    # at PE (None - final flyby without capture), the capture burn [m/s] and whether the plane is assumed
    # (conic model: v∞ only, the plane of the smallest inclination is shown).
    arrival: bool = False
    target_e: float | None = None
    capture_dv: float = 0.0
    plane_assumed: bool = False
    # Target orbit inclination from the mission settings [°] (None: the smallest one) and the one reached: the
    # nearest the arrival asymptote allows when the set one is out of reach.
    target_inclination: float | None = None
    inclination_reached: float | None = None
    # Heliocentric state after the flyby (r, v) [m, m/s], J2000 ecliptic: the path after the target flyby (3D view).
    helio_state: tuple | None = None
    # Speed relative to the Sun at PE time (planet velocity + v∞) [m/s]: before the flyby, after it (with the burn
    # at PE) and, for a powered flyby, after the flyby alone (None for an unpowered one).
    v_sun_in: float = 0.0
    v_sun_out: float = 0.0
    v_sun_free: float | None = None
    # Change of the heliocentric velocity vector [m/s]: by the flyby alone (gravity assist, the v∞ turn) and in
    # total, with the burn at PE.
    assist_dv: float = 0.0
    total_dv: float = 0.0

    @property
    def mission_day(self):
        """Days from the escape burn to Pe (None if the start is unknown)."""
        return None if self.t_mission_start is None else self.t_pe - self.t_mission_start

    # --- hyperbolas -------------------------------------------------------------

    def e(self, vinf):
        return 1 + self.rp * vinf**2 / self.mu

    @property
    def e_in(self):
        return self.e(self.vinf_in)

    @property
    def e_out(self):
        return self.e(self.vinf_out)

    @property
    def nu_inf_in(self):
        return math.acos(-1 / self.e_in)

    @property
    def nu_inf_out(self):
        return math.acos(-1 / self.e_out)

    @property
    def v_pe_in(self):
        return math.sqrt(self.vinf_in**2 + 2 * self.mu / self.rp)

    @property
    def v_pe_out(self):
        return math.sqrt(self.vinf_out**2 + 2 * self.mu / self.rp)

    @property
    def turn_angle(self):
        return math.degrees(math.acos(np.clip(self.v_in_dir @ self.v_out_dir, -1, 1)))

    def _branch(self, vinf, nu):
        """Hyperbola points (planet frame) for true anomalies nu."""
        e = self.e(vinf)
        slr = self.rp * (1 + e)
        q = np.cross(self.normal, self.periapsis)
        r = slr / (1 + e * np.cos(nu))
        return r[:, None] * (np.outer(np.cos(nu), self.periapsis) + np.outer(np.sin(nu), q))

    def _nu_at(self, vinf, r):
        e = self.e(vinf)
        return math.acos(min(1.0, (self.rp * (1 + e) / r - 1) / e))

    def hyperbola_in(self, r_max, n=200):
        return self._branch(self.vinf_in, np.linspace(-self._nu_at(self.vinf_in, r_max), 0, n))

    def hyperbola_out(self, r_max, n=200):
        return self._branch(self.vinf_out, np.linspace(0, self._nu_at(self.vinf_out, r_max), n))

    def position_at(self, nu_deg):
        """Hyperbola point (planet frame) at true anomaly nu [°]: the arrival branch for nu < 0,
        the departure branch for nu ≥ 0 (for a powered flyby they have different eccentricities)."""
        vinf = self.vinf_in if nu_deg < 0 else self.vinf_out
        return self._branch(vinf, np.array([math.radians(nu_deg)]))[0]

    def time_from_pe(self, nu, vinf=None):
        """Time from Pe to the point at true anomaly nu [s] (negative before Pe).
        vinf: hyperbola branch; by default arrival for nu < 0, departure for nu ≥ 0."""
        if vinf is None:
            vinf = self.vinf_in if nu < 0 else self.vinf_out
        e, a = self.e(vinf), self.mu / vinf**2
        f = 2 * math.atanh(math.sqrt((e - 1) / (e + 1)) * math.tan(nu / 2))
        return math.sqrt(a**3 / self.mu) * (e * math.sinh(f) - f)

    def time_to_radius(self, vinf, r):
        return self.time_from_pe(self._nu_at(vinf, r), vinf)

    @property
    def captured(self):
        """Arrival with a capture burn: after PE the probe is on the target orbit (ellipse)."""
        return self.arrival and self.target_e is not None

    def target_orbit(self, n=360):
        """Target orbit after the capture burn: ellipse through the same PE, in the same plane."""
        e = self.target_e
        nu = np.linspace(-math.pi, math.pi, n)
        r = self.rp * (1 + e) / (1 + e * np.cos(nu))
        q = np.cross(self.normal, self.periapsis)
        return r[:, None] * (np.outer(np.cos(nu), self.periapsis) + np.outer(np.sin(nu), q))

    def nodes(self):
        """Equator nodes along the shown path: like node_crossings, but for an arrival with capture the
        nodes after PE lie on the target orbit (time from PE by Kepler's equation for the ellipse)."""
        nodes = self.node_crossings()
        if not self.captured:
            return nodes
        e = self.target_e
        a = self.rp / (1 - e)
        slr = a * (1 - e * e)
        p_dir = np.asarray(self.periapsis, dtype=float)
        q_dir = np.cross(self.normal, p_dir)
        out = []
        for node in nodes:
            nu = math.radians(node.nu)
            if nu < 0:
                out.append(node)
                continue
            big_e = 2 * math.atan(math.sqrt((1 - e) / (1 + e)) * math.tan(nu / 2))
            t = (big_e - e * math.sin(big_e)) * math.sqrt(a**3 / self.mu)
            v = math.sqrt(self.mu / slr) * (-math.sin(nu) * p_dir + (e + math.cos(nu)) * q_dir)
            out.append(Node(ascending=node.ascending, nu=node.nu, t=t, angle=self.inclination,
                            v_normal=float(abs(v[2])), speed=float(np.linalg.norm(v))))
        return out

    def node_crossings(self):
        """Nodes relative to the planet's equator ("<planet>-centred inertial" view): [Node AN, Node DN]."""
        return self._nodes(np.array([0.0, 0.0, 1.0]), 0.0)

    def orbit_nodes(self):
        """Nodes relative to the planet's orbit plane around the Sun ("<planet>–Sun orbit" view, rotating
        with the planet): [Node AN, Node DN]; [] without data on the planet's orbit."""
        if self.orbit_normal is None:
            return []
        return self._nodes(unit(np.asarray(self.orbit_normal, dtype=float)), self.orbit_rate)

    def _nodes(self, k, rate):
        """Crossings of the hyperbola with the plane of normal k (planet frame), like Principia's AN / DN markers.

        The node angle is Principia's "apparent inclination": the angle between the plane normal and the
        angular momentum r × v at the node, with the velocity in the given frame (in a frame rotating with
        angular rate `rate` about k: v − ω × r). The velocity perpendicular to the plane is the second
        value of the marker in Principia."""
        p_dir = np.asarray(self.periapsis, dtype=float)
        q_dir = np.cross(self.normal, p_dir)
        base = math.atan2(-(p_dir @ k), q_dir @ k)
        # Direction to the ascending node: k × h (h - angular momentum; in a frame rotating about k the
        # same line of nodes). Beyond the flyby path the hyperbola-formula velocity is meaningless,
        # so AN / DN come from geometry.
        ascending_dir = np.cross(k, self.normal)
        out = []
        for nu in (base, base + math.pi):
            nu = (nu + math.pi) % (2 * math.pi) - math.pi
            vinf = self.vinf_in if nu < 0 else self.vinf_out
            e = self.e(vinf)
            slr = self.rp * (1 + e)
            v = math.sqrt(self.mu / slr) * (-math.sin(nu) * p_dir + (e + math.cos(nu)) * q_dir)
            limit = self.nu_inf_in if nu < 0 else self.nu_inf_out
            reached = abs(nu) < limit - 1e-6
            speed = None
            if reached:
                r = slr / (1 + e * math.cos(nu)) * (math.cos(nu) * p_dir + math.sin(nu) * q_dir)
                h = np.cross(r, v) - rate * (r @ r) * k      # r ⊥ k, so r × (ω × r) = ω |r|²
                speed = float(np.linalg.norm(v - rate * np.cross(k, r)))   # in the given (possibly rotating) frame
            else:
                h = np.asarray(self.normal, dtype=float)
            out.append(Node(ascending=bool((math.cos(nu) * p_dir + math.sin(nu) * q_dir) @ ascending_dir > 0),
                            nu=math.degrees(nu),
                            t=self.time_from_pe(nu) if reached else None,
                            angle=math.degrees(math.acos(np.clip(unit(h) @ k, -1.0, 1.0))),
                            v_normal=float(abs(v @ k)), speed=speed))
        return sorted(out, key=lambda node: not node.ascending)


@dataclass
class Node:
    """Node of the flyby path relative to a reference plane (the planet's equator or its orbit)."""
    ascending: bool
    nu: float                  # true anomaly from Pe [°]
    t: float | None            # time from Pe [s]; None - outside the flyby path (beyond the asymptote)
    angle: float               # node angle as in Principia (apparent inclination) [°]
    v_normal: float            # velocity perpendicular to the plane [m/s]
    speed: float | None = None # speed relative to the planet at the node [m/s]; None - outside the flyby path

    @property
    def short(self):
        return "AN" if self.ascending else "DN"   # i18n: ok (abbreviations as in Principia)

    @property
    def reached(self):
        return self.t is not None


def powered(leg):
    """Whether the flyby at the start of a conic leg has a burn at its PE (below 0.1 m/s: none)."""
    return leg.flyby_powered and leg.flyby_dv >= 0.1


def flyby(udp, traj, leg_index, number):
    leg = traj.legs[leg_index]
    body = udp.planets[leg_index]
    rp = leg.flyby_rp if np.isfinite(leg.flyby_rp) else body.radius * udp.config.flyby_rp_bounds[1]
    return _flyby_from_velocities(number, leg_index, udp.names[leg_index], body, leg.t_start, rp, leg.r_start,
                                  leg.v_planet_start, leg.v_in, leg.v_out,
                                  powered=powered(leg),
                                  burn_dv=leg.flyby_dv - leg.flyby_turn_dv, turn_dv=leg.flyby_turn_dv)


def _flyby_from_velocities(number, leg_index, key, body, t_pe, rp, r_planet, v_planet, v_helio_in, v_helio_out,
                           powered=False, burn_dv=0.0, turn_dv=0.0):
    """Flyby of ``body`` at time t_pe [MJD2000] from the heliocentric velocities before and after it and the
    periapsis radius rp [m]: the plane contains both v∞."""
    v_in = np.asarray(v_helio_in, dtype=float) - v_planet
    v_out = np.asarray(v_helio_out, dtype=float) - v_planet

    def b(v):
        return frames.to_body_frame(key, v)

    v_in_dir, v_out_dir = unit(b(v_in)), unit(b(v_out))
    normal = unit(np.cross(v_in_dir, v_out_dir))
    mu = body.mu_self
    vinf_out = float(np.linalg.norm(v_out))
    e_out = 1 + rp * vinf_out**2 / mu
    nu_out = math.acos(-1 / e_out)
    # Pe lies nu∞ (departure) before the departure asymptote, in the flyby plane.
    periapsis = unit(math.cos(nu_out) * v_out_dir - math.sin(nu_out) * np.cross(normal, v_out_dir))

    return make_flyby(
        number=number, leg_index=leg_index, key=key, radius=body.radius, mu=mu, t_pe=t_pe, rp=rp,
        vinf_in=float(np.linalg.norm(v_in)), vinf_out=vinf_out, v_in_dir=v_in_dir, v_out_dir=v_out_dir,
        normal=normal, periapsis=periapsis,
        sun_dir=unit(b(-np.asarray(r_planet, dtype=float))),
        body_velocity_dir=unit(b(np.asarray(v_planet, dtype=float))),
        r_planet=r_planet, v_helio_out=v_helio_out, powered=powered, burn_dv=burn_dv, turn_dv=turn_dv)


def final_flyby(udp, traj):
    """The last flyby of the "sun_orbit" target (the arrival, number 0): unpowered, with the periapsis radius and
    plane the conic model optimized, followed by the orbit around the Sun."""
    from hermes.conic.departure import departure
    fb = _flyby_from_velocities(0, len(udp.names) - 1, udp.names[-1], udp.planets[-1], traj.t_arrival,
                                traj.final_rp, traj.r_arrival_planet, np.asarray(traj.v_arrival_planet, dtype=float),
                                traj.legs[-1].v_arrival, traj.v_final)
    set_arrival(fb, udp, traj.arrival_dv)
    fb.t_mission_start = departure(udp, traj).t_burn
    return fb


def arrival(udp, traj):
    """Arrival at the target from the conic model: hyperbola with v∞ of the last leg and the PE altitude
    from the mission settings. The conic model does not fix the plane: shown is the plane containing the
    arrival asymptote with the target inclination from the settings (of the two such planes the one with PE
    further north; the n-body recalculation picks the cheaper one), without it the plane of the smallest
    inclination to the equator (like the parking orbit at departure). None for a rendezvous (no hyperbola). The last
    flyby of the "sun_orbit" target has its plane from the model (``final_flyby``)."""
    from hermes.conic.departure import ZHAT, departure
    if udp.target_type == "rendezvous":
        return None
    if udp.target_type == "sun_orbit":
        return final_flyby(udp, traj)
    key = udp.names[-1]
    body = udp.planets[-1]
    mu = body.mu_self
    rp = udp.target_rp
    v_in = np.asarray(traj.legs[-1].v_arrival, dtype=float) - np.asarray(traj.v_arrival_planet, dtype=float)
    vinf = float(np.linalg.norm(v_in))
    d_in = unit(frames.to_body_frame(key, v_in))
    e = 1 + rp * vinf**2 / mu
    # The arrival direction is PE turned by (π − ν∞) along the motion, so PE is d_in turned back.
    nu_inf = math.acos(-1 / e)

    def periapsis_of(n):
        return unit(-math.cos(nu_inf) * d_in - math.sin(nu_inf) * np.cross(n, d_in))

    i_target = getattr(getattr(udp, "config", None), "target_inclination", None)
    if i_target is None:
        normal = ZHAT - (ZHAT @ d_in) * d_in
        normal = unit(normal) if np.linalg.norm(normal) > 1e-9 else unit(np.cross(d_in, [1.0, 0.0, 0.0]))
        i_reached = None
    else:
        normals, i_reached = inclined_normals(d_in, ZHAT, i_target)
        normal = max(normals, key=lambda n: periapsis_of(n)[2])
    periapsis = periapsis_of(normal)
    # Without capture (final flyby) the probe leaves along the unpowered hyperbola.
    delta = 2.0 * math.asin(1.0 / e)
    d_out = d_in * math.cos(delta) + np.cross(normal, d_in) * math.sin(delta)
    fb = make_flyby(
        number=0, leg_index=len(udp.names) - 1, key=key, radius=body.radius, mu=mu, t_pe=traj.t_arrival, rp=rp,
        vinf_in=vinf, vinf_out=vinf, v_in_dir=d_in, v_out_dir=d_out, normal=normal, periapsis=periapsis,
        sun_dir=unit(frames.to_body_frame(key, -np.asarray(traj.r_arrival_planet, dtype=float))),
        body_velocity_dir=unit(frames.to_body_frame(key, np.asarray(traj.v_arrival_planet, dtype=float))),
        r_planet=traj.r_arrival_planet,
        v_helio_out=traj.v_arrival_planet + frames.icrf_to_ecliptic(frames.body_equatorial_basis(key).T @ (vinf * d_out)),
        powered=False, burn_dv=0.0, turn_dv=0.0)
    set_arrival(fb, udp, traj.arrival_dv)
    fb.plane_assumed = True
    fb.target_inclination, fb.inclination_reached = i_target, i_reached
    fb.t_mission_start = departure(udp, traj).t_burn
    return fb


def set_arrival(fb, udp, capture_dv):
    """Marks a flyby geometry as the arrival at the target (target orbit from the mission settings)."""
    fb.arrival = True
    if udp.target_type == "orbit":
        fb.target_e = udp.target_e
        fb.capture_dv = capture_dv


def make_flyby(number, leg_index, key, radius, mu, t_pe, rp, vinf_in, vinf_out, v_in_dir, v_out_dir, normal,
               periapsis, sun_dir, body_velocity_dir, r_planet, v_helio_out, powered, burn_dv, turn_dv):
    """Flyby from the geometry in the planet's equatorial frame (unit directions) and the heliocentric
    state (J2000 ecliptic): planet position and probe velocity after the flyby."""
    node = np.cross([0.0, 0.0, 1.0], normal)
    node = unit(node) if np.linalg.norm(node) > 1e-12 else np.array([1.0, 0.0, 0.0])
    omega = math.degrees(math.atan2(np.cross(node, periapsis) @ normal, node @ periapsis)) % 360.0
    r_planet = np.asarray(r_planet, dtype=float)
    basis = frames.body_equatorial_basis(key)

    def ecl(v):
        return frames.icrf_to_ecliptic(basis.T @ v)

    # Planet orbit around the Sun: planet velocity = probe velocity after the flyby − departure v∞.
    v_planet = np.asarray(v_helio_out, dtype=float) - ecl(vinf_out * np.asarray(v_out_dir, dtype=float))
    h_planet = np.cross(r_planet, v_planet)
    v_in = np.asarray(v_in_dir, dtype=float) * vinf_in
    v_sun_in = v_planet + ecl(v_in)
    helio_free = v_sun_free = None
    assist_dv = float(np.linalg.norm(vinf_out * np.asarray(v_out_dir, dtype=float) - v_in))
    if powered:
        # Without the burn: |v∞| as on arrival, direction turned by the arrival hyperbola angle
        # (2·asin(1/e)) about the flyby plane normal.
        delta = 2.0 * math.asin(1.0 / (1.0 + rp * vinf_in**2 / mu))
        n = unit(np.asarray(normal, dtype=float))
        d = np.asarray(v_in_dir, dtype=float)
        free_dir = d * math.cos(delta) + np.cross(n, d) * math.sin(delta) + n * (n @ d) * (1 - math.cos(delta))
        helio_free = frames.helio_orbit(r_planet, v_planet + ecl(vinf_in * free_dir))
        v_sun_free = float(np.linalg.norm(v_planet + ecl(vinf_in * free_dir)))
        assist_dv = float(np.linalg.norm(vinf_in * free_dir - v_in))
    return Flyby(
        number=number, leg_index=leg_index, body=key, radius=radius, mu=mu, t_pe=t_pe, rp=rp,
        vinf_in=vinf_in, vinf_out=vinf_out, powered=powered, burn_dv=burn_dv, turn_dv=turn_dv,
        v_in_dir=v_in_dir, v_out_dir=v_out_dir, normal=normal, periapsis=periapsis,
        sun_dir=sun_dir, body_velocity_dir=body_velocity_dir,
        inclination=math.degrees(math.acos(np.clip(normal[2], -1, 1))),
        arg_periapsis=omega,
        pe_latitude=math.degrees(math.asin(np.clip(periapsis[2], -1, 1))),
        r_soi=soi_radius(float(np.linalg.norm(r_planet)), mu, pk.MU_SUN),
        helio=frames.helio_orbit(r_planet, v_helio_out), helio_free=helio_free,
        helio_state=(r_planet, np.asarray(v_helio_out, dtype=float)),
        orbit_normal=unit(frames.to_body_frame(key, h_planet)),
        orbit_rate=float(np.linalg.norm(h_planet) / (r_planet @ r_planet)),
        v_sun_in=float(np.linalg.norm(v_sun_in)), v_sun_out=float(np.linalg.norm(v_helio_out)), v_sun_free=v_sun_free,
        assist_dv=assist_dv, total_dv=float(np.linalg.norm(np.asarray(v_helio_out, dtype=float) - v_sun_in)),
    )


def flybys(udp, traj):
    """All flybys of the trajectory, in order (with the mission day counted from the escape burn)."""
    from hermes.conic.departure import departure
    t0 = departure(udp, traj).t_burn
    out = [flyby(udp, traj, i, n) for n, i in enumerate(range(1, len(traj.legs)), 1)]
    for fb in out:
        fb.t_mission_start = t0
    return out
