"""Departure from the parking orbit (hermes.conic.departure)."""

import numpy as np
import pytest

from reference import REFERENCE, merkury_1969

from hermes.astro import bodies
from hermes.mission.config import Leg, MissionConfig
from hermes.conic.model import Mga1dsm


def test_departure_geometry():
    from hermes.conic.departure import departure
    udp = Mga1dsm(merkury_1969())
    traj = udp.trajectory(REFERENCE["x"])
    dep = departure(udp, traj)
    # Far from Earth the hyperbola runs along its asymptote (v∞ direction).
    far = dep.hyperbola(1e12)[-1]
    assert np.degrees(np.arccos(far @ dep.asymptote / np.linalg.norm(far))) < 0.01
    # Burn as in the model, periapsis on the parking orbit, prograde motion.
    assert dep.burn_dv == pytest.approx(traj.departure_dv)
    assert np.linalg.norm(dep.periapsis * dep.rp) == pytest.approx(bodies.CATALOG["earth"].radius + 200e3)
    assert dep.normal[2] > 0 and abs(dep.normal @ dep.asymptote) < 1e-12
    # Minimum inclination of an orbit containing the asymptote = |DEC| of the asymptote.
    assert dep.inclination == pytest.approx(abs(dep.angle_b), abs=1e-9)
    # Time from the burn to the edge of Earth's sphere of influence (~0.9 million km): about 2 days.
    assert 20 * 3600 < dep.t_to_soi < 100 * 3600
    # Angle to prograde: from the burn point to the projection of Earth's direction of motion onto the
    # orbit plane, in the direction of motion; rotating the burn point by this angle about the normal
    # gives prograde.
    q, p = dep.prograde_in_plane, dep.periapsis
    a = np.radians(dep.angle_to_prograde)
    assert abs(q @ dep.normal) < 1e-12
    assert np.allclose(np.cos(a) * p + np.sin(a) * np.cross(dep.normal, p), q, atol=1e-9)
    # Escape into the inner Solar System (v∞ almost against Earth's motion): the burn is ~180° − ν∞
    # BEHIND prograde, i.e. the angle to prograde is ~360° − (180° − ν∞) = 180° + ν∞.
    assert dep.angle_to_prograde == pytest.approx(180 + np.degrees(dep.nu_inf), abs=15)
    # Ascending node: on the equator and on the orbit, consistent with LAN.
    assert abs(dep.ascending_node[2]) < 1e-12 and abs(dep.ascending_node @ dep.normal) < 1e-12
    assert np.degrees(np.arctan2(dep.ascending_node[1], dep.ascending_node[0])) % 360 == pytest.approx(dep.lan)


def test_departure_other_body():
    from hermes.conic.departure import departure
    cfg = MissionConfig(legs=[Leg("mars", [150, 300])], target="earth")
    udp = Mga1dsm(cfg)
    x = [11000.0, 0.3, 0.6, 3000.0, 0.5, 250.0]
    dep = departure(udp, udp.trajectory(x))
    from hermes.i18n import tr
    assert "równikowy planety" in tr(dep.frame) and dep.burn_dv > 0


def test_departure_burn_time_and_lan():
    import math
    import pykep as pk
    from hermes.conic.departure import departure
    udp = Mga1dsm(merkury_1969())
    traj = udp.trajectory(REFERENCE["x"])
    dep = departure(udp, traj)
    # The burn occurs the time-to-SOI-edge before leaving it (the start of the flight).
    assert dep.t_departure == traj.legs[0].t_start
    assert (dep.t_departure - dep.t_burn) * pk.DAY2SEC == pytest.approx(dep.t_to_soi)
    # An orbit built from (i, LAN) contains the asymptote; at i = DEC the asymptote lies 90° from the node.
    i, lan = math.radians(dep.inclination), math.radians(dep.lan)
    h = np.array([math.sin(i) * math.sin(lan), -math.sin(i) * math.cos(lan), math.cos(i)])
    assert np.allclose(h, dep.normal) and abs(h @ dep.asymptote) < 1e-12
    assert dep.lan == pytest.approx((dep.angle_a - 90) % 360)
    assert dep.u_burn == pytest.approx((90 - math.degrees(dep.nu_inf)) % 360)


def test_departure_minimum_inclination():
    """A minimum inclination above |DEC| tilts the parking orbit to it; the asymptote stays in the plane, on the
    ascending half, and the escape burn does not change. A minimum below |DEC| changes nothing."""
    from dataclasses import replace
    from hermes.conic.departure import departure
    cfg = merkury_1969()
    base = departure(Mga1dsm(cfg), Mga1dsm(cfg).trajectory(REFERENCE["x"]))
    assert base.min_inclination is None
    i_min = abs(base.angle_b) + 10.0
    udp = Mga1dsm(replace(cfg, departure_min_inclination_deg=i_min))
    dep = departure(udp, udp.trajectory(REFERENCE["x"]))
    assert dep.inclination == pytest.approx(i_min) and dep.min_inclination == pytest.approx(i_min)
    assert abs(dep.normal @ dep.asymptote) < 1e-12 and dep.normal[2] > 0
    assert dep.ascending_node @ dep.asymptote > 0
    assert dep.burn_dv == pytest.approx(base.burn_dv)
    assert np.cross(dep.normal, dep.periapsis) @ dep.asymptote > 0     # prograde towards the asymptote
    low = Mga1dsm(replace(cfg, departure_min_inclination_deg=abs(base.angle_b) - 1.0))
    same = departure(low, low.trajectory(REFERENCE["x"]))
    assert same.min_inclination is None and np.allclose(same.normal, base.normal)
