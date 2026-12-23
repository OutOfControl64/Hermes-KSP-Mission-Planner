"""Osculating two-body elements (hermes.astro.osculating) on orbits with known answers."""

import math

import numpy as np
import pytest

from hermes.astro import osculating as osc

MU = 3.986004418e14


def test_circular_orbit():
    r, v = np.array([7e6, 0.0, 0.0]), np.array([0.0, math.sqrt(MU / 7e6), 0.0])
    assert np.linalg.norm(osc.ecc_vector(r, v, MU)) < 1e-15
    assert osc.semi_major_axis(r, v, MU) == pytest.approx(7e6, rel=1e-14)
    assert osc.specific_energy(r, v, MU) == pytest.approx(-MU / (2 * 7e6), rel=1e-14)
    assert osc.period(7e6, MU) == pytest.approx(2 * math.pi * math.sqrt(7e6**3 / MU))
    assert osc.periapsis_radius(r, v, MU) == pytest.approx(7e6, rel=1e-14)


def test_ellipse_at_apoapsis():
    rp, ra = 7e6, 4.2e7
    a = 0.5 * (rp + ra)
    r, v = np.array([-ra, 0.0, 0.0]), np.array([0.0, -math.sqrt(MU * (2 / ra - 1 / a)), 0.0])
    ev = osc.ecc_vector(r, v, MU)
    assert ev == pytest.approx([(ra - rp) / (ra + rp), 0.0, 0.0], abs=1e-12)
    assert osc.semi_major_axis(r, v, MU) == pytest.approx(a, rel=1e-12)
    assert osc.inverse_axis(r, v, MU) == pytest.approx(1 / a, rel=1e-12)
    assert osc.periapsis_radius(r, v, MU) == pytest.approx(rp, rel=1e-12)


def test_hyperbola_time_from_periapsis_under_rounding():
    """Near the periapsis of a Jupiter flyby the time from periapsis keeps its precision under the rounding of a state
    relative to the planet (barycentric coordinates of ~8e11 m and 13 km/s): an arccosine of the true anomaly lost
    milliseconds there (metres of the periapsis-time miss at v∞ = 6 km/s)."""
    mu, rp, vinf = 1.26687e17, 7.0e8, 6000.0
    a = mu / vinf**2
    e = 1 + rp / a
    rng = np.random.default_rng(0)
    for F in (0.0, 1e-7, -1e-5, 0.3):
        r = np.array([a * (e - math.cosh(F)), a * math.sqrt(e * e - 1) * math.sinh(F), 0.0])
        v = math.sqrt(mu * a) / np.linalg.norm(r) * np.array([-math.sinh(F), math.sqrt(e * e - 1) * math.cosh(F), 0.0])
        t = (e * math.sinh(F) - F) / math.sqrt(mu / a**3)
        for _ in range(200):
            h = osc.hyperbola(r + rng.normal(0, 8e11 * 1.1e-16, 3), v + rng.normal(0, 1.3e4 * 1.1e-16, 3), mu)
            assert abs(h.t_from_pe - t) * vinf < 1e-3, (F, h.t_from_pe - t)


def test_hyperbola_at_periapsis():
    rp, vinf = 7e6, 3000.0
    v_pe = math.sqrt(vinf**2 + 2 * MU / rp)
    r, v = np.array([rp, 0.0, 0.0]), np.array([0.0, v_pe, 0.0])
    h = osc.hyperbola(r, v, MU)
    e = 1 + rp * vinf**2 / MU
    assert h.vinf == pytest.approx(vinf, rel=1e-12)
    assert h.e == pytest.approx(e, rel=1e-12)
    assert h.rp == pytest.approx(rp, rel=1e-9)
    assert h.t_from_pe == pytest.approx(0.0, abs=1e-3)
    assert h.p == pytest.approx([1.0, 0.0, 0.0])
    assert h.h == pytest.approx([0.0, 0.0, 1.0])
    # v∞ directions (unit): arrival S = (p + √(e²−1) q)/e, departure (−p + √(e²−1) q)/e, q = h × p.
    out = osc.asymptote(h.p, h.h, h.e, outgoing=True)
    assert np.linalg.norm(out) == pytest.approx(1.0) and np.linalg.norm(h.S) == pytest.approx(1.0)
    assert out[0] == pytest.approx(-1 / e) and out[1] > 0
    assert h.S[0] == pytest.approx(1 / e) and h.S[1] > 0     # S points along the arrival velocity


def test_excess_speed_floor():
    assert osc.excess_speed(-1.0) == pytest.approx(1e-3)
    assert osc.excess_speed(4.5e6) == pytest.approx(3000.0)
