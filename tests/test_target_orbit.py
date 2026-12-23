"""Target orbit at the arrival periapsis in the point-mass + J2 field (hermes.astro.target_orbit)."""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from hermes.astro import target_orbit as to

# Jupiter-like body, a periapsis 75 673 km above the cloud tops at latitude -19° (as in the Juno 2011 preset).
MU, J2, R = 1.26686534e17, 0.014736, 71492e3
POLE = np.array([0.0, 0.0, 1.0])
OBLATE = to.Oblateness(J2, R, POLE)


def _periapsis(alt, lat_deg):
    lat = math.radians(lat_deg)
    r = (R + alt) * np.array([math.cos(lat), 0.0, math.sin(lat)])
    return r, np.array([0.0, 1.0, 0.0])          # tangential direction


def _accel(r):
    """Point mass + J2 as the n-body model's probe feels it (nbody.physics._j2_acceleration)."""
    rn = np.linalg.norm(r)
    z = r @ POLE
    c = 1.5 * MU * J2 * R**2
    return -MU * r / rn**3 + c / rn**5 * ((5 * z * z / rn**2 - 1) * r - 2 * z * POLE)


def test_point_mass_without_oblateness():
    r, _ = _periapsis(75673e3, -19.0)
    assert to.periapsis_speed(r, MU, 0.9) == to.periapsis_speed(r, MU, 0.9, to.Oblateness(0.0, R, POLE))
    assert to.periapsis_speed(r, MU, 0.9) == pytest.approx(math.sqrt(MU * 1.9 / np.linalg.norm(r)), rel=1e-15)


def test_energy_gradient_is_the_force():
    """-∇ of the J2 potential is the J2 acceleration of the flight model, and the speed gradient matches finite
    differences."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        r = rng.normal(size=3) * 1e8
        h = 1.0
        grad = np.array([(to.orbit_energy(r + h * e, np.zeros(3), MU, OBLATE)
                          - to.orbit_energy(r - h * e, np.zeros(3), MU, OBLATE)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(-grad, _accel(r), rtol=1e-6)
        vt = to.periapsis_speed(r, MU, 0.95, OBLATE)
        fd = np.array([(to.periapsis_speed(r + h * e, MU, 0.95, OBLATE)
                        - to.periapsis_speed(r - h * e, MU, 0.95, OBLATE)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(to.periapsis_speed_gradient(r, vt, MU, 0.95, OBLATE), fd, rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize("lat", [-19.0, 0.0, 60.0])
def test_period_in_the_j2_field(lat):
    """Started at the periapsis with ``periapsis_speed``, the orbit integrated in the point-mass + J2 field has the
    period of the Keplerian target orbit; with the point-mass speed it is 16% shorter."""
    e = 0.981
    r, t_hat = _periapsis(75673e3, lat)
    rp = np.linalg.norm(r)
    period = 2 * math.pi * math.sqrt((rp / (1 - e)) ** 3 / MU)

    def period_from(speed):
        def rhs(_t, y):
            return np.concatenate([y[3:], _accel(y[:3])])

        def apo(_t, y):            # r·v from + to −: the apoapsis
            return y[:3] @ y[3:]
        apo.direction = -1
        sol = solve_ivp(rhs, (0.0, 3 * period), np.concatenate([r, speed * t_hat]), method="DOP853",
                        rtol=1e-11, atol=1e-6, events=apo)
        return 2 * sol.t_events[0][0]        # periapsis -> apoapsis is half of the orbit

    assert period_from(to.periapsis_speed(r, MU, e, OBLATE)) == pytest.approx(period, rel=2e-3)
    if lat == -19.0:
        assert period_from(to.periapsis_speed(r, MU, e)) < 0.9 * period


def test_vinf_from_energy():
    r, t_hat = _periapsis(5e6, 10.0)
    v = 60e3 * t_hat
    assert to.vinf(r, v, MU) == pytest.approx(math.sqrt(v @ v - 2 * MU / np.linalg.norm(r)), rel=1e-12)
    assert to.vinf(r, v, MU, OBLATE) != to.vinf(r, v, MU)
