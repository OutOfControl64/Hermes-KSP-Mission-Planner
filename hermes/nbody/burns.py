"""Finite burns as in the Principia flight planner.

The Principia planner does not perform impulses. A burn has a constant thrust F and the engine's
specific impulse Isp, and its input is Δv in Frenet components (tangent / normal / binormal) in the
reference frame chosen for the burn. The duration follows from the Tsiolkovsky rocket equation:

    Δt = m₀ · vₑ / F · (1 − e^(−Δv / vₑ)),   vₑ = Isp · g₀,   m₁ = m₀ · e^(−Δv / vₑ).

Thrust direction:
  * "Frenet" (default) - constant components in the Frenet basis of the trajectory relative to the
    burn's reference body, computed on the fly from the velocity and gravitational acceleration
    (excluding the thrust itself), just as Principia computes the burn basis in a given frame,
  * "inertially fixed" - a direction fixed in space, equal to the direction from the Frenet basis
    at the start of the burn.
Which mode is the game's default and how Principia defines the normal axis during thrust must be
checked in the game; the report warns about this.

The supported burn frames are non-rotating: heliocentric (DSM, TCM) and planet-bound
(escape, periapsis impulse, orbit insertion).
"""

import copy
import math
from dataclasses import dataclass

import heyoka as hy
import numpy as np

from hermes.astro.formulas import G0, unit
from hermes.nbody.constants import AU, DAY, EVENT_BODIES
from hermes.cancel import Cancelled
from hermes.nbody.model import JIT_LOCK, IntegrationError, ModelUnits, has_body, taylor_integrator
from hermes.nbody.physics import equations
from hermes.i18n import tr

REF_BODIES = ["Sun"] + EVENT_BODIES


@dataclass
class Engine:
    thrust: float              # [N]
    isp: float                 # [s]

    @property
    def ve(self):
        return self.isp * G0

    def duration(self, dv, m0):
        """Duration [s] of a burn of Δv [m/s] at initial mass m0 [kg]."""
        return m0 * self.ve / self.thrust * (1.0 - math.exp(-dv / self.ve))

    def mass_after(self, dv, m0):
        return m0 * math.exp(-dv / self.ve)


def frenet_basis(r, v, a, r_ref, v_ref, a_ref):
    """Frenet basis (t, n, b) of the trajectory relative to the reference body; a - gravity acceleration."""
    vr = np.asarray(v) - v_ref
    ar = np.asarray(a) - a_ref
    t = unit(vr)
    n = unit(ar - (ar @ t) * t)
    return t, n, np.cross(t, n)


class BurnModel(ModelUnits):
    """Integrator: bodies + one probe with mass and thrust controlled by parameters.

    Parameters: 0 - F·T²/AU (acceleration = par0/m in AU/T²), 1 - mass flow rate [kg/T],
    2..4 - unit direction in the Frenet basis, 5 - 1 = Frenet, 0 = fixed direction,
    6..8 - fixed direction (ICRF), 9.. - reference body (a one at its position); in the Principia model
    (``system.flight``) the last is the origin time in units of T from MJD2000 = 0 (integrator time is
    counted from origin; from both the rotation angles of all bodies are computed). A system without
    ``FlightPhysics`` (the bodies alone, J2 on the probe: test models only) has no such parameter.

    State: the bodies, the probe and its mass (``ta.state[:n_state]``), then ``pad`` dummy variables, always 0
    (``model.taylor_integrator``).
    """

    def __init__(self, system):
        super().__init__(system)
        N = self.N
        self.origin = 0.0           # time from which integrator time is counted [MJD2000]
        self.refs = [system.index(n) for n in REF_BODIES if has_body(system, n)]
        par = hy.par
        nr = len(self.refs)
        self.principia = system.flight is not None
        self._angle_par = 9 + nr
        self._angle0 = 0.0
        order, rhs, X, Vv = equations(system, 1, time=par[self._angle_par] + hy.time if self.principia else None)
        P = N
        comps = ("x", "y", "z")
        g_sc = [rhs[f"v{c}_{P}"] for c in comps]
        g_ref = [hy.sum([par[9 + m] * rhs[f"v{c}_{i}"] for m, i in enumerate(self.refs)]) for c in comps]
        v_ref = [hy.sum([par[9 + m] * Vv[i][k] for m, i in enumerate(self.refs)]) for k in range(3)]
        vr = [Vv[P][k] - v_ref[k] for k in range(3)]
        ar = [g_sc[k] - g_ref[k] for k in range(3)]
        vn = hy.sqrt(hy.sum([x * x for x in vr]))
        t = [x / vn for x in vr]
        ad = hy.sum([ar[k] * t[k] for k in range(3)])
        ap = [ar[k] - ad * t[k] for k in range(3)]
        an = hy.sqrt(hy.sum([x * x for x in ap]))
        n = [x / an for x in ap]
        b = [t[1] * n[2] - t[2] * n[1], t[2] * n[0] - t[0] * n[2], t[0] * n[1] - t[1] * n[0]]
        u = [par[5] * (par[2] * t[k] + par[3] * n[k] + par[4] * b[k]) + (1.0 - par[5]) * par[6 + k]
             for k in range(3)]
        m = hy.expression("m")
        for k, c in enumerate(comps):
            rhs[f"v{c}_{P}"] = rhs[f"v{c}_{P}"] + par[0] / m * u[k]
        order.append("m")
        rhs["m"] = -par[1]
        self.n_state = 6 * (N + 1) + 1
        self.ta, self.pad = taylor_integrator([(hy.expression(name), rhs[name]) for name in order], self.n_state,
                                              pars=[0.0] * (9 + nr + self.principia))

    # Integrator time is counted from the set_state time (origin), not from J2000: at ~−11 000 days
    # the floating-point resolution is about 0.1 µs, and for short, strong burns
    # (thousands of m/s²) this gives mm/s of velocity error - more than the perturbations
    # to Newtonian derivatives.
    # So the burn length is given directly in seconds, from zero.

    def copy(self):
        """Independent copy (own state) of the integrator without compiling its equations again (see ``Model.copy``;
        the copy of the compiled integrator takes milliseconds, a build about a second, serialized by JIT_LOCK)."""
        out = copy.copy(self)
        with JIT_LOCK:
            out.ta = copy.deepcopy(self.ta)
        return out

    def to_t(self, mjd):
        return (mjd - self.origin) * DAY / self.T

    @property
    def time(self):
        return self.origin + self.ta.time * self.T / DAY

    def set_state(self, t, bodies, r, v, m):
        N = self.N
        st = np.zeros(len(self.ta.state))          # with the dummy variables (``pad``) at 0
        st[:6 * N] = bodies
        st[6 * N:6 * N + 6] = np.concatenate([np.asarray(r) / AU, np.asarray(v) / self.V])
        st[6 * N + 6] = m
        self.ta.state[:] = st
        self.origin = float(t)
        self.ta.time = 0.0
        if self.principia:
            self._angle0 = self.origin * DAY / self.T

    def state(self):
        """(r, v, m, bodies) of the probe [SI, kg] and bodies (internal units)."""
        s = self.ta.state
        N = self.N
        return (s[6 * N:6 * N + 3] * AU, s[6 * N + 3:6 * N + 6] * self.V, float(s[6 * N + 6]),
                s[:6 * N].copy())

    def _run(self, t_int, stop):
        """Integrates to time t_int in integrator units (from origin)."""
        callback = None
        if stop is not None:
            def callback(_):
                return not stop.is_set()
        outcome = self.ta.propagate_until(t_int, callback=callback)[0]
        if outcome == hy.taylor_outcome.cb_stop:
            raise Cancelled()
        if outcome != hy.taylor_outcome.time_limit:
            raise IntegrationError(tr("nbody.burn_integration_interrupted_outcome", outcome=outcome), outcome)

    def burn(self, duration, engine, direction, ref, frenet=True, fixed=None, stop=None):
        """Thrust for ``duration`` seconds from the current time. direction - unit components
        (t, n, b); ref - reference body index; fixed - fixed ICRF direction (when frenet=False)."""
        pars = np.zeros(len(self.ta.pars))
        pars[0] = engine.thrust * self.T**2 / AU
        pars[1] = engine.thrust / engine.ve * self.T
        pars[2:5] = direction
        pars[5] = 1.0 if frenet else 0.0
        pars[6:9] = fixed if fixed is not None else (0.0, 0.0, 1.0)
        pars[9 + self.refs.index(ref)] = 1.0
        self._set_pars(pars)
        self._run(self.ta.time + duration / self.T, stop)

    def _set_pars(self, pars):
        if self.principia:
            pars[self._angle_par] = self._angle0
        self.ta.pars[:] = pars

    def coast(self, t_end, ref=0, stop=None):
        """Free flight (thrust off) until time t_end [MJD2000]."""
        pars = np.zeros(len(self.ta.pars))
        pars[5] = 1.0
        pars[2] = 1.0
        pars[9 + self.refs.index(ref)] = 1.0
        self._set_pars(pars)
        self._run(self.to_t(t_end), stop)


@dataclass
class FiniteBurn:
    """Finite burn: engine, reference body, direction mode; the control is the Frenet Δv components."""
    model: BurnModel
    engine: Engine
    ref: int                   # reference body index (burn frame)
    frenet: bool = True

    def basis(self, bodies, r, v, gravity):
        """Frenet basis at the start time; gravity(bodies, r) -> (a_sc, a_bodies, pos, vel)."""
        a_sc, a_b, pos, vel = gravity(bodies, r)
        return frenet_basis(r, v, a_sc, pos[self.ref], vel[self.ref], a_b[self.ref])

    def run(self, t_start, bodies, r, v, m, comps, t_sync, basis, stop=None):
        """Performs a burn with components comps (t, n, b) [m/s] from t_start, then coasts to t_sync.

        Returns (r, v, m, bodies) at t_sync and the duration [s]."""
        dv = float(np.linalg.norm(comps))
        dur = self.engine.duration(dv, m) if dv > 0 else 0.0
        mdl = self.model
        mdl.set_state(t_start, bodies, r, v, m)
        if dur > 0:
            direction = np.asarray(comps) / dv
            t, n, b = basis
            fixed = direction[0] * t + direction[1] * n + direction[2] * b
            mdl.burn(dur, self.engine, direction, self.ref, self.frenet, fixed, stop)
        if t_sync > mdl.time:
            mdl.coast(t_sync, self.ref, stop)
        return mdl.state(), dur
