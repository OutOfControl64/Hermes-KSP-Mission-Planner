"""Taylor integrator of the bodies and the probe (``Model``) and reducing the Solar System for a flight."""

import copy
import math
import threading
from collections import OrderedDict

import heyoka as hy
import numpy as np

from hermes.i18n import tr
from hermes.nbody.constants import AU, DAY, EVENT_BODIES, N_PARTICLES, principia_name
from hermes.cancel import Cancelled
from hermes.nbody.physics import equations
from hermes.principia.config import parents


# Serializes building heyoka integrators (LLVM JIT compilation). On Windows, many threads compiling at once
# (multiple shooting builds one Model per worker thread) sometimes abort the whole process with
# "LLVM ERROR: IMAGE_REL_AMD64_ADDR32NB relocation requires an ordered section layout". Identical
# integrators come from heyoka's in-memory cache after the first compilation, so the lock costs little.
JIT_LOCK = threading.Lock()

# Taylor tolerance of the n-body integrators (``Model``, ``burns.BurnModel``).
TOL = 1e-15

END, PERIAPSIS, WATCH = "end", "periapsis", "watch"        # how ``Model.advance`` ended

# Stride of the Taylor tape. heyoka's compact mode keeps the Taylor coefficients of a step in one array of doubles at
# order * n_uvars + index (n_uvars = len(ta.decomposition) - len(ta.state)), so the 20 orders of one variable lie
# 8 * n_uvars bytes apart. On a stride that is a multiple of the 4096 B page, or close to one, they fall on the same
# L1 cache sets (inferred; the dependence on the stride is measured) and a step costs up to twice as much. Measured on
# the Voyager 2 far model with one particle (n_uvars 11 264: exactly 22 pages, 923 us per step), by the distance of
# the stride from a multiple of a page: 0 B +105%, 8 B +22-28%, 16 B +11%, 24-48 B +3-5%, clean from 64 B; near half
# a page 2048 B +12%, 2048 ± 8 B +3-5%. The converse too: the full model, 587 us at 1536 B off a page, took 1199 us
# padded onto a page (development notes, 0.42.25).
PAGE = 4096                    # [B]
PAGE_CLEARANCE = 64            # [B] a stride at least this far from every multiple of a page...
HALF_PAGE_CLEARANCE = 16       # [B] ...and this far from an odd multiple of half a page costs nothing more


def tape_padding(n_uvars):
    """Number of dummy state variables (derivative zero) that bring the tape stride of an integrator with ``n_uvars``
    u-variables off the costly strides (``PAGE_CLEARANCE``, ``HALF_PAGE_CLEARANCE``): 0 when it is off them already,
    otherwise the smallest count that does, at most 15. Each dummy adds one u-variable (8 B of stride)."""
    for m in range(PAGE // 8):
        r = 8 * (n_uvars + m) % PAGE
        if min(r, PAGE - r) >= PAGE_CLEARANCE and abs(r - PAGE // 2) >= HALF_PAGE_CLEARANCE:
            return m
    raise AssertionError("unreachable: a page has clean strides")


def taylor_integrator(eqs, n_state, **kwargs):
    """heyoka's compact-mode integrator (tolerance TOL, state 0) of the equations ``eqs`` of ``n_state`` variables off
    the costly tape strides (``tape_padding``): (integrator, number of dummy variables after the ``n_state`` real ones,
    with derivative zero: they stay 0 and the flight is bit for bit the one without them, the same steps).

    heyoka.py 7.10 tells the decomposition size only of a built integrator (the C++ ``taylor_decompose_sys`` is not
    exposed), so a padded integrator is built twice: 2-3 of the 17-71 prototypes of the short mission, Voyager 2 and
    Cassini 1997, 1.4-2.4 s more each with an empty compilation cache, about 0.1 s from heyoka's disk cache
    (development notes). The dummies add one u-variable each; should the second build still be on a
    costly stride, a third one corrects it, and that is the last."""
    pad = 0
    for _ in range(3):
        dummies = [(hy.expression(f"tape_pad_{i}"), hy.expression(0.0)) for i in range(pad)]
        with JIT_LOCK:
            ta = hy.taylor_adaptive(list(eqs) + dummies, [0.0] * (n_state + pad), tol=TOL, compact_mode=True, **kwargs)
        more = tape_padding(len(ta.decomposition) - len(ta.state))
        if not more:
            break
        pad += more
    return ta, pad


class IntegrationError(RuntimeError):
    """The integration stopped before the end time; outcome - heyoka's taylor_outcome, where - the multiple-shooting
    junction whose arc it stopped on (``multishoot.Problem``), None elsewhere."""

    where = None

    def __init__(self, message, outcome):
        super().__init__(message)
        self.outcome = outcome

    @property
    def non_finite(self):
        """Infinite values in the state: the trajectory passes through a body's center."""
        return self.outcome == hy.taylor_outcome.err_nf_state


class ModelUnits:
    """Units of the n-body integrators (``Model``, ``burns.BurnModel``): AU and T = √(AU³/μ☉), so positions and
    velocities have a similar order of magnitude; the bodies' state vector has 6 values per body."""

    def __init__(self, system):
        self.system = system
        self.N = len(system.bodies)
        self.mu_unit = system.bodies[0].mu
        self.T = math.sqrt(AU**3 / self.mu_unit)
        self.V = AU / self.T

    def body_rv(self, bodies, i):
        """(r, v) of body i in SI from a state vector of the bodies in model units (Snapshot.bodies,
        BodyCache.state)."""
        s = bodies[6 * i:6 * i + 6]
        return s[:3] * AU, s[3:] * self.V


class Model(ModelUnits):
    """Integrator: all bodies from the Principia files + ``n_particles`` probe particles. Integrator time is absolute,
    so the body rotation angles of the Principia model's geopotential are computed directly from it.

    The state of the bodies and particles is ``ta.state[:n_state]`` (6 values per body, then per particle); the
    integrator may carry ``pad`` dummy variables after it (``taylor_integrator``), always 0, so two models of the same
    bodies and particles may differ in ``len(ta.state)``: a state passes from one to the other by its first
    ``n_state`` values."""

    def __init__(self, system, n_particles=N_PARTICLES):
        super().__init__(system)
        self.K = n_particles
        self.event_bodies = [system.index(n) for n in EVENT_BODIES if has_body(system, n)]

        N, K = self.N, self.K
        order, rhs, X, Vv = equations(system, K, time=hy.time)

        events = []
        n_ev = len(self.event_bodies)
        self.has_events = bool(K and n_ev)
        if self.has_events:
            # Probe periapsis (particle 0) relative to the body chosen by a parameter: (r−rᵢ)·(v−vᵢ) = 0
            # rises through zero. All parameters 0 and the last 1 = event disabled.
            P = N
            terms = []
            for m, i in enumerate(self.event_bodies):
                dot = hy.sum([(X[P][k] - X[i][k]) * (Vv[P][k] - Vv[i][k]) for k in range(3)])
                terms.append(hy.par[m] * dot)
            events.append(hy.t_event(hy.sum(terms) + hy.par[n_ev], direction=hy.event_direction.positive))
        pars = [0.0] * n_ev + [1.0]

        system_eqs = [(hy.expression(name), rhs[name]) for name in order]
        self.n_state = 6 * (N + K)
        self.ta, self.pad = taylor_integrator(system_eqs, self.n_state, t_events=events,
                                              pars=pars if self.has_events else [])

    def copy(self):
        """Independent copy (own state) of the model without compiling its equations again. Copying the compiled
        integrator takes milliseconds; building an identical Model takes about 1.5 s for a flight model in the
        Principia physics (heyoka's cache skips only the final compilation, not the decomposition and code
        generation), and the builds are serialized by JIT_LOCK."""
        out = copy.copy(self)
        out.__dict__.pop("_bodies_model", None)
        out.__dict__.pop("_coast_model", None)
        out.__dict__.pop("_side_model", None)
        with JIT_LOCK:         # loading the compiled code into the JIT, the step the Windows LLVM abort came from
            out.ta = copy.deepcopy(self.ta)
        return out

    # --- time and state ---------------------------------------------------------------

    def to_t(self, mjd):
        return mjd * DAY / self.T

    def to_mjd(self, t):
        return t * self.T / DAY

    @property
    def time(self):
        """Current time [MJD2000]."""
        return self.to_mjd(self.ta.time)

    def initial_bodies(self):
        """Body state from the Principia file (internal units)."""
        return np.concatenate([np.concatenate([b.r0 / AU, b.v0 / self.V]) for b in self.system.bodies])

    def set_state(self, t, bodies, particles=()):
        """Sets the time [MJD2000], the body state (internal units) and the particles [(r, v) in SI].

        Missing particles get the state of the first.
        """
        N = self.N
        st = np.zeros(len(self.ta.state))          # with the dummy variables (``pad``) at 0
        st[:6 * N] = bodies
        for k in range(self.K):
            r, v = particles[k] if k < len(particles) else particles[0]
            st[6 * (N + k):6 * (N + k) + 6] = np.concatenate([np.asarray(r) / AU, np.asarray(v) / self.V])
        self.ta.state[:] = st
        self.ta.time = self.to_t(t)
        if self.has_events:
            self.ta.reset_cooldowns()

    def take_state(self, other):
        """Stands where ``other`` does, a model of the same bodies with another number of particles (the one-particle
        ``coast_model`` after the probe's flight alone, ``shooting.finish_in_full``): its time and bodies, and its
        particle 0 as every particle here. The integrator's values are copied as they are, not through SI."""
        n = 6 * self.N
        state = other.ta.state
        st = np.zeros(len(self.ta.state))          # with the dummy variables (``pad``) at 0
        st[:self.n_state] = np.concatenate([state[:n], np.tile(state[n:n + 6], self.K)])
        self.ta.state[:] = st
        self.ta.time = other.ta.time
        if self.has_events:
            self.ta.reset_cooldowns()

    def bodies_state(self):
        return self.ta.state[:6 * self.N].copy()

    def body(self, i):
        """(r, v) of body i in SI, barycentric ICRF."""
        return self.body_rv(self.ta.state, i)

    def particle(self, k=0):
        """(r, v) of particle k in SI, barycentric ICRF."""
        return self.body(self.N + k)

    def relative(self, i, k=0):
        """State of particle k relative to body i (SI)."""
        r, v = self.particle(k)
        rb, vb = self.body(i)
        return r - rb, v - vb

    def probe_acceleration(self, bodies, r, t):
        """Acceleration [m/s²] of a probe at r [m, barycentric ICRF] at time t [MJD2000 TT], with the bodies in
        state ``bodies`` (model units): from the same equations as this integrator's particles (point masses,
        oblateness and, in the Principia model, the harmonics acting on probes), unlike ``shooting.gravity``
        (point masses and J2)."""
        f = self.__dict__.get("_probe_f")
        if f is None:
            f = self._probe_f = _probe_function(self)
        q = np.concatenate([np.asarray(bodies).reshape(-1, 6)[:, :3].ravel(), np.asarray(r, dtype=float) / AU])
        return f(q, time=self.to_t(t)) * (AU / self.T**2)

    def bodies_at(self, t0, bodies, times, stop=None):
        """Body states (len(times), 6N) in model units at ascending times ≥ t0 [MJD2000 TT], from the body state
        ``bodies`` at t0, in one pass of a model without probe particles (the same body equations).

        Body positions alone need not follow the probe: on a parking orbit its particles force steps of
        seconds for the whole interval. The model's own state is not changed."""
        times = np.asarray(times, dtype=float)
        N = self.N
        if not len(times):
            return np.empty((0, 6 * N))
        if self.K == 0:
            model = self
        else:
            model = getattr(self, "_bodies_model", None)
            if model is None:
                model = self._bodies_model = model_for(self.system, n_particles=0)
        grid = np.concatenate([[t0], times]) if times[0] > t0 else times
        model.set_state(t0, bodies)
        callback = None
        if stop is not None:
            def callback(_):
                return not stop.is_set()
        outcome, *_, out = model.ta.propagate_grid(model.to_t(grid), callback=callback)
        if outcome == hy.taylor_outcome.cb_stop:
            raise Cancelled()
        if outcome != hy.taylor_outcome.time_limit:
            raise IntegrationError(tr("nbody.n_body_integration_interrupted_outcome", outcome=outcome), outcome)
        return out[len(grid) - len(times):, :6 * N]           # without the dummy variables (``pad``)

    def coast_model(self):
        """Model with one probe particle for a free flight (``shooting.move``): the ±δ particles of the
        derivatives only copy the probe there, and each costs (Voyager 2, full model: 20.5 ms per day with 7
        particles, 8.8 with one). Built on the first use (about 1.5 s)."""
        if self.K <= 1:
            return self
        model = self.__dict__.get("_coast_model")
        if model is None:
            model = self._coast_model = model_for(self.system, n_particles=1)
        return model

    def side_model(self):
        """Independent copy of this model (``copy``) for short side flights from its state, which stays as it is
        (``shooting.core``: past a periapsis); built on the first use."""
        model = self.__dict__.get("_side_model")
        if model is None:
            model = self._side_model = self.copy()
        return model

    # --- integration ------------------------------------------------------------------

    def propagate(self, t_end, periapsis_of=None, record=None, stop=None):
        """Integrates to time t_end [MJD2000].

        periapsis_of - body index: stop at the probe's periapsis relative to it.
        record       - list to which (t, probe r relative to the Sun [AU]) is appended after each step.
        stop         - threading.Event interrupting the computation.
        Returns True if it stopped at periapsis.
        """
        return self.advance(t_end, periapsis_of, record, stop) == PERIAPSIS

    def advance(self, t_end, periapsis_of=None, record=None, stop=None, watch=None):
        """``propagate`` that a check of every step can end (``stages.StageModel``): watch(integrator) is called
        after each step, once its point is recorded, and returns True to end the integration there. Returns END (at
        t_end), PERIAPSIS or WATCH."""
        ta = self.ta
        if periapsis_of is not None and not self.has_events:
            raise ValueError(tr("nbody.model_has_no_bodies_which"))
        if self.has_events:
            pars = np.zeros(len(self.event_bodies) + 1)
            if periapsis_of is None:
                pars[-1] = 1.0
            else:
                pars[self.event_bodies.index(periapsis_of)] = 1.0
            ta.pars[:] = pars
        callback = None
        watched = []
        if record is not None or stop is not None or watch is not None:
            N = self.N

            def callback(t):
                if stop is not None and stop.is_set():
                    return False
                if record is not None:
                    s = t.state
                    record.append((self.to_mjd(t.time), s[6 * N:6 * N + 3] - s[0:3]))
                if watch is not None and watch(t):
                    watched.append(True)
                    return False
                return True

        outcome = ta.propagate_until(self.to_t(t_end), callback=callback)[0]
        if outcome == hy.taylor_outcome.time_limit:
            return END
        if outcome == hy.taylor_outcome.cb_stop:
            if watched:
                return WATCH
            raise Cancelled()
        if outcome in (hy.taylor_outcome.err_nf_state, hy.taylor_outcome.step_limit):
            raise IntegrationError(tr("nbody.n_body_integration_interrupted_outcome", outcome=outcome), outcome)
        return PERIAPSIS


def equations_key(system):
    """Key of the equations ``physics.equations`` builds for ``system``: two systems with the same key give the same
    integrator. Every body field the equations read is in it, so a merged system (``ReducedCache``) or a test system
    with the same files differs too."""
    return (system.fingerprint, system.numerics.key(), system.flight,
            tuple((b.name, b.mu, b.axis_ra, b.axis_dec, b.reference_radius, b.j2, *b.r0, *b.v0, b.geopotential,
                   b.reference_angle, b.angular_frequency, b.reference_instant) for b in system.bodies))


_MODELS = OrderedDict()        # (equations_key, particles) -> prototype Model, only copied (model_for)
_MODELS_LOCK = threading.Lock()
# Prototypes kept (least recently used dropped and rebuilt on the next use). The levels of a stage model are built
# as they fly (``stages.StageModel``): Cassini 1997 in Sol, the largest run (main, cruise, minor-moons and its cruise
# systems, 5-6 levels each, 1 to 15 particles), makes 10 prototypes with its far levels only, at most 32 without the
# full levels and 38 with them; Voyager 2 at most 32 and 37. Estimated from the decomposition sizes, those 38 take
# 1.6-3.0 GB (1.0-2.0 GB without the full levels; development notes).
MAX_MODELS = 40


def model_for(system, n_particles=N_PARTICLES):
    """A ``Model`` of ``system`` with ``n_particles`` probe particles, its own state and integrator.

    The first call for given equations builds a prototype (about 1.5 s for a flight model in the Principia
    physics, serialized by JIT_LOCK); every call returns a copy of it (milliseconds, ``Model.copy``). The
    prototype is never integrated, so a copy is the integrator a new build would give: ``set_state`` sets the
    time, the state and the event cooldowns before every flight, and ``propagate`` the event parameters."""
    key = (equations_key(system), n_particles)
    with _MODELS_LOCK:         # one build per key even when threads ask at once (multiple shooting workers)
        proto = _MODELS.get(key)
        if proto is None:
            proto = _MODELS[key] = Model(system, n_particles)
            while len(_MODELS) > MAX_MODELS:
                _MODELS.popitem(last=False)
        else:
            _MODELS.move_to_end(key)
    return proto.copy()


_PROBE_FUNCTIONS = {}          # equations of a model -> compiled probe acceleration (Model.probe_acceleration)


def _probe_function(model):
    """Probe particle acceleration in ``model``'s equations compiled into a heyoka function of the body and probe
    positions (AU) and the integrator time; built once for all models with the same equations."""
    s = model.system
    key = equations_key(s)
    with JIT_LOCK:
        f = _PROBE_FUNCTIONS.get(key)
        if f is None:
            _, rhs, X, _ = equations(s, 1, time=hy.time)
            P = model.N
            f = hy.cfunc([rhs[f"{c}_{P}"] for c in ("vx", "vy", "vz")], [x for row in X for x in row],
                         compact_mode=True)
            _PROBE_FUNCTIONS[key] = f
    return f


def body_states(system, cache, times, stop=None):
    """Body states (len(times), 6N) in model units at ascending times [MJD2000 TT].

    Integrated by the n-body model of the flight from the ``cache`` state at times[0], in one pass: the same
    body motion as during the flight, and much faster than reading ``BodyCache`` at every time (each read
    integrates QT12 at a 10 min step)."""
    times = np.asarray(times, dtype=float)
    if not len(times):
        return np.empty((0, 6 * len(system.bodies)))
    return model_for(system, n_particles=0).bodies_at(times[0], cache.state(times[0], stop=stop), times, stop)


# ``Ephemeris.position_error``: interpolation over two steps off by more than this [AU] (15 000 km) does not follow
# the body (in RSS with 2-day steps: the Moon 0.5 km... Io 1e6 km).
POSITION_RESOLVED = 1e-4


class Ephemeris:
    """Body states every ``step`` days over the mission interval; the state at any time is integrated from
    the nearest earlier node (at most ``step`` days).

    The nodes are the samples of the body table when ``cache`` offers them at this spacing (``nodes``: Principia's
    library every 2 days, ``LibraryCache.nodes``): no integration over the mission (Voyager 2 18 s shorter, Cassini
    1997 25 s) and no drift from the table. They are the library's raw states: a state integrated from one to the next
    is within 4 m of the fitted table (``LibraryCache.state``) for every planet and most moons, but off by up to 18 m
    for Mimas in RSS (15 km at single nodes in Sol), 86 km for Amalthea (Sol) and 26 km for Phobos (RSS), so the body
    states are not continuous across a node. The first node is then the sample at or before t0. Otherwise - Hermes'
    port (``BodyCache``), a body state given (``initial``), another step - the nodes are one integration of the bodies
    (the n-body model without particles: point masses and J2) from the state at t0."""

    def __init__(self, cache, t0, t1, step=2.0, stop=None, on_message=None, initial=None):
        """initial - body state at time t0 (e.g. from the game) instead of from ``cache``."""
        self.step = step
        self._nodes = None                 # node positions and velocities as arrays (``positions``)
        taken = self._table_nodes(cache, t0, t1, step, stop, on_message) if initial is None else None
        if taken is not None:
            self.t0 = float(taken[0][0])
            self.states = list(taken[1])
            self._day = DAY / ModelUnits(cache.system).T     # model time units per day
            return
        model = model_for(cache.system, n_particles=0)
        self.t0 = t0
        self._day = DAY / model.T
        state = initial if initial is not None else cache.state(t0, model, on_message, stop)
        self.states = [state]
        model.set_state(t0, state)
        n = math.ceil((t1 - t0) / step) + 1
        for k in range(1, n):
            model.propagate(t0 + k * step, stop=stop)
            self.states.append(model.bodies_state())

    @staticmethod
    def _table_nodes(cache, t0, t1, step, stop, on_message):
        """(times, states) of ``cache.nodes`` covering [t0, t1] when they are ``step`` days apart, otherwise None."""
        nodes = getattr(cache, "nodes", None)
        taken = nodes(t0, t1, on_message=on_message, stop=stop) if nodes is not None else None
        if taken is None or not len(taken[0]) or not np.allclose(np.diff(taken[0]), step, rtol=0, atol=1e-9):
            return None
        return taken

    @property
    def t1(self):
        """Time of the last node [MJD2000 TT]."""
        return self.t0 + (len(self.states) - 1) * self.step

    def covers(self, t0, t1):
        return self.t0 <= t0 and t1 <= self.t1

    def _node(self, t):
        return int(np.clip((t - self.t0) // self.step, 0, len(self.states) - 1))

    def state(self, t, model):
        k = self._node(t)
        model.set_state(self.t0 + k * self.step, self.states[k])
        if t != self.t0 + k * self.step:
            model.propagate(t)
        return model.bodies_state()

    def _node_arrays(self):
        """Body positions [AU] and velocities [AU/d] of the nodes, (nodes, N, 3) each."""
        if self._nodes is None:
            st = np.asarray(self.states).reshape(len(self.states), -1, 6)
            self._nodes = st[:, :, :3], st[:, :, 3:] * self._day
        return self._nodes

    def positions(self, times):
        """Body positions [AU] at times within the interval, (len(times), N, 3), without integrating: cubic Hermite
        interpolation between the nodes (position and velocity at both ends); its error per body is bounded by
        ``position_error``."""
        p, v = self._node_arrays()
        x = (np.asarray(times, dtype=float) - self.t0) / self.step
        k = np.clip(np.floor(x).astype(int), 0, len(p) - 2)
        s = (x - k)[:, None, None]
        h = self.step
        return ((2 * s**3 - 3 * s**2 + 1) * p[k] + (s**3 - 2 * s**2 + s) * h * v[k]
                + (3 * s**2 - 2 * s**3) * p[k + 1] + (s**3 - s**2) * h * v[k + 1])

    def position_error(self):
        """Bound [AU] of the error of ``positions`` per body, (N,): the interpolation over two steps checked at the
        node in the middle - over one step the error is about 16 times smaller (∝ step⁴). Infinite for a body the
        check finds not followed (above POSITION_RESOLVED: a fast moon whose orbit the steps do not resolve)."""
        p, v = self._node_arrays()
        if len(p) < 3:
            return np.full(p.shape[1], np.inf)
        h2 = 2 * self.step
        mid = 0.5 * (p[:-2:2] + p[2::2]) + 0.125 * h2 * (v[:-2:2] - v[2::2])
        check = np.linalg.norm(mid - p[1:-1:2], axis=2).max(axis=0)
        return np.where(check < POSITION_RESOLVED, check, np.inf)

    def states_at(self, times, model):
        """Body states (len(times), 6N) at ascending times within the interval; each run of times less than a step
        apart in one pass from the node before it (``Model.bodies_at``). model - without particles."""
        times = np.asarray(times, dtype=float)
        out, first = [], 0
        for i in range(1, len(times) + 1):
            if i == len(times) or times[i] - times[i - 1] > self.step:
                k = self._node(times[first])
                out.append(model.bodies_at(self.t0 + k * self.step, self.states[k], times[first:i]))
                first = i
        return np.concatenate(out) if out else np.empty((0, len(self.states[0])))


def has_body(system, name):
    try:
        system.index(name)
        return True
    except KeyError:
        return False


def _top_parent(parents, i):
    """Index of the body orbiting the Sun to whose system body i belongs (i itself for planets)."""
    while parents.get(i, 0) != 0:
        i = parents[i]
    return i


class Reduction:
    """Body model for the probe flight: moon systems of planets outside ``keep`` merged into a single body
    at the system barycenter (sum of μ, μ-weighted state).

    The integrator step is set by the fastest moons (Phobos 7.6 h, Mimas, Io), even when the probe
    is far from them. Far from a moon system its attraction is in practice the attraction of the
    barycenter: without them an interplanetary flight is computed about 100 times faster, and the probe
    position after 150 days differs by millimeters. Body motion from 1950 (``BodyCache``) is still computed
    with the full model; only the state at the flight start time is merged.

    keep - body names (Principia) from the mission sequence: the full system of the planet around which
    each of them orbits stays. The merged body carries the planet's name; its J2 acts from the barycenter
    (negligible far from the planet).

    minor - also merge the minor moons (``minor_moons``) of the kept systems into their planet: the model in which
    the flight near a giant planet is iterated (``minor_reduction``)."""

    def __init__(self, system, keep, minor=False):
        import dataclasses

        self.full = system
        parent_of = parents(system)
        kept = {_top_parent(parent_of, system.index(n)) for n in keep}
        into = minor_moons(system, parent_of) if minor else {}    # minor moon -> its planet
        self.groups = []           # [full-model indices] for each body of the reduced model
        for i in range(len(system.bodies)):
            top = _top_parent(parent_of, i) if i else 0
            if top in kept or i == 0:
                if i not in into:
                    self.groups.append([i] + [j for j, planet in into.items() if planet == i])
            elif top == i:
                self.groups.append([i] + [j for j in range(1, len(system.bodies))
                                          if j != i and _top_parent(parent_of, j) == i])
        self.merged = [system.bodies[g[0]].name for g in self.groups
                       if len(g) > 1 and _top_parent(parent_of, g[0]) not in kept]
        self.minor = [system.bodies[j].name for j in into]     # minor moons merged into their (kept) planet
        bodies = []
        for g in self.groups:
            b = system.bodies[g[0]]
            if len(g) > 1:
                mu = np.array([system.bodies[j].mu for j in g])
                r0 = mu @ np.array([system.bodies[j].r0 for j in g]) / mu.sum()
                v0 = mu @ np.array([system.bodies[j].v0 for j in g]) / mu.sum()
                b = dataclasses.replace(b, mu=float(mu.sum()), r0=r0, v0=v0)
            bodies.append(b)
        self.system = dataclasses.replace(system, bodies=bodies)
        self._mu = [np.array([system.bodies[j].mu for j in g]) for g in self.groups]

    def state(self, full_state):
        """Full-model body state -> reduced-model state (same units)."""
        st = np.asarray(full_state, dtype=float).reshape(-1, 6)
        return np.concatenate([st[g[0]] if len(g) == 1 else mu @ st[g] / mu.sum()
                               for g, mu in zip(self.groups, self._mu)])


# Minor moons of the giant planets (``FAST_MOONS_OF``): lighter than this [m³/s²]. In the Sol planet pack Amalthea and
# Thebe (Jupiter, periods 0.50 and 0.68 d), Hyperion and Phoebe (Saturn, irregular fields of up to 24 terms), Puck
# (Uranus, 0.76 d) and Proteus (Neptune, 1.12 d): they shorten the integration step near their planet 1.5 to 10 times
# but pull a passing probe by less than 1 mm/s even at 2 Jupiter radii. RSS has none (its lightest such moon, Mimas,
# has 2.5e9), so its flights are unchanged.
MINOR_MOON_MU = 2e9


def minor_moons(system, parent_of=None):
    """{index of a minor moon: index of its planet} in ``system`` (``MINOR_MOON_MU``)."""
    parent_of = parents(system) if parent_of is None else parent_of
    out = {}
    for i, b in enumerate(system.bodies):
        top = _top_parent(parent_of, i) if i else 0
        if top not in (0, i) and system.bodies[top].name in FAST_MOONS_OF and b.mu < MINOR_MOON_MU:
            out[i] = top
    return out


def minor_reduction(system):
    """``Reduction`` of a flight model (``system``, maybe already reduced) with the minor moons of its giant planets
    merged into them, for the iterations near those planets (``CruiseModel``); None when it has none (RSS)."""
    red = Reduction(system, keep=[b.name for b in system.bodies], minor=True)
    return red if red.minor else None


def mission_system(system, names, merge=True):
    """Body model for the probe flight of a mission with sequence ``names`` (Hermes keys): a ``Reduction`` or
    None when we do not merge (merge=False) or there is nothing to merge."""
    if not merge:
        return None
    red = Reduction(system, [principia_name(k) for k in dict.fromkeys(names) if has_body(system, principia_name(k))])
    return red if red.merged else None


class ReducedCache:
    """``BodyCache`` supplying the body states of the reduced model (``Reduction``)."""

    def __init__(self, cache, reduction):
        self.cache = cache
        self.reduction = reduction
        self.system = reduction.system

    def state(self, t, model=None, on_message=None, stop=None):
        return self.reduction.state(self.cache.state(t, on_message=on_message, stop=stop))

    def nodes(self, t0, t1, on_message=None, stop=None, on_progress=None):
        """The inner cache's ``nodes`` (``LibraryCache.nodes``) in the reduced model; None when it has none."""
        nodes = getattr(self.cache, "nodes", None)
        taken = None if nodes is None else nodes(t0, t1, on_message=on_message, stop=stop, on_progress=on_progress)
        if taken is None:
            return None
        times, states = taken
        return times, np.array([self.reduction.state(x) for x in states])


class ReducedEphemeris:
    """``Ephemeris`` supplying the body states of the reduced model (``Reduction``), for one thread.

    model - a model without particles of the full system (the ephemeris integrates in it from its nodes); the
    model the callers pass to ``state`` is not used."""

    def __init__(self, eph, reduction, model):
        self.eph = eph
        self.reduction = reduction
        self.model = model

    @property
    def t0(self):
        return self.eph.t0

    @property
    def t1(self):
        return self.eph.t1

    def covers(self, t0, t1):
        return self.eph.covers(t0, t1)

    def state(self, t, model=None):
        return self.reduction.state(self.eph.state(t, self.model))


def merged_note(names):
    """Description of the merged moon systems for the log and report."""
    from hermes.astro.bodies import body_name
    return ", ".join(body_name(n.lower()) for n in names)


# Planets whose moons set a short integration step (Io 1.8 d, Mimas 0.9 d, Miranda 1.4 d, Triton 5.9 d): only with
# one of them in the flight model is the merged cruise of leg-by-leg shooting worth its ephemeris.
FAST_MOONS_OF = ("Jupiter", "Saturn", "Uranus", "Neptune")
