"""Flight models that change along the flight: ``StageModel`` - far from the bodies the probe flies in a model
without the harmonics that are exactly zero there (the same flight, faster) - and ``CruiseModel`` - the cruise
stretches of the iterations with the moon systems merged (an approximation, finished in the full model)."""

import numpy as np

from hermes.nbody.constants import AU, N_PARTICLES
from hermes.nbody.model import FAST_MOONS_OF, PERIAPSIS, WATCH, Model, ModelUnits, Reduction, model_for
from hermes.nbody.physics import far_flight, near_flights

# An earlier (cheaper) model of a ``StageModel`` takes over when every particle is beyond its radii by this fraction
# of them (and gives the flight back at the radius itself, so a particle moving along a radius does not switch at
# each step).
ENTER = 0.02


class StageModel:
    """Several ``Model``s of the same bodies and particles flown as one: at every time the cheapest of them that is
    exact where the particles are.

    levels      - [(system, {body index: radius [m]})] from the cheapest; the last holds everywhere (an empty
                  dictionary).
    n_particles - the probe particles of every level (K).
    models      - the levels' Models already built, None for one not built (``copy``).

    The model of a level may fly while every particle is beyond the radius of each body in its dictionary: the
    harmonics it leaves out are exactly zero there (``physics.far_flight``, ``physics.near_flights``), so its flight
    is the flight of the last model. The levels are no chain: a near model of one planet has the radii of the
    others, which the near model of another planet leaves out, so the radii of a body may grow from one level to the
    next. The models differ only in the forces on the particles: the state vector means the same in all of them and
    passes from one to the other by its first ``n_state`` values, the dummy variables of each model (``Model.pad``)
    staying 0.

    A propagation checks the particles after every step of the integrator (``Model.advance``). When one of them has
    come within a radius of the model in use - at the end of the step or on the way, taken as the straight path
    between the ends bent by the change of the relative velocity - the step is undone and the first other model of
    the list whose radii that path does not enter flies on from the state before it (the last one at worst); no
    step of a model is kept that reached inside its radii. A model whose step from a state was undone is not tried
    again from it, so the undoing ends. When all the particles are beyond the radii of an earlier model by ENTER,
    that model flies on from there. The check costs a few microseconds per step, against 70 or more for the step
    itself (development notes).

    A level's model is built (``model.model_for``) when it first flies, the first level's at once: a level the
    particles never get to costs no build and no memory (in the short mission and Hermes One the full model flies no
    step). A copy keeps its own list of the built levels. Everything else is the ``Model`` interface, answered by
    the model in use (``cur``: time, state, particles; always built) or from the equations of the last level
    without building it (``system``, ``probe_acceleration``, ``bodies_at``)."""

    def __init__(self, levels, n_particles, models=None):
        levels = list(levels)
        self.systems = [s for s, _ in levels]
        self.radii = [dict(r) for _, r in levels]
        self.K = n_particles
        self.models = list(models) if models is not None else [None] * len(self.systems)    # None: not built
        self.j = 0                             # the model in use
        N = self.level(0).N
        self._p = 6 * (N + np.arange(self.K))[:, None] + np.arange(3)      # particle positions in the state (K, 3)
        self._at = []              # per level: positions of its bodies in the state (B, 3) and radii [AU] (B,)
        for r in self.radii:
            idx = sorted(r)
            self._at.append((6 * np.array(idx, dtype=int)[:, None] + np.arange(3),
                             np.array([r[i] for i in idx]) / AU) if idx else None)
        self._field = _Field(self.systems[-1])

    def __getattr__(self, name):
        if name in ("models", "j"):            # not set yet
            raise AttributeError(name)
        return getattr(self.models[self.j], name)

    def level(self, i):
        """The ``Model`` of level i, built on its first use (a copy of the prototype of ``model.model_for``, which
        builds that once for all threads)."""
        model = self.models[i]
        if model is None:
            model = self.models[i] = model_for(self.systems[i], self.K)
        return model

    @property
    def cur(self):
        """The model in use: it holds the state."""
        return self.models[self.j]

    @property
    def system(self):
        return self.systems[-1]

    def probe_acceleration(self, bodies, r, t):
        """``Model.probe_acceleration`` of the last level, without building it (``_Field``)."""
        return self._field.probe_acceleration(bodies, r, t)

    def bodies_at(self, t0, bodies, times, stop=None):
        """``Model.bodies_at`` of the last level, without building it: a Model with particles flies the bodies in a
        model of the same system without them anyway (their motion does not depend on the probe)."""
        model = self.__dict__.get("_bodies_model")
        if model is None:
            model = self._bodies_model = model_for(self.system, n_particles=0)
        return model.bodies_at(t0, bodies, times, stop)

    def copy(self):
        """Independent copy (``Model.copy``): the built levels copied with their state, the others still not
        built."""
        out = StageModel(zip(self.systems, self.radii), self.K,
                         [m.copy() if m is not None else None for m in self.models])
        out.j = self.j
        return out

    def coast_model(self):
        """The same stages with one probe particle (``Model.coast_model``), its levels built as they fly too."""
        if self.K <= 1:
            return self
        model = self.__dict__.get("_coast_model")
        if model is None:
            model = self._coast_model = StageModel(zip(self.systems, self.radii), 1)
        return model

    def side_model(self):
        """Independent copy for short side flights (``Model.side_model``)."""
        model = self.__dict__.get("_side_model")
        if model is None:
            model = self._side_model = self.copy()
        return model

    # --- which model ------------------------------------------------------------------

    def _relative(self, i, s):
        """Positions and velocities of the particles relative to the bodies of level i in the state s (model units),
        (B, K, 3) each."""
        at = self._at[i][0]
        return s[self._p] - s[at][:, None], s[self._p + 3] - s[at + 3][:, None]

    def _clearance(self, i, s):
        """How far beyond the radii of level i the particles are in the state s: the smallest distance / radius - 1
        (negative: inside a radius; infinite for the last level)."""
        if self._at[i] is None:
            return np.inf
        d = self._relative(i, s)[0]
        return float(np.sqrt(np.einsum("bkc,bkc->bk", d, d) / self._at[i][1][:, None] ** 2).min()) - 1.0

    def _path_clearance(self, i, before, after, dt):
        """``_clearance`` of level i over a step of dt (model time): before, after - ``_relative`` at its ends. The
        path is taken as the straight one between the ends, brought closer to each body by its largest distance
        from the true one under a constant acceleration, |change of the relative velocity| x dt / 8."""
        (d0, w0), (d1, w1) = before, after
        e = d1 - d0
        ee = np.einsum("bkc,bkc->bk", e, e)
        u = np.clip(-np.einsum("bkc,bkc->bk", d0, e) / np.where(ee > 0.0, ee, 1.0), 0.0, 1.0)
        c = d0 + u[:, :, None] * e
        bend = np.sqrt(np.einsum("bkc,bkc->bk", w1 - w0, w1 - w0)) * abs(dt) / 8.0
        return float(((np.sqrt(np.einsum("bkc,bkc->bk", c, c)) - bend) / self._at[i][1][:, None]).min()) - 1.0

    def _level(self, s):
        """The cheapest model that may fly the state s."""
        return next(i for i in range(len(self.models)) if self._clearance(i, s) >= 0.0)

    def _entry(self, j, before, after, dt, tried):
        """The model to fly on after a step of model j from the state before to the state after (dt: model time)
        that reached inside the radii of j: the first other one, not in tried, whose radii the path of that step
        does not enter. The last model always qualifies (it has no radii and its steps are never undone)."""
        return next(i for i, at in enumerate(self._at) if i != j and i not in tried and (
            at is None or self._path_clearance(i, self._relative(i, before), self._relative(i, after), dt) >= 0.0))

    def _use(self, i):
        """Hands the state of the model in use to model i (built now if it has never flown), which flies on."""
        if i != self.j:
            a, b = self.models[self.j].ta, self.level(i).ta
            n = self.models[i].n_state             # without the dummy variables, which differ (``Model.pad``)
            b.state[:n] = a.state[:n]
            b.dtime = a.dtime
            if self.models[i].has_events:
                b.reset_cooldowns()
            self.j = i

    # --- state and integration --------------------------------------------------------

    def set_state(self, t, bodies, particles=()):
        self.j = 0
        self.models[0].set_state(t, bodies, particles)
        self._use(self._level(self.models[0].ta.state))

    def take_state(self, other):
        self.j = 0
        self.models[0].take_state(other)
        self._use(self._level(self.models[0].ta.state))

    def propagate(self, t_end, periapsis_of=None, record=None, stop=None):
        """``Model.propagate`` in the cheapest model that holds along the way."""
        tried = (None, ())     # (dtime, the models whose step from the state at that time was undone)
        while True:
            model = self.cur
            watch = _Watch(self, record, tried)
            out = model.advance(t_end, periapsis_of, record, stop, watch)
            if out != WATCH and not watch.inside(model.ta):
                return out == PERIAPSIS
            tried = (None, ())
            if watch.undo:
                model.ta.state[:] = watch.state
                model.ta.dtime = watch.dtime
                if record is not None:
                    del record[watch.n:]
                tried = (watch.dtime, watch.tried)
            self._use(watch.to)


class _Watch:
    """The check of the steps of one ``Model.advance`` of a ``StageModel`` in its model j (``StageModel``): called
    after every step, it returns True when another model is to fly on - ``to``, from the state before the step when
    ``undo`` (kept here: ``state``, ``dtime`` and the length ``n`` of the recorded track; ``tried``: the models whose
    step from that state has been undone, this one included).

    tried - (dtime, models) of the last undone step of the propagation: the models not to fly from that state."""

    def __init__(self, stage, record, tried=(None, ())):
        self.stage, self.record, self.j = stage, record, stage.j
        self.to, self.undo = None, False
        self._tried = tried
        self.keep(stage.cur.ta, None)

    def keep(self, ta, rel):
        """Remembers the state the integrator stands at as the last one flown by this model; rel - its
        ``_relative`` when already computed."""
        stage, j = self.stage, self.j
        self.state, self.dtime = ta.state.copy(), ta.dtime
        self.n = len(self.record) if self.record is not None else 0
        if stage._at[j] is not None:
            self.rel = rel if rel is not None else stage._relative(j, self.state)

    def inside(self, ta):
        """Whether the step that brought the integrator here reached inside the radii of this model (then another
        model flies on from the state before it, ``StageModel._entry``). A state already checked is not checked
        again."""
        stage, j = self.stage, self.j
        if stage._at[j] is None or ta.dtime == self.dtime:
            return False
        rel = stage._relative(j, ta.state)
        dt = ta.time - self.dtime[0]
        if stage._path_clearance(j, self.rel, rel, dt) < 0.0:
            at, tried = self._tried
            self.tried = (tried if at == self.dtime else ()) + (j,)
            self.to, self.undo = stage._entry(j, self.state, ta.state, dt, self.tried), True
            return True
        self._rel = rel
        return False

    def __call__(self, ta):
        stage = self.stage
        self._rel = None
        if self.inside(ta):
            return True
        s = ta.state
        for i in range(self.j):
            if stage._clearance(i, s) >= ENTER:
                self.to, self.undo = i, False
                return True
        self.keep(ta, self._rel)
        return False


class _Field(ModelUnits):
    """The probe acceleration in the equations of ``system`` (``Model.probe_acceleration``, its own code) without an
    integrator: it needs only the units and the compiled function of these equations (``model._probe_function``),
    which every Model of them shares, so the values are those of a Model of the system."""

    to_t = Model.to_t
    probe_acceleration = Model.probe_acceleration


def flight_model(system, n_particles=N_PARTICLES):
    """The ``Model`` of a probe flight in ``system``. In the Principia physics a ``StageModel`` of the far system
    (``physics.far_flight``), the near system of each planet of the mission (``physics.near_flights``) and
    ``system`` itself, when the far one differs from it."""
    far, radii = far_flight(system)
    if far is None or not n_particles:
        return model_for(system, n_particles)
    return StageModel([(far, radii)] + near_flights(system) + [(system, {})], n_particles)


# Cruise stretches: from CRUISE_DAYS after a planet to CRUISE_DAYS before the next one the probe may fly with every
# moon system merged into its barycentre (``MissionConfig.nbody_merged_cruise``: the multiple-shooting arcs and the
# iterations of leg-by-leg shooting). On Voyager 2 that cost below 0.3 mm/s of correction per arc at 20 days, up to
# 44 mm/s at 3 days (development notes).
CRUISE_DAYS = 20.0
MIN_CRUISE_DAYS = 10.0         # a shorter cruise stretch of a propagation stays in the full model (CruiseModel)


def cruise_reduction(system):
    """``Reduction`` with every moon system merged for the ``CruiseModel`` of a flight in ``system``, or None when
    no planet with fast moons keeps them in it (none of them is in the mission sequence)."""
    red = Reduction(system, keep=[])
    return red if any(name in FAST_MOONS_OF for name in red.merged) else None


class CruiseModel:
    """The flight ``Model`` whose propagations fly the cruise stretches with every moon system merged and, with minor
    moons (``minor_reduction``), the rest with those moons merged into their planets.

    The fastest moons set the integration step of the whole flight even years away from them; merged into their
    barycentres (``Reduction``) a cruise integrates 30 times faster on Voyager 2. A ``propagate`` without a periapsis
    stop flies its cruise stretches in the merged model and the rest in the full model, which it takes up again
    with the bodies from ``eph`` (they do not depend on the probe). Everything else - the state, bodies and
    particles, the periapsis stop - is the full model's (``full``): a propagation always ends in it.

    Where the cruise stretches are is said in one of two ways:

    - ``encounters`` (leg-by-leg shooting: the times of the escape and of the flyby periapses). A forward propagation
      flies in the full model up to CRUISE_DAYS after the last encounter, in the merged model up to CRUISE_DAYS
      before its end time or before the next encounter, and in the full model again from there. A stretch shorter
      than MIN_CRUISE_DAYS stays in the full model.
    - ``cruise`` (the arcs of multiple shooting, ``multishoot.Problem``): the stretches themselves, [(start, end)].
      A propagation, forward or back in time, flies the part of each that lies on its way in the merged model,
      whatever its length. ``probe_acceleration`` then answers from the equations that fly at the time asked for.

    ``near`` (``minor_reduction`` of the full model, e.g. Sol's Amalthea and Thebe at Jupiter): the stretches that
    would fly in the full model - near the planets, with a periapsis stop too - fly in a model with those moons
    merged, then the state returns to the full model with the bodies from ``eph`` (Sol: Jupiter flyby 3.5 times
    faster, the probe within 0.07 mm/s at 5 Jupiter radii after 40 days, 1 mm/s at 2-3 radii). Without ``near`` those
    stretches are the full model's as before.

    On Voyager 2 the probe reaches the next flyby 0.02-3 km away from the full model's flight (0.04 mm/s at the
    maneuver) with the same derivatives to 1e-7 (development notes): good for the Newton iterations
    of leg-by-leg shooting, which finishes every maneuver in the full model."""

    def __init__(self, model, eph, reduction, near=None):
        self.full = model
        self.eph = eph
        self.reduction = reduction
        self.far = flight_model(reduction.system, model.K) if reduction is not None else None
        self.near_reduction = near
        self.near = flight_model(near.system, model.K) if near is not None else None
        self.encounters = []   # [MJD2000 TT], set by shooting.fly
        self.cruise = None     # [(start, end)] [MJD2000 TT], set by multishoot.Problem
        self._eph_model = model_for(model.system, n_particles=0)

    def __getattr__(self, name):
        if name == "full":     # not set yet
            raise AttributeError(name)
        return getattr(self.full, name)

    def coast_model(self):
        """Itself: a free flight keeps its cruise stretch in the merged model (``Model.coast_model``)."""
        return self

    def stretch(self, t, t_end):
        """Cruise stretch (start, end) [MJD2000 TT] of a propagation from t to t_end by ``encounters``, or None."""
        if self.reduction is None:
            return None
        a = max([t] + [e + CRUISE_DAYS for e in self.encounters if e <= t])
        b = min([t_end - CRUISE_DAYS, self.eph.t1] + [e - CRUISE_DAYS for e in self.encounters if e > t])
        return (a, b) if b - a >= MIN_CRUISE_DAYS and b >= self.eph.t0 else None

    def _cruise(self):
        """The stretches of ``cruise`` inside the ephemeris, in time order."""
        parts = [(max(a, self.eph.t0), min(b, self.eph.t1)) for a, b in self.cruise]
        return sorted(p for p in parts if p[1] > p[0])

    def stretches(self, t, t_end):
        """The cruise stretches [(from, to)] [MJD2000 TT] of a propagation from t to t_end, in the order and the
        direction it flies them: the one of ``stretch`` or, with ``cruise``, the parts of its stretches between t
        and t_end."""
        if self.reduction is None:
            return []
        if self.cruise is None:
            one = self.stretch(t, t_end)
            return [one] if one is not None else []
        lo, hi = min(t, t_end), max(t, t_end)
        parts = [(max(a, lo), min(b, hi)) for a, b in self._cruise()]
        parts = [p for p in parts if p[1] > p[0]]
        return parts if t_end >= t else [(b, a) for a, b in reversed(parts)]

    def propagate(self, t_end, periapsis_of=None, record=None, stop=None):
        """``Model.propagate`` with the cruise stretches in the merged model (and the rest in ``near``)."""
        full = self.full
        if periapsis_of is None:
            for a, b in self.stretches(full.time, t_end):
                if a != full.time:
                    self._propagate_near(a, None, record, stop)
                far = self.far
                far.set_state(full.time, self.reduction.state(full.bodies_state()),
                              [full.particle(k) for k in range(full.K)])
                far.propagate(b, record=record, stop=stop)
                full.set_state(b, self.eph.state(b, self._eph_model), [far.particle(k) for k in range(far.K)])
                if b == t_end:
                    return False
        return self._propagate_near(t_end, periapsis_of, record, stop)

    def _propagate_near(self, t_end, periapsis_of, record, stop):
        """A propagation of the full model, flown in ``near`` when there is one and ``eph`` covers it."""
        full, near = self.full, self.near
        if near is None or not self.eph.covers(min(full.time, t_end), max(full.time, t_end)):
            return full.propagate(t_end, periapsis_of, record, stop)
        red = self.near_reduction
        near.set_state(full.time, red.state(full.bodies_state()), [full.particle(k) for k in range(full.K)])
        target = None if periapsis_of is None else next(k for k, g in enumerate(red.groups) if periapsis_of in g)
        hit = near.propagate(t_end, target, record, stop)
        t = near.time
        full.set_state(t, self.eph.state(t, self._eph_model), [near.particle(k) for k in range(near.K)])
        return hit

    def probe_acceleration(self, bodies, r, t):
        """``Model.probe_acceleration`` (bodies - of the full model): with ``cruise``, from the equations a
        propagation flies at time t - the merged model's inside a cruise stretch, ``near``'s outside when there is
        one. The node-time derivatives of an arc need the equations it is integrated with
        (``multishoot.nodes.dynamics``)."""
        if self.cruise is not None:
            if any(a <= t <= b for a, b in self._cruise()):
                return self.far.probe_acceleration(self.reduction.state(bodies), r, t)
            if self.near is not None and self.eph.covers(t, t):
                return self.near.probe_acceleration(self.near_reduction.state(bodies), r, t)
        return self.full.probe_acceleration(bodies, r, t)

    def bodies_at(self, t0, bodies, times, stop=None):
        """``Model.bodies_at`` from the ephemeris when it covers the times (no pass over the whole interval)."""
        times = np.asarray(times, dtype=float)
        if len(times) and self.eph.covers(times[0], times[-1]):
            return self.eph.states_at(times, self._eph_model)
        return self.full.bodies_at(t0, bodies, times, stop)
