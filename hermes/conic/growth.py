"""Growth stage of the conic search: flights built leg by leg with a beam (``conic.optimize`` runs it after the
search, before the candidates are chosen, and dispatches its tasks; this module computes them and picks the beam).

A prefix is the first ``n`` legs of the mission as a problem of its own, computed by the compiled objective
(``conic.fast.total_dv``) with arguments taken from the full problem's: no new ephemerides or bodies. Two
variants: "prefix" ends with a free flyby of the body reached, without any cost there; "finish" ends with the
mission's own target type at the body reached (with all legs: the full problem). The decision vector of a prefix
has the model's layout for a mission with those legs (``Mga1dsm``): ``[t0, u, v, v∞, eta_1, T_1] + [beta, rp/R,
eta_i, T_i] * (n - 1)``, the ratio variables of the prefix's powered flybys in leg order, then (finish variant,
target ``sun_orbit``) ``[beta, rp/R]`` of the final flyby; its bounds are the matching ones of the full problem.

The stage:
  1. Seeds: starts of the search (sade, then the local chain) on the 1-leg prefix, as many as the beam holds
     (islands x rounds); those below ``CHILD_LIMIT`` are the first beam.
  2. Every prefix of the beam is extended by the next leg (``Grower.extend``): a scan of the leg's flight time
     ``T`` (step ``STEP``; at each ``T`` the minimum over ``SAMPLES`` random points of the leg's other free
     variables, the flight so far frozen); every valley (local minimum of the scan below the parent's cost +
     ``VALLEY_LIMIT``) refined by Nelder-Mead over the leg's free variables; the ``VALLEYS`` cheapest refined
     minima re-optimized by Subplex over the whole prefix; children below ``CHILD_LIMIT`` are kept. Where the
     prefix ends at the mission's target body the task also gives each child's finish-now cost (of the finish
     variant).
  3. The next beam (``select``): one child per launch date and flight-time pattern (the cheapest), ranked by the
     finish-now cost where there is one, else by the prefix cost.
  4. After the last leg the best full flights go through the local chain of the search on the full problem and
     join the search results (``conic.optimize``).

The constants are the first values of the prototype, not tuned.
"""

import math

import numpy as np

from hermes.conic.model import conic_fast

CHILD_LIMIT = 1500.0     # m/s: a seed or child whose prefix costs this or more is dropped
VALLEY_LIMIT = 3000.0    # m/s over the parent's cost: a scan minimum above this is no valley
VALLEYS = 8              # at most this many children per extended prefix (2x as many valleys refined)
SAMPLES = 150            # points of the new leg's other free variables at every flight time of the scan
RATIO_FACTOR = 2         # ... times this with a powered flyby's ratio variable
STEP = 1.0               # d, flight-time step of the scan
MERGE_DAYS = 1.5         # d: a refined minimum this close in T to a kept one is the same valley
FINISH_SAMPLES = 300     # points of the final flyby's (beta, rp/R) tried for a finish-now cost (target sun_orbit)
KEY_LAUNCH_DAYS = 2.0    # d: launch dates rounded to this ...
KEY_TOF_DAYS = 3.0       # ... and flight times to this give the pattern key of a child (one child per key)
VALLEY_NELDER_MEAD = {"xatol": 1e-7, "fatol": 1e-2, "maxfev": 1500}
FINISH_NELDER_MEAD = {"xatol": 1e-7, "fatol": 1e-2, "maxfev": 400}
NAN_COST = 1e9           # m/s: cost of a point the compiled objective cannot compute (NaN)


def same_body_legs(udp):
    """Indices of the legs from a body back to itself."""
    return [i for i in range(udp.n_legs) if udp.names[i] == udp.names[i + 1]]


def applicable(udp, settings):
    """Whether the growth stage runs for this problem: the setting is on, the mission has at least two legs and a
    leg from a body back to itself, and the compiled objective computes it."""
    if not settings.growth or getattr(udp, "n_legs", 0) < 2 or not same_body_legs(udp):
        return False
    return conic_fast is not None and conic_fast.arguments(udp) is not None


def ends_at_target(udp, n):
    """Whether the n-leg prefix ends at the mission's target body (there it has a finish-now cost)."""
    return udp.names[n] == udp.names[-1]


def _ratio_legs(udp, n):
    return [i for i in sorted(udp.ratio_index) if i < n]


def indices(udp, n, finish=False):
    """Indices in the full decision vector of the n-leg prefix's variables, in the prefix's own order."""
    idx = list(range(6 + 4 * (n - 1)))
    idx += [udp.ratio_index[i] for i in _ratio_legs(udp, n)]
    if finish and udp.sun_orbit:
        idx += [udp.final_index, udp.final_index + 1]
    return np.array(idx, dtype=np.int64)


def arguments(udp, full, n, finish=False):
    """Arguments of ``conic_fast.total_dv`` (after x) for the n-leg prefix, from those of the full problem
    (``full``: ``conic_fast.arguments(udp)``). The per-leg arrays are sliced, the indices of the ratio variables and
    of the final flyby recomputed for the prefix's layout; the bodies and their tables are shared."""
    (seq_start, seq_end, tab_r, tab_v, tab_n, tab_t, mu_body, radius, dsm, _, free, res_k,
     max_revs, rp_min_ratio, free_weight, penalty, target_type, target_rp, target_e, flyby_vinf_max, departure_rp,
     include_departure_burn, vinf_max, leg_mu, final_index, pe_max, sun_pole, cos_i_min, *encounter) = full
    base = 6 + 4 * (n - 1)
    ratio_legs = _ratio_legs(udp, n)
    ratio_index = np.full(n, -1, dtype=np.int64)
    for j, i in enumerate(ratio_legs):
        ratio_index[i] = base + j
    if not finish:
        target_type, flyby_vinf_max, final_index = conic_fast.TARGET_FLYBY, 0.0, 0
    else:
        final_index = base + len(ratio_legs) if udp.sun_orbit else 0
        if n < udp.n_legs:      # Mga1dsm.target_rp of the body reached
            target_rp = float(radius[seq_end[n - 1]] + udp.config.target_periapsis_alt_km * 1000.0)
    return (seq_start[:n].copy(), seq_end[:n].copy(), tab_r, tab_v, tab_n, tab_t, mu_body,
            radius, dsm[:n].copy(), ratio_index, free[:n].copy(), res_k[:n].copy(), max_revs, rp_min_ratio,
            free_weight, penalty, target_type, target_rp, target_e, flyby_vinf_max, departure_rp,
            include_departure_burn, vinf_max, leg_mu[:n].copy(), final_index, pe_max, sun_pole, cos_i_min, *encounter)


def leg_times(x, n):
    """Flight times of the n legs of a decision vector [d]."""
    return [x[5]] + [x[9 + 4 * i] for i in range(n - 1)]


def pattern(x, n):
    """Key of a prefix: its launch date and flight times, rounded (one child per key is kept)."""
    return (round(x[0] / KEY_LAUNCH_DAYS),) + tuple(round(t / KEY_TOF_DAYS) for t in leg_times(x, n))


class Prefix:
    """A prefix problem as a pygmo UDP; NaN of the compiled objective (where Mga1dsm computes the point in Python)
    counts as ``NAN_COST``."""

    def __init__(self, args, lb, ub, legs):
        self.args, self.lb, self.ub, self.legs = args, lb, ub, legs

    def cost(self, x):
        value = conic_fast.total_dv(np.asarray(x, dtype=float), *self.args)
        return value if value == value else NAN_COST

    def fitness(self, x):
        return [self.cost(x)]

    def get_bounds(self):
        return list(self.lb), list(self.ub)

    def get_name(self):
        return f"MGA-1DSM prefix of {self.legs} legs"

    # pygmo copies the problem for every population; nothing here changes, so the copies share the tables.
    def __deepcopy__(self, memo):
        return self


class Grower:
    """The growth tasks of a worker: the prefix problems of the mission ``udp`` and the tasks on them.
    ``search(problem)`` gives the search's task server (``conic.optimize._Search``) for a prefix problem."""

    def __init__(self, udp, search):
        self.udp = udp
        self._search = search
        self._full = conic_fast.arguments(udp)
        lb, ub = udp.get_bounds()
        self._lb, self._ub = np.array(lb, dtype=float), np.array(ub, dtype=float)
        self._problems = {}

    def problem(self, n, finish=False):
        """(Prefix, its task server) of the n-leg prefix."""
        key = (n, finish)
        if key not in self._problems:
            idx = indices(self.udp, n, finish)
            prefix = Prefix(arguments(self.udp, self._full, n, finish), self._lb[idx], self._ub[idx], n)
            self._problems[key] = (prefix, self._search(prefix))
        return self._problems[key]

    def seed(self, seed):
        """A start of the search on the 1-leg prefix: (x, cost)."""
        _, search = self.problem(1)
        x, f = search.start_seeded(seed)
        return np.asarray(x, dtype=float), float(f)

    def extend(self, n, x_parent, seed):
        """Children of the n-leg prefix ``x_parent``, one leg longer: [(x, cost, x_finish, finish_cost)] with the
        finish-now values None where the child does not end at the target body. ``seed`` - of the task's random
        points."""
        from scipy.optimize import minimize

        udp = self.udp
        parent, _ = self.problem(n)
        child, search = self.problem(n + 1)
        lb, ub = child.lb, child.ub
        # The parent's variables keep their values: the first 6 + 4 (n - 1) and its ratios, which move behind the
        # new leg's [beta, rp/R, eta, T] (base part) and keep their order.
        idx = list(indices(udp, n + 1))
        z = np.empty(len(idx))
        z[[idx.index(k) for k in indices(udp, n)]] = x_parent
        jb = 6 + 4 * (n - 1)                      # beta, rp/R, eta, T of the new leg (same place in both)
        z[jb:jb + 3] = 0.5 * (lb[jb:jb + 3] + ub[jb:jb + 3])   # kept where the model does not use them
        t_index = jb + 3
        free = [jb, jb + 1, jb + 2] if udp.dsm[n] else []      # without a DSM only T matters
        ratio = n in udp.ratio_index
        if ratio:
            free.append(idx.index(udp.ratio_index[n]))
        free = np.array(free, dtype=np.int64)

        rng = np.random.default_rng(seed)
        lo, hi = lb[free].copy(), ub[free].copy()
        if udp.dsm[n]:
            lo[0], hi[0] = -math.pi, math.pi       # beta: one turn
        count = SAMPLES * (RATIO_FACTOR if ratio else 1) if len(free) else 1
        samples = lo + rng.random((count, len(free))) * (hi - lo)
        grid = np.arange(lb[t_index], ub[t_index] + 1e-9, STEP)
        cost, best = conic_fast.scan_leg(z, free, samples, t_index, grid, NAN_COST, child.args)

        parent_cost = parent.cost(x_parent)
        m = len(grid)
        minima = [a for a in range(m) if (a == 0 or cost[a] <= cost[a - 1]) and (a == m - 1 or cost[a] <= cost[a + 1])
                  and cost[a] < parent_cost + VALLEY_LIMIT]
        minima.sort(key=lambda a: (cost[a], a))
        var = np.append(free, t_index)
        lo_var, hi_var = lb[var], ub[var]

        def leg_cost(p):
            z[var] = np.clip(p, lo_var, hi_var)
            return child.cost(z)

        refined = []
        for a in minima[:2 * VALLEYS]:
            r = minimize(leg_cost, np.append(samples[best[a]], grid[a]), method="Nelder-Mead",
                         options=VALLEY_NELDER_MEAD)
            p = np.clip(r.x, lo_var, hi_var)
            if any(abs(p[-1] - x[t_index]) < MERGE_DAYS for x, _ in refined):
                continue
            x = z.copy()
            x[var] = p
            refined.append((x, float(r.fun)))
        refined.sort(key=lambda c: c[1])

        children = []
        for x, _ in refined[:VALLEYS]:
            x, f = search.subplex(x)           # the whole prefix re-optimized
            if f < CHILD_LIMIT:
                children.append((x, f, None, None))
        if children and ends_at_target(udp, n + 1):
            finish, _ = self.problem(n + 1, True)
            children = [(x, f, *self._finish(finish, x, seed)) for x, f, _, _ in children]
        return children

    @staticmethod
    def _finish(finish, x, seed):
        """(x of the finish variant, its cost) for the prefix ``x``: with target ``sun_orbit`` the final flyby's
        (beta, rp/R) from ``FINISH_SAMPLES`` random points, then Nelder-Mead."""
        from scipy.optimize import minimize

        if len(finish.lb) == len(x):
            return x, finish.cost(x)
        lb, ub = finish.lb[-2:], finish.ub[-2:]
        lo, hi = np.array([-math.pi, lb[1]]), np.array([math.pi, ub[1]])
        tail = lo + np.random.default_rng([seed, 1]).random((FINISH_SAMPLES, 2)) * (hi - lo)
        start = tail[int(np.argmin([finish.cost(np.concatenate([x, t])) for t in tail]))]
        r = minimize(lambda t: finish.cost(np.concatenate([x, np.clip(t, lb, ub)])), start, method="Nelder-Mead",
                     options=FINISH_NELDER_MEAD)
        return np.concatenate([x, np.clip(r.x, lb, ub)]), float(r.fun)


def select(children, n, beam, by_finish):
    """The next beam from the children of one level (n legs; in beam order of their parents): one child per
    ``pattern`` (the cheapest by prefix cost, the earlier one on a tie), ranked by the finish-now cost
    (``by_finish``) or the prefix cost, ties in order; at most ``beam``."""
    best = {}
    for c in children:
        key = pattern(c[0], n)
        if key not in best or c[1] < best[key][1]:
            best[key] = c
    kept = list(best.values())
    score = [c[3] if by_finish else c[1] for c in kept]
    order = sorted(range(len(kept)), key=lambda j: (score[j], j))
    return [kept[j] for j in order[:beam]]
