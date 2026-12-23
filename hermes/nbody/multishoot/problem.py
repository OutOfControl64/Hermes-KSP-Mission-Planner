"""The multiple-shooting problem (``Problem``): variables, scaling, objective (sum of |Δv|) and constraints
(continuity at the matching points, flyby and arrival periapsis, arrival inclination, parking orbit plane) with their
Jacobians from the arcs computed in parallel."""

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hermes.i18n import tr
from hermes.astro import target_orbit
from hermes.astro.bodies import body_name
from hermes.astro.final_orbit import apoapsis_burn
from hermes.report.labels import maneuver_name
from hermes.nbody.constants import DAY
from hermes.cancel import Cancelled
from hermes.nbody.model import IntegrationError, ReducedEphemeris
from hermes.nbody.stages import CruiseModel, flight_model
from hermes.nbody.physics import probe_oblateness
from hermes.nbody.multishoot.nodes import (DR, DV, EPS, N_ARC, POS, TIME, VEL, arc, cruise_stretches, dynamics,
                                           inclination_constraint, node_state, parking_plane_constraints,
                                           planet_node)


# --- problem --------------------------------------------------------------------------------

class Problem:
    """Dimensionless variable vector x: (value − initial value) / scale.

    near - ``model.minor_reduction`` of ``system`` (minor moons merged into their giant planets): the arcs are
    integrated in its system; None: in ``system`` itself.
    cruise - ``stages.cruise_reduction`` of the system of the arcs (every moon system merged): the arcs fly their
    cruise stretches with it (about 90 times faster far from the giant planets), changing the model inside the arc
    (``stages.CruiseModel``). The stretches are those of the node times of the evaluated point
    (``nodes.cruise_stretches``). None: no cruise stretches.
    Polishing finishes the solution in the full model."""

    def __init__(self, system, nodes, eph, cfg, include_escape, escape_max, stop=None, workers=None, burner=None,
                 cruise=None, near=None):
        self.system = system
        self.cruise = cruise
        self.near = near
        self.burner = burner           # NodeBurner: finite burns of the nodes (None: impulses)
        self.nodes = nodes
        self.eph = eph
        self.cfg = cfg
        self.include_escape = include_escape
        self.escape_max = escape_max
        self.stop = stop
        off = 0
        for n in nodes:
            n.offset = off
            off += n.layout()
        self.n = off
        self.scale = np.concatenate([n.scales() for n in nodes])
        self.ref = np.concatenate([n.reference() for n in nodes])
        self._local = threading.local()   # this thread's models (``_models``)
        # By default one thread per junction, but no more than the number of cores.
        self.workers = workers or default_workers(len(nodes))
        self.pool = ThreadPoolExecutor(self.workers)
        self._x = None
        self.evaluations = 0
        self._linear = None            # the constant inequalities for the current scales (``_linear_inequalities``)

    def close(self):
        self.pool.shutdown(wait=True)

    def _thread_model(self, name, build):
        """This thread's model ``name``, from ``build()`` on its first use."""
        loc = self._local
        model = getattr(loc, name, None)
        if model is None:
            model = build()
            setattr(loc, name, model)
        return model

    def _eph_model(self):
        """This thread's model without particles (body states at the nodes)."""
        return self._thread_model("eph", lambda: flight_model(self.system, 0))

    def _arc_model(self):
        """This thread's model of the arcs: the flight model in stages (``stages.flight_model``) of ``system``, or of
        the system of ``near``, so an arc flies without the harmonics that are zero where it is; with ``cruise`` its
        ``CruiseModel``, which flies the cruise stretches with the moon systems merged."""
        # Copies of the models of ``model.model_for`` instead of a build per thread: identical builds take about
        # 1.5 s each and go one at a time (JIT_LOCK), so with 18 threads the first evaluation waited about 25 s.
        def build():
            near = self.near
            model = flight_model(near.system if near is not None else self.system, N_ARC)
            if self.cruise is None:
                return model
            eph = self.eph if near is None else ReducedEphemeris(self.eph, near, self._eph_model())
            return CruiseModel(model, eph, self.cruise)
        return self._thread_model("arc", build)

    def ephemeris_model(self):
        """Model without particles for body states (this thread's copy)."""
        return self._eph_model()

    def node_states(self, x):
        """Node states at point x (integrates the arcs if x is not the last evaluated point)."""
        self.evaluate(x)
        return self._states

    def physical(self, x):
        return self.ref + np.asarray(x) * self.scale

    # --- computations ---

    def _node(self, k, v):
        eph_model = self._eph_model()
        node = self.nodes[k]
        return node_state(node, v[node.offset:node.offset + node.size], self.eph, eph_model, self.burner)

    def _arc(self, k, sa, sb, stretches=None):
        """Junction between nodes k and k + 1: (residual 6, J with respect to the variables of k, J with respect
        to k + 1). stretches - the cruise stretches of this evaluation (with ``cruise``)."""
        bodies_a, bodies_b, fp, fm = sa.bodies, sb.bodies, sa.fp, sb.fm
        arc_model = self._arc_model()
        if self.cruise is not None or self.near is not None:
            # Bodies reduced to the system of the arcs, and f from the equations that fly at the node (the merged
            # ones in a cruise stretch) - the node-time derivative must use the equations the arc is integrated with.
            if self.cruise is not None:
                arc_model.cruise = stretches
            if self.near is not None:
                bodies_a, bodies_b = self.near.state(sa.bodies), self.near.state(sb.bodies)
            fp, fm = dynamics(arc_model, bodies_a, sa.Xp, sa.t), dynamics(arc_model, bodies_b, sb.Xm, sb.t)
        tm = 0.5 * (sa.t + sb.t)
        # Time-shift direction: the explicit time dependence of the node state (planet motion) minus f.
        try:
            xf, phf, dtf, bodies_m = arc(arc_model, sa.t, bodies_a, sa.Xp, tm, sa.Jp[:, 0] - fp, self.stop)
            xb, phb, dtb, _ = arc(arc_model, sb.t, bodies_b, sb.Xm, tm, sb.Jm[:, 0] - fm, self.stop)
        except IntegrationError as e:
            e.where = self.junction_label(k)
            raise
        ff = dynamics(arc_model, bodies_m, xf, tm)
        fb = dynamics(arc_model, bodies_m, xb, tm)
        # The matching point t_m = (t_a + t_b)/2 shifts the end of both arcs: +½(f_f − f_b) with respect to both times.
        mid = 0.5 * (ff - fb)
        Ja = phf @ sa.Jp
        Ja[:, 0] = dtf + mid
        Jb = -(phb @ sb.Jm)
        Jb[:, 0] = -dtb + mid
        return xf - xb, Ja, Jb

    def evaluate(self, x):
        """Integrates the arcs (continuity) and computes the explicit part; results in the fields _obj, _grad, _eq, _Jeq,
        _ineq, _Jin (continuity + explicit) and _c, _Jc (continuity only)."""
        if self._x is not None and np.array_equal(x, self._x):
            return
        if self.stop is not None and self.stop.is_set():
            raise Cancelled()
        v = self.physical(x)
        states = list(self.pool.map(lambda k: self._node(k, v), range(len(self.nodes))))
        stretches = cruise_stretches(self.nodes, [s.t for s in states]) if self.cruise is not None else None
        arcs = list(self.pool.map(lambda k: self._arc(k, states[k], states[k + 1], stretches),
                                  range(len(self.nodes) - 1)))
        self.evaluations += 1
        n = self.n
        cscale = np.array([POS] * 3 + [VEL] * 3)
        c, Jc = [], []
        for k, (res, Ja, Jb) in enumerate(arcs):
            a, b = self.nodes[k], self.nodes[k + 1]
            row = np.zeros((6, n))
            row[:, a.offset:a.offset + a.size] = Ja
            row[:, b.offset:b.offset + b.size] = Jb
            c.append(res / cscale)
            Jc.append(row / cscale[:, None])
        self._x = np.array(x)
        self._c = np.concatenate(c)
        self._Jc = np.vstack(Jc) * self.scale
        self._states = states
        self._arcs = arcs
        obj, grad, eq, Jeq, ineq, Jin = self.explicit(x)
        self._obj, self._grad = obj, grad
        self._eq = np.concatenate([self._c, eq])
        self._Jeq = np.vstack([self._Jc, Jeq])
        self._ineq, self._Jin = ineq, Jin

    def explicit(self, x):
        """Objective and constraints that are explicit functions of the variables (no integration).

        Returns (objective [m/s], gradient, equalities, their Jacobian, inequalities ≥ 0, their Jacobian);
        all with respect to the dimensionless x.
        """
        v = self.physical(x)
        n = self.n
        obj, g = 0.0, np.zeros(n)
        eq, Jeq, ineq, Jin = [], [], [], []
        for node in self.nodes:
            o = node.offset
            if node.kind in ("coast", "start"):
                continue
            if node.kind == "final":
                c, d = self._final_cost(node, v[o + 1:o + 7])
                obj += c
                g[o:o + node.size] += d
                continue
            if node.kind in ("escape", "dsm"):
                # Escape: one variable (prograde Δv), two for a measured orbit (prograde, normal),
                # DSM: the impulse vector.
                i0, k = ((o + 7, 2) if node.measured else (o + 1, 1)) if node.kind == "escape" else (o + 7, 3)
                dv = v[i0:i0 + k]
                dvn = math.sqrt(dv @ dv + EPS**2)
                if node.kind == "dsm" or self.include_escape:
                    obj += dvn
                    g[i0:i0 + k] += dv / dvn
                else:
                    row = np.zeros(n)
                    row[i0:i0 + k] = -dv / dvn
                    ineq.append((self.escape_max - dvn) / VEL)
                    Jin.append(row / VEL)
                if node.kind == "escape" and node.turn_axis is not None and not node.measured:
                    c, rows = parking_plane_constraints(node, v[o + 2:o + 5], n)
                    ineq += c
                    Jin += rows
                continue
            r, vv = v[o + 1:o + 4], v[o + 4:o + 7]
            rn = np.linalg.norm(r)
            if node.powered:
                dvt = v[o + 7]
                c = math.sqrt(dvt * dvt + EPS**2)
                obj += c
                g[o + 7] += dvt / c
            if node.kind == "arrival":
                c, d = self._arrival_cost(node, r, vv)
                obj += c
                g[o:o + node.size] += d
            # Periapsis: (r·v)/|r| = 0.
            row = np.zeros(n)
            row[o + 1:o + 4] = vv / rn - (r @ vv) * r / rn**3
            row[o + 4:o + 7] = r / rn
            eq.append((r @ vv) / rn / VEL)
            Jeq.append(row / VEL)
            drow = np.zeros(n)
            drow[o + 1:o + 4] = r / rn
            if node.kind == "arrival" and not node.last_flyby:
                eq.append((rn - node.rp_target) / POS)
                Jeq.append(drow / POS)
                if node.inclination is not None:
                    c, d = inclination_constraint(node, r, vv, n)
                    eq.append(c)
                    Jeq.append(d)
            else:
                lo, hi = node.rp_bounds
                ineq += [(rn - lo) / POS, (hi - rn) / POS]
                Jin += [drow / POS, -drow / POS]
        first, second, sign, gap, rows = self._linear_inequalities()
        linear = (sign * (v[first] - v[second]) - gap) / TIME
        s = self.scale
        return (obj, g * s, np.array(eq), np.vstack(Jeq) * s if Jeq else np.zeros((0, n)),
                np.concatenate([ineq, linear]), np.vstack([np.vstack(Jin) * s, rows]) if Jin else rows)

    def _linear_inequalities(self):
        """The inequalities between node times, whose coefficients do not depend on the variables:
        (sign · (t_first − t_second) − gap) / TIME ≥ 0 as (offsets of the first times, of the second ones, signs,
        gaps [s], rows of the Jacobian in the scaled variables; read-only).

        Node order in time: at least 1 day apart, and when nodes are closer (a correction or an escape shortly after
        the state measured in the game) - half the initial gap. Built once per set of scales (``rescale`` replaces
        them): ``explicit`` is called thousands of times in every optimization."""
        if self._linear is None or self._linear[0] is not self.scale:
            first, second, sign, gap = [], [], [], []
            for a, b in zip(self.nodes, self.nodes[1:]):
                first.append(b.offset)
                second.append(a.offset)
                sign.append(1.0)
                gap.append(min(DAY, 0.5 * (b.t - a.t) * DAY))
            first, second = np.array(first, dtype=int), np.array(second, dtype=int)
            sign, gap = np.array(sign), np.array(gap)
            rows = np.zeros((len(first), self.n))
            at = np.arange(len(first))
            rows[at, first], rows[at, second] = sign / TIME, -sign / TIME
            rows = rows * self.scale
            rows.flags.writeable = False
            self._linear = (self.scale, first, second, sign, gap, rows)
        return self._linear[1:]

    def _final_cost(self, node, X):
        """Burn at the next aphelion of the orbit around the Sun at the "final" node (X - its state relative to the
        Sun) that gives the target perihelion and inclination (``final_orbit.apoapsis_burn``, as the conic model and
        ``shooting.final`` compute it) [m/s], with its derivatives by central differences (100 m, 1 mm/s)."""
        def cost(Y):
            return apoapsis_burn(Y[:3], Y[3:], node.mu, self.cfg.target_perihelion, node.pole,
                                 self.cfg.target_sun_inclination).dv
        d = np.zeros(node.size)
        for k in range(6):
            e = np.zeros(6)
            e[k] = DR if k < 3 else DV
            d[1 + k] = (cost(X + e) - cost(X - e)) / (2 * e[k])
        return cost(X), d

    def _arrival_cost(self, node, r, vv):
        rn, vn = np.linalg.norm(r), np.linalg.norm(vv)
        d = np.zeros(node.size)
        mu = node.mu
        if self.cfg.target_type == "orbit":
            e, oblate = self.cfg.target_e, probe_oblateness(self.system, node.body)
            vt = target_orbit.periapsis_speed(r, mu, e, oblate)
            d[4:7] = vv / vn
            d[1:4] = -target_orbit.periapsis_speed_gradient(r, vt, mu, e, oblate)
            return vn - vt, d
        if self.cfg.target_type == "rendezvous":
            vinf = math.sqrt(max(vn * vn - 2 * mu / rn, 1e-6))
            d[4:7] = vv / vinf
            d[1:4] = mu / (rn**2 * vinf) * r / rn
            return vinf, d
        return 0.0, d

    def rescale(self):
        """Variable scales chosen so that a unit of each variable changes the junctions by about 1
        (1000 km or 1 m/s). Sensitivities differ enormously: shifting the periapsis by 1000 km changes
        the junction by millions of km, and a DSM by 1 m/s - by thousands; without this the trust region (a common
        box) would be too large for some variables and too small for others."""
        self.evaluate(np.zeros(self.n))
        col = np.max(np.abs(self._Jc), axis=0)
        self.scale = self.scale / np.clip(col, 1e-3, 1e6)
        self._x = None

    _FIELDS = ("_x", "_c", "_Jc", "_states", "_arcs", "_obj", "_grad", "_eq", "_Jeq", "_ineq", "_Jin")

    def snapshot(self):
        """Results of the last integration (so that they need not be recomputed after a rejected step)."""
        return {k: getattr(self, k) for k in self._FIELDS}

    def restore(self, saved):
        for k, val in saved.items():
            setattr(self, k, val)

    def dv_floor(self):
        """Smallest possible objective [m/s]: every maneuver of the objective at zero Δv (|Δv| smoothed by EPS),
        or None when the arrival has a cost that does not go to zero (target orbit or rendezvous)."""
        if self.cfg.target_type in ("orbit", "rendezvous"):
            return None
        terms = sum(1 for n in self.nodes if n.kind == "dsm" or n.powered
                    or (n.kind == "escape" and self.include_escape))
        return terms * EPS

    def max_defect(self, x):
        """Largest junction discontinuities: (position [m], velocity [m/s])."""
        self.evaluate(x)
        d = np.array([res for res, _, _ in self._arcs])
        return float(np.max(np.abs(d[:, :3]))), float(np.max(np.abs(d[:, 3:])))

    def worst_junction(self, x):
        """Description of the junction with the largest discontinuity (position in units of 1000 km and
        velocity in m/s, whichever is larger), e.g. "escape burn (Earth) → flyby 1 (Venus) − 3.0 d"; an arc
        between a node and a free-flight node placed by it as the time span from that node, e.g.
        "arrival (Mercury) −3.0 d…0"."""
        self.evaluate(x)
        d = np.array([np.max(np.abs(res[:3])) / POS + np.max(np.abs(res[3:])) / VEL for res, _, _ in self._arcs])
        return self.junction_label(int(np.argmax(d)))

    def junction_label(self, k):
        """Description of the junction between nodes k and k + 1 (see ``worst_junction``)."""
        a, b = self.nodes[k], self.nodes[k + 1]
        if a.kind == "coast" and a.anchor < 0 and b.kind != "coast":
            return f"{self.node_label(k + 1)} −{b.t - a.t:.1f} d…0"
        if b.kind == "coast" and b.anchor > 0 and a.kind != "coast":
            return f"{self.node_label(k)} 0…+{b.t - a.t:.1f} d"
        return f"{self.node_label(k)} → {self.node_label(k + 1)}"

    def node_label(self, k):
        """Node name for the log; a free-flight node by the nearest other node it is placed by (e.g. "flyby 1
        (Venus) − 3.0 d")."""
        node = self.nodes[k]
        if node.kind == "coast":
            j = planet_node(self.nodes, k, skip=("coast",)) if node.anchor else None
            if j is None:
                return tr("nbody.node_coast")
            dt = node.t - self.nodes[j].t
            return f"{self.node_label(j)} {'+' if dt >= 0 else '−'} {abs(dt):.1f} d"
        if node.kind == "start":
            return tr("nbody.node_measured_state")
        if node.kind == "flyby":
            return tr("common.flyby_n_body_2", n=node.number, body=body_name(node.key))
        if node.kind == "arrival":
            return tr("common.arrival_body", body=body_name(node.key))
        if node.kind == "final":
            return tr("nbody.node_final_orbit")
        return maneuver_name(node.name) if node.name else node.kind


def default_workers(n_nodes):
    """Threads for "auto": as many as junctions (arcs between nodes), but no more than cores."""
    return max(1, min(n_nodes - 1, os.cpu_count() or 4))
