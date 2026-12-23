"""Multiple shooting with Δv optimization in the n-body model (the "Refine in n-body" stage).

Sequential shooting only corrects successive legs, each separately, so the differences between
the patched-conic model and n-body (a different trajectory bend in flybys, a start from a parking
orbit instead of from the planet's center) accumulate into ever larger DSMs. Here all maneuvers
and flybys are optimized together:

  * nodes: the escape impulse, every DSM and the periapsis of every flyby and of the arrival; the
    node variables are the time, the probe state (relative to the planet for a flyby) and the
    impulse, and for escape the time, the purely prograde Δv and the parking orbit rotation (plane
    and impulse point); additionally, free-flight nodes a few days after and before each flyby, so
    that the short, strongly nonlinear arcs near the planet are separated from the nearly linear
    arcs around the Sun,
  * arcs integrated from the nodes forward and backward to a matching point halfway, so that
    no arc passes through a flyby (integrating outward from periapsis removes the huge
    flyby sensitivity that spoils one-directional shooting); optionally (``nbody_merged_cruise``) an arc flies
    from 20 days after a planet to 20 days before the next one with every moon system merged into its
    barycentre, changing the model on the way - the moons set the integration step even years away from them,
  * constraints: continuity of position and velocity at the matching points, periapsis at the flyby
    node (r·v = 0), flyby altitude within the range from the configuration, the arrival periapsis,
    the parking orbit plane turned about the escape asymptote by at most a degree from the sequential one
    and not below the launch site latitude (the objective is nearly flat in that turn, so without the bound the
    plane drifted tens of degrees from the plan),
  * objective: the sum of |Δv| as in the patched-conic objective function (without separate TCM corrections).

Arc derivatives: the state transition matrix Φ from central differences and the derivative with
respect to the node time without additional integration - all from 15 particles in one integrator.
Shifting the node time by dt at a constant state relative to the planet acts like a perturbation
of the initial state by (Ṗ − f)·dt, so ∂x(t₁)/∂t₀ = Φ·(Ṗ − f) is computed directly with two particles
shifted by ±(Ṗ − f)·τ (composing it from the columns of Φ loses accuracy, since it is a small difference
of large terms, e.g. on a parking orbit), and ∂x(t₁)/∂t₁ = f(x(t₁), t₁). τ = 0.1 s is a compromise
measured on a parking orbit and at Venus periapsis: for smaller τ integration noise dominates, for larger
ones nonlinearity (error about 5e-5 instead of 5e-3 at 1 s and 1e-1 at 1e-5 s). Arcs are computed in
parallel (heyoka releases the GIL). Solver: SLSQP from scipy.

Finally, the solution is polished by sequential shooting with targets from the optimization,
to give one continuous flight to enter into Principia (the matching points have an error on the order
of meters, which a flyby amplifies; the corrections come out on the order of m/s).

Package layout (each module imports only the ones before it):
  nodes - nodes and their probe state, arcs, nodes built from the sequential flight (``build_nodes``,
  ``build_resume_nodes``, ``add_coast_nodes``) or from the conic plan (``plan_flight``, ``plan_nodes``), the cruise
  stretches (``cruise_stretches``); the body states over the mission are ``model.Ephemeris``, shared with
  leg-by-leg shooting,
  problem - the optimization problem (``Problem``: variables, objective, constraints and Jacobians),
  optimization - the SLSQP iterations and the polishing (``optimize``, ``optimize_and_polish``).
The names below are the package's API (``from hermes.nbody import multishoot as ms``: ``ms.optimize_and_polish``,
``ms.build_nodes`` ...) and the constants code or tests read from the package; the other tuning constants and the
private helpers are imported from the module that defines them.
"""

from hermes.nbody.model import Ephemeris
from hermes.nbody.stages import CRUISE_DAYS
from hermes.nbody.multishoot.nodes import (EPS, INCL_UNIT, POS, T_MARGIN, Node, NodeBurn, NodeBurner, add_coast_nodes,
                                           build_nodes, build_resume_nodes, cruise_stretches, last_node_time,
                                           node_count, node_state, plan_flight, plan_nodes)
from hermes.nbody.multishoot.problem import Problem, default_workers
from hermes.nbody.multishoot.optimization import (MAX_REJECTED, NO_STEP_ITERS, SUBPROBLEM_ITER, ZERO_DV,
                                                  OptimizeSettings, optimize, optimize_and_polish, polish_steps)

__all__ = [
    "Ephemeris", "Node", "NodeBurn", "NodeBurner", "node_state", "build_nodes", "build_resume_nodes", "add_coast_nodes",
    "cruise_stretches", "last_node_time", "node_count", "plan_flight", "plan_nodes", "Problem", "default_workers",
    "OptimizeSettings", "optimize", "optimize_and_polish", "polish_steps",
    # constants read through the package (the other tuning constants: from their modules)
    "CRUISE_DAYS", "EPS", "INCL_UNIT", "MAX_REJECTED", "NO_STEP_ITERS", "POS", "SUBPROBLEM_ITER", "T_MARGIN", "ZERO_DV",
]
