"""Shooting: adjusting impulses so the n-body model hits the flybys from the plan.

Sequential shooting, leg by leg. The control is an impulse vector (DSM or TCM correction) and,
for escape, the prograde Δv plus a rotation of the parking orbit (ParkingControl: an impulse
with no normal / binormal components; the orbit plane and the impulse point are fitted instead).
The target is the next point of the plan from the patched-conic model:
  * flyby / arrival - the B-plane (B·T, B·R) and the time of periapsis,
  * DSM point on the first leg - position relative to the Sun at the DSM time.
Newton with derivatives from central differences (particles ±δ in ``nbody.Model``), with the
step limited and shortened until the miss stops decreasing.

Far from the target (e.g. when a flyby in n-body bent the trajectory differently than in the
patched-conic model) the B-plane from osculating elements is highly nonlinear, so we first aim
at the planet's position at the planned time (approach phase, nearly linear like the Lambert
problem) and refine the B-plane only from a distance below half the sphere of influence.

B-plane: S - direction of the arrival v∞, T = S × planet pole (normalized), R = S × T,
B - vector from the planet to the arrival asymptote. |B| = rp·√(1 + 2μ/(rp·v∞²)).

A flyby before a leg without a DSM (e.g. a resonant one): the v∞ direction after the flyby follows
from the arrival v∞, which the B-plane and the periapsis time do not fix. In n-body it differs from
the patched-conic model by degrees, and on a leg without a DSM there is nothing to compensate for
it - a TCM correction after the flyby cost over 1.5 km/s. So such a flyby is replanned (``Chain``,
``_replan_flyby``): from the arrival v∞ from n-body and the Lambert arc to the target beyond the
leg we determine the periapsis, the plane and the impulse at Pe (as in the patched-conic model),
the maneuver before the flyby aims at them, and the remainder (the difference between the two-body
and n-body models on the leg) is corrected by a TCM. Aiming directly with the maneuver before the
flyby at the target beyond it does not work: the dependence is nearly singular and linear only over
a fraction of a m/s. On a resonant leg the probe returns almost to the flyby location, so a few
days after it a plane change is very expensive; the TCM then goes a quarter of an orbit after the
flyby if it is cheaper there (``replan.tcm_time``, e.g. 1.5 m/s instead of 200 m/s).

Package layout (each module imports only the ones before it):
  core - plan and flight types, aiming (hyperbola, B-plane residuals), Newton's method (``solve``), escape controls,
  targets - the steps built from the patched-conic plan (``build_steps``, ``warm_steps``, ``raise_low_flybys``),
  replan - flybys replanned before legs without a DSM, the TCM time after them, small TCMs moved or skipped,
  finite - finite burns (setup, solve, record) and the RCS limits,
  arrival - the arrival plane and the capture burn,
  flight - the whole flight (``fly``).
The names below are the package's API (``from hermes.nbody import shooting as sh``: ``sh.fly``, ``sh.Step`` ...);
helpers shared between the modules are imported from the module that defines them.
"""

from hermes.astro.osculating import Hyperbola, hyperbola
from hermes.nbody.shooting.core import (Aim, BurnContext, BurnSettings, Chain, DELTA, Flight, FlightFailed,
                                        GUESS_SCALES, MAX_ITER, NEAR_RADIUS, OrbitEscapeControl,
                                        POLISH_TOLERANCE, ParkingControl, Snapshot, Step, TOLERANCE, approach_distance,
                                        approach_point, evaluate, gravity, link_chains, lstsq,
                                        maneuver_components, move, residuals, rotation, solve, target_normal)
from hermes.nbody.shooting.targets import build_steps, raise_low_flybys, warm_steps
from hermes.nbody.shooting.replan import (MAX_TCM_MOVES, MIN_FLYBY_ALT, NEAR_LEAD, REPLAN_DAYS, REPLAN_ITER,
                                          REPLAN_STEP, SKIP_TCM)
from hermes.nbody.shooting.finite import rcs_fits, rcs_misfit
from hermes.nbody.shooting.arrival import NBODY_INCLINATION_TOL
from hermes.nbody.shooting.flight import fly

__all__ = [
    "DELTA", "TOLERANCE", "POLISH_TOLERANCE", "MAX_ITER", "Snapshot", "BurnSettings", "BurnContext", "Aim", "Chain",
    "Step", "Flight",
    "NEAR_RADIUS", "Hyperbola", "hyperbola", "target_normal", "approach_point",
    "residuals", "rotation", "ParkingControl", "OrbitEscapeControl", "evaluate", "link_chains", "approach_distance",
    "solve", "GUESS_SCALES", "FlightFailed", "build_steps", "warm_steps", "raise_low_flybys", "lstsq", "gravity",
    "maneuver_components", "move", "rcs_fits", "rcs_misfit", "MIN_FLYBY_ALT", "REPLAN_ITER", "REPLAN_DAYS",
    "REPLAN_STEP", "NEAR_LEAD", "SKIP_TCM", "MAX_TCM_MOVES", "fly", "NBODY_INCLINATION_TOL",
]
