"""N-body model "as in Principia" (heyoka): body motion, the probe and the state cache.

Physics as close to Principia as possible for the Real Solar System:
  * bodies, their μ, axes and initial state from the Principia files (``hermes.principia.config``); motion
    integrated from Principia's initial time (1950), Newtonian, without GR - as in the game,
    rather than read from the DE440 ephemerides,
  * body motion from 1950 to the mission start: Principia's own library of the installed mod
    (``LibraryCache``), without it (``BodyCache``) computed as in Principia: the QT12
    integrator with a 10 min step and the geopotential of every oblate body acting on every body,
    with harmonics damped with distance (``hermes.principia``: ``qt12``, ``geopotential``),
  * during the probe flight the bodies and the probe fly together in a Taylor integrator (tol 1e-15), in the
    Principia flight physics (``FlightPhysics``): on bodies the same forces as in ``BodyCache``, on the probe
    the geopotential of every oblate body with damping as in Principia - without the harmonics that are already
    damped out at the probe-to-body distances expected. (The old flight model with undamped J2, "j2" / "departure"
    in ``NbodyResult.geopotential`` of results saved before 0.43.0, was removed.)

Derivatives for shooting are computed by central differences: additional particles with the
velocity perturbed by ±δ fly in the same integrator. Each costs about 5% of the time, whereas
heyoka's variational equations (``var_ode_sys``) for over 200 variables were about 20 times slower.

Units inside the integrator: AU and T = √(AU³/μ☉) (about 58 days). Positions and velocities then
have a similar order of magnitude, and heyoka controls the error relative to the largest state component.
Frame: barycentric equatorial ICRF, as in Principia. Integrator time: MJD2000 in the TT scale
(as in the Principia files). Hermes (and pykep) dates are in UTC, so at the boundary we convert them
with the ``utc_to_tt`` / ``tt_to_utc`` functions.

Package layout:
  constants, timescales - units, Principia names and time scales (no heyoka: cheap to import),
  physics - forces and the probe flight physics, model - the Taylor integrator (``Model``),
  stages - the flight models that change along the flight (``StageModel``, ``CruiseModel``),
  cache - body motion from 1950 (``BodyCache``), result - ``NbodyResult`` (no heyoka),
  run - ``run_nbody``, shooting / multishoot / burns - the corrections, resume - correction from the game
  state, ephemeris - planet tables for the conic model (the "principia" ephemeris source), from Principia's library
  (``BodyCache`` without it).
The reports and 3D views of the recomputation are in ``hermes.report`` (``nbody_plan``, ``nbody_scene``), the
child-process tasks of the window in ``hermes.app.tasks``.

Uses ``hermes.astro``, ``hermes.principia``, ``hermes.conic`` (the conic trajectory as the starting point),
``hermes.mission.config`` and ``hermes.report.labels`` (log messages); not the window, the application
services or the game link (the allowed imports between packages are checked by ``tests/test_architecture.py``).

The main names are also available as ``hermes.nbody.<name>``; they are imported on first use, so
``import hermes.nbody.constants`` does not load heyoka.
"""

import importlib

_EXPORTS = {
    **dict.fromkeys(['BodyCache', 'EphemerisEngine', 'default_cache_dir', 'ephemeris_info', 'ephemeris_note'], "cache"),
    **dict.fromkeys(['AU', 'DAY', 'EVENT_BODIES', 'N_PARTICLES', 'principia_name'], "constants"),
    **dict.fromkeys(['Ephemeris', 'IntegrationError', 'MINOR_MOON_MU', 'Model', 'ReducedCache', 'Reduction', 'body_states', 'model_for', 'has_body', 'merged_note', 'minor_moons', 'minor_reduction', 'mission_system'], "model"),
    **dict.fromkeys(['DEFAULT_LO_SOI', 'FlightPhysics', 'LO_FLYBY', 'NEAR_LO', 'SUN_PROBE_LO', 'default_lo', 'equations', 'far_flight', 'flight_physics', 'geopotential_acceleration', 'lowered_lo', 'near_flights', 'near_planets', 'principia_flight', 'probe_groups', 'probe_info', 'probe_lo_violations', 'probe_note', 'violation_text', 'with_min_lo'], "physics"),
    **dict.fromkeys(['Encounter', 'Maneuver', 'NbodyResult', 'RESULT_FORMAT', 'ZERO_TCM', 'flight_dv', 'rcs_limits', 'thin_track'], "result"),
    **dict.fromkeys(['burn_settings', 'check_probe_lo', 'make_result', 'reduce_for_flight', 'run_nbody'], "run"),
    **dict.fromkeys(['CRUISE_DAYS', 'CruiseModel', 'StageModel', 'cruise_reduction', 'flight_model'], "stages"),
    **dict.fromkeys(['game_epoch', 'tt_minus_utc', 'tt_to_ut', 'tt_to_utc', 'ut_to_tt', 'utc_to_tt'], "timescales"),
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)


def __dir__():
    return sorted(list(globals()) + list(_EXPORTS))
