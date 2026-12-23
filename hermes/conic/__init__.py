"""Patched-conic MGA-1DSM model and its optimization.

  model - the trajectory model (``Mga1dsm``, a pygmo problem), fast - its objective function in numba,
  optimize - the search (seeded starts, hops, polish) in worker processes, departure / flyby - escape and flyby
  geometry in the planet frame (their texts: ``hermes.report.encounter_text``), analysis - quantities derived
  from a trajectory (resonance).

Uses ``hermes.astro`` and ``hermes.mission`` (``MissionConfig``); the "principia" ephemeris source comes from
``hermes.nbody.ephemeris`` (the allowed imports between packages are checked by ``tests/test_architecture.py``).
"""
