"""Principia's Real Solar System: its configuration files and the algorithms ported from Principia.

  config - bodies, initial state and numerics from the Principia files (``load_system``) and the body each
    body orbits (``parents``),
  geopotential - geopotential with the harmonics damped with distance, as in Principia,
  qt12, qt12_fast - Principia's body-motion integrator (Quinlan-Tremaine order 12) and its numba kernels.

The n-body model (``hermes.nbody``) builds on these; this package does not import it, except for its units
(``hermes.nbody.constants``). It also uses the small formulas of ``hermes.astro.formulas`` and finds the mod files in
the KSP folder (``hermes.game.install``) (the allowed imports between packages are checked by
``tests/test_architecture.py``).
"""
