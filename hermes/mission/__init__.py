"""A mission as the user defines and keeps it.

  config - ``MissionConfig``: the problem definition (bodies, dates, limits, optimizer settings), presets,
  mission_store - the mission file: variants,
  run_store - the run folders: results, logs and progress,
  nbody_store - the n-body recomputation of a run and its corrections,
  session - the open mission and its variants without Qt (the main window is a view over it).

Uses ``hermes.astro``; run_store and nbody_store also read the saved conic and n-body results (``hermes.conic``,
``hermes.nbody``) (the allowed imports between packages are checked by ``tests/test_architecture.py``).
"""
