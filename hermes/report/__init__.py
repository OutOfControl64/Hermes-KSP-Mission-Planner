"""Everything Hermes shows, without Qt: texts, mission plans, the HTML report, plots and 3D scenes.

  plan, nbody_plan - the mission plan as data (conic model, n-body recomputation), with reference frames,
  nbody_events - the events and groups of the n-body reports,
  html_report - its HTML rendering, labels - texts built from the stored results,
  encounter_text - texts of the escape, flyby and arrival panels and plot boxes,
  frame_text - reference frame names and heliocentric orbits as texts,
  scene3d, nbody_scene - 3D scenes drawn by the window (OpenGL) and by plots (matplotlib PNG files),
  palette - colour themes, outputs - saving a result together with the files rendered from it.

The window (``hermes.gui``) displays these; the computation packages do not import this one, except
``labels`` for their log messages. It uses the computation packages and the measured game state
(``hermes.game.ksp_state``) (the allowed imports between packages are checked by ``tests/test_architecture.py``).
"""
