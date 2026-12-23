"""Link with the game: the probe state read through kRPC (``ksp_state``) and the Talaria mod (``talaria``),
which writes Hermes plans into a Principia flight plan, and the KSP install folder (``install``).

Uses ``hermes.astro``, ``hermes.nbody`` (body motion and units) and ``hermes.report.labels`` (log messages)
(the allowed imports between packages are checked by ``tests/test_architecture.py``)."""
