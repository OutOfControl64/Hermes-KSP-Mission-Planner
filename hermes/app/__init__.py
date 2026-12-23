"""Application services between the window and the computations, without Qt.

  tasks - the n-body tasks of the window, run in a child process (``hermes.process``: a native crash does not close
  the window), benchmark - the Benchmark menu.

Uses every package except the window (``hermes.gui``) (the allowed imports between packages are checked by ``tests/test_architecture.py``).
"""
