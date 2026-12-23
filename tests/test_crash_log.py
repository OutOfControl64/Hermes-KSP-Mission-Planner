"""Crash log (hermes.crash_log): Python and native stderr, faulthandler, Qt messages."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(code):
    """Separate process: the log redirects stderr and ends the process via abort()."""
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, timeout=120)


def test_crash_log_captures_stderr_and_abort(tmp_path):
    log = tmp_path / "hermes_crash.log"
    log.write_text("poprzedni\n", encoding="utf-8")
    _run(f"""
        import os, sys, faulthandler
        from hermes import crash_log
        crash_log.enable({str(log)!r})
        print("python-stderr", file=sys.stderr)
        os.write(2, b"native-stderr\\n")
        faulthandler._sigabrt()
    """)
    text = log.read_text(encoding="utf-8")
    assert "=== Hermes" in text
    assert "python-stderr" in text
    assert "native-stderr" in text
    assert "Fatal Python error" in text and "most recent call first" in text
    assert (tmp_path / "hermes_crash.prev.log").read_text(encoding="utf-8") == "poprzedni\n"


def test_crash_log_qt_messages(tmp_path):
    log = tmp_path / "hermes_crash.log"
    result = _run(f"""
        from hermes import crash_log
        crash_log.enable({str(log)!r})
        crash_log.install_qt_handler()
        from PySide6.QtCore import qWarning
        qWarning("qt-warning-test")
    """)
    assert result.returncode == 0, result.stderr
    assert "[Qt warning] qt-warning-test" in log.read_text(encoding="utf-8")


def test_crash_log_goes_on_in_another_folder(tmp_path):
    """``move_to``: Python, native and Qt messages and a crash go to the log in the new folder, after what it already
    holds; a folder where the log cannot be opened keeps the previous one in use."""
    old, new = tmp_path / "old", tmp_path / "new"
    new.mkdir()
    log, moved = old / "hermes_crash.log", new / "hermes_crash.log"
    moved.write_text("earlier\n", encoding="utf-8")
    result = _run(f"""
        import os, sys, faulthandler
        from hermes import crash_log
        crash_log.enable({str(log)!r})
        crash_log.install_qt_handler()
        try:
            crash_log.move_to({str(tmp_path / "missing")!r})
        except OSError:
            print("refused", file=sys.stderr)
        os.write(2, b"native-old\\n")
        previous = sys.stderr
        crash_log.move_to({str(new)!r})
        assert previous.closed and crash_log._file is sys.stderr
        print("python-new", file=sys.stderr)
        os.write(2, b"native-new\\n")
        from PySide6.QtCore import qWarning
        qWarning("qt-new")
        faulthandler._sigabrt()
    """)
    assert result.returncode != 0 and not result.stderr
    before, after = log.read_text(encoding="utf-8"), moved.read_text(encoding="utf-8")
    assert "refused" in before and "native-old" in before and str(moved) in before and "new\n" not in before
    assert after.startswith("earlier\n=== Hermes") and str(log) in after
    assert all(text in after for text in ("python-new", "native-new", "[Qt warning] qt-new", "Fatal Python error"))


def test_crash_log_starts_in_another_folder(tmp_path):
    """The packaged app whose log could not be opened at the start: ``move_to`` opens one in the new folder, with the Qt
    messages, or raises OSError; run from a console it does nothing."""
    blocked, new = tmp_path / "blocked", tmp_path / "new"
    blocked.write_text("a file, not a folder", encoding="utf-8")
    new.mkdir()
    log = new / "hermes_crash.log"
    result = _run(f"""
        import sys
        from hermes import crash_log
        from PySide6.QtCore import qWarning
        crash_log.move_to({str(new)!r})
        assert crash_log._file is None
        sys.frozen = True
        assert crash_log.enable({str(blocked / "hermes_crash.log")!r}) is None
        crash_log.install_qt_handler()
        try:
            crash_log.move_to({str(tmp_path / "missing")!r})
        except OSError:
            print("refused")
        assert crash_log._file is None
        crash_log.move_to({str(new)!r})
        print("python-new", file=sys.stderr)
        qWarning("qt-new")
    """)
    assert result.returncode == 0 and result.stdout.split() == ["refused"], result.stderr
    text = log.read_text(encoding="utf-8")
    assert text.startswith("=== Hermes") and "python-new" in text and "[Qt warning] qt-new" in text
