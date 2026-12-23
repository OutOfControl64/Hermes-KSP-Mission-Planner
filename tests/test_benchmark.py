"""N-body benchmark (hermes.app.benchmark) and its Benchmark menu in the main window."""

import json
import os
import zipfile

import pytest

from hermes.app import benchmark
from hermes.process import ProcessCrashed

CASES = benchmark.CASES[:3]


def fake_process(results):
    """Stand-in for run_in_process: returns the case's entry of ``results`` (or raises it) without a child process."""
    def run(task, args=(), on_message=None, stderr_path=None, **_):
        case = args[0]
        on_message(f"computing {case.id}")
        value = results[case.id]
        if isinstance(value, ProcessCrashed):          # the native message of the crashed process
            stderr_path.write_text("LLVM ERROR: test\n", encoding="utf-8")
        if isinstance(value, Exception):
            raise value
        return dict(value)
    return run


RESULTS = {"body_table": {"compute_s": 20.0, "cpu_user_s": 19.0, "cpu_system_s": 0.5, "peak_memory_mib": 900.0},
           "short_sequential": {"compute_s": 5.0, "cpu_user_s": 5.0, "cpu_system_s": 0.1, "peak_memory_mib": 1000.0,
                                "converged": True, "total_dv_m_s": 4123.45, "maneuvers": 5},
           "short_finite_burns": ProcessCrashed("crashed")}


def test_cases_have_data():
    """Every mission case points to files bundled with the application; the estimate is the sum of the cases."""
    from hermes.mission.config import presets_dir
    for case in benchmark.CASES:
        if case.mission:
            mission = (presets_dir() / case.mission.removeprefix("preset:") if case.mission.startswith("preset:")
                       else benchmark.DATA_DIR / case.mission)
            assert mission.exists() and (benchmark.DATA_DIR / case.reference).exists()
    assert benchmark.estimate_s() == pytest.approx(sum(c.estimate_s for c in benchmark.CASES))
    assert benchmark.peak_memory_mib() > 0


def test_estimate_by_system(monkeypatch):
    """The estimates follow the operating system: Hermes.exe on Windows is slower to start each case process."""
    monkeypatch.setattr(benchmark.sys, "platform", "linux")
    linux = benchmark.estimate_s()
    monkeypatch.setattr(benchmark.sys, "platform", "win32")
    windows = benchmark.estimate_s()
    assert linux == pytest.approx(45.8) and windows == pytest.approx(53.4)


def test_run_and_save(tmp_path, monkeypatch):
    """Cases one after another, a crashed one recorded and the next one still run; results as JSON, summary and log;
    saved as a folder or a ZIP archive."""
    monkeypatch.setattr("hermes.process.run_in_process", fake_process(RESULTS))
    started, messages = [], []
    result = benchmark.run_benchmark(tmp_path / "work", CASES, on_case=lambda i, c: started.append(i),
                                     on_message=messages.append)
    assert started == [0, 1, 2]
    assert [c["status"] for c in result["cases"]] == ["ok", "ok", "crashed"]
    error = result["cases"][2]["error"]
    assert "LLVM ERROR: test" in error and "short_finite_burns_process.log" in error
    assert result["cases"][1]["total_dv_m_s"] == 4123.45 and result["cases"][1]["wall_s"] >= 0
    assert "computing short_sequential" in messages
    results_dir = tmp_path / "work" / "results"
    assert json.loads((results_dir / "benchmark.json").read_text(encoding="utf-8"))["cases"] == result["cases"]
    text = (results_dir / "benchmark.txt").read_text(encoding="utf-8")
    assert format(4123.45, ".1f") in text and "LLVM ERROR" in text and result["system"]["cpu"] in text
    assert "computing body_table" in (results_dir / "benchmark.log").read_text(encoding="utf-8")

    name = benchmark.default_name(result)
    assert name.startswith("hermes_benchmark_") and ":" not in name
    folder = benchmark.save_results(results_dir, tmp_path / "out" / name, zipped=False)
    assert sorted(p.name for p in folder.iterdir()) == ["benchmark.json", "benchmark.log", "benchmark.txt",
                                                         "short_finite_burns_process.log"]
    archive = benchmark.save_results(results_dir, tmp_path / "out" / "wyniki", zipped=True)
    assert archive.name == "wyniki.zip"
    with zipfile.ZipFile(archive) as z:
        assert "wyniki/benchmark.json" in z.namelist() and len(z.namelist()) == 4


def test_stop_between_cases(tmp_path, monkeypatch):
    import threading
    from hermes.cancel import Cancelled
    monkeypatch.setattr("hermes.process.run_in_process", fake_process(RESULTS))
    stop = threading.Event()
    with pytest.raises(Cancelled):
        benchmark.run_benchmark(tmp_path, CASES, on_case=lambda i, c: stop.set(), stop=stop)


def test_benchmark_menu(app, tmp_path, monkeypatch):
    """Benchmark menu between Settings and Help; nothing runs without confirmation; after the run the results
    are saved where the user chose (ZIP) and the work folder is removed."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QThread
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from hermes.gui import benchmark_dialog
    from hermes.gui.main_window import MainWindow
    from hermes.i18n import tr

    w = MainWindow(missions_root=tmp_path)
    titles = [a.text() for a in w.menuBar().actions()]
    i = titles.index(tr("window.benchmark_menu"))
    assert titles[i - 1] == tr("window.settings_menu") and titles[i + 1] == tr("window.help_menu")

    answers = [QMessageBox.No]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: answers.pop(0))
    w.jobs.start_benchmark()
    assert not w.tasks.busy and not answers

    monkeypatch.setattr(benchmark, "CASES", CASES)
    work = tmp_path / "tmp"
    work.mkdir()
    monkeypatch.setattr(benchmark_dialog.tempfile, "tempdir", str(work))
    monkeypatch.setattr("hermes.process.run_in_process", fake_process(RESULTS))
    target = tmp_path / "wyniki.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    shown = []

    def exec_(dialog):
        shown.append(dialog.result)
        dialog.save()
        return 1

    monkeypatch.setattr(benchmark_dialog.BenchmarkResultDialog, "exec", exec_)
    answers.append(QMessageBox.Yes)
    w.jobs.start_benchmark()
    assert w.tasks.busy and w.jobs.benchmark_dialog.isVisible()
    for _ in range(500):
        app.processEvents()
        if not w.tasks.busy:
            break
        QThread.msleep(10)
    assert not w.tasks.busy and w.jobs.benchmark_dialog is None
    assert len(shown) == 1 and len(shown[0]["cases"]) == len(CASES)
    with zipfile.ZipFile(target) as z:
        assert "wyniki/benchmark.txt" in z.namelist()
    assert str(target) in w.statusBar().currentMessage()
    assert not any(work.iterdir())                       # the work folder (body table, results) removed
    w.close()
