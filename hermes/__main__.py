"""Application entry point: ``python -m hermes`` or Hermes.exe.

``Hermes.exe --self-test PLIK`` checks without a window that the whole
computation chain works (pykep, CSPICE, DE440, the search worker processes, saving results) and writes
a report to FILE. Useful for diagnosing the packaged build.
"""

import multiprocessing
import sys


def self_test(out_path):
    import tempfile
    import time
    import traceback
    from pathlib import Path

    lines = []
    try:
        import os

        from hermes.report import outputs
        from hermes.app.benchmark import peak_memory_mib
        from hermes.mission.config import MissionConfig, OptimizerSettings, presets_dir
        from hermes.conic.model import Mga1dsm
        from hermes.conic.optimize import optimize
        from hermes.i18n import tr

        from hermes import __version__
        lines.append(f"Hermes {__version__}")
        lines.append(f"frozen: {getattr(sys, 'frozen', False)}")
        lines.append(f"CSPICE_SHARED_LIB: {os.environ.get('CSPICE_SHARED_LIB')}")
        lines.append(f"OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS')}")
        from hermes.conic import model
        lines.append(tr("cli.numba_conic_objective_function_status",
                        status=model.CONIC_FAST_ERROR or tr("cli.yes"), cache=os.environ.get('NUMBA_CACHE_DIR')))
        if model.CONIC_FAST_ERROR:          # numba is required: without it the optimization is many times slower
            raise RuntimeError(tr("cli.numba_required", error=model.CONIC_FAST_ERROR))
        cfg = MissionConfig.load(presets_dir() / "05_maven_2013.json")  # DE440
        udp = Mga1dsm(cfg)
        t = time.perf_counter()
        udp.fitness(udp.get_bounds()[0])
        lines.append(tr("cli.first_objective_function_call",
                        s=time.perf_counter() - t, fast=tr("cli.yes") if udp._fast else tr("cli.no")))
        # Same number of islands as a normal run (core count): catches memory problems
        # that do not show up with only a few processes.
        settings = OptimizerSettings(islands=0, pop=10, gen=30, rounds=1)
        t = time.perf_counter()
        x = optimize(udp, settings)
        lines.append(tr("cli.optimization_n_islands_s_s", n=settings.resolved_islands(),
                        s=time.perf_counter() - t, dv=udp.fitness(x)[0]))
        lines.append(tr("cli.peak_memory_main_process_mb", mb=peak_memory_mib()))
        run_dir = outputs.save_run(Path(tempfile.mkdtemp()), udp, x, command="--self-test")
        lines.append(tr("cli.saved_files_files", files=sorted(p.name for p in run_dir.iterdir())))
        lines.append("SELF-TEST OK")
    except Exception:
        lines.append(traceback.format_exc())
        lines.append(tr("cli.self_test_failed"))
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    # Must come first: in the packaged app the search worker processes are copies of Hermes.exe.
    multiprocessing.freeze_support()

    if "--self-test" in sys.argv:
        i = sys.argv.index("--self-test")
        self_test(sys.argv[i + 1] if i + 1 < len(sys.argv) else "hermes_self_test.txt")
        return

    # Work folder chosen at the first start, before anything writes to it (crash log, numba cache, missions).
    from hermes import runtime_env
    from hermes.game import install
    from hermes.gui.settings import WORK_DIR, saved_radii_source, settings, start_ksp_dir
    work_dir = settings().value(WORK_DIR)
    if work_dir:
        runtime_env.set_home(work_dir)

    # After freeze_support: the search worker processes must not overwrite the window's log.
    from hermes import crash_log
    crash_log.enable()

    install.set_ksp_dir(start_ksp_dir())
    install.set_radii_source(saved_radii_source())

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    # Language and colour theme before the first dialog or window is built (it sets its texts and colours then).
    from hermes import i18n
    # First run (no saved choice): English; the language is changed from the Language menu.
    lang = str(settings().value("language") or "en")
    i18n.set_language(lang if lang in i18n.SELECTABLE else "en")
    from hermes.report import palette
    palette.set_theme(str(settings().value("theme") or "dark"))

    from hermes.gui.theme import ICONS, apply_theme

    from hermes.gui import gl3d
    gl3d.configure()   # OpenGL format for the 3D views: before QApplication is created

    crash_log.install_qt_handler()
    app = QApplication(sys.argv)
    crash_log.write(f"3D: {'OpenGL' if gl3d.use_gl() else 'matplotlib'} ({gl3d.gl_status()[1]})")
    app.setApplicationName("Hermes")
    app.setWindowIcon(QIcon(f"{ICONS}/hermes.ico"))
    apply_theme(app)
    from hermes.gui import wheel_guard
    wheel_guard.install(app)
    body_table = None if work_dir else first_run()
    # The main window imports the computation modules (numba reads its cache folder then): after the work folder.
    from hermes.gui.main_window import MainWindow
    window = MainWindow.current = MainWindow()
    window.show()
    # Before any computation: whether to use an installed Principia version not checked with Hermes.
    from hermes.gui import principia_version
    principia_version.check(window)
    if body_table is not None:
        window.jobs.start_body_table(*body_table)
    # Last: a request of the Talaria mod that already waits starts a computation, which needs the choice above and would
    # keep the body motion from starting (it waits for the body motion instead).
    window.corrections.start_link()
    del window      # another one may take its place (MainWindow.current)
    sys.exit(app.exec())


def first_run():
    """First start (no work folder in the settings): the work folder, the KSP folder and the body motion of the
    Principia model.
    Returns (end, stored so far, estimated time [s]) of the motion to compute now, or None. Cancelling the dialog
    keeps the default folder for this session and asks again at the next start."""
    from hermes import runtime_env
    from hermes.gui.first_run import FirstRunDialog
    from hermes.nbody.cache import body_table_s
    from hermes.game import install
    from hermes.gui.settings import WORK_DIR, apply_ksp_dir, settings
    dialog = FirstRunDialog(ksp_dir=install.ksp_dir())
    if dialog.exec() != FirstRunDialog.Accepted:
        return None
    work_dir = dialog.work_dir().resolve()
    runtime_env.set_home(work_dir)
    settings().setValue(WORK_DIR, str(work_dir))
    if dialog.ksp_dir() is not None:
        apply_ksp_dir(dialog.ksp_dir())
    t_end = dialog.compute_until()
    if t_end is None:
        return None
    t_start, _ = dialog.span()
    return t_end, t_start, body_table_s(t_end - t_start)


if __name__ == "__main__":
    main()
