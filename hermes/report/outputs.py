"""Saving results together with the files rendered from them: the PNG charts.

``mission.run_store`` and ``mission.nbody_store`` read and write the data files (result.json, nbody.json,
correction_*.json); the functions here write the data through them and add the charts. The reports are not saved as files: the window renders
them from the data (``html_report.render_html``).
"""

from pathlib import Path

from hermes.mission import mission_store, nbody_store, run_store


def save_run(mission_dir, udp, x, loaded_from=None, command=None, variant=None):
    """Saves the full set of results in a new folder and marks it as the variant's latest result
    (variant=None: the mission's current variant in the folder, or the first one if there is no mission yet)."""
    variant = variant or mission_store.current_variant(mission_dir) or "v1"
    run_dir = run_store.new_run_dir(mission_dir, udp, loaded=loaded_from is not None)
    traj = udp.trajectory(x)
    run_store.write_result(run_dir, udp, x, traj, loaded_from, command, variant)
    render_run(run_dir, udp, traj)
    run_store.mark_latest(run_dir, variant, udp.config)
    return run_dir


def render_run(run_dir, udp, traj):
    """Charts of a conic result in the run folder."""
    from hermes.report import plots

    paths = {key: Path(run_dir) / name for key, name in run_store.RUN_FILES.items()}
    plots.plot_overview(udp, traj, paths["trajectory"])
    plots.plot_legs(udp, traj, paths["legs"])
    plots.plot_departure(udp, traj, paths["departure"])
    plots.plot_flybys(udp, traj, run_dir)


def save_nbody(run_dir, udp, result):
    """Saves the N-body recomputation in the run folder (overwrites the previous one) and keeps the N-body
    settings used in the run's result."""
    nbody_store.write_nbody(run_dir, result)
    run_store.keep_nbody_settings(run_dir, udp.config)
