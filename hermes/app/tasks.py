"""N-body computations of the window run as child-process tasks (``hermes.process``).

Each task computes and saves its results in the result folder itself and returns nothing large."""


def recalc_task(ctx, udp, traj, principia_dir, run_dir, previous=None):
    """Recomputation of a result in Principia's n-body model; saves nbody.json in run_dir."""
    from hermes.report import outputs
    from hermes.nbody.run import run_nbody
    result = run_nbody(udp, traj, principia_dir, on_message=ctx.say, stop=ctx.stop, finish=ctx.finish,
                       previous=previous, on_progress=ctx.progress)
    outputs.save_nbody(run_dir, udp, result)


def talaria_state_task(ctx, principia_dir, request):
    """Vessel state from a request of the Talaria mod (ksp_state.MeasuredState): the body comparison uses a heyoka
    model, hence the child process."""
    from hermes.principia import config as principia_cfg
    from hermes.game.talaria import measured_from_request
    system = principia_cfg.load_system(principia_dir)
    return measured_from_request(request, system, on_message=ctx.say, stop=ctx.stop)


def resume_task(ctx, udp, traj, measured, previous, delay_h, principia_dir, sync_bodies, run_dir, next_only=False):
    """Recomputation of the rest of the mission (next_only: only the next maneuver) from the state measured in the
    game; saves the correction in run_dir and returns the path of its .json file. It continues the plan being flown
    (``nbody_store.plan_base``: a correction of the whole plan gives its targets), and a correction of only the next
    maneuver keeps the rest of that plan (``plan_rest``)."""
    from hermes.mission import nbody_store, run_store
    from hermes.report.labels import plan_base_text
    from hermes.nbody.resume import resume_nbody
    from hermes.nbody.result import plan_rest
    from hermes.i18n import tr
    name, base = nbody_store.plan_base(run_dir, measured.t)
    correction = (name, base) if base is not None and name != run_store.NBODY_FILES["data"] else None
    result = resume_nbody(udp, traj, measured, previous, delay_h, principia_dir, on_message=ctx.say,
                          stop=ctx.stop, sync_bodies=sync_bodies, finish=ctx.finish, next_only=next_only,
                          base=correction)
    if next_only and base is not None:
        result.rest_maneuvers, result.rest_encounters = plan_rest(result, base)
        result.resumed_from["plan_base"] = name
        if result.rest_maneuvers:
            ctx.say(tr("nbody.plan_rest_kept", n=len(result.rest_maneuvers), base=plan_base_text(name)))
    return nbody_store.write_correction(run_dir, result)


def krpc_task(ctx, principia_dir, host, rpc_port, stream_port, fix_velocity):
    """Vessel state read from the game over kRPC and calibrated to ICRF (ksp_state.MeasuredState); the body
    states for the calibration come from a heyoka model, hence the child process."""
    from hermes.principia import config as principia_cfg
    from hermes.game.ksp_state import read_krpc
    system = principia_cfg.load_system(principia_dir)
    return read_krpc(system, host, rpc_port, stream_port, on_message=ctx.say, stop=ctx.stop,
                     fix_velocity=fix_velocity)


def body_table_task(ctx, principia_dir, t_end, cache_dir):
    """Solar System body motion as in Principia from 1950 up to t_end [MJD2000 TT], computed into the n-body cache
    (first start of the window); returns the time up to which it is stored [MJD2000 TT]."""
    from hermes.principia import config as principia_cfg
    from hermes.nbody.cache import precompute
    system = principia_cfg.load_system(principia_dir)
    return precompute(system, t_end, cache_dir, on_message=ctx.say, on_progress=ctx.progress, stop=ctx.stop)
