"""Arrival at the target in shooting: the arrival plane with the inclination from the settings and the capture burn
(impulsive or finite)."""

import math
from dataclasses import replace

import numpy as np

from hermes.i18n import tr
from hermes.astro import target_orbit
from hermes.astro.formulas import unit
from hermes.astro.osculating import hyperbola
from hermes.report.labels import maneuver_name
from hermes.nbody.constants import DAY
from hermes.nbody.physics import probe_oblateness
from hermes.nbody.result import Maneuver
from hermes.nbody.shooting.core import (FlightFailed, Step, maneuver_components, move, parking_control, snapshot,
                                        solve)
from hermes.nbody.shooting.finite import finite_maneuver, finite_setup, rcs_fits


NBODY_INCLINATION_TOL = 0.1   # [°] the arrival inclination reached in the n-body flight counts as the target


def choose_arrival_plane(model, snap, step, stop, on_message):
    """Arrival with a target inclination and no plane chosen yet (``Aim.branch`` 0): of the two planes with that
    inclination, the one the maneuver before the arrival reaches with the smaller Δv (impulsive estimate from
    ``snap``). Leaves ``branch`` 0 (the first plane) when neither can be reached."""
    aim = step.aim
    if aim is None or aim.kind != "arrival" or aim.inclination is None or aim.normal is not None or aim.branch:
        return
    s0 = move(model, snap, step.t, None, stop) if step.t > snap.t else snap
    control = parking_control(model, step, s0, stop=stop)
    guess = step.guess if control is None else np.array([float(np.linalg.norm(step.guess)), 0.0, 0.0])
    costs = {}
    for branch in (1, -1):
        try:
            dv, _, _, _, ok, _ = solve(model, s0, guess, replace(aim, branch=branch), True, stop, control=control)
        except FlightFailed:
            continue
        if ok:
            costs[branch] = float(np.linalg.norm(dv if control is None else control.impulse(dv)[2]))
    if not costs:
        return
    aim.branch = min(costs, key=costs.get)
    if on_message and len(costs) == 2 and abs(costs[1] - costs[-1]) > 1e-3:
        on_message(tr("nbody.arrival_plane_chosen", label=maneuver_name(step.name), i=aim.inclination,
                      dv=costs[aim.branch], other=costs[-aim.branch]))


def arrival_burn(model, aim, cfg):
    """Impulse at arrival periapsis (orbit insertion) or velocity matching."""
    r, v = model.relative(aim.body, 0)
    if cfg.target_type == "flyby":
        return None
    hyp = hyperbola(r, v, aim.mu)
    if cfg.target_type == "orbit":
        # The orbit with the target's energy in the point-mass + J2 field the probe flies in.
        v_target = target_orbit.periapsis_speed(r, aim.mu, cfg.target_e, probe_oblateness(model.system, aim.body))
        dv = (v_target - float(np.linalg.norm(v))) * unit(v)
        name = {"key": "orbit_insertion", "body": aim.key}
    else:
        dv = -hyp.vinf * unit(v)
        name = {"key": "match_velocity", "body": aim.key}
    snap = snapshot(model)
    comps = maneuver_components(model, snap.bodies, snap.r, snap.v, dv, [f"inertial:{aim.key}"])
    return Maneuver(kind="arrival", name=name, t=model.time, ref=aim.key, dv=dv, r_rel=r, v_rel=v,
                    mu_ref=aim.mu, dv_pc=None, leg=-1, miss=0.0, converged=True, components=comps)


def arrival_burn_finite(model, aim, udp, burns, snap, stop):
    """Orbit insertion with a finite burn centered on the arrival periapsis.

    Δv chosen by the secant method so that after the burn the orbit has the energy of the target orbit (semi-major
    axis rp / (1 − e)) in the point-mass + J2 field despite gravity losses. The engine is chosen from the impulse Δv; when the Δv after
    the secant iterations does not fit the RCS limits - a retry with the main engine.
    Rendezvous and flyby: as with impulses.
    """
    cfg = udp.config
    if cfg.target_type != "orbit":
        return arrival_burn(model, aim, cfg)
    r, v = model.relative(aim.body, 0)
    oblate = probe_oblateness(model.system, aim.body)
    energy_target = target_orbit.energy(aim.mu, float(np.linalg.norm(r)), cfg.target_e)
    dv_imp = float(np.linalg.norm(v)) - target_orbit.periapsis_speed(r, aim.mu, cfg.target_e, oblate)
    step = Step("arrival", {"key": "orbit_insertion", "body": aim.key}, snap.t, aim.key, None, None,
                None, -1)
    i = aim.body

    def attempt(dv, use_rcs):
        s0, ctx, _, _ = finite_setup(model, burns, step, snap, snap.t, -dv * unit(v), stop, use_rcs=use_rcs)
        comps = np.array([-dv, 0.0, 0.0])
        t_end = s0.t + ctx.burn.engine.duration(dv, s0.m) / DAY
        (r1, v1, m1, bodies), dur = ctx.burn.run(s0.t, s0.bodies, s0.r, s0.v, s0.m, comps, t_end, ctx.basis,
                                                 stop)
        ctx.last = (m1, dur)
        rb, vb = model.body_rv(bodies, i)
        rr, vv = r1 - rb, v1 - vb
        return target_orbit.orbit_energy(rr, vv, aim.mu, oblate) - energy_target, s0, ctx, comps

    def secant(use_rcs):
        # Δv at most such that 5% of the mass remains - the secant iterations must not run off to infinity.
        dv_max = (burns.rcs if use_rcs else burns.engine).ve * math.log(20.0)
        x0, x1 = dv_imp, min(dv_imp * 1.02, dv_max)
        f0 = attempt(x0, use_rcs)[0]
        for _ in range(12):
            f1, s0, ctx, comps = attempt(x1, use_rcs)
            if abs(f1) < 1e-7 * abs(energy_target) or f1 == f0:
                break
            x0, x1, f0 = x1, float(np.clip(x1 - f1 * (x1 - x0) / (f1 - f0), 0.0, dv_max)), f1
        return s0, ctx, comps

    try:
        use_rcs = rcs_fits(burns, "arrival", abs(dv_imp), snap.m)
        s0, ctx, comps = secant(use_rcs)
        if use_rcs and not rcs_fits(burns, "arrival", float(np.linalg.norm(comps)), snap.m):
            s0, ctx, comps = secant(False)
    except RuntimeError:
        return arrival_burn(model, aim, cfg)
    if ctx.engine_kind == "rcs":
        burns.rcs_used += float(np.linalg.norm(comps))
    return finite_maneuver(model, step, s0, ctx, comps, 0.0, True, abs(dv_imp), False, udp)
