"""The orbit around the Sun after the last flyby (target "sun_orbit") in shooting.

The last flyby is aimed by its B-plane like the others (``targets.build_steps``). From its periapsis the probe flies
on past the planet's sphere of influence (``final_delay``), where its osculating orbit around the Sun is the one it
is left on. When that orbit misses the target perihelion or inclination, the probe flies on to the next aphelion
and burns there what ``astro.final_orbit.apoapsis_burn`` gives for the orbit at that point (the burn the conic model
charges, not corrected further, like the orbit insertion of an "orbit" target). Then it flies to the first
perihelion, whose state ``Flight.final_orbit`` keeps for the report."""

import math

import numpy as np

from hermes.astro.final_orbit import apoapsis_burn, time_to_apsis
from hermes.astro.formulas import hyperbola_time, soi_radius
from hermes.nbody.constants import DAY
from hermes.nbody.result import Maneuver
from hermes.nbody.shooting.core import Snapshot, Step, maneuver_components, move
from hermes.nbody.shooting.finite import finite_maneuver, finite_setup, rcs_fits

FINAL_BURN_MIN = 0.05      # [m/s] a smaller burn after the last flyby is not made (0.0 in the report)
FINAL_DAYS = 3.0           # [d] the orbit after the last flyby is read at least this long after its periapsis
APSIS_ITER = 6             # Newton steps on r·v = 0 to an apsis relative to the Sun
APSIS_TOL = 1e-3           # [s] a step this small ends them
FINITE_ITER = 5            # finite burn at aphelion: at most this many burns with corrected components


def final_delay(mu, vinf, rp, distance, mu_sun):
    """Time from the last flyby's periapsis to where the orbit around the Sun is read [d]: the probe at twice the
    planet's sphere of influence (``distance`` from the Sun [m]) on its hyperbola (v∞, rp [m]), at least
    FINAL_DAYS."""
    r = 2.0 * soi_radius(distance, mu, mu_sun)
    if not vinf > 0 or rp >= r:
        return FINAL_DAYS
    return max(FINAL_DAYS, hyperbola_time(mu / vinf**2, 1.0 + rp * vinf**2 / mu, mu, r) / DAY)


def sun_state(model, snap):
    """Probe position and velocity relative to the Sun (barycentric ICRF axes) [m, m/s]."""
    rb, vb = model.body_rv(snap.bodies, 0)
    return snap.r - rb, snap.v - vb


def to_apsis(model, snap, apo, track=None, stop=None):
    """The probe's next aphelion (apo=True) or perihelion after ``snap``: the Kepler estimate of the time, then Newton
    on r·v relative to the Sun with its two-body rate v² − μ/r. None when the osculating orbit has no such apsis
    ahead (unbound)."""
    mu = model.system.bodies[0].mu
    dt = time_to_apsis(*sun_state(model, snap), mu, apo)
    if dt is None:
        return None
    s = move(model, snap, snap.t + dt / DAY, track, stop)
    for _ in range(APSIS_ITER):
        r, v = sun_state(model, s)
        rate = float(v @ v) - mu / float(np.linalg.norm(r))
        if rate == 0.0:
            break
        tau = -float(r @ v) / rate
        if not math.isfinite(tau) or abs(tau) < APSIS_TOL:
            break
        s = move(model, s, s.t + tau / DAY, track, stop)
    if track is not None:
        track[:] = [p for p in track if p[0] <= s.t]
    return s


def target_burn(model, snap, cfg):
    """``apoapsis_burn`` of the probe's osculating orbit around the Sun at ``snap``: the Sun's μ and pole from the
    Principia file."""
    sun = model.system.bodies[0]
    return apoapsis_burn(*sun_state(model, snap), sun.mu, cfg.target_perihelion, sun.pole, cfg.target_sun_inclination)


def fly_final(model, snap, aim, udp, burns=None, track=None, stop=None):
    """From the last flyby's periapsis (``snap``, the arrival target ``aim``): the burn at the next aphelion if the
    orbit misses the target (Maneuver of kind "arrival" relative to the Sun, finite with ``burns``) and the first
    perihelion after it. Returns (maneuver or None, final orbit {"t" [MJD2000 TT], "r", "v" relative to the Sun
    (ICRF) [m, m/s], "perihelion": whether the state is at the perihelion (otherwise past the sphere of influence:
    the orbit is unbound), "t_read", "r_read", "v_read": where the orbit was read past the sphere of influence, before
    the burn (the "final" node of multiple shooting)})."""
    cfg = udp.config
    sun = model.system.bodies[0]
    r_pl, v_pl = model.body_rv(snap.bodies, aim.body)
    rel_v = snap.v - v_pl
    vinf = math.sqrt(max(float(rel_v @ rel_v) - 2.0 * aim.mu / float(np.linalg.norm(snap.r - r_pl)), 0.0))
    rb, _ = model.body_rv(snap.bodies, 0)
    t_read = snap.t + final_delay(aim.mu, vinf, float(np.linalg.norm(snap.r - r_pl)),
                                  float(np.linalg.norm(r_pl - rb)), sun.mu)
    s = move(model, snap, t_read, track, stop)
    read = sun_state(model, s)
    maneuver = None
    burn = target_burn(model, s, cfg)
    if burn.bound and burn.dv >= FINAL_BURN_MIN:
        s = to_apsis(model, s, True, track, stop)
        burn = target_burn(model, s, cfg)
        maneuver, s = _burn(model, s, burn.dv_vec, udp, burns, stop)
    end = to_apsis(model, s, False, track, stop)
    perihelion = end is not None
    end = end if perihelion else s
    r, v = sun_state(model, end)
    return maneuver, {"t": float(end.t), "r": r.tolist(), "v": v.tolist(), "perihelion": perihelion,
                      "t_read": float(t_read), "r_read": read[0].tolist(), "v_read": read[1].tolist()}


def _burn(model, s, dv, udp, burns, stop):
    """The burn ``dv`` [m/s] (ICRF) at the state ``s``: (Maneuver, state after it). Finite with ``burns``: centred on
    s.t, its Frenet components then corrected (the start kept) by the burn still missing after it
    (``target_burn`` of the orbit after the burn), at most FINITE_ITER times while that decreases - a long burn with
    constant components turns the plane differently than the impulse (a 3.9 km/s test burn of 346 s left 0.13° of
    inclination and 62 m/s)."""
    name = {"key": "aphelion_burn"}
    r, v = sun_state(model, s)
    size = float(np.linalg.norm(dv))
    if burns is None:
        comps = maneuver_components(model, s.bodies, s.r, s.v, dv, ["helio"])
        m = Maneuver(kind="arrival", name=name, t=s.t, ref="sun", dv=np.asarray(dv, dtype=float), r_rel=r, v_rel=v,
                     mu_ref=model.system.bodies[0].mu, dv_pc=None, leg=-1, miss=0.0, converged=True,
                     components=comps)
        return m, Snapshot(s.t, s.bodies, s.r, s.v + dv, s.m)
    step = Step("arrival", name, s.t, "sun", np.asarray(dv, dtype=float), None, None, -1)
    use_rcs = rcs_fits(burns, "arrival", size, s.m)
    s0, ctx, comps, stage = finite_setup(model, burns, step, s, s.t, np.asarray(dv, dtype=float), stop,
                                         use_rcs=use_rcs)
    best = None
    for _ in range(FINITE_ITER):
        burned = ctx.burn.run(s0.t, s0.bodies, s0.r, s0.v, s0.m, comps,
                              s0.t + ctx.burn.engine.duration(float(np.linalg.norm(comps)), s0.m) / DAY, ctx.basis,
                              stop)
        (r1, v1, m1, bodies), dur = burned
        after = Snapshot(s0.t + dur / DAY, bodies, r1, v1, m1)
        rest = target_burn(model, after, udp.config)
        if best is not None and not rest.dv < best[0]:
            break
        best = (rest.dv, comps, (m1, dur), after)
        if not rest.bound or rest.dv < FINAL_BURN_MIN:
            break
        t, n, b = ctx.basis
        comps = comps + np.array([rest.dv_vec @ t, rest.dv_vec @ n, rest.dv_vec @ b])
    _, comps, ctx.last, after = best
    if ctx.engine_kind == "rcs":
        burns.rcs_used += float(np.linalg.norm(comps))
    return finite_maneuver(model, step, s0, ctx, comps, 0.0, True, size, stage, udp), after
