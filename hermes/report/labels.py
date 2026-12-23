"""Texts built from data stored in the results (nbody.json, correction_*.json).

The result files contain only numbers, body keys and short English codes; sentences are built here,
at display time, in the application language.

A maneuver name is a dict, e.g. ``{"key": "dsm", "n": 1, "leg": 2, "from": "venus", "to": "venus"}``:

* ``escape`` (body) - escape burn,
* ``pe_burn`` (n, body) - burn at the Pe of flyby n,
* ``tcm`` (n, body) - TCM correction after flyby n,
* ``tcm_now`` (target) - correction from the current state (recomputation from the game state); target as in
  ``tcm_target`` (missing in files of versions before 0.23.0),
* ``dsm`` (n, leg, from, to) - DSM n on leg (1-based),
* ``orbit_insertion`` (body), ``match_velocity`` (body) - maneuver at the target,
* ``aphelion_burn`` - burn at the aphelion after the last flyby (target "sun_orbit"),

and ``"rcs": true`` marks a maneuver performed with RCS thrusters.
"""

from hermes.i18n.fmt import fmt_runtime
from hermes.i18n import tr


def _body(key):
    from hermes.astro.bodies import body_name
    return body_name(key)


def maneuver_name(name, short=False, route=True):
    """Maneuver name in the application language; short - without the parenthesized part (e.g. "DSM 1"); route=False - a
    DSM without the bodies of its leg ("DSM 1 (leg 2)")."""
    key = name["key"]
    if key == "escape":
        text = tr("label.escape_burn_body", body=_body(name["body"]))
    elif key == "pe_burn":
        text = tr("label.burn_pe_flyby_n_body", n=name["n"], body=_body(name["body"]))
    elif key == "tcm":
        text = tr("label.tcm_after_flyby_n_body", n=name["n"], body=_body(name["body"]))
    elif key == "tcm_now":
        text = _tcm_now(name.get("target"))
    elif key == "dsm" and not route:
        text = tr("label.dsm_k_leg_i", k=name["n"], i=name["leg"])
    elif key == "dsm":
        text = tr("common.dsm_k_leg_i_route", k=name["n"], i=name["leg"],
                  route=f"{_body(name['from'])} → {_body(name['to'])}")
    elif key == "orbit_insertion":
        text = tr("label.orbit_insertion_body", body=_body(name["body"]))
    elif key == "match_velocity":
        text = tr("label.velocity_matching_target_body_vinf", body=_body(name["body"]))
    elif key == "aphelion_burn":
        text = tr("label.aphelion_burn")
    else:
        raise ValueError(f"unknown maneuver name: {name!r}")
    if short:
        return text.split(" (")[0]
    return text + " (RCS)" if name.get("rcs") else text


def _tcm_now(target):
    if not target:
        return tr("label.tcm_from_game_state")
    if target["kind"] == "flyby":
        return tr("label.tcm_to_flyby_n_body", n=target["n"], body=_body(target["body"]))
    if target["kind"] == "dsm":
        return tr("label.tcm_to_dsm_point_leg", leg=target["leg"])
    return tr("label.tcm_to_arrival_body", body=_body(target["body"]))


def tcm_target(aim, leg):
    """Target of a correction from the current state for its name: ``{"kind": "flyby", "n", "body"}``,
    ``{"kind": "arrival", "body"}`` or ``{"kind": "dsm", "leg"}`` (the DSM point of leg ``leg``, 1-based), from
    the shooting target (shooting.Aim) of the maneuver it continues and its leg (0-based, shooting.Step.leg)."""
    if aim.kind == "position":
        return {"kind": "dsm", "leg": leg + 1}
    if aim.number:
        return {"kind": "flyby", "n": aim.number, "body": aim.key}
    return {"kind": "arrival", "body": aim.key}


def plan_base_text(name):
    """Plan the rest of a correction of only the next maneuver comes from (file name in the result folder):
    the n-body recomputation or a correction of the whole plan."""
    from hermes.mission import nbody_store, run_store
    if name == run_store.NBODY_FILES["data"]:
        return tr("common.n_body_recalculation")
    return tr("label.correction_date", date=nbody_store.correction_name(name)[0])


NO_VALUE = "—"      # in place of a value an unreadable file does not give


def correction_maneuver(entry, route=False):
    """Name of the first maneuver of a saved correction (nbody_store.CorrectionEntry), NO_VALUE when its file does not
    give it; route: with the bodies of a DSM's leg."""
    try:
        return maneuver_name(entry.maneuver, route=route)
    except (KeyError, TypeError, ValueError):
        return NO_VALUE


def correction_text(entry):
    """A saved correction (nbody_store.CorrectionEntry) by its number in the Corrections list and its first
    maneuver."""
    return tr("label.correction_number_maneuver", n=entry.number, maneuver=correction_maneuver(entry))


def optimization_message(message):
    """End-of-multiple-shooting message from a code (``{"code": ..., fields}``)."""
    if not message:
        return ""
    code = message["code"]
    if code == "converged_no_gain":
        return tr("label.converged_model_sees_no_further")
    if code == "converged_zero_dv":
        return tr("label.converged_zero_dv")
    if code == "converged_gain_below":          # results before 0.37.1: the window counted iterations
        return tr("label.converged_gain_below_dv_m", n=message["n"],
                  dv=message["dv"])
    if code == "converged_gain_below_steps":
        return tr("label.converged_gain_below_steps", n=message["n"], dv=message["dv"])
    if code == "rejected_steps":
        return tr("label.rejected_steps", n=message["n"])
    if code == "step_too_small":
        return tr("label.step_too_small")
    if code == "no_step":
        return tr("label.no_step", n=message["n"])
    if code == "stopped":
        return tr("label.interrupted_best_point_so_far")
    if code == "iteration_limit":   # i18n: ok (code)
        return tr("label.iteration_limit")
    raise ValueError(f"unknown optimization message: {message!r}")


def target_text(target):
    """Check target without a correction: ``{"kind": "flyby", "n", "body"}``, ``{"kind": "arrival", "body"}``
    or ``{"kind": "first_maneuver"}``."""
    kind = target["kind"]
    if kind == "flyby":
        return tr("common.flyby_n_body_2", n=target["n"], body=_body(target["body"]))
    if kind == "arrival":
        return tr("common.arrival_body", body=_body(target["body"]))
    return tr("label.target_first_manoeuvre")


def source_text(source):
    """Source of the state measured in the game: ``"krpc"``, ``"principia"`` (Talaria mod) or ``"manual"``."""
    if source == "principia":
        return tr("label.principia_talaria")
    return "kRPC" if source == "krpc" else tr("label.manual")


def progress_line(p):
    """Optimization log line for progress ``p`` (optimize.Progress) or None - the same in the window
    and in the saved optimize.log: one line at the end of each phase (search, growth, hops, polishing)."""
    if not p.phase_finished:
        return None
    kw = {"dv": p.best_dv / 1000, "step": fmt_runtime(p.phase_elapsed), "time": fmt_runtime(p.elapsed)}
    change = None if p.prev_best_dv is None else (p.best_dv - p.prev_best_dv) / 1000
    if p.phase == "search":
        return tr("view.log_search", done=p.done, total=p.total, **kw)
    if p.phase == "growth":
        if p.done < p.total and not p.stopped:     # no prefix left at the next leg
            return tr("view.log_growth_empty", leg=p.done + 1, total=p.total, **kw)
        return tr("view.log_growth", done=p.done, total=p.total, change=change, **kw)
    if p.phase == "hops":
        return tr("view.log_hops", done=p.done, total=p.total, change=change, **kw)
    if p.phase == "end":
        return tr("view.log_polishing", change=change, **kw)
    return None
