"""Export of an n-body result or correction to Talaria, the KSP mod that writes it into a Principia flight plan.

Hermes writes plan.json into the folder shared with the mod (``link_dir``: GameData/Talaria/PluginData/link in the KSP
folder); the mod reads it in the game and adds the maneuvers to a new
flight plan of the active vessel. The format ("talaria.plan", version 1) is described in docs/plan_json.md of
the Talaria repository (not public yet):

- times are game times: TT seconds since the game epoch (the mod does not know game_epoch),
- bodies are named as in the Principia files ("Sun", "Venus"),
- each maneuver carries its first (recommended) Frenet frame: "helio" and "inertial:<key>" -> Principia's
  body-centred non-rotating frame, "sunorbit:<key>" -> body-centred body-direction frame (planet, Sun),
- finite burns carry their start, thrust, Isp and engine ("main", "rcs" or "stage": the mod marks RCS burns
  with Principia's "Active RCS", the others with "Active Engines"); impulses are turned by the mod into
  Principia's "Instant Impulse" burns, whatever the vessel's engines are.

The file is replaced atomically (temporary file + os.replace), so the mod never reads half of it.

The mod also writes requests to the same folder (request_<id>.json, "talaria.request" v1, docs/request_json.md of
the Talaria repository): the vessel state and all body states read from Principia, in ICRS axes and game time.
``measured_from_request`` turns one into the state for a correction (as a kRPC reading, without calibration).
Newer mods also give the vessel's engines and RCS (vessel.engines, vessel.rcs: thrust_n, isp_s, as Principia's burn
editor computes them); the Flight panel copies them with the mass into the mission form.
A "tcm" request may set tcm.scope ("all" when missing, or "next": only the next maneuver, as "Next manoeuvre only");
the result's summary.scope tells the mod which one was computed.

Each maneuver has an "origin": "recomputed" (computed from the measured state by this correction) or "plan" (from
the n-body recomputation, or the rest of the plan after a correction of only the next maneuver - not recomputed,
it may need a recomputation after the corrected burn). With such a rest the plan names its source in "plan_base"
and the result's summary gives "plan_rest" (number of these maneuvers); "first_name" is the name of the first one.

Hermes can also ask the mod for the current state ("Load from Talaria"): it writes query_<id>.json ("hermes.query" v1,
kind "state"); the mod, while the flight scene is open, answers with request_<id>.json of kind "state" under the
same id, or with reply_<id>.json ("talaria.reply" v1) carrying an error. Hermes removes the query when it gives up
waiting, so a late mod does not answer it. Mods that do not know queries leave them unanswered.
"""

import contextlib
import dataclasses
import json
import math
import os
import time
from datetime import datetime, timezone

import numpy as np

from hermes.report.labels import maneuver_name
from hermes.nbody.constants import DAY, principia_name
from hermes.i18n import tr

FORMAT = "talaria.plan"
FORMAT_VERSION = 1
PLAN_FILE = "plan.json"
REQUEST_FORMAT = "talaria.request"
REQUEST_VERSION = 1
REQUEST_PREFIX = "request_"
# Scope of a "tcm" request (tcm.scope) and of its result (summary.scope): the whole plan or the next maneuver only.
SCOPE_ALL = "all"
SCOPE_NEXT = "next"
STATUS_FORMAT = "talaria.status"
STATUS_VERSION = 1
QUERY_FORMAT = "hermes.query"
QUERY_VERSION = 1
QUERY_PREFIX = "query_"
REPLY_FORMAT = "talaria.reply"
REPLY_VERSION = 1
REPLY_PREFIX = "reply_"
# How long Hermes waits for the mod to answer a state query [s] (the mod looks for queries every second).
QUERY_TIMEOUT_S = 15.0
# Requests older than this are left without an answer (e.g. written while Hermes was closed) [s].
REQUEST_MAX_AGE_S = 600.0
# Largest rotation between the request axes and ICRS fitted from the body directions (Hermes model vs game) [″]:
# the Hermes ephemeris agrees with Principia to ~1e-7″, a wrong axis conversion in the mod gives degrees.
ICRS_AXES_MAX_ARCSEC = 1.0


# Origin of a maneuver in the plan ("origin"): computed by the correction, or taken from the plan unchanged.
ORIGIN_RECOMPUTED = "recomputed"
ORIGIN_PLAN = "plan"


class ExportError(ValueError):
    """The result cannot be sent to the game (message for the user)."""


class RequestError(ValueError):
    """A request of the mod cannot be used (message for the user)."""


def link_dir():
    """Folder shared with the Talaria mod: GameData/Talaria/PluginData/link in the KSP folder from the settings
    (``install.talaria_link_dir``); without a KSP folder Documents/Hermes/link, where Talaria looked before,
    whatever the work folder."""
    from hermes import runtime_env
    from hermes.game import install
    ksp = install.ksp_dir()
    return install.talaria_link_dir(ksp) if ksp else runtime_env.default_home() / "link"


def make_link_dir():
    """``link_dir()``, created with its parents. FileNotFoundError when the KSP folder from the settings is no install
    (deleted or moved): creating the link folder would leave an empty GameData that later passes for one."""
    from hermes.game import install
    ksp = install.ksp_dir()
    if ksp is not None and not install.is_install(ksp):
        raise FileNotFoundError(tr("window.ksp_folder_gone", path=ksp))
    folder = link_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _frame(key):
    """Principia frame of a maneuver's Frenet components (key as in Maneuver.components)."""
    kind, _, body = key.partition(":")
    if kind == "helio":
        return {"type": "body_centred_non_rotating", "centre": "Sun"}
    if kind == "inertial" and body:
        return {"type": "body_centred_non_rotating", "centre": principia_name(body)}
    if kind == "sunorbit" and body:
        return {"type": "body_centred_body_direction", "primary": principia_name(body), "secondary": "Sun"}
    raise ExportError(tr("talaria.unknown_frame", frame=key))


def plan_dict(result, mission="", source=""):
    """Plan for the mod from an NbodyResult (all its maneuvers and targets)."""
    from hermes import __version__

    epoch = result.game_epoch
    if epoch is None:
        raise ExportError(tr("talaria.no_game_epoch"))

    def game_time(t):
        return (t - epoch) * DAY

    own = ORIGIN_RECOMPUTED if result.method == "resume" else ORIGIN_PLAN
    flown = [(m, own) for m in sorted(result.maneuvers, key=lambda m: m.t)]
    rest = [(m, ORIGIN_PLAN) for m in result.rest_maneuvers]
    maneuvers = []
    # Every maneuver of the flight, also a TCM hidden in the report as zero: the maneuvers after it were computed
    # for the trajectory with it. After a correction of only the next maneuver, the rest of the plan follows.
    for m, origin in flown + rest:
        name = maneuver_name(m.name, short=True)
        if not m.components:
            raise ExportError(tr("talaria.no_components", name=name))
        c = m.components[0]
        entry = {"name": name, "kind": m.kind, "origin": origin, "time": game_time(m.t), "frame": _frame(c["frame"]),
                 "tnb_m_s": [float(c["tangent"]), float(c["normal"]), float(c["binormal"])],
                 "inertially_fixed": not m.frenet}
        # The other frames Hermes computed the same maneuver in: the mod's maneuver panel can switch to them.
        if len(m.components) > 1:
            entry["alternative_frames"] = [
                {"frame": _frame(a["frame"]),
                 "tnb_m_s": [float(a["tangent"]), float(a["normal"]), float(a["binormal"])]}
                for a in m.components[1:]]
        if m.finite:
            entry["finite"] = {"start_time": game_time(m.t_start), "duration_s": float(m.duration),
                               "thrust_n": float(m.thrust), "isp_s": float(m.isp), "engine": m.engine}
        maneuvers.append(entry)
    if not maneuvers:
        raise ExportError(tr("talaria.no_maneuvers"))
    for prev, cur in zip(maneuvers, maneuvers[1:]):
        if cur["time"] <= prev["time"]:
            raise ExportError(tr("talaria.same_time", first=prev["name"], second=cur["name"]))

    targets = [{"body": principia_name(e.body), "periapsis_time": game_time(e.t_pe),
                "periapsis_radius_m": float(e.rp), "inclination_deg": float(e.inclination)}
               for e in sorted(result.encounters, key=lambda e: e.t_pe) + list(result.rest_encounters)]
    out = {"format": FORMAT, "version": FORMAT_VERSION, "hermes_version": __version__, "mission": mission,
           "source": source, "created_utc": _utc_now(),
           "maneuvers": maneuvers, "targets": targets}
    if rest:
        out["plan_base"] = (result.resumed_from or {}).get("plan_base", "")
    return out


# Replacing a file the mod is reading fails on Windows (PermissionError): retries and the pause between them [s].
REPLACE_TRIES = 20
REPLACE_PAUSE_S = 0.05


def write_json(directory, name, data):
    """Writes directory/name atomically (temporary file in the same folder + os.replace); returns the path.
    The replacement is retried for a while, because the mod may be reading the previous version."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    tmp = directory / f"{name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == REPLACE_TRIES - 1:
                    raise
                time.sleep(REPLACE_PAUSE_S)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return path


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_plan(result, mission="", source="", directory=None):
    """Writes plan.json for the mod (replacing the previous one) and returns its path."""
    data = plan_dict(result, mission, source)
    return write_json(make_link_dir() if directory is None else directory, PLAN_FILE, data)


# --- requests of the mod -------------------------------------------------------------------------------------------

def read_request(path):
    """Request of the mod (dict) from request_<id>.json; RequestError for another format or version. OSError
    when the file cannot be opened (on Windows right after the mod renamed it into the folder: try again)."""
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except ValueError as e:
        raise RequestError(tr("talaria.request_unreadable", name=path.name, error=e)) from e
    if not isinstance(data, dict) or data.get("format") != REQUEST_FORMAT or data.get("version") != REQUEST_VERSION:
        raise RequestError(tr("talaria.request_format", name=path.name))
    return data


def request_scope(data):
    """Scope of a "tcm" request: SCOPE_ALL (also when missing) or SCOPE_NEXT; RequestError otherwise."""
    scope = (data.get("tcm") or {}).get("scope", SCOPE_ALL)
    if scope not in (SCOPE_ALL, SCOPE_NEXT):
        raise RequestError(tr("talaria.request_scope", scope=scope))
    return scope


def _game_states(data, system):
    """(reference body name, {body name: (r, v)} relative to it) from the request: the vessel's centre and every
    body including the Sun, in the request's (ICRS) axes. Bodies in the request are relative to their parents."""
    known = {b.name for b in system.bodies}
    rel = {}
    for b in data["bodies"]:
        for name in (b["name"], b["centre"]):
            if name not in known:
                raise RequestError(tr("talaria.request_unknown_body", name=name))
        rel[b["name"]] = (b["centre"], np.asarray(b["q"], dtype=float), np.asarray(b["p"], dtype=float))
    sun = system.bodies[0].name
    helio = {sun: (np.zeros(3), np.zeros(3))}

    def state(name, depth=0):
        if name not in helio:
            if name not in rel or depth > len(rel):
                raise RequestError(tr("talaria.request_unknown_body", name=name))
            centre, q, p = rel[name]
            rc, vc = state(centre, depth + 1)
            helio[name] = (rc + q, vc + p)
        return helio[name]

    ref = data["state"]["centre"]
    if ref not in known:
        raise RequestError(tr("talaria.request_unknown_body", name=ref))
    r_ref, v_ref = state(ref)
    return ref, {name: (state(name)[0] - r_ref, state(name)[1] - v_ref) for name in [sun, *rel] if name != ref}


def _rotation_arcsec(R):
    """Rotation angle of the orthogonal matrix R [″] (accurate for small angles)."""
    sin = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return math.degrees(math.atan2(sin, (np.trace(R) - 1) / 2)) * 3600


def measured_from_request(data, system, cache_dir=None, on_message=None, stop=None, states=None):
    """State for a correction (ksp_state.MeasuredState, source "principia") from a request of the mod.

    Principia gives the vessel and the bodies in ICRS, so unlike a kRPC reading there is no axis calibration
    and no velocity fix: the body directions only check the axes (RequestError when they are rotated by more
    than ICRS_AXES_MAX_ARCSEC) and the bodies are compared with the Hermes model (BodyCheck). states - model body
    states as in ``ksp_state.calibrate`` (tests)."""
    from hermes.game import ksp_state

    if system.game_epoch is None:
        raise RequestError(tr("nbody.principia_initial_state_file_does"))
    ref, bodies = _game_states(data, system)
    vessel = data.get("vessel") or {}
    mass_t = vessel.get("mass_t")
    raw = {"ut": float(data["time"]), "ref": ref, "r": data["state"]["q"], "v": data["state"]["p"],
           "bodies": bodies, "mass": None if mass_t is None else float(mass_t) * 1000.0,
           # Mission elapsed time of the vessel (vessel.met_s, Talaria 0.11+; None before).
           "met": None if vessel.get("met_s") is None else float(vessel["met_s"]),
           "vessel": vessel.get("name", ""), "ref_radius": None, "axes": {}}
    # Propulsion as Principia's burn editor computes it (vessel.engines and vessel.rcs: thrust_n, isp_s; newer mods).
    for key, prefix in (("engines", ""), ("rcs", "rcs_")):
        part = vessel.get(key) or {}
        raw[prefix + "thrust"], raw[prefix + "isp"] = ksp_state.combined_thrust(
            [(float(part.get("thrust_n") or 0.0), float(part.get("isp_s") or 0.0))])
    ms = ksp_state.calibrate(raw, system, cache_dir, on_message, stop, fix_velocity=False, states=states)
    # calibrate turns the game axes into ICRS with the fitted rotation: here it must be the identity.
    names = list(ms.bodies)
    R = ksp_state.rotation_from_vectors([bodies[n][0] for n in names], [ms.bodies[n][0] for n in names])[0]
    angle = _rotation_arcsec(R)
    if np.linalg.det(R) < 0 or angle > ICRS_AXES_MAX_ARCSEC:
        raise RequestError(tr("talaria.request_axes_not_icrs", angle=angle))
    return dataclasses.replace(
        ms, r=np.asarray(raw["r"], dtype=float), v=np.asarray(raw["v"], dtype=float), v_raw=None, v_fix=None,
        velocity_fixed=False, source="principia",
        bodies={n: (np.asarray(bodies[n][0], dtype=float), np.asarray(bodies[n][1], dtype=float)) for n in names})


def status_path(directory, request_id):
    return directory / f"status_{request_id}.json"


def write_status(directory, request_id, state, message=None, progress=None, result=None):
    """Writes status_<id>.json for the mod ("talaria.status" v1): queued, running, done, error or cancelled."""
    data = {"format": STATUS_FORMAT, "version": STATUS_VERSION, "id": request_id, "state": state}
    if message:
        data["message"] = message
    if progress is not None:
        data["progress"] = float(progress)
    if result:
        data["result"] = result
    data["updated_utc"] = _utc_now()
    return write_json(directory, status_path(directory, request_id).name, data)


def _created(data, path):
    """Time the request was written (datetime UTC): created_utc or the file time."""
    try:
        return datetime.strptime(data["created_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (KeyError, TypeError, ValueError):
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)


def new_requests(directory, handled, now=None):
    """Requests in the link folder to answer: [(id, request dict or RequestError)], oldest first.

    handled - set of ids already seen (updated here), so each request is read once. Skipped: temporary files,
    requests that already have a status (answered before) and requests older than REQUEST_MAX_AGE_S. A file
    that cannot be opened yet (locked by the mod or an antivirus right after it appeared) is left for the next
    call; it gets an error only when it stays unreadable for REQUEST_MAX_AGE_S."""
    now = now or datetime.now(timezone.utc)
    out = []
    for path in sorted(directory.glob(f"{REQUEST_PREFIX}*.json")):
        request_id = path.name[len(REQUEST_PREFIX):-len(".json")]
        if request_id in handled:
            continue
        if status_path(directory, request_id).exists():
            handled.add(request_id)
            continue
        try:
            data = read_request(path)
        except RequestError as e:
            handled.add(request_id)
            out.append((request_id, e))
            continue
        except OSError as e:
            try:
                age = now.timestamp() - path.stat().st_mtime
            except OSError:
                continue                    # gone or still locked: the next call decides
            if age > REQUEST_MAX_AGE_S:
                handled.add(request_id)
                out.append((request_id, RequestError(tr("talaria.request_unreadable", name=path.name, error=e))))
            continue
        handled.add(request_id)
        if (now - _created(data, path)).total_seconds() > REQUEST_MAX_AGE_S:
            continue
        out.append((request_id, data))
    return out


def latest_request(directory):
    """Newest request_<id>.json in the link folder (ids start with the UTC time, so they sort by time) or None."""
    paths = sorted(directory.glob(f"{REQUEST_PREFIX}*.json")) if directory.exists() else []
    return paths[-1] if paths else None


def cancel_requested(directory, request_id):
    """The mod asked to stop the request (cancel_<id>.json)."""
    return (directory / f"cancel_{request_id}.json").exists()


# --- queries of Hermes ---------------------------------------------------------------------------------------------

def new_id(now=None):
    """Id as the mod makes them: UTC time and 6 hex characters (sorts by time), e.g. 20261005T101500Z-1a2b3c."""
    now = now or datetime.now(timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ") + "-" + os.urandom(3).hex()


def query_path(directory, query_id):
    return directory / f"{QUERY_PREFIX}{query_id}.json"


def write_state_query(directory, now=None):
    """Asks the mod for the current vessel state: writes query_<id>.json and returns the id."""
    from hermes import __version__

    query_id = new_id(now)
    write_json(directory, query_path(directory, query_id).name,
                {"format": QUERY_FORMAT, "version": QUERY_VERSION, "kind": "state", "id": query_id,
                 "created_utc": _utc_now(), "hermes_version": __version__})
    return query_id


def query_answer(directory, query_id):
    """Answer of the mod to a state query: None (not yet), request dict (the state, request_<id>.json) or
    RequestError (the mod's error from reply_<id>.json, or an unusable request). A file that cannot be opened yet
    (just renamed into the folder) counts as no answer."""
    request = directory / f"{REQUEST_PREFIX}{query_id}.json"
    reply = directory / f"{REPLY_PREFIX}{query_id}.json"
    try:
        if request.exists():
            data = read_request(request)
            if data.get("kind") != "state":
                raise RequestError(tr("talaria.request_kind", kind=data.get("kind")))
            return data
        if reply.exists():
            try:
                data = json.loads(reply.read_text(encoding="utf-8"))
            except ValueError as e:
                raise RequestError(tr("talaria.request_unreadable", name=reply.name, error=e)) from e
            if not isinstance(data, dict) or data.get("format") != REPLY_FORMAT:
                raise RequestError(tr("talaria.request_unreadable", name=reply.name, error=REPLY_FORMAT))
            raise RequestError(tr("talaria.query_failed", error=data.get("message") or data.get("state") or "?"))
    except RequestError as e:
        return e
    except OSError:
        return None
    return None


def end_query(directory, query_id):
    """Removes the query and the mod's error reply (the state answer stays: it is a request like the others)."""
    for path in (query_path(directory, query_id), directory / f"{REPLY_PREFIX}{query_id}.json"):
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def tcm_summary(result):
    """Summary of a correction for the mod's window ("summary" of result_<id>.json); fields that are unknown
    are left out. "scope" is always given (older Hermes versions computed the whole plan without it).
    The corrected rest of the plan (``resume.resume_nbody``, ``resumed_from["check"]``; with scope "next" flown only
    to check it): "converged" - every target hit, "cost_extra_m_s" - its Δv minus the plan's, "cost_warning" - Hermes
    warned about that cost. A correction saved before Hermes 0.51.2 has none of them."""
    resumed = result.resumed_from or {}
    out = {"scope": SCOPE_NEXT if resumed.get("scope") == SCOPE_NEXT else SCOPE_ALL}
    if resumed.get("phase"):
        out["phase"] = resumed["phase"]
    flown = sorted(result.maneuvers, key=lambda m: m.t)
    if flown:
        out["first_name"] = maneuver_name(flown[0].name, short=True)
    if flown and result.game_epoch is not None:
        out["tcm_time"] = (flown[0].t - result.game_epoch) * DAY
        out["tcm_dv_m_s"] = float(flown[0].dv_norm)
    if out["scope"] == SCOPE_NEXT:
        out["plan_rest"] = len(result.rest_maneuvers)
    uncorrected = resumed.get("uncorrected") or {}
    target = uncorrected.get("target") or {}
    if target.get("body"):
        out["target"] = principia_name(target["body"])
        out["miss_before_m"] = float(uncorrected["miss"])
        number = target.get("n", 0) if target.get("kind") == "flyby" else 0
        enc = next((e for e in result.encounters if e.number == number and e.body == target["body"]), None)
        if enc is not None:
            out["miss_after_m"] = float(enc.miss)
    check = resumed.get("check") or {}
    if "converged" in check:
        out["converged"] = bool(check["converged"])
    if check.get("cost_extra") is not None:
        out["cost_extra_m_s"] = float(check["cost_extra"])
    if "cost_warning" in check:
        out["cost_warning"] = bool(check["cost_warning"])
    return out


def write_result(directory, request_id, result, mission="", source=""):
    """Writes result_<id>.json (the plan of ``plan_dict`` with request_id and summary) and returns its name.
    Written before the "done" status, so the mod can read it as soon as it sees the status."""
    data = plan_dict(result, mission, source)
    data["request_id"] = request_id
    data["summary"] = tcm_summary(result)
    return write_json(directory, f"result_{request_id}.json", data).name
