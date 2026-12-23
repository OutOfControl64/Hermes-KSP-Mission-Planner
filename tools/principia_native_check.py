"""Compare body motion from Principia's own library with the game (Talaria requests) and with Hermes' port.

Builds Principia's plugin from the configuration files with the released library (``hermes.principia.native``),
reads every body relative to its parent (ICRS axes) and prints the differences per body:

  * against Talaria requests (request_*.json: the body states Principia sent from the game at that time),
  * against Hermes' own body motion (``nbody.BodyCache``, QT12 port; computes from 1950 on the first run).

Usage:
  python tools/principia_native_check.py --library .../GameData/Principia/Linux/x64/principia.so \
      [--config DIR] [--requests FILE_OR_DIR ...] [--dates 1960-01-01,1977-01-01] [--allow-untested]

Without --library the library comes from HERMES_PRINCIPIA_LIBRARY, the KSP folder in HERMES_KSP_DIR or the typical
Steam install.
Dates are TT calendar dates; request times are game times (TT seconds since the game epoch).
"""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hermes.principia import native

J2000 = datetime(2000, 1, 1)


def mjd2000(text):
    return (datetime.fromisoformat(text) - J2000).total_seconds() / native.DAY


def load_requests(paths):
    """[(name, request dict)] from files and directories (request_*.json), by game time."""
    out = []
    for p in map(Path, paths):
        files = sorted(p.glob("request_*.json")) if p.is_dir() else [p]
        for f in files:
            out.append((f.name, json.loads(f.read_text(encoding="utf-8"))))
    return sorted(out, key=lambda x: float(x[1]["time"]))


def hermes_relative(spec, times):
    """Hermes' BodyCache states of every body relative to its parent [m, m/s] at ``times`` [MJD2000 TT]:
    {name: (q (n, 3), p (n, 3))}."""
    from hermes.nbody.cache import BodyCache, default_cache_dir
    from hermes.nbody.constants import AU
    from hermes.principia import config as cfg

    system = cfg.load_system(spec.source)
    cache = BodyCache(system, default_cache_dir())
    index = {b.name: i for i, b in enumerate(system.bodies)}
    rows = []
    for t in times:
        x = cache.state(t).reshape(-1, 6)
        rows.append((x[:, :3] * AU, x[:, 3:] * cache.V))
    out = {}
    for b in spec.bodies:
        if b.parent is None:
            continue
        i, j = index[b.params["name"]], index[spec.bodies[b.parent].params["name"]]
        out[b.params["name"]] = (np.array([r[0][i] - r[0][j] for r in rows]),
                                 np.array([r[1][i] - r[1][j] for r in rows]))
    return out


def report(title, samples, other, k):
    """Differences library − other at sample k; other: {name: (q, p)} for that sample."""
    print(f"\n{title}")
    print(f"  {'body':10s} {'parent':8s} {'|Δq| [m]':>14s} {'|Δp| [mm/s]':>14s}  identical")
    worst = 0.0
    for name, parent in zip(samples.names, samples.parents):
        if name not in other:
            continue
        q, p = samples.state(name, k)
        oq, op = (np.asarray(v, dtype=float) for v in other[name])
        dq, dp = np.linalg.norm(q - oq), np.linalg.norm(p - op) * 1e3
        same = "yes" if np.array_equal(q, oq) and np.array_equal(p, op) else ""
        worst = max(worst, dq)
        print(f"  {name:10s} {parent:8s} {dq:14.6f} {dp:14.6f}  {same}")
    print(f"  largest |Δq|: {worst:.6f} m")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", help="principia.dll / principia.so")
    ap.add_argument("--config", help="directory with the Principia files (default: as Hermes finds them)")
    ap.add_argument("--requests", nargs="*", default=[], help="Talaria request files or folders")
    ap.add_argument("--dates", default="", help="comma-separated TT dates to compare with Hermes' BodyCache")
    ap.add_argument("--no-hermes", action="store_true", help="skip the comparison with Hermes' BodyCache")
    ap.add_argument("--allow-untested", action="store_true", help="run a Principia version not in TESTED_VERSIONS")
    ap.add_argument("--timeout", type=float, default=3600.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")   # "−", "Lévy": a Windows console or pipe defaults to cp1250

    spec = native.plugin_spec(args.config)
    requests = load_requests(args.requests)
    dates = [d.strip() for d in args.dates.split(",") if d.strip()]
    # (label, t [MJD2000 TT], game time [s], request): request times are passed to the library exactly
    labelled = [(f"request {name} (game time {float(r['time']):.3f} s)",
                 spec.game_epoch_tt + float(r["time"]) / native.DAY, float(r["time"]), r) for name, r in requests]
    labelled += [(f"date {d} TT", mjd2000(d), float(spec.game_time(mjd2000(d))), None) for d in dates]
    if not labelled:
        ap.error("give --requests or --dates")
    labelled.sort(key=lambda x: x[2])
    game_times = np.array([g for _, _, g, _ in labelled])
    keep = np.concatenate([[True], np.diff(game_times) > 0])
    labelled = [x for x, k in zip(labelled, keep) if k]
    times = np.array([t for _, t, _, _ in labelled])
    game_times = game_times[keep]

    samples = native.sample(times, spec=spec, library=args.library, allow_untested=args.allow_untested,
                            timeout=args.timeout, game_times=game_times)
    print(f"Principia {samples.version}\nlibrary {samples.library}\nfiles {spec.source}")
    hermes = None if args.no_hermes else hermes_relative(spec, times)
    for k, (label, _t, _g, request) in enumerate(labelled):
        if request is not None:
            game = {b["name"]: (b["q"], b["p"]) for b in request["bodies"]}
            report(f"{label}: library − game (Talaria, Principia {request.get('principia_version')})",
                   samples, game, k)
        if hermes is not None:
            report(f"{label}: library − Hermes BodyCache", samples,
                   {n: (q[k], p[k]) for n, (q, p) in hermes.items()}, k)
    return 0 if all(math.isfinite(x) for x in samples.q.ravel()) else 1


if __name__ == "__main__":
    sys.exit(main())
