"""Benchmark of the n-body computations (Benchmark menu): the same computations as the slow tests, timed.

Every case runs in its own child process (``process.run_in_process``, as an n-body recomputation in the
window), so the peak memory of a case is that of its process. The first case builds the Solar System body table
(motion since 1950) in a fresh cache folder, so the results do not depend on what the user's own cache already
holds; the mission cases then read that table. All cases use the Principia files bundled with the application.

The results (``benchmark.json`` with the data, ``benchmark.txt`` with a readable summary, ``benchmark.log``
with the computation messages) are written to a work folder; ``save_results`` copies them to the folder chosen
by the user or packs them into a ZIP archive.
"""

import json
import os
import platform
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from hermes.i18n import N_, tr
from hermes.nbody.cache import BODY_TABLE_ESTIMATE_S, REFERENCE_CPU

FORMAT = 1
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmark"
RESULT_FILES = {"json": "benchmark.json", "text": "benchmark.txt", "log": "benchmark.log"}
WARM_UNTIL = 0.0      # body table up to 2000-01-01 (MJD2000 = 0), as in the slow tests
LIBRARIES = ("heyoka", "pykep", "pygmo", "numpy", "scipy", "numba", "PySide6")


@dataclass(frozen=True)
class Case:
    """One timed computation. ``mission`` - mission file (in DATA_DIR, or ``preset:<name>`` for a preset),
    ``reference`` - file with the conic-model solution x; no mission - the body table. ``linux_s`` / ``windows_s`` -
    wall time of the case measured on the reference computer (REFERENCE_CPU): Linux in WSL2 (version 0.42.5, mean of
    two runs; Merkury 1969 in 0.42.8) and Hermes.exe on Windows 11 (version 0.28.1, scaled by the Linux change since
    then; process start and imports take about 1-2 s longer there).
    The mission cases were timed in the old flight model ("full at departure", removed in 0.43.0) and are to be
    measured again (development notes)."""
    id: str
    name: str
    linux_s: float
    windows_s: float
    mission: str | None = None
    reference: str | None = None
    method: str = "sequential"
    changes: dict = field(default_factory=dict)

    @property
    def estimate_s(self):
        """Expected wall time on the reference computer in this operating system [s]."""
        return self.windows_s if sys.platform == "win32" else self.linux_s


MEMORY_GB = 1.5       # free RAM the benchmark needs (largest case about 0.6 GiB on Linux, with a margin)
SHORT = ("merkury_2x.json", "merkury_2x_reference.json")   # i18n: ok (file names)
CASES = (
    Case("body_table", N_("benchmark.case_body_table"), BODY_TABLE_ESTIMATE_S, BODY_TABLE_ESTIMATE_S),
    Case("short_sequential", N_("benchmark.case_short_sequential"), 2.2, 3.9, *SHORT),
    Case("short_finite_burns", N_("benchmark.case_short_finite_burns"), 2.3, 4.0, *SHORT,
         changes={"nbody_burns": "finite"}),
    Case("short_no_dsm", N_("benchmark.case_short_no_dsm"), 3.3, 5.5,
         "merkury_2x_bez_dsm.json", "merkury_2x_bez_dsm_reference.json"),  # i18n: ok
    Case("merkury_1969_multiple_shooting", N_("benchmark.case_merkury_1969_multiple_shooting"),  # i18n: ok
         10.0, 12.0, "preset:01_merkury_1969.json", "merkury_1969_reference.json",  # i18n: ok
         method="multiple_shooting"),
)


def estimate_s(cases=CASES):
    """Expected wall time of the whole benchmark on the reference computer [s]."""
    return sum(c.estimate_s for c in cases)


def peak_memory_mib():
    """Peak memory of this process [MiB]: private (commit) on Windows, RSS on Linux."""
    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes as w

        class Counters(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]

        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = w.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(Counters), w.DWORD]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakPagefileUsage / 2**20
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 1024   # bytes on macOS, KiB on Linux


def _cpu_name():
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _ram_gib():
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                    "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

        s = Status()
        s.dwLength = ctypes.sizeof(s)
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.ullTotalPhys / 2**30 if ok else None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def system_info():
    """Computer, system and library versions for the results."""
    from hermes import __version__
    libraries = {}
    for name in LIBRARIES:
        try:
            libraries[name] = str(__import__(name).__version__)
        except Exception:
            libraries[name] = None
    return {"hermes": __version__, "frozen": bool(getattr(sys, "frozen", False)), "os": platform.platform(),
            "cpu": _cpu_name(), "logical_cpus": os.cpu_count(), "ram_gib": _ram_gib(),
            "python": platform.python_version(), "libraries": libraries,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}


# --- child process --------------------------------------------------------------------------------------------

def _body_table(ctx, case, cache_dir):
    from hermes.principia import config as principia_cfg
    from hermes.nbody.cache import BodyCache
    system = principia_cfg.load_system(principia_cfg.bundled_dir())
    BodyCache(system, cache_dir).state(WARM_UNTIL, on_message=ctx.say, stop=ctx.stop)
    return {}


def _mission(ctx, case, cache_dir):
    from hermes.principia import config as principia_cfg
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    from hermes.nbody.run import run_nbody
    if case.mission.startswith("preset:"):
        path = presets_dir() / case.mission.removeprefix("preset:")
    else:
        path = DATA_DIR / case.mission
    cfg = MissionConfig.load(path)
    for key, value in case.changes.items():
        setattr(cfg, key, value)
    udp = Mga1dsm(cfg)
    x = json.loads((DATA_DIR / case.reference).read_text(encoding="utf-8"))["x"]
    res = run_nbody(udp, udp.trajectory(x), principia_cfg.bundled_dir(), cache_dir=cache_dir, on_message=ctx.say,
                    stop=ctx.stop, method=case.method)
    return {"converged": bool(res.converged), "total_dv_m_s": float(res.total_dv), "maneuvers": len(res.maneuvers)}


def case_task(ctx, case, cache_dir):
    """Child-process task: computes one case; returns its times [s], peak memory [MiB] and result summary."""
    # Imports before the clock starts (they are part of the process overhead, not of the computation).
    import hermes.nbody.run  # noqa: F401
    from hermes.nbody.cache import BodyCache  # noqa: F401
    t0, c0 = time.perf_counter(), os.times()
    out = (_mission if case.mission else _body_table)(ctx, case, Path(cache_dir))
    c1 = os.times()
    out.update(compute_s=time.perf_counter() - t0, cpu_user_s=c1.user - c0.user,
               cpu_system_s=c1.system - c0.system, peak_memory_mib=peak_memory_mib())
    return out


# --- parent process -------------------------------------------------------------------------------------------

def run_benchmark(work_dir, cases=CASES, on_case=None, on_message=None, stop=None):
    """Runs the cases one after another, each in its own process; writes the results to ``work_dir/results``
    and returns them (dict as in benchmark.json). The body table goes to ``work_dir/cache``.

    on_case(index, case) - a case starts; on_message(text) - computation messages. ``stop`` (threading.Event)
    interrupts (Cancelled). A case that fails or whose process crashes is recorded and the next one runs."""
    from hermes.mission import run_store
    from hermes.cancel import Cancelled
    from hermes.process import ProcessCrashed, TaskError, run_in_process, stderr_tail

    work_dir = Path(work_dir)
    out_dir, cache_dir = work_dir / "results", work_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    log = run_store.RunLog(out_dir, RESULT_FILES["log"], tr("benchmark.title"), started)

    def say(text):
        log.write(text)
        if on_message:
            on_message(text)

    result = {"format": FORMAT, "started": started.isoformat(timespec="seconds"), "system": system_info(),
              "reference_cpu": REFERENCE_CPU, "cases": []}
    t_start = time.perf_counter()
    for i, case in enumerate(cases):
        if stop is not None and stop.is_set():
            raise Cancelled()
        if on_case:
            on_case(i, case)
        say(tr("benchmark.case_start", n=i + 1, count=len(cases), name=tr(case.name)))
        entry = {"id": case.id, "status": "ok", "estimate_s": case.estimate_s}
        stderr_path = out_dir / f"{case.id}_process.log"
        t0 = time.perf_counter()
        try:
            # No retry after a crash (it would distort the time): the crash is recorded and the next case runs.
            entry.update(run_in_process(case_task, (case, str(cache_dir)), on_message=say, stop=stop,
                                        stderr_path=stderr_path, passthrough=(Cancelled,), retries=0))
        except ProcessCrashed:
            entry["status"] = "crashed"
            entry["error"] = tr("benchmark.crash_detail", log=stderr_path.name, detail=stderr_tail(stderr_path))
        except TaskError as e:
            entry["status"], entry["error"] = "error", str(e)
        entry["wall_s"] = time.perf_counter() - t0
        result["cases"].append(entry)
        say(tr("benchmark.case_done", name=tr(case.name), status=_status(entry), wall=entry["wall_s"]))
    result["total_s"] = time.perf_counter() - t_start
    result["finished"] = datetime.now().isoformat(timespec="seconds")
    (out_dir / RESULT_FILES["json"]).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / RESULT_FILES["text"]).write_text(summary_text(result), encoding="utf-8")
    return result


_STATUS = {"ok": N_("benchmark.status_ok"), "crashed": N_("benchmark.status_crashed"),
           "error": N_("benchmark.status_error")}


def _status(entry):
    if entry["status"] != "ok":
        return tr(_STATUS[entry["status"]])
    if "converged" in entry and not entry["converged"]:
        return tr("benchmark.status_not_converged")
    return tr(_STATUS["ok"])


def _cell(value, fmt):
    return "-" if value is None else format(value, fmt)


def summary_text(result):
    """Readable summary of the results (the window and benchmark.txt)."""
    s = result["system"]
    names = {c.id: tr(c.name) for c in CASES}
    libs = ", ".join(f"{k} {v}" for k, v in s["libraries"].items() if v)
    ram = tr("benchmark.ram", gib=s["ram_gib"]) if s.get("ram_gib") else ""
    lines = [tr("benchmark.title") + f" - Hermes {s['hermes']}",
             tr("benchmark.started", date=result["started"].replace("T", " ")),
             tr("benchmark.computer", cpu=s["cpu"], threads=s["logical_cpus"], ram=ram),
             tr("benchmark.system", os=s["os"], python=s["python"]),
             tr("benchmark.libraries", libraries=libs),
             tr("benchmark.total", total=result["total_s"], estimate=sum(c["estimate_s"] for c in result["cases"]),
                cpu=result["reference_cpu"]),
             ""]
    rows = [(tr("benchmark.col_case"), tr("benchmark.col_wall"), tr("benchmark.col_compute"), tr("benchmark.col_cpu"),
             tr("benchmark.col_memory"), tr("benchmark.col_dv"), tr("benchmark.col_status"))]
    for c in result["cases"]:
        cpu = c.get("cpu_user_s")
        cpu = None if cpu is None else cpu + c.get("cpu_system_s", 0.0)
        rows.append((names.get(c["id"], c["id"]), _cell(c.get("wall_s"), ".1f"), _cell(c.get("compute_s"), ".1f"),
                     _cell(cpu, ".1f"), _cell(c.get("peak_memory_mib"), ".0f"), _cell(c.get("total_dv_m_s"), ".1f"),
                     _status(c)))
    widths = [max(len(r[k]) for r in rows) for k in range(len(rows[0]))]
    for r in rows:
        lines.append("  ".join(v.ljust(w) if k in (0, 6) else v.rjust(w)
                               for k, (v, w) in enumerate(zip(r, widths))).rstrip())
    lines += ["", tr("benchmark.notes")]
    errors = [(names.get(c["id"], c["id"]), c["error"]) for c in result["cases"] if c.get("error")]
    for name, error in errors:
        lines += ["", f"{name}:", error]
    return "\n".join(lines) + "\n"


def default_name(result):
    """Folder / archive name of the results, from the start time: hermes_benchmark_2026-10-03_14-05-00."""
    return "hermes_benchmark_" + result["started"].replace("T", "_").replace(":", "-")


def save_results(results_dir, target, zipped):
    """Copies the result files to the new folder ``target`` or packs them into the ZIP archive ``target`` (the
    files inside a folder named like the archive). Returns the path written."""
    results_dir, target = Path(results_dir), Path(target)
    files = sorted(p for p in results_dir.iterdir() if p.is_file())
    if zipped:
        if target.suffix.lower() != ".zip":
            target = target.with_name(target.name + ".zip")
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, f"{target.stem}/{p.name}")
    else:
        target.mkdir(parents=True, exist_ok=False)
        for p in files:
            shutil.copy2(p, target / p.name)
    return target
