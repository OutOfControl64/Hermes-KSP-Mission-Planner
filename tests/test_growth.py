"""Growth stage of the conic search (hermes.conic.growth and its place in hermes.conic.optimize)."""

import dataclasses
import threading

import numpy as np
import pytest

from reference import merkury_1969, powered_merkury, set_dsm

from hermes.conic import growth
from hermes.conic.model import Mga1dsm, conic_fast
from hermes.mission.config import MissionConfig, OptimizerSettings, presets_dir

pytestmark = pytest.mark.skipif(conic_fast is None, reason="numba unavailable")


def _preset(name, **kw):
    return dataclasses.replace(MissionConfig.load(presets_dir() / name), ephemeris="de440", **kw)


def _no_dsm_merkury():
    cfg = merkury_1969()
    set_dsm(cfg, [True, False, True, False, True])     # legs without a DSM: a powered and a ballistic start
    cfg.legs[3].pe_burn = False                        # leg 4: free flyby (v∞ mismatch as a penalty)
    return cfg


MISSIONS = {
    "powered flybys with a DSM": powered_merkury,
    "target sun_orbit": lambda: _preset("10_parker_solar_probe_2018.json"),
    "legs without a DSM": _no_dsm_merkury,
    "barycentre legs": lambda: _preset("09_galileo_1989.json"),
}


def _same(a, b):
    return a == b or (a != a and b != b)


def _points(udp, count=40, seed=5):
    lb, ub = (np.array(b) for b in udp.get_bounds())
    return lb + np.random.default_rng(seed).random((count, len(lb))) * (ub - lb)


@pytest.mark.parametrize("mission", list(MISSIONS))
def test_prefix_problems_equal_missions_built_with_those_legs(mission):
    """The prefix arguments sliced from the full problem's give the values of a mission built with those legs: with
    a free flyby target ("prefix"), with the mission's own target type at the body reached ("finish"; all legs: the
    full problem itself)."""
    cfg = MISSIONS[mission]()
    udp = Mga1dsm(cfg)
    full = conic_fast.arguments(udp)
    seq = cfg.sequence
    for n in range(1, udp.n_legs + 1):
        built = {False: dataclasses.replace(cfg, legs=list(cfg.legs[:n]), target=seq[n], target_type="flyby",
                                            flyby_vinf_max_kms=0.0),
                 True: dataclasses.replace(cfg, legs=list(cfg.legs[:n]), target=seq[n])}
        for finish, config in built.items():
            other = Mga1dsm(config)
            idx = growth.indices(udp, n, finish)
            lb, ub = udp.get_bounds()
            assert [list(b) for b in other.get_bounds()] == [list(np.array(lb)[idx]), list(np.array(ub)[idx])]
            args, expected = growth.arguments(udp, full, n, finish), conic_fast.arguments(other)
            for x in _points(udp):
                a = conic_fast.total_dv(x[idx], *args)
                b = conic_fast.total_dv(x[idx], *expected)
                assert _same(a, b), (n, finish)
                if finish and n == udp.n_legs and a == a:
                    assert a == udp.total_dv(x)


def test_scan_gives_the_values_of_the_objective():
    """The compiled flight-time scan gives the minimum of total_dv over the samples at every time, as calls of
    total_dv from Python."""
    udp = Mga1dsm(powered_merkury())
    grower = growth.Grower(udp, lambda problem: None)
    child, _ = grower.problem(3)
    z = _points(udp, 1)[0][growth.indices(udp, 3)]
    free = np.array([10, 11, 12, len(z) - 1], dtype=np.int64)       # beta, rp/R, eta of leg 3 and its ratio
    rng = np.random.default_rng(1)
    lo, hi = child.lb[free], child.ub[free]
    samples = lo + rng.random((7, len(free))) * (hi - lo)
    grid = np.arange(child.lb[13], child.lb[13] + 20.0, 1.0)
    cost, best = conic_fast.scan_leg(z.copy(), free, samples, 13, grid, growth.NAN_COST, child.args)
    for a, t in enumerate(grid):
        values = []
        for s in samples:
            x = z.copy()
            x[free], x[13] = s, t
            values.append(child.cost(x))
        assert cost[a] == min(values) and best[a] == int(np.argmin(values))


def test_select_keeps_one_child_per_pattern_and_ranks_by_finish_cost():
    x = np.zeros(10)
    x[[0, 5, 9]] = [100.0, 200.0, 300.0]
    near = x.copy()
    near[9] += 1.0                                   # the same pattern (flight times rounded to 3 d)
    other = x.copy()
    other[9] += 30.0
    children = [(x, 50.0, x, 900.0), (near, 40.0, near, 950.0), (other, 60.0, other, 100.0)]
    assert [c[1] for c in growth.select(children, 2, 5, by_finish=True)] == [60.0, 40.0]
    assert [c[1] for c in growth.select(children, 2, 5, by_finish=False)] == [40.0, 60.0]
    assert [c[1] for c in growth.select(children, 2, 1, by_finish=False)] == [40.0]


def test_applicable_only_with_a_same_body_leg_and_the_setting():
    on, off = OptimizerSettings(), OptimizerSettings(growth=False)
    merkury = Mga1dsm(merkury_1969())
    assert growth.applicable(merkury, on) and not growth.applicable(merkury, off)
    assert not growth.applicable(Mga1dsm(_preset("03_mariner10_1973.json")), on)


def _settings(**kw):
    return OptimizerSettings(**{"islands": 2, "pop": 10, "gen": 2, "rounds": 1, **kw})


@pytest.mark.parametrize("preset, setting", [("03_mariner10_1973.json", True), ("01_merkury_1969.json", False)])
def test_optimize_without_the_growth_stage(monkeypatch, preset, setting):
    """Without a same-body leg or with the setting off the stage is not run and reports nothing."""
    from hermes.conic import optimize as opt

    def fail(*args):
        raise AssertionError("growth stage run")

    monkeypatch.setattr(opt, "_grow", fail)
    progress = []
    opt.optimize(Mga1dsm(_preset(preset)), _settings(growth=setting), on_progress=progress.append)
    assert all(p.phase != "growth" and p.next_phase is None for p in progress)
    assert [p.phase for p in progress if p.phase_finished] == ["search", "hops", "end"]


def test_optimize_with_the_growth_stage_is_reproducible():
    """A mission with same-body legs: the stage runs between the search and the hops (legs built up to all of
    them), the result is inside the bounds and the same seed gives the same x."""
    from hermes.conic.optimize import optimize
    from hermes.mission import run_store
    udp = Mga1dsm(merkury_1969())
    progress = []
    a = optimize(udp, _settings(), on_progress=progress.append)
    b = optimize(udp, _settings())
    assert np.array_equal(a, b)
    lb, ub = udp.get_bounds()
    assert np.all(a >= lb) and np.all(a <= ub)
    finished = [p for p in progress if p.phase_finished]
    assert [p.phase for p in finished] == ["search", "growth", "hops", "end"]
    search, grown = finished[:2]
    assert search.next_phase == "growth" and run_store.conic_phase_mark(search) == run_store.CONIC_PHASE_GROWTH
    assert run_store.conic_phase_mark(grown) == run_store.CONIC_PHASE_HOPS
    assert not grown.stopped and grown.done == grown.total == udp.n_legs and grown.prev_best_dv == search.best_dv
    done = [p.done for p in progress if p.phase == "growth"]
    assert done == sorted(done)
    assert progress[-1].best_dv == pytest.approx(udp.fitness(a)[0])


def test_stop_during_the_growth_stage():
    """Stop during the stage: nothing grown is used, no hops, the candidates of the search are polished."""
    from hermes.conic.optimize import optimize
    udp = Mga1dsm(merkury_1969())
    stop, progress = threading.Event(), []

    def on_progress(p):
        progress.append(p)
        if p.phase == "growth" and p.done >= 1:
            stop.set()

    x = optimize(udp, _settings(), on_progress=on_progress, stop=stop)
    lb, ub = udp.get_bounds()
    assert np.all(x >= lb) and np.all(x <= ub)
    finished = [p for p in progress if p.phase_finished]
    assert [p.phase for p in finished] == ["search", "growth", "end"]
    assert finished[1].stopped and finished[1].done < udp.n_legs and progress[-1].stopped
    assert all(p.phase != "hops" for p in progress)
    assert progress[-1].best_dv == pytest.approx(udp.fitness(x)[0])
    assert progress[-1].best_dv <= finished[0].best_dv


def test_growth_progress_texts():
    from hermes.conic.optimize import Progress
    from hermes.mission import run_store
    from hermes.report.labels import progress_line
    done = Progress("growth", 60.0, 900.0, 5, 5, phase_finished=True, prev_best_dv=1200.0, phase_elapsed=30.0)
    assert progress_line(done).startswith("leg-by-leg build: 5/5 legs, best Δv 0.900 km/s (-0.300 vs the search)")
    empty = Progress("growth", 60.0, 1200.0, 2, 5, phase_finished=True, prev_best_dv=1200.0, phase_elapsed=30.0)
    assert "at leg 3/5" in progress_line(empty)
    stopped = dataclasses.replace(empty, stopped=True)
    assert progress_line(stopped).startswith("leg-by-leg build: 2/5 legs")
    assert run_store.conic_phase_mark(stopped) == run_store.CONIC_PHASE_POLISHING
    assert progress_line(dataclasses.replace(done, phase_finished=False)) is None
