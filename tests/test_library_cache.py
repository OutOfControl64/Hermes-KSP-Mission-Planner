"""Body motion from Principia's library (hermes.nbody.library_cache).

Without the library the table is made of Hermes' own body motion (BodyCache) and the integration between its nodes
is checked against it, also from a node with a Phobos as loosely fitted as the library's. The test against the
library itself runs when HERMES_PRINCIPIA_LIBRARY names principia.so / principia.dll."""

import os

import numpy as np
import pytest

from hermes.nbody.cache import BodyCache, body_cache, cache_info, ephemeris_note, precompute_span, saved_until
from hermes.nbody.constants import AU
from hermes.nbody.library_cache import (AHEAD_DAYS, NODE_DAYS, SAMPLE_DAYS, LibraryCache, accept, barycentric,
                                        relative_to_sun, version_name)
from hermes.nbody.physics import parents
from hermes.principia import native


def _relative(system, q, p):
    """States relative to the parents (bodies − 1, 3) of barycentric ones (bodies, 3)."""
    parent = parents(system)
    n = len(system.bodies)
    return (np.array([q[i] - q[parent[i]] for i in range(1, n)]),
            np.array([p[i] - p[parent[i]] for i in range(1, n)]))


def test_relative_to_sun(system):
    """Each body relative to the Sun from the states relative to the parents (a moon: its planet's offset added)."""
    r0 = np.array([b.r0 for b in system.bodies])
    v0 = np.array([b.v0 for b in system.bodies])
    rel_q, rel_p = _relative(system, r0, v0)
    d, w = relative_to_sun(system, parents(system), rel_q[None], rel_p[None])
    np.testing.assert_allclose(d[0], r0 - r0[0], rtol=0, atol=1e-3)
    np.testing.assert_allclose(w[0], v0 - v0[0], rtol=0, atol=1e-9)
    assert not d[0, 0].any() and not w[0, 0].any()


def test_barycentric_from_relative(system):
    """The Sun from the uniform motion of the barycentre: the initial state back, also moved along with it."""
    r0 = np.array([b.r0 for b in system.bodies])
    v0 = np.array([b.v0 for b in system.bodies])
    rel_q, rel_p = _relative(system, r0, v0)
    mu = np.array([b.mu for b in system.bodies])
    drift = mu @ v0 / mu.sum()
    days = 1000.0
    q, p = barycentric(system, parents(system), np.stack([rel_q, rel_q]), np.stack([rel_p, rel_p]),
                       np.array([system.epoch, system.epoch + days]))
    np.testing.assert_allclose(q[0], r0, rtol=0, atol=1e-4)
    np.testing.assert_allclose(p[0], v0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(q[1], r0 + drift * days * 86400.0, rtol=0, atol=1e-3)


def _table_cache(system, tmp_path, nodes=6):
    """LibraryCache whose table is Hermes' own body motion every NODE_DAYS from the initial time, and its samples
    every SAMPLE_DAYS over the same interval (generation "test"; ``_save_accepted`` saves it as computed by the
    library file)."""
    fake = tmp_path / "principia.so"
    fake.write_bytes(b"not a library")
    lc = LibraryCache(system, tmp_path, library=fake)
    bc = BodyCache(system, tmp_path)
    lc._t = system.epoch + NODE_DAYS * np.arange(nodes)
    lc._ts = system.epoch + SAMPLE_DAYS * np.arange(int((nodes - 1) * NODE_DAYS / SAMPLE_DAYS) + 1)
    states = {t: bc.state(t) for t in sorted(set(lc._t) | set(lc._ts))}
    lc._x = np.array([states[t] for t in lc._t])
    lc._xs = np.array([states[t] for t in lc._ts])
    lc.version = "2026101016-Lichnerowicz-0-gtest"
    lc.generation = "test"
    return lc, bc


def _save_accepted(lc):
    """Saves the table and records its library file as computing it, as ``LibraryCache.store`` does."""
    assert lc._save()
    accept(lc.system, lc.directory, lc.library, lc.version, lc.generation)


def _distances(system, a, b):
    a, b = np.asarray(a).reshape(-1, 6), np.asarray(b).reshape(-1, 6)
    return {body.name: float(np.linalg.norm(a[i, :3] - b[i, :3]) * AU) for i, body in enumerate(system.bodies)}


def test_between_nodes_follows_the_table(system, tmp_path):
    lc, bc = _table_cache(system, tmp_path)
    for t in (system.epoch + 2.3, system.epoch + NODE_DAYS + 4.9):
        d = _distances(system, lc.state(t), bc.state(t))
        assert max(d.values()) < 0.5, d
        assert max(d[n] for n in ("Earth", "Jupiter", "Saturn", "Pluto")) < 0.01, d
    np.testing.assert_array_equal(lc.state(system.epoch + 2.3), lc.state(system.epoch + 2.3))


def test_loose_node_is_fitted(system, tmp_path):
    """A Phobos 3 m and 30 mm/s off at the start node (the library's loose fit) still follows its motion: the start
    is fitted to the next nodes. Started as it is, it would be about 10 km off in 4 days."""
    lc, bc = _table_cache(system, tmp_path)
    i = system.index("Phobos")
    x = lc._x[0].reshape(-1, 6)
    x[i, :3] += np.array([3.0, -2.0, 1.0]) / np.sqrt(14) * 3.0 / AU
    x[i, 3:] += np.array([0.0, 0.03, 0.0]) / lc.V
    t = system.epoch + 4.0
    d = _distances(system, lc.state(t), bc.state(t))
    assert d["Phobos"] < 20.0, d


def test_fit_takes_back_steps_that_miss_more(system, tmp_path, monkeypatch):
    """A Gauss-Newton step that makes a body's miss larger (Miranda at 2030-01-31 with the library, the fit badly
    conditioned) is halved and then taken back: here every step overshoots 1000 times, and no body moves far from
    the table's start state. Kept as they came, the steps put the moons thousands of km off."""
    lc, bc = _table_cache(system, tmp_path)
    solve = np.linalg.lstsq

    def overshoot(a, b, rcond=None):
        x = solve(a, b, rcond=rcond)
        return (x[0] * 1000.0,) + tuple(x[1:])
    monkeypatch.setattr(np.linalg, "lstsq", overshoot)
    q, _ = lc._refine(0)
    x = lc._x[0].reshape(-1, 6)
    moved = np.linalg.norm(q.reshape(-1, 3) - x[:, :3] * AU, axis=1)
    assert moved.max() < 1.0, dict(zip((b.name for b in system.bodies), moved))
    d = _distances(system, lc.state(system.epoch + 4.0), bc.state(system.epoch + 4.0))
    assert max(d.values()) < 0.5, d


def test_far_node_fitted_from_the_node_before(system, tmp_path, monkeypatch):
    """A node whose Phobos velocity is far off (Principia's library gives Miranda's so that it misses the next nodes
    by 1300 km in 2011, its positions fine) is fitted again from the node before, moved on to it, when the fit from
    its own state still misses by more than REFINE_RESTART_M."""
    from hermes.nbody import library_cache
    lc, bc = _table_cache(system, tmp_path)
    i = system.index("Phobos")
    x = lc._x[1].reshape(-1, 6)
    x[i, 3:] += np.array([3.0, 0.0, 0.0]) / lc.V
    monkeypatch.setattr(library_cache, "REFINE_ITERATIONS", 1)     # the fit from the node's own state stops short
    t = system.epoch + NODE_DAYS + 3.0
    d = _distances(system, lc.state(t), bc.state(t))
    assert d["Phobos"] < 20.0, d


def test_cache_choice_and_note(system, tmp_path, monkeypatch):
    assert isinstance(body_cache(system, tmp_path), BodyCache)             # no library of an installed mod
    assert saved_until(system, tmp_path) is None
    fake = tmp_path / "principia.so"
    fake.write_bytes(b"not a library")
    monkeypatch.setattr("hermes.nbody.cache.library_path", lambda ksp_dir=None: fake)
    assert isinstance(body_cache(system, tmp_path), LibraryCache)           # the library is the default body motion
    assert saved_until(system, tmp_path) is None
    assert precompute_span(system, system.epoch + 500.0, tmp_path) == (system.epoch, system.epoch + 500.0)
    lc, _ = _table_cache(system, tmp_path)
    lc._save()
    assert saved_until(system, tmp_path) is None                            # the record does not accept the file
    _save_accepted(lc)
    assert saved_until(system, tmp_path) == pytest.approx(lc.stored_until)
    info = cache_info(lc)
    assert info["model"] == "principia_library" and info["node_days"] == NODE_DAYS
    assert "Lichnerowicz" in ephemeris_note(info)
    assert version_name("2026091103-Lévy-0-gc6db14e") == "Lévy (2026091103)"


def test_nodes_cover_an_interval(system, tmp_path):
    """``nodes``: the samples from the last one at or before t0 to the first at or after t1, in the units and layout
    of ``state``, as copies; a time before the initial one is refused, an interval past the samples recomputes."""
    lc, _ = _table_cache(system, tmp_path)
    e = system.epoch
    times, states = lc.nodes(e + 3.1, e + 8.0)
    np.testing.assert_array_equal(times, e + np.array([2.0, 4.0, 6.0, 8.0]))
    assert states.shape == (4, 6 * len(system.bodies))
    for t, x in zip(times, states):
        d = _distances(system, x, lc.state(t))
        assert max(d.values()) < 0.5, d
    np.testing.assert_array_equal(lc.nodes(e + 2.0, e + 7.9)[0], times)
    np.testing.assert_array_equal(lc.nodes(e, e)[0], [e])
    times[:] = 0.0
    states[:] = 0.0
    again = lc.nodes(e + 3.1, e + 8.0)
    np.testing.assert_array_equal(again[0], e + np.array([2.0, 4.0, 6.0, 8.0]))
    np.testing.assert_array_equal(again[1], lc._xs[1:5])
    with pytest.raises(ValueError):
        lc.nodes(e - 1.0, e + 4.0)

    class Recomputed(Exception):
        pass

    def compute(t_end, on_message, stop, on_progress):
        raise Recomputed(t_end)
    lc._compute = compute
    with pytest.raises(Recomputed) as hit:
        lc.nodes(e + 10.0, e + 30.0)
    assert hit.value.args[0] == pytest.approx(e + 30.0 + AHEAD_DAYS)


def test_table_file_with_samples(system, tmp_path):
    """The samples are saved and read with the nodes; a table file without them is not read (computed again)."""
    lc, _ = _table_cache(system, tmp_path)
    _save_accepted(lc)
    back = LibraryCache(system, tmp_path, library=lc.library)
    for name in ("_t", "_x", "_ts", "_xs"):
        np.testing.assert_array_equal(getattr(back, name), getattr(lc, name))
    assert back.version == lc.version and back.generation == lc.generation
    np.testing.assert_array_equal(back.nodes(system.epoch + 1.0, system.epoch + 5.0)[1], lc._xs[0:4])
    assert LibraryCache.saved_until(system, tmp_path, lc.library) == pytest.approx(lc.stored_until)
    np.savez(lc.path, t=lc._t, x=lc._x, version=np.array(lc.version), generation=np.array(lc.generation))
    old = LibraryCache(system, tmp_path, library=lc.library)
    assert old._t is None and old._ts is None and old.version is None
    assert LibraryCache.saved_until(system, tmp_path, lc.library) is None


def test_compute_samples_in_one_library_call(system, tmp_path, monkeypatch):
    """One call of the library over the union of the node and sample grids: the nodes come out as from a call on
    their grid alone, and the samples as from a call on theirs."""
    from types import SimpleNamespace
    from hermes.principia.config import parents as config_parents

    s = system
    N = len(s.bodies)
    r0 = np.array([b.r0 for b in s.bodies])
    v0 = np.array([b.v0 for b in s.bodies])
    rel_q, rel_p = _relative(s, r0, v0)

    def fake_states(times):    # states relative to the parents that depend on the time alone
        w = np.sin(np.asarray(times, dtype=float))[:, None, None]
        return rel_q[None] + 1e3 * w * np.arange(1, N)[None, :, None], rel_p[None] + 0.1 * w

    calls = []

    def sample(times, spec=None, library=None, stop=None, on_progress=None, timeout=None):
        calls.append(np.array(times))
        q, p = fake_states(times)
        return SimpleNamespace(q=q, p=p, version="2026101016-Lichnerowicz-0-gtest")

    monkeypatch.setattr(native, "plugin_spec", lambda source=None: SimpleNamespace(names=[b.name for b in s.bodies]))
    monkeypatch.setattr(native, "sample", sample)
    fake = tmp_path / "principia.so"
    fake.write_bytes(b"not a library")
    lc = LibraryCache(s, tmp_path, library=fake)
    lc._compute(s.epoch + 21.0, None, None, None)
    assert len(calls) == 1
    nodes = s.epoch + NODE_DAYS * np.arange(1, 6)          # up to past t_end, as before the samples
    samples = s.epoch + SAMPLE_DAYS * np.arange(1, 12)
    np.testing.assert_array_equal(calls[0], np.union1d(nodes, samples))

    def expected(times):       # the table rows of a library call on ``times`` alone
        q, p = barycentric(s, config_parents(s), *fake_states(times), times)
        x = np.concatenate([q / AU, p / lc.V], axis=2).reshape(len(times), -1)
        return np.concatenate([lc._initial()[None, :], x])

    np.testing.assert_array_equal(lc._t, np.concatenate([[s.epoch], nodes]))
    np.testing.assert_array_equal(lc._x, expected(nodes))
    np.testing.assert_array_equal(lc._ts, np.concatenate([[s.epoch], samples]))
    np.testing.assert_array_equal(lc._xs, expected(samples))
    back = LibraryCache(s, tmp_path, library=fake)
    np.testing.assert_array_equal(back._xs, lc._xs)


@pytest.mark.skipif(not os.environ.get(native.LIBRARY_ENV), reason="needs Principia's library")
def test_library_cache_matches_library(system, tmp_path):
    """Between two nodes as the library computes it: the planets to centimetres, Phobos (its loose fit) to tens of
    metres, against kilometres from Hermes' own body motion."""
    lc = LibraryCache(system, tmp_path)
    t = system.epoch + 61.3
    x = lc.state(t)
    spec = native.plugin_spec(system.source)
    s = native.sample([t], spec=spec, library=lc.library, timeout=600)
    q, p = barycentric(system, parents(system), s.q, s.p, np.array([t]))
    d = {b.name: float(np.linalg.norm(x.reshape(-1, 6)[i, :3] * AU - q[0, i])) for i, b in enumerate(system.bodies)}
    assert d["Phobos"] < 50.0, d
    assert max(v for name, v in d.items() if name != "Phobos") < 2.0, d
    assert max(d[n] for n in ("Earth", "Jupiter", "Saturn", "Neptune")) < 0.05, d
    reloaded = LibraryCache(system, tmp_path)
    assert reloaded.version == lc.version and reloaded.stored_until == lc.stored_until
