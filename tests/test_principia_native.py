"""Principia's own library driven through its C interface (hermes.principia.native).

Without the library only the data side is checked: the C struct layout, the plugin built from the bundled files
and the AliceSun → ICRS axes. The test against the library itself runs when HERMES_PRINCIPIA_LIBRARY names
principia.so / principia.dll."""

import ctypes
import json
import os
from pathlib import Path

import numpy as np
import pytest

from hermes.principia import config as principia_cfg
from hermes.principia import native

REQUEST = Path(__file__).parent / "data" / "talaria_request.json"


def test_struct_layout():
    """Field order and padding as the C++ declarations generated from journal.proto (64-bit)."""
    ptr = ctypes.sizeof(ctypes.c_void_p)
    assert ptr == 8
    assert native.BodyParameters.has_ocean.offset == 7 * ptr
    assert native.BodyParameters.axis_right_ascension.offset == 8 * ptr
    assert native.BodyParameters.j2.offset == 13 * ptr
    assert native.BodyParameters.geopotential.offset == 14 * ptr
    assert ctypes.sizeof(native.BodyParameters) == 15 * ptr
    assert ctypes.sizeof(native.BodyGeopotentialElement) == 5 * ptr
    assert ctypes.sizeof(native.QP) == 48
    assert ctypes.sizeof(native.WXYZ) == 32


def test_plugin_spec_bundled():
    """The bodies the game has, with the strings of the files and the game's parents (as Talaria reports them)."""
    spec = native.plugin_spec(principia_cfg.bundled_dir())
    assert spec.game_epoch == "JD2433647.5"
    assert spec.solar_system_epoch == "JD2433282.500000000"
    assert spec.bodies[0].params["name"] == "Sun" and spec.bodies[0].parent is None
    assert "Eris" not in spec.names
    assert [b.index for b in spec.bodies] == list(range(len(spec.bodies)))
    assert set(spec.numerics) == {"downsampling", "ephemeris", "history", "psychohistory"}
    assert spec.numerics["ephemeris"]["integration_step_size"] == "10 min"

    by_name = {b.params["name"]: b for b in spec.bodies}
    ariel = by_name["Ariel"]
    assert ariel.params["gravitational_parameter"] == "8.346344431770477e+01 km^3/s^2"
    assert ariel.params["reference_radius"] is None and ariel.params["mean_radius"] == "1 m"
    assert ariel.geopotential == []
    earth = by_name["Earth"]
    assert earth.params["mean_radius"] == earth.params["reference_radius"] == "6378.1363 km"
    assert earth.geopotential[0] == {"degree": "2", "order": "0", "cos": "-4.84169457320000017e-04", "j": None,
                                     "sin": "0.00000000000000000e+00"}
    assert by_name["Sun"].params["j2"] == "2.11060885327268404e-07"
    assert all(v is not None for v in earth.state)

    request = json.loads(REQUEST.read_text(encoding="utf-8"))
    game_parents = {b["name"]: b["centre"] for b in request["bodies"]}
    parents = {b.params["name"]: spec.bodies[b.parent].params["name"] for b in spec.bodies if b.parent is not None}
    assert parents == game_parents


class _FakeLibrary:
    """Records the body identifiers ``build_plugin`` and ``compute_states`` hand to the library."""

    def __init__(self, cities):
        self.hermes_cities = cities
        self.inserted = []         # (identifier, parent identifier or None)
        self.asked = []

    def principia__CityHash64(self, name):
        return 2 ** 63 + sum(name)             # above the int range, as real hashes mostly are

    def principia__InsertCelestialAbsoluteCartesian(self, plugin, body, parent, *rest):
        self.inserted.append((body, None if parent is None else parent._obj.value))

    def principia__CelestialFromParent(self, plugin, body):
        self.asked.append(body)
        return native.QP()

    def principia__CelestialSphereRotation(self, plugin):
        return native.WXYZ(1.0, 0.0, 0.0, 0.0)

    def __getattr__(self, name):               # the other calls: nothing to record
        return lambda *args: 1


@pytest.mark.parametrize("cities", [False, True])
def test_body_identifiers(cities, monkeypatch):
    """Up to Lichnerowicz the bodies go to the library by index, since Lie by the CityHash64 of their names
    (64-bit, also for the parent passed by pointer)."""
    spec = native.plugin_spec(principia_cfg.bundled_dir())
    lib = _FakeLibrary(cities)
    monkeypatch.setattr(native, "load_tested", lambda library, allow_untested=False: (lib, "test"))
    native.compute_states("unused", spec, [1.0])
    expected = {b.index: lib.principia__CityHash64(b.params["name"].encode()) if cities else b.index
                for b in spec.bodies}
    assert lib.inserted == [(expected[b.index], None if b.parent is None else expected[b.parent])
                            for b in spec.bodies]
    assert lib.asked == [expected[b.index] for b in spec.bodies if b.parent is not None]


class _MovingLibrary(_FakeLibrary):
    """``_FakeLibrary`` whose bodies move: each state and the sphere rotation are functions of the time advanced to
    and of the body; records the times and the bodies read at each."""

    def __init__(self):
        super().__init__(False)
        self.t = 0.0
        self.read = []             # (time, body identifier)

    def principia__AdvanceTime(self, plugin, t, planetarium_rotation):
        self.t = t

    def principia__CelestialFromParent(self, plugin, body):
        self.read.append((self.t, body))
        a, b = 1e9 * (body + 1), self.t / (body + 3.0)
        return native.QP(native.XYZ(a * np.cos(b), a * np.sin(b), 1e3 * body),
                         native.XYZ(-a * np.sin(b) / 7e3, a * np.cos(b) / 7e3, 0.1 * body))

    def principia__CelestialSphereRotation(self, plugin):
        c, s = np.cos(self.t / 9.0), np.sin(self.t / 9.0)
        return native.WXYZ(c, 0.3 * s, 0.4 * s, np.sqrt(0.75) * s)


def test_partial_reading(monkeypatch):
    """``compute_states`` / ``sample_parts`` reading only some bodies at most times: the same values as reading every
    body at every time; every body is read only at the ``full`` times, the others only at the rest."""
    spec = native.plugin_spec(principia_cfg.bundled_dir())
    lib = _MovingLibrary()
    monkeypatch.setattr(native, "load_tested", lambda library, allow_untested=False: (lib, "test"))
    times = 1000.0 + 3600.0 * np.arange(12)
    whole = native.compute_states("unused", spec, times)
    read, full = [2, 0, 5], [1, 4, 11]
    lib.read.clear()
    part = native.compute_states("unused", spec, times, bodies=read, full=full)
    assert np.array_equal(part["q"], whole["q"][:, read]) and np.array_equal(part["p"], whole["p"][:, read])
    assert np.array_equal(part["full_q"], whole["q"][full]) and np.array_equal(part["full_p"], whole["p"][full])
    n = len(whole["q"][0])
    for k, t in enumerate(times):
        asked = [body for when, body in lib.read if when == t]
        assert len(asked) == (n if k in full else len(read)), k

    # The same through ``sample_parts`` (computed in this process), with the bodies by name.
    monkeypatch.setattr(native, "in_daemon", lambda: True)
    t = spec.epoch_tt + 1.0 + np.arange(12) / 24.0
    names = [b.params["name"] for b in spec.bodies if b.parent is not None]
    every = native.sample(t, spec=spec, library="unused")
    some, both = native.sample_parts(t, ["Mars", "Earth", "Moon"], [3, 7], spec=spec, library="unused")
    rows = sorted(names.index(name) for name in ("Mars", "Earth", "Moon"))
    assert some.names == [names[i] for i in rows] and both.names == names
    assert np.array_equal(some.t, t) and np.array_equal(both.t, t[[3, 7]])
    assert np.array_equal(some.q, every.q[:, rows]) and np.array_equal(some.p, every.p[:, rows])
    assert np.array_equal(both.q, every.q[[3, 7]]) and np.array_equal(both.p, every.p[[3, 7]])
    assert some.parents[some.names.index("Moon")] == "Earth"


def test_city_collision():
    """Two names with one hash would CHECK-fail in the library: refused before it is called."""
    spec = native.plugin_spec(principia_cfg.bundled_dir())
    lib = _FakeLibrary(True)
    lib.principia__CityHash64 = lambda name: 7
    with pytest.raises(native.NativeError):
        native.celestial_ids(lib, spec)


def test_alice_sun_to_icrs_matches_talaria():
    """The raw vessel state of a Talaria request turned into ICRS as the mod did."""
    request = json.loads(REQUEST.read_text(encoding="utf-8"))
    raw = request["raw"]
    rotation = raw["celestial_sphere_rotation_wxyz"]
    q = native.alice_sun_to_icrs(rotation, raw["vessel_from_parent"]["q"])
    p = native.alice_sun_to_icrs(rotation, raw["vessel_from_parent"]["p"])
    np.testing.assert_allclose(q, request["state"]["q"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(p, request["state"]["p"], rtol=0, atol=1e-9)
    both = native.alice_sun_to_icrs(rotation, np.array([raw["vessel_from_parent"]["q"]] * 2))
    np.testing.assert_array_equal(both[1], q)


def test_times_must_increase():
    spec = native.plugin_spec(principia_cfg.bundled_dir())
    with pytest.raises(ValueError):
        native.sample([spec.epoch_tt], spec=spec, library="unused")
    with pytest.raises(ValueError):
        native.sample([spec.epoch_tt + 2, spec.epoch_tt + 1], spec=spec, library="unused")


def test_missing_library(monkeypatch, tmp_path):
    monkeypatch.setenv(native.LIBRARY_ENV, str(tmp_path / "principia.so"))
    with pytest.raises(native.NativeError):
        native.find_library()
    monkeypatch.delenv(native.LIBRARY_ENV)
    with pytest.raises(native.NativeError):
        native.find_library(ksp_dir=tmp_path)


def test_library_dir_without_settings(monkeypatch, tmp_path):
    """Outside the app (no HERMES_KSP_DIR) the library is looked for in the typical install, not Path(None)."""
    from hermes.game import install
    monkeypatch.delenv(install.KSP_ENV, raising=False)
    monkeypatch.setattr(install, "default_ksp_dir", lambda: tmp_path)
    assert native.library_dir().parent == tmp_path / "GameData" / "Principia"
    monkeypatch.delenv(native.LIBRARY_ENV, raising=False)
    with pytest.raises(native.NativeError):
        native.find_library()


def test_log_tail_keeps_check_message(tmp_path):
    """The frames of a CHECK stack trace (Windows: dozens, without symbols) do not push out the message."""
    log = tmp_path / "stderr.log"
    log.write_text("I0000 info\nF0000 parser_body.hpp:248] Check failed: invalid floating-point number\n"
                   "*** Check failure stack trace: ***\n"
                   + "    @   00007FFE11F454F2  \t(No symbol)\n" * 40, encoding="utf-8")
    tail = native._log_tail(log)
    assert "Check failed" in tail and "No symbol" not in tail


def test_game_times_must_match():
    spec = native.plugin_spec(principia_cfg.bundled_dir())
    t = [spec.epoch_tt + 1, spec.epoch_tt + 2]
    with pytest.raises(ValueError):
        native.sample(t, spec=spec, library="unused", game_times=[1.0])
    with pytest.raises(ValueError):
        native.sample(t, spec=spec, library="unused", game_times=[2.0, 1.0])


@pytest.mark.skipif(not os.environ.get(native.LIBRARY_ENV), reason="needs Principia's library")
def test_library_matches_talaria_request():
    """The library at the time of the Talaria request: the same body states as the game sent, up to the last bits.

    The fixture comes from the Windows build of Lévy; the Linux builds of Lichnerowicz and Lie agree to ~20 ulp
    (Uranus and Pluto by 1-3 mm at 3-4e12 m), the moons relative to their planets to a micrometre."""
    request = json.loads(REQUEST.read_text(encoding="utf-8"))
    spec = native.plugin_spec(principia_cfg.bundled_dir())
    t = spec.game_epoch_tt + float(request["time"]) / native.DAY
    samples = native.sample([t], spec=spec, allow_untested=True, timeout=600)
    for b in request["bodies"]:
        q, p = samples.state(b["name"], 0)
        np.testing.assert_allclose(q, b["q"], rtol=1e-14, atol=1e-3, err_msg=b["name"])
        np.testing.assert_allclose(p, b["p"], rtol=1e-14, atol=1e-6, err_msg=b["name"])


@pytest.mark.skipif(not os.environ.get(native.LIBRARY_ENV), reason="needs Principia's library")
def test_conic_tables_from_library_match_port(tmp_path, monkeypatch):
    """The conic model's planet tables sampled from the library agree with those of Hermes' port (it agrees with the
    game for the planets to centimetres; Pluto is the least certain, 0.6 m by 1977)."""
    import pykep as pk
    from hermes.nbody import cache, ephemeris
    monkeypatch.setattr(native, "in_daemon", lambda: True)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    d = principia_cfg.bundled_dir()
    system = principia_cfg.load_system(d)
    t0 = pk.epoch("1960-01-01T00:00:00").mjd2000
    t1 = t0 + 3.0
    step = ephemeris._step(system)
    library = native.find_library()
    times = t0 + step * np.arange(int(np.ceil((t1 - t0) / step)) + 1)
    r_lib, v_lib = ephemeris._compute(system, times, tmp_path, library, None, None)
    r_port, v_port = ephemeris._compute(system, times, tmp_path, None, None, None)
    for j, key in enumerate(ephemeris.PLANETS):
        assert np.linalg.norm(r_lib[j] - r_port[j], axis=1).max() < 2.0, key
        assert np.linalg.norm(v_lib[j] - v_port[j], axis=1).max() < 1e-4, key
