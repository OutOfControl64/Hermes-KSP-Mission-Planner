"""Principia files (hermes.principia.config, hermes.nbody.ephemeris) and game time formats."""

import math

import numpy as np
import pytest

from hermes import nbody
from hermes.principia import config as principia_cfg


def test_principia_files(system):
    # 33 bodies as in the RSS game (the files also have Eris, which the game and so Principia do not integrate).
    assert len(system.bodies) == 33 and "Eris" not in {b.name for b in system.bodies}
    assert system.bodies[0].name == "Sun"
    assert system.epoch == pytest.approx(2433282.5 - 2451544.5)
    earth = system.body("Earth")
    assert earth.mu == pytest.approx(398600.435436096e9)
    assert earth.reference_radius == pytest.approx(6378136.3)
    assert earth.j2 == pytest.approx(1.0826e-3, rel=1e-3)          # from C̄20 (normalized)
    assert system.body("Jupiter").j2 == pytest.approx(0.0146965720)   # given directly as "j"
    assert system.body("Sun").j2 == pytest.approx(2.1106e-7, rel=1e-4)
    assert system.body("Io").j2 == 0.0
    # Earth's axis = the ICRF pole.
    assert np.allclose(earth.pole, [0, 0, 1], atol=1e-12)


def test_config_parser_syntax():
    text = """
    // komentarz
    outer:NEEDS[X] {
      a = 1.5 km   // na końcu linii
      inner
      {
        b = 2 deg / d
      }
    }
    """
    root = principia_cfg.parse_config(text)
    outer = principia_cfg.find_node(root, "outer")
    assert principia_cfg.quantity(principia_cfg.value(outer, "a")) == 1500.0
    inner = principia_cfg.nodes(outer, "inner")[0]
    assert principia_cfg.quantity(principia_cfg.value(inner, "b")) == pytest.approx(math.radians(2) / 86400)
    with pytest.raises(ValueError):
        principia_cfg.quantity("3 parsec")
    assert principia_cfg.instant("JD2451545.0") == 0.5


def test_config_dir_lookup(tmp_path):
    ksp = tmp_path / "KSP"
    d = ksp / "GameData" / "Principia" / "real_solar_system"
    d.mkdir(parents=True)
    (ksp / "GameData" / "RealSolarSystem").mkdir()      # the files need it (NEEDS[RealSolarSystem])
    for f in principia_cfg.bundled_dir().glob("*.cfg"):
        (d / f.name).write_bytes(f.read_bytes())
    assert principia_cfg.find_config_dir(ksp) == d
    assert principia_cfg.find_config_dir(ksp / "GameData") == d
    # A directory without files: keep searching (installation or the copy in the app).
    assert principia_cfg.find_config_dir(tmp_path / "pusty") != tmp_path / "pusty"



def test_needs_met(tmp_path):
    for name in ("A", "B", "Sub/Dir"):
        (tmp_path / name).mkdir(parents=True)
    met = principia_cfg.needs_met
    assert met("node", tmp_path) and met("node:NEEDS[A]", tmp_path) and met("node:NEEDS[a]", tmp_path)
    assert not met("node:NEEDS[C]", tmp_path) and not met("node:NEEDS[A,C]", tmp_path)
    assert met("node:NEEDS[A|C]", tmp_path) and met("node:NEEDS[A&B]", tmp_path) and met("node:NEEDS[Sub/Dir]", tmp_path)
    assert met("node:NEEDS[!C]", tmp_path) and not met("node:NEEDS[!A]", tmp_path)
    assert met("node:NEEDS[C]", None)             # outside a KSP install


def _url_config(parent_url, text):
    """A node as Module Manager keeps it in its cache."""
    return f"UrlConfig\n{{\n\tparentUrl = {parent_url}\n" + text + "\n}\n"


def _planet_pack(tmp_path, cache=True):
    """KSP install with a planet pack: Principia's RSS files inactive (no RealSolarSystem), the pack's Principia nodes
    (the bundled RSS ones without NEEDS) and a Kopernicus Jupiter radius in Module Manager's cache."""
    ksp = tmp_path / "KSP"
    game_data = ksp / "GameData"
    files = game_data / "Principia" / "real_solar_system"
    files.mkdir(parents=True)
    pack = game_data / "Pack"
    pack.mkdir()
    texts = {}
    for f in principia_cfg.bundled_dir().glob("*.cfg"):
        (files / f.name).write_bytes(f.read_bytes())
        text = f.read_text(encoding="utf-8").replace(":NEEDS[RealSolarSystem]", "")
        (pack / f.name).write_text(text, encoding="utf-8")
        texts[f.name] = text
    if cache:
        kopernicus = ("Kopernicus\n{\n\tBody\n\t{\n\t\tname = Jupiter\n\t\tTemplate\n\t\t{\n\t\t\tname = Jool\n\t\t}\n"
                      "\t\tProperties\n\t\t{\n\t\t\tradius = 66316000\n\t\t}\n\t}\n}")
        content = "".join(_url_config(f"Pack/{name}", text) for name, text in sorted(texts.items()))
        content += _url_config("Pack/Bodies.cfg", kopernicus)
        (game_data / principia_cfg.CONFIG_CACHE).write_text(content, encoding="utf-8")
    return ksp


def test_planet_pack_from_module_manager_cache(tmp_path, monkeypatch):
    """A KSP install whose Principia files the game does not load: the configuration and the radii come from Module
    Manager's cache; an RSS install keeps its files."""
    import os
    from hermes.astro import bodies
    from hermes.game import install
    ksp = _planet_pack(tmp_path)
    cache = ksp / "GameData" / principia_cfg.CONFIG_CACHE
    assert principia_cfg.find_config_dir(ksp) == cache
    system = principia_cfg.load_system(ksp)
    rss = principia_cfg.load_system(principia_cfg.bundled_dir())
    assert system.source == cache and len(system.bodies) == len(rss.bodies)
    assert system.numerics == rss.numerics and system.radii == {"Jupiter": 66316000.0}
    assert system.fingerprint != rss.fingerprint and not rss.radii
    assert principia_cfg.load_system(system.source).fingerprint == system.fingerprint   # as results reload it
    from hermes.principia import native
    spec = native.plugin_spec(ksp)
    assert spec.source == str(cache) and len(spec.bodies) == len(rss.bodies)
    # The library is given the system's source, the cache itself; a stray GameData/GameData does not hide it.
    (ksp / "GameData" / "GameData").mkdir()
    assert principia_cfg.find_config_dir(cache) == cache
    assert native.plugin_spec(system.source).source == str(cache)

    # Radii in the game: Kopernicus where the pack has them, the catalogue elsewhere and when the settings choose it.
    monkeypatch.setenv(install.KSP_ENV, str(ksp))
    monkeypatch.setenv(install.RADII_ENV, "game")
    assert bodies.radius("jupiter") == 66316000.0 and bodies.radius("venus") == bodies.CATALOG["venus"].radius
    assert bodies.Body("jupiter").radius == 66316000.0
    monkeypatch.setenv(install.RADII_ENV, "catalog")
    assert bodies.radius("jupiter") == bodies.CATALOG["jupiter"].radius

    # A pack file changed after the cache was written: the game has not loaded it yet.
    later = cache.stat().st_mtime + 60
    os.utime(ksp / "GameData" / "Pack" / principia_cfg.GRAVITY_FILE, (later, later))
    with pytest.raises(principia_cfg.ConfigError):
        principia_cfg.find_config_dir(ksp)

    # With RealSolarSystem installed the game loads Principia's files: those, as before.
    (ksp / "GameData" / "RealSolarSystem").mkdir()
    assert principia_cfg.find_config_dir(ksp) == ksp / "GameData" / "Principia" / "real_solar_system"
    assert principia_cfg.load_system(ksp).fingerprint == rss.fingerprint


def test_rss_radii_from_module_manager_cache(tmp_path, monkeypatch):
    """An RSS install (Principia's files loaded by the game) takes the radii from Module Manager's cache too: KSP and
    Principia measure altitudes from the Kopernicus radius, for the oblate giant planets the equatorial one. Without a
    cache, outside an install or with the catalogue chosen: the catalogue."""
    from hermes.astro import bodies
    from hermes.game import install
    ksp = _planet_pack(tmp_path)
    (ksp / "GameData" / "RealSolarSystem").mkdir()
    cache = ksp / "GameData" / principia_cfg.CONFIG_CACHE
    cache.write_text(cache.read_text(encoding="utf-8").replace("66316000", "70941833.4167727"), encoding="utf-8")
    assert principia_cfg.find_config_dir(ksp) == ksp / "GameData" / "Principia" / "real_solar_system"
    assert principia_cfg.game_cache(principia_cfg.find_config_dir(ksp)) == cache
    assert principia_cfg.game_cache(principia_cfg.bundled_dir()) is None
    monkeypatch.setenv(install.KSP_ENV, str(ksp))
    monkeypatch.setenv(install.RADII_ENV, "game")
    assert bodies.radius("jupiter") == 70941833.4167727 and bodies.radius("venus") == bodies.CATALOG["venus"].radius
    monkeypatch.setenv(install.RADII_ENV, "catalog")
    assert bodies.radius("jupiter") == bodies.CATALOG["jupiter"].radius
    monkeypatch.setenv(install.RADII_ENV, "game")
    cache.unlink()
    monkeypatch.setenv(install.KSP_ENV, str(ksp / "GameData"))      # another folder key: read again
    assert bodies.radius("jupiter") == bodies.CATALOG["jupiter"].radius


def test_inactive_files_without_cache(tmp_path, monkeypatch):
    """Principia's files that the game does not load and no Module Manager cache: an error for the chosen folder,
    never another install's files; a typical install in that state is skipped."""
    from hermes.game import install
    ksp = _planet_pack(tmp_path, cache=False)
    with pytest.raises(principia_cfg.ConfigError):
        principia_cfg.find_config_dir(ksp)
    assert principia_cfg.rss_dir(ksp) is None
    monkeypatch.delenv(install.KSP_ENV, raising=False)
    monkeypatch.setattr(install, "KSP_DIRS", [ksp])
    assert principia_cfg.find_config_dir() == principia_cfg.bundled_dir()

def test_principia_ephemeris(tmp_path, monkeypatch):
    """Planets from the Principia n-body model: heliocentric ecliptic J2000, UTC, μ from Principia.

    At 1950 itself (the Principia initial state) they agree with DE440 to hundreds of km. Comparison at the
    same TT instant: pykep computes DE440 with a constant TT − UTC = 64.184 s (the 2000 value), while the
    Principia ephemerides - like the n-body module - use the true one (in 1950: 32.184 s).
    """
    import pykep as pk
    from hermes.astro import bodies
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    d = principia_cfg.bundled_dir()
    principia_ephemeris.clear_memory()
    t0 = pk.epoch("1950-01-02T00:00:00").mjd2000
    t1 = t0 + 20.0
    # Jupiter: DE440 in Hermes is the barycenter of its system, Principia - the planet alone, which the
    # Galilean moons sway by thousands of km and up to about 2 m/s.
    for key, limit_km, limit_ms in [("mercury", 500, 0.5), ("venus", 500, 0.5), ("earth", 500, 0.5),
                                    ("jupiter", 3000, 5.0)]:
        b = bodies.Body(key, "principia", d)
        b.tabulate(t0, t1)
        assert b.mu_self == pytest.approx(principia_ephemeris.mu(key, d))
        t = t0 + 10.3
        r, v = b.eph_mjd(t)
        rd, vd = bodies.Body(key, "de440").eph_mjd(t + (nbody.tt_minus_utc(t) - 64.184) / 86400)
        assert np.linalg.norm(np.array(r) - rd) / 1e3 < limit_km, key
        assert np.linalg.norm(np.array(v) - vd) < limit_ms, key
        # Outside the table: Kepler motion from the edge (for drawing full orbits).
        r_out, _ = b.eph_mjd(t1 + 5.0)
        assert np.linalg.norm(np.array(r_out) - bodies.Body(key, "de440").eph_mjd(t1 + 5.0)[0]) < 1e8
    # The table from disk on second use.
    assert list(tmp_path.glob("eph_*.npz"))
    principia_ephemeris.clear_memory()
    b = bodies.Body("earth", "principia", d)
    b.tabulate(t0, t1)
    step = b.table.step
    assert b.table.t0 <= t0 and b.table.t0 / step == pytest.approx(round(b.table.t0 / step), abs=1e-9)  # common grid
    # The chosen Principia directory travels with the body to the optimizer's island processes.
    import pickle
    assert pickle.loads(pickle.dumps(b)).principia_dir == d



def test_asteroid_target_tables(tmp_path, monkeypatch):
    """An asteroid target (Vesta) gets its table rows computed on their own: the planets' table and its saved file are
    those of a mission without it."""
    import pykep as pk
    from hermes.astro import bodies
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)          # computed in this process
    d = principia_cfg.bundled_dir()
    principia_ephemeris.clear_memory()
    t0 = pk.epoch("1950-01-02T00:00:00").mjd2000
    planets = principia_ephemeris.tables(t0, t0 + 10.0, d)
    files = set(tmp_path.glob("eph_*.npz"))
    assert "vesta" not in planets and len(files) == 1
    vesta = bodies.Body("vesta", "principia", d)
    vesta.tabulate(t0, t0 + 10.0)
    assert len(set(tmp_path.glob("eph_*.npz")) - files) == 1
    assert 2.0 < np.linalg.norm(vesta.eph_mjd(t0 + 5.0)[0]) / pk.AU < 2.7
    both = principia_ephemeris.tables(t0, t0 + 10.0, d, extra=("vesta",))
    assert np.array_equal(both["earth"]._arrays[0], planets["earth"]._arrays[0])

def test_table_grid_years():
    """The common grid: the nodes of consecutive years follow each other; the years of an interval have a node at or
    before its start and one at or after its end; the first year starts after Principia's initial instant."""
    import pykep as pk
    from hermes.nbody import ephemeris as principia_ephemeris
    mjd = lambda text: pk.epoch(text).mjd2000
    grid = principia_ephemeris._Grid(principia_cfg.bundled_dir(), None)
    step = grid.step
    assert grid.k_range(2030)[1] == grid.k_range(2031)[0]
    assert grid.k_range(2030)[0] * step >= mjd("2030-01-01T00:00:00") > (grid.k_range(2030)[0] - 1) * step
    for t0, t1 in [("2030-03-05T12:00:00", "2031-07-01T00:00:00"), ("2030-01-01T00:00:00", "2032-01-01T00:00:00"),
                   ("2031-12-31T23:00:00", "2032-01-01T01:00:00")]:
        years = grid.years(mjd(t0), mjd(t1))
        assert grid.k_range(years[0])[0] * step <= mjd(t0) and (grid.k_range(years[-1])[1] - 1) * step >= mjd(t1)
    assert list(grid.years(mjd("2030-03-05T12:00:00"), mjd("2031-07-01T00:00:00"))) == [2030, 2031]
    first = grid.k_range(1950)
    assert first[0] == grid.first_k and first[0] * step > principia_ephemeris.epoch_utc(principia_cfg.bundled_dir())
    assert grid.k_range(1949)[0] == grid.k_range(1949)[1]                     # before the initial instant: empty


def test_tables_shared_by_nearby_windows(tmp_path, monkeypatch):
    """A mission within years already computed uses their files; a longer one computes only its missing years. The
    table put together from the files is the one computed at once (the common grid)."""
    import pykep as pk
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)          # computed in this process
    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: None)
    d = principia_cfg.bundled_dir()
    computed = []
    compute = principia_ephemeris._compute

    def counted(sys_, times, *args, **kwargs):
        computed.append((principia_ephemeris._year(times[0]), principia_ephemeris._year(times[-1])))
        return compute(sys_, times, *args, **kwargs)
    monkeypatch.setattr(principia_ephemeris, "_compute", counted)
    principia_ephemeris.clear_memory()
    t0 = pk.epoch("1950-03-01T00:00:00").mjd2000
    assert principia_ephemeris.cached(t0, t0 + 20.0, d) is None and computed == []
    first = principia_ephemeris.tables(t0, t0 + 20.0, d)
    assert computed == [(1950, 1950)] and len(list(tmp_path.glob("eph_*.npz"))) == 1
    principia_ephemeris.clear_memory()
    assert principia_ephemeris.cached(t0 + 3.0, t0 + 200.0, d)["mars"].t0 == first["mars"].t0   # from the file
    second = principia_ephemeris.tables(t0 + 300.0, t0 + 400.0, d)        # into 1951: only that year
    assert computed == [(1950, 1950), (1951, 1951)] and len(list(tmp_path.glob("eph_*.npz"))) == 2
    n = len(first["mars"]._arrays[0])
    assert np.array_equal(second["mars"]._arrays[0][:n], first["mars"]._arrays[0])

    # The same two years computed at once in another folder: the same nodes.
    other = tmp_path / "other"
    principia_ephemeris.clear_memory()
    both = principia_ephemeris.tables(t0 + 300.0, t0 + 400.0, d, cache_dir=other)
    assert computed[-1] == (1950, 1951)
    for key in principia_ephemeris.PLANETS:
        assert np.array_equal(both[key]._arrays[0], second[key]._arrays[0]), key
        assert np.array_equal(both[key]._arrays[1], second[key]._arrays[1]), key


def test_conic_model_ephemerides_ready(tmp_path, monkeypatch):
    """``Mga1dsm.ephemerides_ready``: other sources always; Principia tables only once they are computed (then from
    memory or disk). The tables prepared are those the bodies take: the planets, and one more per asteroid target."""
    from hermes.conic.model import Mga1dsm
    from hermes.mission.config import MissionConfig
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: None)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)          # computed in this process
    window = ["1950-02-01T00:00:00", "1950-02-10T00:00:00"]
    assert Mga1dsm(MissionConfig(ephemeris="de440", launch_window=window)).ephemerides_ready()
    udp = Mga1dsm(MissionConfig(ephemeris="principia", launch_window=window), principia_cfg.bundled_dir())
    principia_ephemeris.clear_memory()
    assert not udp.ephemerides_ready()
    udp.prepare_ephemerides()
    assert udp.ephemerides_ready()
    principia_ephemeris.clear_memory()
    assert udp.ephemerides_ready()                                          # from the file
    udp.names = ["earth", "vesta", "mars", "vesta"]
    assert udp._table_extras() == [(), ("vesta",)]


def test_load_system_parsed_once(tmp_path, monkeypatch):
    """The Principia configuration is parsed once per set of files: later calls return copies (their lists can be
    changed without touching the kept system); a changed file is parsed again."""
    import os
    import shutil
    d = tmp_path / "rss"
    shutil.copytree(principia_cfg.bundled_dir(), d)
    parsed = []
    parse = principia_cfg._parse_system
    monkeypatch.setattr(principia_cfg, "_parse_system", lambda texts: parsed.append(texts.source) or parse(texts))
    first = principia_cfg.load_system(d)
    second = principia_cfg.load_system(d)
    assert len(parsed) == 1 and second.fingerprint == first.fingerprint
    second.bodies.pop()
    assert len(principia_cfg.load_system(d).bodies) == len(first.bodies)
    gravity = d / principia_cfg.GRAVITY_FILE
    st = gravity.stat()
    os.utime(gravity, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    principia_cfg.load_system(d)
    assert len(parsed) == 2


def test_ephemeris_save_and_read(tmp_path, monkeypatch):
    """The file locked by another process (Windows: replacing it fails) leaves no half-written file behind; a table
    saved before dwarf planets were added, on another grid or damaged is not used."""
    import os
    from hermes.nbody import ephemeris as principia_ephemeris
    grid = principia_ephemeris._Grid(principia_cfg.bundled_dir(), None)
    path = grid.path(tmp_path, "planets", 1960)
    k0, k1 = grid.k_range(1960)
    r = np.zeros((len(principia_ephemeris.PLANETS), k1 - k0, 3))

    def locked(src, dst):
        raise PermissionError(5, "Access is denied")
    principia_ephemeris.clear_memory()
    with monkeypatch.context() as m:
        m.setattr(os, "replace", locked)
        principia_ephemeris._save(path, k0, r, r)
    assert not path.exists() and not list(tmp_path.glob("*.tmp.npz"))
    principia_ephemeris._save(path, k0, r, r)
    assert principia_ephemeris._chunk(grid, tmp_path, "planets", 1960)[0].shape == r.shape
    principia_ephemeris.clear_memory()
    np.savez(path, k0=np.array(k0), r=r[:9], v=r[:9])
    assert principia_ephemeris._chunk(grid, tmp_path, "planets", 1960) is None
    np.savez(path, k0=np.array(k0 + 1), r=r, v=r)                      # another grid
    assert principia_ephemeris._chunk(grid, tmp_path, "planets", 1960) is None
    np.savez(path, k0=np.array(k0), r=r, v=r[:, :5])                   # velocities of another length
    assert principia_ephemeris._chunk(grid, tmp_path, "planets", 1960) is None
    principia_ephemeris._save(path, k0, r, r)
    whole = path.read_bytes()
    for damaged in (whole[:len(whole) // 2], b""):                     # cut short, empty: computed again
        path.write_bytes(damaged)
        assert principia_ephemeris._chunk(grid, tmp_path, "planets", 1960) is None


def test_ephemeris_tables_in_child_process(tmp_path, monkeypatch):
    """The window process does not compile the forces (LLVM may abort it): a child process computes the tables and
    saves them, the parent reads the file. A crashed child is reported, a daemon process computes by itself."""
    import pykep as pk
    from hermes import process
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    d = principia_cfg.bundled_dir()
    t0 = pk.epoch("1950-01-02T00:00:00").mjd2000
    t1 = t0 + 5.0

    def not_here(*args, **kwargs):
        raise AssertionError("computed in the calling process")
    principia_ephemeris.clear_memory()
    with monkeypatch.context() as m:
        m.setattr(principia_ephemeris, "_compute", not_here)
        with monkeypatch.context() as crash:
            crash.setenv("HERMES_TEST_PROCESS_ABORT", "1")      # the child dies before it computes anything
            with pytest.raises(process.ProcessCrashed):
                principia_ephemeris.tables(t0, t1, d)
        assert not list(tmp_path.glob("eph_*.npz"))
        table = principia_ephemeris.tables(t0, t1, d)
        assert list(tmp_path.glob("eph_*.npz")) and set(table) == set(principia_ephemeris.PLANETS)
        principia_ephemeris.clear_memory()
        assert set(principia_ephemeris.tables(t0, t1, d)) == set(principia_ephemeris.PLANETS)   # from the file

    # A daemon process (island, task of the window) may not spawn: it computes the table itself.
    for f in tmp_path.glob("eph_*.npz"):
        f.unlink()
    principia_ephemeris.clear_memory()
    with monkeypatch.context() as m:
        m.setattr(process, "in_daemon", lambda: True)
        m.setattr(process, "run_in_process", not_here)
        assert set(principia_ephemeris.tables(t0, t1, d)) == set(principia_ephemeris.PLANETS)
    assert list(tmp_path.glob("eph_*.npz"))


def _library_from_port(monkeypatch, tmp_path, system, cheap=False):
    """Principia's library replaced by Hermes' own body motion: ``native.sample`` returns the BodyCache states
    relative to the parents in ICRS, as the library does. Returns the list of the libraries it was called with.
    ``cheap``: smooth made-up states instead, for tests of which times are computed (the port's states of years of
    table times take tens of seconds)."""
    from hermes.nbody import cache
    from hermes.nbody.constants import AU
    from hermes.principia.config import parents
    from hermes.principia import native
    fake = tmp_path / "principia.so"
    fake.write_bytes(b"not a library")
    port = cache.BodyCache(system, tmp_path)
    parent = parents(system)
    n = len(system.bodies)
    calls = []

    def sample(times, spec=None, library=None, stop=None, **kwargs):
        calls.append(library)
        if cheap:
            t = np.asarray(times, dtype=float)[:, None, None]
            i = np.arange(n)[None, :, None]
            x = np.concatenate([np.cos(t / (i + 3) + i), np.sin(t / (i + 3)), np.cos(t + i) / (i + 1),
                                np.sin(t / (i + 5)), np.cos(t / (i + 2)), np.sin(t + i)], axis=2) * 0.1
        else:
            x = np.array([port.state(t) for t in times]).reshape(len(times), n, 6)
        q, v = x[:, :, :3] * AU, x[:, :, 3:] * port.V
        rel = lambda a: np.stack([a[:, i] - a[:, parent[i]] for i in range(1, n)], axis=1)
        return native.Samples(version="2026101016-Lichnerowicz-0-gtest", library=str(library),
                              names=[b.name for b in system.bodies[1:]], parents=[], t=np.asarray(times),
                              q=rel(q), p=rel(v))

    def sample_parts(times, bodies, full, spec=None, library=None, stop=None, **kwargs):
        whole = sample(times, spec, library, stop)
        cols = [whole.names.index(name) for name in bodies]
        full = np.asarray(full, dtype=int)
        return (native.Samples(whole.version, whole.library, list(bodies), [], whole.t, whole.q[:, cols],
                               whole.p[:, cols]),
                native.Samples(whole.version, whole.library, whole.names, [], whole.t[full], whole.q[full],
                               whole.p[full]))
    monkeypatch.setattr(native, "sample", sample)
    monkeypatch.setattr(native, "sample_parts", sample_parts)
    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: fake)
    return fake, calls


def test_ephemeris_tables_from_library(tmp_path, monkeypatch):
    """The planet tables of the conic model come from Principia's library; Hermes' port only without it. The
    library's states (here: the port's, handed over as the library would) end up as the same tables, in a file of
    their own, with the message of what they come from."""
    import pykep as pk
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache
    from hermes.principia import native
    d = principia_cfg.bundled_dir()
    system = principia_cfg.load_system(d)
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)   # computed in this process
    t0 = pk.epoch("1950-01-02T00:00:00").mjd2000
    t1 = t0 + 3.0
    fake, calls = _library_from_port(monkeypatch, tmp_path, system)
    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: None)
    principia_ephemeris.clear_memory()
    said = []
    from_port = principia_ephemeris.tables(t0, t1, d, on_message=said.append)
    assert calls == [] and any("port" in m for m in said)

    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: fake)
    said.clear()
    from_library = principia_ephemeris.tables(t0, t1, d, on_message=said.append)
    assert calls == [fake] and any("Lichnerowicz" in m for m in said)
    assert len(list(tmp_path.glob("eph_*.npz"))) == 2                # one file per source
    step, start = from_port["earth"].step, from_port["earth"].t0
    for key in principia_ephemeris.PLANETS:
        for k in (0, 5, 20):
            r_p, v_p = from_port[key].eph_mjd(start + k * step)
            r_l, v_l = from_library[key].eph_mjd(start + k * step)
            assert np.linalg.norm(np.subtract(r_p, r_l)) < 1e-3 and np.linalg.norm(np.subtract(v_p, v_l)) < 1e-9, key
    # The second use reads the file: the library is not asked again.
    principia_ephemeris.clear_memory()
    principia_ephemeris.tables(t0, t1, d)
    assert calls == [fake]

    # A library with other bodies than the Principia files: refused.
    class Other:
        names = ["Sun"]
    monkeypatch.setattr(native, "plugin_spec", lambda config_dir=None: Other())
    principia_ephemeris.clear_memory()
    with pytest.raises(native.NativeError):
        principia_ephemeris.tables(t0 + 400.0, t1 + 400.0, d)      # the next year: a new table


def test_library_pass_stores_nbody_table(tmp_path, monkeypatch):
    """One pass of the library gives the conic tables of a mission, with all its asteroid targets, and the n-body body
    motion (``LibraryCache``) up to ``nbody_end`` of its last year, the same as from a pass of its own. A later pass
    within that motion only samples its tables. (No table horizon here: the request's years only.)"""
    import pykep as pk
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache
    from hermes.nbody.library_cache import NODE_DAYS, LibraryCache
    d = principia_cfg.bundled_dir()
    system = principia_cfg.load_system(d)
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)   # computed in this process
    fake, calls = _library_from_port(monkeypatch, tmp_path, system)
    principia_ephemeris.clear_memory()
    t0 = pk.epoch("1950-01-02T00:00:00").mjd2000
    said = []
    principia_ephemeris.prepare(t0, t0 + 3.0, d, extra=["vesta"], on_message=said.append)
    assert len(calls) == 1 and len(said) == 3 and "1950–1950" in said[0]
    assert principia_ephemeris.cached(t0, t0 + 3.0, d, extra=("vesta",)) is not None
    lib = LibraryCache(system, tmp_path, fake)
    assert principia_ephemeris.nbody_end(1950) <= lib.stored_until < principia_ephemeris.nbody_end(1950) + NODE_DAYS
    own = LibraryCache(system, tmp_path / "own", fake)
    own._compute(lib.stored_until - 1e-6, None, None, None)
    assert np.array_equal(own._t, lib._t) and np.array_equal(own._x, lib._x)
    m = min(len(own._ts), len(lib._ts))
    assert np.array_equal(own._xs[:m], lib._xs[:m])

    # Vesta's year computed again: the n-body table reaches far enough, only the tables are sampled.
    principia_ephemeris._Grid(d, fake).path(tmp_path, "vesta", 1950).unlink()
    principia_ephemeris.clear_memory()
    said.clear()
    principia_ephemeris.prepare(t0, t0 + 3.0, d, extra=["vesta"], on_message=said.append)
    assert len(calls) == 3 and len(said) == 2
    assert LibraryCache(system, tmp_path, fake).stored_until == lib.stored_until

    # Only an early year is missing and the n-body table is gone: the pass stores it past the mission's last year,
    # not only past the missing year.
    principia_ephemeris.prepare(t0 + 400.0, t0 + 410.0, d)
    LibraryCache.file_path(system, tmp_path).unlink()
    principia_ephemeris._Grid(d, fake).path(tmp_path, "planets", 1950).unlink()
    principia_ephemeris.clear_memory()
    principia_ephemeris.prepare(t0, t0 + 410.0, d)
    assert LibraryCache(system, tmp_path, fake).stored_until >= principia_ephemeris.nbody_end(1951)


def test_tables_pass_to_horizon(tmp_path, monkeypatch):
    """A request with a missing year computes, in one pass, every missing year from Principia's first year up to the
    table horizon; year files already there are kept, not computed again. Later requests within the horizon compute
    nothing; one past it moves the pass to its own last year. The pass stores the n-body table up to the horizon
    (``nbody_end``), and its year files equal those of passes of their own. The same rule holds for Hermes' port."""
    import pykep as pk
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache
    from hermes.nbody.library_cache import NODE_DAYS, LibraryCache
    d = principia_cfg.bundled_dir()
    system = principia_cfg.load_system(d)
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)   # computed in this process
    fake, calls = _library_from_port(monkeypatch, tmp_path, system, cheap=True)
    grid = principia_ephemeris._Grid(d, fake)
    computed = []                                                     # years of the table times of each pass
    compute = principia_ephemeris._compute

    def spy(sys_, times, *args, **kwargs):
        computed.append(sorted({principia_ephemeris._year(t) for t in times}))
        return compute(sys_, times, *args, **kwargs)
    monkeypatch.setattr(principia_ephemeris, "_compute", spy)
    epoch = lambda text: pk.epoch(text).mjd2000
    principia_ephemeris.clear_memory()
    principia_ephemeris.prepare(epoch("1951-06-01T00:00:00"), epoch("1951-06-05T00:00:00"), d)    # no horizon
    kept = grid.path(tmp_path, "planets", 1951)
    kept_stat = kept.stat().st_mtime_ns

    monkeypatch.setattr(principia_ephemeris, "HORIZON_YEAR", 1952)
    principia_ephemeris.clear_memory()
    said = []
    principia_ephemeris.prepare(epoch("1950-03-01T00:00:00"), epoch("1950-03-05T00:00:00"), d, on_message=said.append)
    assert computed[-1] == [1950, 1952] and len(calls) == 2
    assert "1950–1952" in said[0] and "(2 " in said[0]
    assert kept.stat().st_mtime_ns == kept_stat
    assert all(grid.path(tmp_path, "planets", y).exists() for y in (1950, 1951, 1952))
    lib = LibraryCache(system, tmp_path, fake)
    end = principia_ephemeris.nbody_end(1952)
    assert end <= lib.stored_until < end + NODE_DAYS

    principia_ephemeris.clear_memory()
    said.clear()
    principia_ephemeris.prepare(epoch("1952-06-01T00:00:00"), epoch("1952-07-01T00:00:00"), d, on_message=said.append)
    assert len(computed) == 2 and len(calls) == 2 and said == []        # within the horizon: nothing

    principia_ephemeris.prepare(epoch("1953-03-01T00:00:00"), epoch("1953-03-05T00:00:00"), d)    # past it
    assert computed[-1] == [1953] and len(calls) == 3
    assert LibraryCache(system, tmp_path, fake).stored_until >= principia_ephemeris.nbody_end(1953)

    # The year files of the horizon pass equal those of a pass of their own.
    own = tmp_path / "own"
    monkeypatch.setattr(principia_ephemeris, "HORIZON_YEAR", None)
    principia_ephemeris.clear_memory()
    principia_ephemeris.tables(epoch("1952-06-01T00:00:00"), epoch("1952-06-05T00:00:00"), d, cache_dir=own)
    with np.load(grid.path(own, "planets", 1952)) as a, np.load(grid.path(tmp_path, "planets", 1952)) as b:
        assert np.array_equal(a["r"], b["r"]) and np.array_equal(a["v"], b["v"])

    # Hermes' port (no library): the same rule.
    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: None)
    monkeypatch.setattr(principia_ephemeris, "HORIZON_YEAR", 1951)
    principia_ephemeris.clear_memory()
    principia_ephemeris.tables(epoch("1950-03-01T00:00:00"), epoch("1950-03-05T00:00:00"), d)
    assert computed[-1] == [1950, 1951]
    port = principia_ephemeris._Grid(d, None)
    assert [port.path(tmp_path, "planets", y).exists() for y in (1950, 1951, 1952)] == [True, True, False]


def _other_library(monkeypatch, tmp_path, name, offset=0.0, version="2026110907-Lie-0-gtest"):
    """Another library file (a new release, or the KSP folder moved) beside the fake one of ``_library_from_port``
    (call that first): it answers as that one with its own ``version``, every position moved by ``offset`` [m] (0: the
    same motion bit for bit)."""
    from pathlib import Path
    from hermes.principia import native
    other = tmp_path / name / "principia.so"
    other.parent.mkdir()
    other.write_bytes(b"another library file")
    sample, sample_parts = native.sample, native.sample_parts

    def changed(s, library):
        if Path(library) == other:
            s.version = version
            s.q = s.q + offset
        return s

    def sample2(times, spec=None, library=None, stop=None, **kwargs):
        return changed(sample(times, spec, library, stop), library)

    def sample_parts2(times, bodies, full, spec=None, library=None, stop=None, **kwargs):
        part, whole = sample_parts(times, bodies, full, spec, library, stop)
        return changed(part, library), changed(whole, library)
    monkeypatch.setattr(native, "sample", sample2)
    monkeypatch.setattr(native, "sample_parts", sample_parts2)
    return other


def _year_generation(path):
    with np.load(path) as data:
        return str(data["generation"])


def test_new_library_file_with_the_same_motion(tmp_path, monkeypatch):
    """A library file the acceptance record does not list (a new release, a moved KSP folder): the tables are not
    ready (``cached`` None, without starting any process) until it is checked against the stored n-body table. With
    the same motion bit for bit it joins the record: no pass, no table file changed, the tables ready for both files.
    A missing or damaged record accepts no file: the check runs again and restores it."""
    from unittest.mock import ANY
    import pykep as pk
    from hermes import process
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache, library_cache
    from hermes.principia import native
    d = principia_cfg.bundled_dir()
    system = principia_cfg.load_system(d)
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)   # computed in this process
    fake, calls = _library_from_port(monkeypatch, tmp_path, system, cheap=True)
    other = _other_library(monkeypatch, tmp_path, "moved")
    computed = []
    compute = principia_ephemeris._compute

    def spy(*args, **kwargs):
        computed.append(args[1])
        return compute(*args, **kwargs)
    monkeypatch.setattr(principia_ephemeris, "_compute", spy)
    t0 = pk.epoch("1950-03-01T00:00:00").mjd2000
    principia_ephemeris.clear_memory()
    principia_ephemeris.prepare(t0, t0 + 3.0, d)
    generation, files = library_cache.read_record(system, tmp_path)
    assert len(computed) == 1 and set(files) == {library_cache.library_key(fake)}
    stamps = {p.name: p.stat().st_mtime_ns for p in tmp_path.glob("*.npz")}
    assert len(stamps) == 2 and all(_year_generation(p) == generation for p in tmp_path.glob("eph_*.npz"))

    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: other)
    principia_ephemeris.clear_memory()

    def no_process(*args, **kwargs):
        raise AssertionError("a process started")
    with monkeypatch.context() as m:
        m.setattr("hermes.process.in_daemon", lambda: False)
        m.setattr(process, "run_in_process", no_process)
        m.setattr(native, "run_child", no_process)
        m.setattr(native, "sample", no_process)
        assert principia_ephemeris.cached(t0, t0 + 3.0, d) is None             # not ready before the check
    assert library_cache.LibraryCache.saved_until(system, tmp_path, other) is None
    said = []
    principia_ephemeris.prepare(t0, t0 + 3.0, d, on_message=said.append)
    assert len(computed) == 1 and calls[-1] == other and len(said) == 2       # checked, nothing computed
    assert str(other) in said[0] and "Lichnerowicz (2026101016)" in said[0]
    assert "Lie (2026110907)" in said[1] and "Lichnerowicz (2026101016)" in said[1]
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.glob("*.npz")} == stamps
    again, files = library_cache.read_record(system, tmp_path)
    assert again == generation and set(files) == {library_cache.library_key(p) for p in (fake, other)}
    assert files[library_cache.library_key(other)]["version"] == "2026110907-Lie-0-gtest"
    assert principia_ephemeris.cached(t0, t0 + 3.0, d) is not None
    principia_ephemeris.clear_memory()
    assert principia_ephemeris.cached(t0, t0 + 3.0, d) is not None            # from the files
    assert library_cache.LibraryCache.saved_until(system, tmp_path, other) is not None
    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: fake)
    assert principia_ephemeris.cached(t0, t0 + 3.0, d) is not None            # the first file still accepted

    # A missing or damaged record accepts no file: checked again (the same motion), the record written anew.
    record = library_cache.record_path(system, tmp_path)
    for damage in (record.unlink, lambda: record.write_text("{\"generation\": ", encoding="utf-8")):
        damage()
        principia_ephemeris.clear_memory()
        assert principia_ephemeris.cached(t0, t0 + 3.0, d) is None
        n = len(calls)
        principia_ephemeris.prepare(t0, t0 + 3.0, d)
        assert len(calls) == n + 1 and len(computed) == 1
        assert library_cache.read_record(system, tmp_path) == (generation, {library_cache.library_key(fake): ANY})
        assert principia_ephemeris.cached(t0, t0 + 3.0, d) is not None
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.glob("*.npz")} == stamps

    # No record and no n-body table: nothing to compare with, every table computed again under a new generation.
    record.unlink()
    library_cache.LibraryCache.file_path(system, tmp_path).unlink()
    principia_ephemeris.clear_memory()
    principia_ephemeris.prepare(t0, t0 + 3.0, d)
    new, files = library_cache.read_record(system, tmp_path)
    assert len(computed) == 2 and new != generation and set(files) == {library_cache.library_key(fake)}
    assert all(_year_generation(p) == new for p in tmp_path.glob("eph_*.npz"))
    assert library_cache.LibraryCache(system, tmp_path, fake).generation == new


def test_new_library_file_with_another_motion(tmp_path, monkeypatch):
    """A library file computing another motion: the check says by how much, and the pass computes every year to the
    horizon and the n-body table again under a new generation; the record then holds only that file. No year file of
    the old motion counts any more, also one past the horizon the pass did not compute again."""
    import pykep as pk
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache, library_cache
    d = principia_cfg.bundled_dir()
    system = principia_cfg.load_system(d)
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)   # computed in this process
    fake, calls = _library_from_port(monkeypatch, tmp_path, system, cheap=True)
    other = _other_library(monkeypatch, tmp_path, "new", offset=1e-3)
    epoch = lambda text: pk.epoch(text).mjd2000
    grid = principia_ephemeris._Grid(d, fake)
    principia_ephemeris.clear_memory()
    principia_ephemeris.prepare(epoch("1952-03-01T00:00:00"), epoch("1952-03-05T00:00:00"), d)    # 1952 alone
    monkeypatch.setattr(principia_ephemeris, "HORIZON_YEAR", 1951)
    principia_ephemeris.prepare(epoch("1950-03-01T00:00:00"), epoch("1950-03-05T00:00:00"), d)    # 1950-1951
    old, _ = library_cache.read_record(system, tmp_path)
    nbody = library_cache.LibraryCache(system, tmp_path, fake)
    old_end = nbody.stored_until
    assert all(_year_generation(grid.path(tmp_path, "planets", y)) == old for y in (1950, 1951, 1952))

    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: other)
    monkeypatch.setattr(principia_ephemeris, "HORIZON_YEAR", 1950)
    principia_ephemeris.clear_memory()
    said = []
    principia_ephemeris.prepare(epoch("1951-03-01T00:00:00"), epoch("1951-03-05T00:00:00"), d, on_message=said.append)
    assert "Lie (2026110907)" in said[1] and "Lichnerowicz (2026101016)" in said[1]
    difference = float(said[1].split("up to ")[1].split(" m")[0])
    assert 1e-3 <= difference < 1e-2
    assert "1950–1951" in said[2]                                         # every year to the horizon again
    new, files = library_cache.read_record(system, tmp_path)
    assert new != old and set(files) == {library_cache.library_key(other)}
    assert all(_year_generation(grid.path(tmp_path, "planets", y)) == new for y in (1950, 1951))
    assert _year_generation(grid.path(tmp_path, "planets", 1952)) == old   # still on disk, but it does not count
    assert principia_ephemeris.cached(epoch("1952-03-01T00:00:00"), epoch("1952-03-05T00:00:00"), d) is None
    nbody = library_cache.LibraryCache(system, tmp_path, other)
    assert nbody.generation == new and nbody.version == "2026110907-Lie-0-gtest"
    assert nbody.stored_until < old_end                                   # replaced, though the old one reached further

    # The first file now computes another motion than the tables: checked, and the tables computed again.
    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: fake)
    principia_ephemeris.clear_memory()
    assert principia_ephemeris.cached(epoch("1950-03-01T00:00:00"), epoch("1950-03-05T00:00:00"), d) is None
    principia_ephemeris.prepare(epoch("1950-03-01T00:00:00"), epoch("1950-03-05T00:00:00"), d)
    last, files = library_cache.read_record(system, tmp_path)
    assert last not in (old, new) and set(files) == {library_cache.library_key(fake)}


def test_library_cache_checks_a_new_library_file(tmp_path, monkeypatch):
    """The n-body table alone (no planet tables) follows the same rule: a library file not in the record is checked
    before the table serves a state; the same motion keeps the table, another one computes it again under a new
    generation, after which no year file of the old motion counts."""
    import pykep as pk
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache, library_cache
    from hermes.nbody.library_cache import LibraryCache
    d = principia_cfg.bundled_dir()
    system = principia_cfg.load_system(d)
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr("hermes.process.in_daemon", lambda: True)   # computed in this process
    fake, calls = _library_from_port(monkeypatch, tmp_path, system, cheap=True)
    same = _other_library(monkeypatch, tmp_path, "same")
    moved = _other_library(monkeypatch, tmp_path, "moved", offset=1e-3)
    e = system.epoch
    first = LibraryCache(system, tmp_path, fake)
    times, states = first.nodes(e + 100.0, e + 120.0)
    generation, _ = library_cache.read_record(system, tmp_path)
    assert len(calls) == 1 and first.generation == generation

    lc = LibraryCache(system, tmp_path, same)
    said = []
    times2, states2 = lc.nodes(e + 100.0, e + 120.0, on_message=said.append)
    assert len(calls) == 2 and len(said) == 2 and "bit for bit" in said[1]
    np.testing.assert_array_equal(states2, states)
    assert library_cache.read_record(system, tmp_path)[0] == generation
    assert len(library_cache.read_record(system, tmp_path)[1]) == 2
    assert calls[-1] == same and lc.stored_until == first.stored_until

    t0 = pk.epoch("1950-03-01T00:00:00").mjd2000
    principia_ephemeris.clear_memory()
    principia_ephemeris.prepare(t0, t0 + 3.0, d)                          # year files of this generation
    assert principia_ephemeris.cached(t0, t0 + 3.0, d) is not None

    lc = LibraryCache(system, tmp_path, moved)
    said.clear()
    times3, states3 = lc.nodes(e + 100.0, e + 120.0, on_message=said.append)
    assert len(said) == 4 and "up to" in said[1]                          # checked, then computed
    assert not np.array_equal(states3, states)
    new, files = library_cache.read_record(system, tmp_path)
    assert new != generation and set(files) == {library_cache.library_key(moved)} and lc.generation == new
    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: moved)
    principia_ephemeris.clear_memory()
    assert principia_ephemeris.cached(t0, t0 + 3.0, d) is None            # the year files of the old motion
    monkeypatch.setattr(cache, "library_path", lambda ksp_dir=None: fake)
    assert principia_ephemeris.cached(t0, t0 + 3.0, d) is None


def test_principia_ephemeris_validation():
    from hermes.mission.config import MissionConfig
    cfg = MissionConfig(ephemeris="principia", launch_window=["1949-06-01T00:00:00", "1949-12-31T00:00:00"])
    assert any("1950" in e for e in cfg.validate())
    assert "pluto" in __import__("hermes.astro.bodies", fromlist=["x"]).available("principia")


def test_game_epoch_and_time_formats(system):
    from hermes.i18n.fmt import fmt_game_date, fmt_met
    assert system.game_epoch == pytest.approx(2433647.5 - 2451544.5)       # RSS: 1951-01-01
    assert fmt_game_date(nbody.ut_to_tt(0.0, system)) == "1951-01-01 00:00:00 (czas gry)"
    ut = 578_000_123.4
    assert nbody.tt_to_ut(nbody.ut_to_tt(ut, system), system) == pytest.approx(ut, abs=1e-4)
    assert fmt_met(2 * 86400 + 3 * 3600 + 4 * 60 + 5.4) == "T+ 2 d 03:04:05"
    assert fmt_met(-90.0) == "T- 0 d 00:01:30"
    no_epoch = principia_cfg.PrincipiaSystem(system.bodies, system.epoch, system.source, "x")
    with pytest.raises(ValueError):
        nbody.ut_to_tt(0.0, no_epoch)


def test_precise_time_formats():
    """Maneuver instants with tenths of a second (to enter in the Principia planner), rounded to 0.1 s."""
    from hermes.i18n.fmt import fmt_date, fmt_game_date, fmt_met
    t = 1.0 + (3600 + 29 * 60 + 10.2166) / 86400.0
    assert fmt_game_date(t, precise=True) == "2000-01-02 01:29:10.2 (czas gry)"
    assert fmt_game_date(t) == "2000-01-02 01:29:10 (czas gry)"
    assert fmt_date(t, precise=True) == "2000-01-02 01:29:10.2 UTC"
    assert fmt_date(t, seconds=True) == "2000-01-02 01:29:10 UTC"
    assert fmt_date(1.0 + 59.96 / 86400.0, precise=True) == "2000-01-02 00:01:00.0 UTC"
    assert fmt_met(5350.2166, precise=True) == "T+ 0 d 01:29:10.2"
    assert fmt_met(86400 * 2 + 59.96, precise=True) == "T+ 2 d 00:01:00.0"
    assert fmt_met(-1.5, precise=True) == "T- 0 d 00:00:01.5"


def test_principia_ephemeris_dwarf_planets(tmp_path, monkeypatch):
    """Ceres in the Principia ephemeris tables (from the n-body motion, like the planets): near 1950
    they agree with the bundled initial state; a table saved without them is computed again."""
    import pykep as pk
    from hermes.astro import bodies, frames
    from hermes.nbody import ephemeris as principia_ephemeris
    from hermes.nbody import cache
    from hermes.nbody.timescales import utc_to_tt
    from hermes.report.scene3d import _principia_state
    monkeypatch.setattr(cache, "default_cache_dir", lambda: tmp_path)
    d = principia_cfg.bundled_dir()
    t0 = pk.epoch("1950-01-02T00:00:00").mjd2000
    t1 = t0 + 20.0
    principia_ephemeris.clear_memory()
    principia_ephemeris.tables(t0, t1, d)
    path = next(tmp_path.glob("eph_*.npz"))
    data = np.load(path)
    np.savez(path, k0=data["k0"], r=data["r"][:9], v=data["v"][:9])      # table from before the dwarf planets
    principia_ephemeris.clear_memory()
    for key in ("ceres",):
        b = bodies.Body(key, "principia", d)
        b.tabulate(t0, t1)
        assert b.mu_self == pytest.approx(principia_ephemeris.mu(key, d))
        r, _ = b.eph_mjd(t0 + 10.0)
        r_kepler, _ = _principia_state(key, utc_to_tt(t0 + 10.0))
        assert np.linalg.norm(np.array(r) - r_kepler) < 1e-5 * np.linalg.norm(r_kepler), key
        assert key in frames.IAU_POLES
    with np.load(path) as data:
        assert len(data["r"]) == len(principia_ephemeris.PLANETS)
    # The child could not save the table (the file is locked by another process, on Windows replacing it fails):
    # the calling process computes it and returns it all the same.
    import os

    def locked(src, dst):
        raise PermissionError(5, "Access is denied")
    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(principia_ephemeris, "_compute_in_child", lambda *args: None)
    with np.load(path) as data:
        old = {"r": data["r"][:9], "v": data["v"][:9]}
    np.savez(path, **old)
    principia_ephemeris.clear_memory()
    assert set(principia_ephemeris.tables(t0, t1, d)) == set(principia_ephemeris.PLANETS)
    assert not list(tmp_path.glob("*.tmp.npz"))
