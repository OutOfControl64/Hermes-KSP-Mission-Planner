"""Bodies and ephemerides (hermes.astro.bodies): DE440, ephemeris tables, barycentres, arc centres."""

import numpy as np
import pytest

from hermes.astro import bodies
from hermes.mission.config import MissionConfig, presets_dir


def test_de440_bodies():
    """DE440 relative to the Sun, not to the Solar System barycentre (pykep's default): the Sun's own position
    relative to the SSB is the difference (in 1990 about 100 thousand km, up to 1.5 million km at other times)."""
    import pykep as pk
    when = pk.epoch("1990-01-01T00:00:00")
    r_sun = np.array(pk.planet(pk.udpla.de440s("SUN", obs="SSB")).eph(when)[0])
    assert np.linalg.norm(r_sun) > 5e7
    for key in ["mercury", "venus", "earth", "mars", "jupiter"]:
        de = bodies.Body(key, "de440")
        assert de.radius > 0 and de.mu_self == bodies.CATALOG[key].mu > 0
        r_ssb = np.array(pk.planet(pk.udpla.de440s(bodies.CATALOG[key].spice, obs="SSB")).eph(when)[0])
        assert np.linalg.norm(np.array(de.eph(when)[0]) - (r_ssb - r_sun)) < 1e3, key       # m
    assert "pluto" in bodies.available("de440")


def test_dwarf_planets_principia_only():
    """Ceres: a mission body available only with the Principia ephemerides (absent from DE440); DE440 gives a clear error in the body and in the mission validation. Eris is not in the game."""
    assert "eris" not in bodies.CATALOG
    for key in ("ceres",):
        assert key in bodies.available("principia")
        assert key not in bodies.available("de440")
        with pytest.raises(ValueError, match="Principi"):
            bodies.Body(key, "de440")
        assert key in bodies.SIDEREAL_DAYS and key in bodies.OUTER_PLANETS | {"ceres"}
    cfg = MissionConfig(target="ceres", ephemeris="de440")
    assert any("Principi" in e for e in cfg.validate())



def test_asteroid_targets(monkeypatch):
    """Asteroid targets: Principia ephemerides only, offered when the game's Principia configuration has them (RSS:
    Vesta; Sol: also Pallas...); the barycentre stays that of the planets, Pluto and Ceres, so no arc changes."""
    import dataclasses
    import pykep as pk
    from hermes.astro import frames
    from hermes.nbody import EVENT_BODIES
    from hermes.principia import config as principia_cfg
    rss = principia_cfg.load_system(principia_cfg.bundled_dir())
    monkeypatch.setattr(principia_cfg, "game_bodies", lambda: {b.name: b for b in rss.bodies})
    assert "vesta" in bodies.available("principia") and "pallas" not in bodies.available("principia")
    assert "vesta" in bodies.selectable() and "pallas" not in bodies.selectable()
    assert "vesta" not in bodies.available("de440")
    assert bodies.barycentre_keys("principia") == list(bodies.BARYCENTRE_KEYS)
    assert bodies.center_mu("barycenter", "de440") == pytest.approx(
        pk.MU_SUN + sum(bodies.CATALOG[k].mu for k in bodies.available("de440")))
    assert all(k in bodies.SIDEREAL_DAYS for k in bodies.ASTEROIDS)
    assert all(k.capitalize() in EVENT_BODIES for k in [*bodies.ASTEROIDS, "ceres"])
    assert np.allclose(frames.pole_icrf("vesta"), rss.body("Vesta").pole)
    assert any("KSP" in e for e in MissionConfig(target="pallas", ephemeris="principia").validate())
    pallas = dataclasses.replace(rss.body("Vesta"), name="Pallas")
    monkeypatch.setattr(principia_cfg, "game_bodies", lambda: {"Pallas": pallas, **{b.name: b for b in rss.bodies}})
    assert "pallas" in bodies.selectable() and "pallas" in bodies.available("principia")
    assert not any("KSP" in e for e in MissionConfig(target="pallas", ephemeris="principia").validate())

@pytest.mark.parametrize("key", bodies.available("de440"))
def test_ephemeris_table_accuracy(key):
    import pykep as pk
    body = bodies.Body(key, "de440")
    body.tabulate(-11400.0, -8900.0)
    rng = np.random.default_rng(7)
    for t in rng.uniform(-11400.0, -8900.0, 300):
        r_tab, v_tab = body.eph_mjd(t)
        r_ref, v_ref = body._planet.eph(pk.epoch(t))
        assert np.linalg.norm(np.subtract(r_tab, r_ref)) < 100.0, key            # m
        assert np.linalg.norm(np.subtract(v_tab, v_ref)) < 0.02, key             # m/s
    # Outside the table: SPICE directly.
    assert body.eph_mjd(0.0)[0] == pytest.approx(body._planet.eph(pk.epoch(0.0))[0])


def test_de440_beyond_span_kepler():
    """A full orbit of Pluto from 2006 (New Horizons) reaches past the de440s.bsp span (to ~2254): beyond it the
    motion continues as a Kepler orbit from the edge of the span instead of a SPICE error, without a jump there."""
    import pykep as pk
    pluto = bodies.Body("pluto", "de440")
    pts = pluto.orbit_points(pk.epoch("2006-01-19T00:00:00").mjd2000)
    assert len(pts) == 200 and np.all(np.isfinite(pts))
    hi = bodies.DE440_RANGE[1]
    r_in, r_out = (np.array(pluto.eph_mjd(t)[0]) for t in (hi, hi + 1e-6))
    assert np.linalg.norm(r_out - r_in) < 1e3       # m


def test_barycentre_matches_spice():
    """The barycenter from the DE440 planets agrees with the Sun's position relative to the SSB in SPICE (the
    difference is asteroids and other masses outside the catalog: hundreds of km at an offset of ~10⁶ km)."""
    import pykep as pk
    t0 = pk.epoch("1998-01-01T00:00:00").mjd2000
    ssb = bodies.Barycentre("de440")
    ssb.tabulate(t0, t0 + 4000)
    sun = pk.planet(pk.udpla.de440s("SUN", obs="SSB"))
    for t in (t0 + 0.3, t0 + 1234.56, t0 + 3999.0):
        r, v = ssb.eph_mjd(t)
        r_sun, v_sun = sun.eph(pk.epoch(t))
        assert np.linalg.norm(r) > 5e8
        assert np.linalg.norm(np.add(r, r_sun)) < 1e6 and np.linalg.norm(np.add(v, v_sun)) < 0.01
        assert np.allclose(r, ssb._direct(t)[0], rtol=0, atol=1.0)     # table: error below one meter
    assert bodies.center_mu("barycenter", "de440") == pytest.approx(1.00134 * pk.MU_SUN, rel=1e-5)


def test_leg_centers():
    """A leg to or from Jupiter or beyond is around the barycenter, the rest around the Sun."""
    cassini = MissionConfig.load(presets_dir() / "04_cassini_1997.json").sequence
    assert cassini == ["earth", "venus", "venus", "earth", "jupiter", "saturn"]
    assert bodies.leg_centers(cassini) == ["sun", "sun", "sun", "barycenter", "barycenter"]
    merkury = MissionConfig.load(presets_dir() / "01_merkury_1969.json").sequence
    assert bodies.leg_centers(merkury) == ["sun"] * (len(merkury) - 1)
    assert bodies.leg_centers(["saturn", "earth"]) == ["barycenter"]
    assert list(bodies.EPHEMERIDES) == ["de440", "principia"]
