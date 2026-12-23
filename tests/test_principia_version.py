"""The user's choice about an installed Principia library whose version has not been checked with Hermes
(hermes.gui.principia_version, native.set_choice)."""

import pytest

from hermes.nbody.cache import library_path as real_library_path   # the conftest replaces it during the tests
from hermes.principia import native

UNTESTED = "2026120901-Lindelöf-0-gefa6ded93dd2453b3b08bccdef79af947648f0b7"


@pytest.fixture
def clean_env(monkeypatch):
    """The choice's environment variables restored after the test."""
    monkeypatch.delenv(native.APPROVED_ENV, raising=False)
    monkeypatch.delenv(native.REJECTED_ENV, raising=False)


@pytest.fixture
def library(tmp_path, monkeypatch, clean_env):
    """A fake installed library file; its version is read once (counted)."""
    path = tmp_path / "principia.dll"
    path.write_bytes(b"x")
    reads = []
    monkeypatch.setattr(native, "find_library", lambda ksp_dir=None, variant=None: path)
    monkeypatch.setattr(native, "library_version", lambda p: reads.append(p) or UNTESTED)
    return path, reads


def _fake_load(monkeypatch, ver):
    monkeypatch.setattr(native, "load", lambda path: object())
    monkeypatch.setattr(native, "version", lambda lib: ("2026-12-09", ver, "Windows"))


def test_load_tested_accepts_approved_version(monkeypatch, clean_env):
    _fake_load(monkeypatch, UNTESTED)
    with pytest.raises(native.UntestedVersion):
        native.load_tested("principia.dll")
    native.set_choice(approved=UNTESTED)
    assert native.load_tested("principia.dll")[1] == UNTESTED
    native.set_choice(approved="2026010101-Other-0-g0")
    with pytest.raises(native.UntestedVersion):
        native.load_tested("principia.dll")


def test_rejected_library_is_not_used(library):
    path, _ = library
    assert real_library_path() == path
    native.set_choice(rejected=path)
    assert real_library_path() is None
    native.set_choice()
    assert real_library_path() == path


def test_choice_asked_once_and_remembered(app, library, monkeypatch):
    from hermes.gui import principia_version as pv
    path, reads = library
    asked = []
    monkeypatch.setattr(pv, "ask", lambda parent, ver, p, current=None: asked.append(current) or pv.PORT)
    pv.check(None)
    assert asked == [None] and real_library_path() is None
    pv.check(None)                                 # remembered: neither asked nor read again
    assert len(asked) == 1 and len(reads) == 1 and real_library_path() is None

    monkeypatch.setattr(pv, "ask", lambda parent, ver, p, current=None: asked.append(current) or pv.LIBRARY)
    pv.check(None, ask_again=True)                 # Settings > Principia library
    assert asked == [None, pv.PORT]
    assert real_library_path() == path and native.os.environ[native.APPROVED_ENV] == UNTESTED
    pv.check(None)
    assert len(asked) == 2 and native.os.environ[native.APPROVED_ENV] == UNTESTED


def test_tested_version_not_asked(app, library, monkeypatch):
    from hermes.gui import principia_version as pv
    monkeypatch.setattr(native, "library_version", lambda p: native.TESTED_VERSIONS[-1])
    monkeypatch.setattr(pv, "ask", lambda *a, **k: pytest.fail("asked about a tested version"))
    native.set_choice(rejected=library[0])         # a choice left from another library is cleared
    pv.check(None)
    assert real_library_path() == library[0] and native.APPROVED_ENV not in native.os.environ
