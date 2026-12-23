"""Language of the UI, reports and log.

The code uses short English keys, e.g. ``tr("flyby.pe_altitude", h=...)``; the texts live in
``hermes/i18n/locales/<language>.json`` (``key -> text``, ``{name}`` fields filled by ``str.format`` with a
format spec, as in an f-string). A text missing in the current language falls back to English, then to the
key itself. ``N_("key")`` marks a key stored in a constant and translated later with ``tr``.

Another language is one more JSON file in ``locales/`` (with ``"_language": "<name of the language>"``);
``tools/i18n_check.py`` checks that every key used in the code has a text with the same fields in every file.
A frozen language (``FROZEN``) is no longer offered in the window and its file is not extended: texts missing
in it fall back to English.

Saved results (JSON, format 2) hold only data and short English codes; ``hermes.report.labels`` composes
the texts at display time.

The language is chosen in the window (remembered in the settings) and applies at once: a text is translated when it is
used, never at import, in a class body or a default argument, and the window is built anew
(``MainWindow.set_language``). The ``HERMES_LANG`` environment variable passes it on to child processes started later
(optimization islands, n-body tasks).

Imports no other Hermes package (the allowed imports between packages are checked by ``tests/test_architecture.py``).
"""

import json
import os
from pathlib import Path

LOCALES = Path(__file__).resolve().parent / "locales"
ENV = "HERMES_LANG"
DEFAULT = "pl"
FALLBACK = "en"
FROZEN = {"pl"}     # languages not offered in the window; their files get no new texts


def _read(code):
    return json.loads((LOCALES / f"{code}.json").read_text(encoding="utf-8"))


def _languages():
    """{code: name of the language in itself}, from the files in locales/ (default language first)."""
    out = {}
    for path in sorted(LOCALES.glob("*.json"), key=lambda p: (p.stem != DEFAULT, p.stem)):
        out[path.stem] = _read(path.stem).get("_language", path.stem)
    return out


LANGUAGES = _languages()
SELECTABLE = {code: name for code, name in LANGUAGES.items() if code not in FROZEN}
_tables = {}
_lang = os.environ.get(ENV, DEFAULT) if os.environ.get(ENV, DEFAULT) in LANGUAGES else DEFAULT


def language():
    return _lang


def set_language(code):
    """Set the language (a file name in ``locales/``) in this process and in child processes started from now on."""
    global _lang
    if code not in LANGUAGES:
        raise ValueError(f"Unknown language: {code}")
    _lang = code
    os.environ[ENV] = code


def table(code):
    """Texts of a language: {key: text}."""
    if code not in _tables:
        _tables[code] = _read(code)
    return _tables[code]


def has(key):
    """Whether the key has a text (in the current or the fallback language)."""
    return key in table(_lang) or key in table(FALLBACK)


def tr(key, /, **fields):
    """Text of the key in the current language; ``fields`` fill the text's ``{name}`` fields."""
    text = table(_lang).get(key)
    if text is None:
        text = table(FALLBACK).get(key, key)
    return text.format(**fields) if fields else text


def N_(key):
    """Mark a key stored in a constant (translated later with ``tr``)."""
    return key
