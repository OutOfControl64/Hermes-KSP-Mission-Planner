"""Colour themes of the window, plots and reports: "dark" (navy, the original look) and "light".

The other modules read a colour when they use it: ``colors.bg``, in the reports ``report_colors.bg``. Never at import,
in a class body or a default argument (``tests/test_i18n.py`` checks that): the theme changes while the program runs.
``set_theme`` chooses it, at the start (``hermes.__main__``) and in the Settings menu (``MainWindow.set_theme``).
"""

THEMES = ("dark", "light")

# Dark: a navy background instead of black (easier on the eyes), muted planet orbits ("orbit") and bright, saturated
# trajectory colours that stand out against them. "marker" - the DSM symbol: a fixed, contrasting colour (its edge has
# the leg's colour), so it does not get lost against the orbit.
DARK = {
    "bg": "#10141c", "panel": "#1b212c", "panel_hover": "#2a3342", "hover": "#36404f", "input": "#232a36",
    "text": "#e6e9ef", "muted": "#8b95a5", "orbit": "#566070", "grid": "#2e3645",
    "accent": "#4cc9f0", "accent_hover": "#72d7f5", "active": "#1b3a4b",
    "danger": "#b3404a", "danger_hover": "#cc4b56", "run": "#52b788", "run_hover": "#74c69d",
    "send": "#e3b341", "send_hover": "#f0c45c", "send_text": "#10141c",
    "burn": "#ffb703", "dsm": "#ff6b6b", "flyby": "#80ed99", "arrival": "#c77dff", "state": "#8ecae6",
    "met": "#b8c4d6", "duration": "#c77dff", "dv": "#80ed99",
    "legs": ["#4cc9f0", "#ffb703", "#80ed99", "#ff6b6b", "#c77dff",
             "#f4a261", "#ff8fab", "#90e0ef", "#e9ff70", "#b8c0ff"],
    "sun": "#ffd23f", "sun_edge": "#ff9f1c", "marker": "#ffffff", "craft": "#ffffff", "nbody_track": "#f1f1f1",
    "body": "#2f6f9f", "node": "#ff8fab",
    "planets": {"mercury": "#a8a8a8", "venus": "#e9c46a", "earth": "#4895ef", "mars": "#e76f51",
                "jupiter": "#f4a261", "saturn": "#e9d8a6", "uranus": "#90e0ef", "neptune": "#4361ee",
                "pluto": "#b5a48b", "ceres": "#c9b8a0", "vesta": "#a3b8c9"},
    "time_bg": "#2a2616", "diff_bg": "#5a4a1a", "label_bg": "rgba(27, 33, 44, 225)", "icons": "",
}

# Light: the same roles on a dimmed grey-blue background (pure white was too bright); trajectory and event colours
# darker and more saturated, so they read on it.
LIGHT = {
    "bg": "#dce1e7", "panel": "#cfd5dd", "panel_hover": "#c0c8d2", "hover": "#b2bbc7", "input": "#e9ecf0",
    "text": "#1a202c", "muted": "#4f5a68", "orbit": "#939eae", "grid": "#bcc4cf",
    "accent": "#0a7fb8", "accent_hover": "#2591c6", "active": "#bcdcec",
    "danger": "#c23b45", "danger_hover": "#d64f59", "run": "#2b8a4f", "run_hover": "#3a9d60",
    "send": "#d9a426", "send_hover": "#e3b341", "send_text": "#1a202c",
    "burn": "#c26a00", "dsm": "#d1313a", "flyby": "#1f8a3f", "arrival": "#8a3fc4", "state": "#2a7fa6",
    "met": "#4a5568", "duration": "#8a3fc4", "dv": "#1f8a3f",
    "legs": ["#0a7fb8", "#c26a00", "#1f8a3f", "#d1313a", "#8a3fc4",
             "#b85c1f", "#c2366b", "#1b8c99", "#7a8a00", "#4d5bd1"],
    "sun": "#e0a800", "sun_edge": "#c46d00", "marker": "#1d2330", "craft": "#1d2330", "nbody_track": "#3a3f4a",
    "body": "#2f6f9f", "node": "#c2366b",
    "planets": {"mercury": "#7d7d7d", "venus": "#b8932a", "earth": "#2f6fd1", "mars": "#c2502f",
                "jupiter": "#c2742f", "saturn": "#a68f4a", "uranus": "#2a9db0", "neptune": "#3048c9",
                "pluto": "#8a7759", "ceres": "#7a6a52", "vesta": "#4f6a80"},
    "time_bg": "#e9dcbd", "diff_bg": "#e3cc8a", "label_bg": "rgba(207, 213, 221, 235)", "icons": "_dark",
}

# Colours of the reports (html_report). Dark: those of the window. Light: nearly white, with the texts in the window's
# hues, darker - each has a contrast of at least 4.5:1 on "bg" and "panel".
REPORT_KEYS = ("bg", "panel", "text", "muted", "orbit", "grid", "accent", "burn", "dsm", "flyby", "arrival", "state",
               "met", "duration", "dv")
DARK["report"] = {key: DARK[key] for key in REPORT_KEYS}
LIGHT["report"] = {
    "bg": "#f5f7fa", "panel": "#e8ecf1", "text": "#171c26", "muted": "#454e5a", "orbit": "#9aa5b4", "grid": "#c9d0d9",
    "accent": "#096ea0", "burn": "#a05700", "dsm": "#b72931", "flyby": "#1b7837", "arrival": "#7835ac",
    "state": "#256e90", "met": "#404a5a", "duration": "#7835ac", "dv": "#1b7837",
}

_THEMES = {"dark": DARK, "light": LIGHT}
_current = "dark"


def set_theme(name):
    """Chooses the theme; unknown names give "dark"."""
    global _current
    _current = name if name in _THEMES else "dark"


def theme():
    return _current


class _Colors:
    """Colours (or a list / dict of colours) of the current theme by name: ``colors.bg``, ``colors["bg"]``; of a part
    of it with ``section``."""

    def __init__(self, section=None):
        self._section = section

    def __getitem__(self, key):
        table = _THEMES[_current]
        return (table if self._section is None else table[self._section])[key]

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


colors = _Colors()
report_colors = _Colors("report")
