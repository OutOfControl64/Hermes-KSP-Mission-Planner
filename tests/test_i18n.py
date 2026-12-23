"""English translation: dictionary completeness, texts stored in results, reports, charts and the window in English."""

import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

from report_text import plan_text

from hermes import i18n
from hermes.i18n import tr

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
# Polish characters and words that must not remain in English text (mission names are substituted).
POLISH = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]|\b(?:przed|oraz|przelot\w*|odcin\w*|wokół|względem|sond\w*|manewr\w*|"
                    r"korekt\w*|obieg\w*|dni|stopnie|Ziemia|Wenus|Merkury|Jowisz|Uran|Neptun|Pluton|Słońce)\b")


def polish_lines(text):
    return [line.strip()[:160] for line in text.splitlines() if POLISH.search(line)]


@pytest.fixture
def english():
    i18n.set_language("en")
    try:
        yield
    finally:
        i18n.set_language("pl")


def _checker():
    spec = importlib.util.spec_from_file_location("i18n_check", ROOT / "tools" / "i18n_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_translation_table_complete(capsys):
    """Every key used in the code has a text with the same fields in every language, and Polish texts
    outside the language files are marked as internal (tools/i18n_check.py)."""
    code = _checker().main()
    assert code == 0, capsys.readouterr().out


def test_tooltip_keys_found():
    """The tooltip check finds the texts shown as tooltips however they reach ``setToolTip``: directly, through a class
    constant overridden in a subclass, a helper's parameter (``header_field``, ``ToggleButton`` with its on/off
    texts), a mapping passed to a helper and the joined lines of a history row; texts that are no tooltips stay out."""
    import ast
    checker = _checker()
    known = set(checker.load_locales()["en"])
    trees = {p: ast.parse(p.read_text(encoding="utf-8")) for p in sorted(checker.PACKAGE.rglob("*.py"))}
    found = checker.TooltipKeys(trees, known).found
    assert {"view.view_perpendicular_flyby_plane", "form.rounds_tip",
            "form.merged_cruise_tip", "form.merged_cruise_on", "view.minor_bodies_tip",
            "view.history_folder_tip"} <= set(found)
    assert not {"window.about_text", "form.arc_centre", "window.save"} & set(found)


def test_tr(english):
    assert tr("body.venus") == "Venus"
    assert tr("common.flyby_n_body", n=2, body=tr("body.mercury")) == "Flyby 2: Mercury"
    assert tr("no.such_key") == "no.such_key"
    i18n.set_language("pl")
    assert tr("common.flyby_n_body", n=2, body=tr("body.mercury")) == "Przelot 2: Merkury"
    assert os.environ[i18n.ENV] == "pl"


def test_iteration_log_without_scientific_notation(english):
    """Multiple-shooting iteration log: step and trust region in plain notation across their whole range."""
    for step, delta in [(1280.0, 2560.0), (86.4123, 10000.0), (0.00391, 0.0015625), (0.0, 5000.0)]:
        text = tr("nbody.iteration_dv_dv_m_s", it=7, dv=2122.4, change=-168.5, stall="-", dr=1.23, dvv=0.001,
                  step=step, delta=delta, rho=0.97, verdict="accepted", where="Earth")
        assert "e+" not in text and "e-" not in text, text
    text = tr("nbody.iteration_dv_dv_m_s", it=7, dv=2122.4, change=-168.5, stall="-", dr=1.23, dvv=0.001,
              step=1280.0, delta=2560.0, rho=0.97, verdict="accepted", where="Earth")
    assert "step 1280  " in text and "Δ 2560 " in text and "ρ  0.97 accepted   discontinuity" in text


def test_locales():
    """Languages come from the files in hermes/i18n/locales; keys are English, texts per language."""
    assert list(i18n.LANGUAGES) == ["pl", "en"] and i18n.LANGUAGES["pl"] == "Polski"
    pl, en = i18n.table("pl"), i18n.table("en")
    # Polish is frozen: not offered in the window, no new texts (they fall back to English).
    assert i18n.FROZEN == {"pl"} and list(i18n.SELECTABLE) == ["en"]
    assert "window.load_mission" in en and "window.load_mission" not in pl
    assert all(re.fullmatch(r"[a-z0-9_]+(\.[a-z0-9_]+)+", k) for k in pl if k != "_language")
    assert i18n.has("preset.01_merkury_1969") and not i18n.has("no.such_key")


def test_result_data_names(english):
    """Results store data (body keys, codes), and texts are built on display in the application language."""
    from hermes.report import labels
    from hermes import nbody
    assert labels.maneuver_name({"key": "escape", "body": "earth"}) == "Escape burn (Earth)"
    dsm = {"key": "dsm", "n": 1, "leg": 3, "from": "mercury", "to": "mercury"}
    assert labels.maneuver_name(dsm) == "DSM 1 (leg 3: Mercury → Mercury)"
    assert labels.maneuver_name(dsm, short=True) == "DSM 1"
    assert labels.maneuver_name({"key": "tcm", "n": 1, "body": "venus", "rcs": True}) == "TCM after flyby 1 (Venus) (RCS)"
    assert labels.optimization_message({"code": "converged_gain_below", "n": 3, "dv": 0.01}).startswith("converged")
    assert labels.optimization_message({"code": "converged_gain_below_steps", "n": 3, "dv": 0.01}) == \
        "converged (gain below 0.01 m/s over 3 accepted steps, joints continuous)"
    assert labels.optimization_message({"code": "rejected_steps", "n": 8}) == "stopped after 8 rejected steps in a row"
    assert labels.target_text({"kind": "flyby", "n": 1, "body": "venus"}) == "flyby 1 (Venus)"
    assert labels.source_text("manual") == "manual" and labels.source_text("krpc") == "kRPC"
    info = {"bodies": [{"body": "earth", "terms": ["J2", "C22"], "degrees": [3, 10]}], "sun_j2": False}
    assert nbody.probe_note(info) == ("on the probe, body geopotentials with damping as in Principia - Earth: J2, "
                                      "C22, degrees 3–10; the Sun's J2 does not act on the probe (it fades out at "
                                      "about 0.05 AU from the Sun)")
    i18n.set_language("pl")
    assert labels.maneuver_name({"key": "escape", "body": "earth"}) == "Impuls ucieczki (Ziemia)"


def _reference():
    from hermes.mission.config import MissionConfig, presets_dir
    from hermes.conic.model import Mga1dsm
    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    cfg = MissionConfig.load(presets_dir() / "01_merkury_1969.json")
    cfg.name = "Test"
    udp = Mga1dsm(cfg)
    return udp, udp.trajectory(ref["x"])


def test_reports_in_english(english):
    """Patched-conics model report, n-body recomputation (stored in Polish) and correction in English - text and HTML."""
    from hermes import nbody
    from hermes.report.nbody_plan import build_plan_for
    from hermes.report.plan import build_plan
    from hermes.report.html_report import render_html
    from nbody_cases import fake_result

    udp, traj = _reference()
    plans = [build_plan(udp, traj), build_plan_for(udp, traj, fake_result())]
    stored = DATA / "merkury_1969_nbody.json"
    if stored.exists():
        plans.append(build_plan_for(udp, traj, nbody.NbodyResult.from_dict(json.loads(stored.read_text()))))
    for plan in plans:
        text = plan_text(plan)
        assert not polish_lines(text), polish_lines(text)[:10]
        html = render_html(plan)
        assert not polish_lines(html), polish_lines(html)[:10]
    text, html = plan_text(plans[0]), render_html(plans[0])
    assert "Δv budget" in html and "Conventions" in html and "Auxiliary values" in html and "ESCAPE BURN" in text


def test_resume_report_in_english(english):
    from hermes.principia import config as principia_cfg
    from hermes.report.nbody_plan import build_plan_for
    from nbody_cases import fake_resume_result

    udp, traj = _reference()
    res = fake_resume_result(principia_cfg.load_system(principia_cfg.bundled_dir()))
    text = plan_text(build_plan_for(udp, traj, res))
    assert not polish_lines(text), polish_lines(text)[:10]
    assert "CORRECTION FROM THE GAME STATE" in text and "(game time)" in text
    assert "Check: without the correction flyby 1 (Venus) is missed by 1 234.0 km." in text


def test_figures_in_english(english):
    from matplotlib.text import Text
    from hermes.report import plots
    from hermes.conic.flyby import flybys

    udp, traj = _reference()
    figures = [plots.overview_figure(udp, traj), plots.legs_figure(udp, traj), plots.departure_figure(udp, traj),
               plots.flyby_figure(flybys(udp, traj)[0])]
    for fig in figures:
        texts = [t.get_text() for t in fig.findobj(Text)]
        for ax in fig.axes:
            legend = ax.get_legend()
            if legend is not None:
                texts += [t.get_text() for t in legend.get_texts()]
        bad = [t for t in texts if POLISH.search(t)]
        assert not bad, bad[:10]


def test_main_window_in_english(english, tmp_path):
    """Window in English: labels, tooltips, tabs and menus without Polish text; loaded result and report."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from hermes.gui import settings
    settings.ORG = "HermesTest" + os.environ.get("PYTEST_XDIST_WORKER", "")
    settings.settings().clear()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from PySide6.QtWidgets import QAbstractButton, QGroupBox, QLabel, QTabWidget
    from hermes.report import outputs
    from hermes.gui.main_window import MainWindow

    udp, traj = _reference()
    ref = json.loads((DATA / "merkury_1969_reference.json").read_text())
    run = outputs.save_run(tmp_path / "Test", udp, ref["x"])
    w = MainWindow(missions_root=tmp_path)
    w.load_run(run)
    app.processEvents()
    texts = []
    for widget in w.findChildren(QtWidgets.QWidget):
        texts.append(widget.toolTip())
        if isinstance(widget, (QAbstractButton, QLabel)):
            texts.append(widget.text())
        if isinstance(widget, QGroupBox):
            texts.append(widget.title())
        if isinstance(widget, QTabWidget):
            texts += [widget.tabText(i) for i in range(widget.count())]
    texts += [a.text() for a in w.menuBar().actions()]
    for menu in w.menuBar().findChildren(QtWidgets.QMenu):
        texts += [a.text() for a in menu.actions()]
    bad = [t for t in texts if t and POLISH.search(t) and t != "Polski"]
    assert not bad, bad[:15]
    assert "&Settings" in [a.text() for a in w.menuBar().actions()]
    assert "&Language" in [m.title() for m in w.menuBar().findChildren(QtWidgets.QMenu)]
    assert "Δv budget" in w.report_view.toPlainText()
    assert w.tabs.tabText(0) == "Trajectory" and w.trajectory_tabs.tabText(0) == "Overview"
    w.close()


def test_texts_and_colours_read_when_used():
    """No text is translated and no colour of the theme is read at import, in a class body or in a default argument: the
    language and the theme change while the program runs."""
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "hermes"
    names = {"tr", "colors", "report_colors", "leg_color", "body_name"}
    found = []

    def visit(node, path):
        """Names used in what runs at import (a function's body does not, its defaults and decorators do)."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            children = [*node.args.defaults, *node.args.kw_defaults, *getattr(node, "decorator_list", [])]
        else:
            children = ast.iter_child_nodes(node)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in names:
                found.append(f"{path.relative_to(root)}:{node.lineno} {node.id}")
        for child in children:
            if child is not None:
                visit(child, path)

    for path in sorted(root.rglob("*.py")):
        visit(ast.parse(path.read_text(encoding="utf-8")), path)
    assert found == []
