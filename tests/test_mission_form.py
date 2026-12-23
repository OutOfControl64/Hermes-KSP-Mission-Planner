"""Mission form (MissionForm): conversion to and from MissionConfig, the sequence table and the n-body
options."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from hermes.mission.config import Leg, MissionConfig, list_presets, presets_dir
from hermes.gui.mission_form import MissionForm
from hermes.i18n import tr


@pytest.mark.parametrize("path", [p for _, p in list_presets()], ids=lambda p: p.stem)
def test_form_roundtrip(app, path):
    cfg = MissionConfig.load(path)
    form = MissionForm()
    form.set_config(cfg)
    assert form.get_config() == cfg
    cfg.probe_name = "Mariner 10"
    form.set_config(cfg)
    assert form.get_config().probe_name == "Mariner 10"


def tofs(cfg):
    return [leg.tof_days for leg in cfg.legs]


def dsm(cfg):
    return [leg.dsm for leg in cfg.legs]


def pe_burns(cfg):
    """Burn at Pe of the flybys (legs after the first)."""
    return [leg.pe_burn for leg in cfg.legs[1:]]


def test_sequence_editing(app):
    form = MissionForm()
    form.set_config(MissionConfig(legs=[Leg("earth", [150, 300])], target="mars"))
    # The Earth -> Mars leg is in Earth's row (flight to the next body); the Target row has no leg.
    assert form.table.cellWidget(0, 1).value() == 150
    assert not form.table.cellWidget(1, 1).isEnabled()

    form.table.selectRow(0)
    form.table.add_row()  # new body after Earth: Earth's flight unchanged, the new body gets a default leg onward
    cfg = form.get_config()
    assert cfg.sequence == ["earth", "earth", "mars"]
    assert tofs(cfg) == [[150, 300], [100.0, 400.0]] and cfg.validate() == []

    form.table.selectRow(2)
    form.table.move_row(-1)
    assert form.get_config().sequence == ["earth", "mars", "earth"]

    form.table.selectRow(1)
    form.table.remove_row()  # removes the body and the leg starting at it
    cfg = form.get_config()
    assert cfg.sequence == ["earth", "earth"] and tofs(cfg) == [[150, 300]]

    form.table.selectRow(1)
    form.table.add_row()  # after the target: the former target gets a default leg to the new one
    cfg = form.get_config()
    assert tofs(cfg) == [[150, 300], [100.0, 400.0]] and cfg.validate() == []
    form.table.selectRow(2)
    form.table.remove_row()

    form.table.remove_row()  # at least two bodies
    assert len(form.get_config().sequence) == 2


@pytest.mark.parametrize("initial_style", ["Fusion", "windows11"])
def test_spinbox_arrows(app, initial_style):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QStyle, QStyleFactory, QStyleOptionSpinBox

    from hermes.gui.theme import apply_theme

    if initial_style not in QStyleFactory.keys():  # noqa: SIM118
        pytest.skip(f"styl {initial_style} niedostępny na tym systemie")
    # windows11 places ▲ and ▼ side by side; apply_theme is meant to fix that.
    app.setStyle(initial_style)
    apply_theme(app)
    form = MissionForm()
    form.set_config(MissionConfig.load(list_presets()[0][1]))
    form.sections["optimizer"].box.setVisible(True)    # collapsed by default, and "pop" is in it (not saved)
    form.resize(520, 900)
    form.show()
    app.processEvents()
    spins = {"pop": form.pop, "vinf_max": form.vinf_max, "rp_max": form.rp_max}
    for name, spin in spins.items():
        opt = QStyleOptionSpinBox()
        spin.initStyleOption(opt)
        style = spin.style()
        up = style.subControlRect(QStyle.CC_SpinBox, opt, QStyle.SC_SpinBoxUp, spin)
        down = style.subControlRect(QStyle.CC_SpinBox, opt, QStyle.SC_SpinBoxDown, spin)
        assert up.bottom() <= down.top(), name  # ▲ above ▼

        # Click where the user sees the arrows: top-right / bottom-right corner.
        w, h = spin.width(), spin.height()
        start = spin.value()
        QTest.mouseClick(spin, Qt.LeftButton, pos=QPoint(w - 8, h // 4))
        assert spin.value() > start, f"{name}: ▲ nie zwiększa"
        QTest.mouseClick(spin, Qt.LeftButton, pos=QPoint(w - 8, 3 * h // 4))
        assert spin.value() == pytest.approx(start), f"{name}: ▼ nie zmniejsza"
    # Flight times in the sequence table: no arrow buttons, the arrow keys still change them.
    tof = form.table.cellWidget(1, 2)
    start = tof.value()
    tof.setFocus()
    QTest.keyClick(tof, Qt.Key_Up)
    assert tof.value() > start
    form.close()


def test_active_row_highlight(app):
    form = MissionForm()
    form.set_config(MissionConfig.load(list_presets()[0][1]))
    labels = [form.table.verticalHeaderItem(r).text() for r in range(form.table.rowCount())]
    assert labels[0] == "Start" and labels[-1] == "Cel" and labels[1] == "Przelot 1"
    # With a flyby target the last body is the final flyby: no Target row.
    form.target_type.setCurrentIndex(form.target_type.findData("flyby"))
    n = form.table.rowCount()
    assert form.table.verticalHeaderItem(n - 1).text() == f"Przelot {n - 1}"
    form.target_type.setCurrentIndex(form.target_type.findData("orbit"))
    assert form.table.verticalHeaderItem(n - 1).text() == "Cel"

    def active_rows():
        return {r for r in range(form.table.rowCount())
                if all(form.table.cellWidget(r, c).property("activeRow") for c in range(3))}

    form.table.setCurrentCell(2, 1)
    assert active_rows() == {2}
    form.table.add_row()  # new row after the 2nd, and it becomes active
    assert form.table.currentRow() == 3 and active_rows() == {3}


def test_dsm_column(app):
    form = MissionForm()
    cfg = MissionConfig.load(list_presets()[0][1])
    for leg, on in zip(cfg.legs, [True, False, True, False, True]):
        leg.dsm = on
    form.set_config(cfg)
    assert dsm(form.get_config()) == [True, False, True, False, True]
    assert not form.table.dsm_check(form.table.rowCount() - 1).isEnabled()  # the target has no leg
    assert form.table.dsm_check(0).isChecked() and not form.table.dsm_check(1).isChecked()  # flight from Earth / from Venus
    form.table.dsm_check(0).setChecked(False)
    assert form.get_config().legs[0].dsm is False
    form.table.setCurrentCell(1, 0)
    form.table.move_row(1)  # we move a body; the DSM stays with its leg
    assert dsm(form.get_config()) == [False, False, True, False, True]
    assert form.get_config().validate() == []


def test_power_column(app):
    form = MissionForm()
    cfg = MissionConfig.load(list_presets()[0][1])   # Earth, Venus, 4× Mercury
    for leg, on, pe in zip(cfg.legs, [True, True, False, True, True], [False, True, True, False, False]):
        leg.dsm, leg.pe_burn = on, pe
    form.set_config(cfg)
    n = form.table.rowCount()
    # Start: escape burn always (checked, locked); target: no leg.
    assert form.table.pwr_check(0).isChecked() and not form.table.pwr_check(0).isEnabled()
    assert not form.table.pwr_check(n - 1).isEnabled()
    assert form.table.pwr_check(1).isChecked() and form.table.pwr_check(1).isEnabled()
    # Leg 3 (Mercury -> Mercury, row 2) without DSM: burn at Pe as before, but can be unchecked.
    assert form.table.pwr_check(2).isChecked() and form.table.pwr_check(2).isEnabled()
    got = form.get_config()
    assert got == cfg and pe_burns(got) == [True, True, False, False]
    # Unchecked = free flyby without a burn.
    form.table.pwr_check(2).setChecked(False)
    got = form.get_config()
    assert pe_burns(got) == [True, False, False, False] and not got.legs[2].dsm
    assert got.validate() == []
    # DSM back on: the same toggle means an ordinary burn at Pe (unchecked = none).
    form.table.dsm_check(2).setChecked(True)
    got = form.get_config()
    assert pe_burns(got) == [True, False, False, False] and got.legs[2].dsm
    form.table.pwr_check(3).setChecked(True)
    assert pe_burns(form.get_config()) == [True, False, True, False]
    # Moving a body carries its burn flag along with it.
    form.table.setCurrentCell(1, 0)
    form.table.move_row(1)
    cfg2 = form.get_config()
    assert cfg2.sequence[:3] == ["earth", "mercury", "venus"] and pe_burns(cfg2)[:2] == [False, True]
    assert cfg2.validate() == []
    form.set_config(cfg2)
    assert form.get_config() == cfg2


def test_nbody_form_options(app):
    cfg = MissionConfig(tcm_delay_days=3.5, min_tcm_dv_ms=1.25, nbody_method="multiple_shooting",
                        nbody_burns="finite", nbody_burn_direction="inertial", spacecraft_mass_kg=750.25,
                        engine_thrust_n=90.05, engine_isp_s=310.37, escape_mass_kg=15750.02,
                        escape_thrust_n=67000.5, escape_isp_s=441.87, escape_engine="spacecraft", nbody_threads=6,
                        nbody_max_iter=120, nbody_stall_iters=4, nbody_stall_dv=3.5, nbody_max_rejected=3,
                        rcs_enabled=True, rcs_thrust_n=2.5, rcs_isp_s=229.95, rcs_max_dv_ms=5.0,
                        rcs_max_burn_s=1800.0, rcs_total_dv_ms=40.0, rcs_maneuvers=["tcm", "pe_burn"],
                        nbody_merge_moons=False)
    form = MissionForm()
    form.set_config(cfg)
    assert not form.rcs_thrust.isHidden() and form.rcs_kinds["pe_burn"].isChecked()
    # The probe performs the escape: stage fields greyed out (still shown); stage - enabled.
    assert form.escape_engine.currentData() == "spacecraft" and not form.stage_thrust.isEnabled()
    assert not form.stage_thrust.isHidden()
    form.escape_engine.setCurrentIndex(form.escape_engine.findData("stage"))
    assert form.stage_thrust.isEnabled()
    form.escape_engine.setCurrentIndex(form.escape_engine.findData("spacecraft"))
    assert not form.rcs_kinds["dsm"].isChecked()
    # RCS off: its rows hidden (with their labels).
    form.rcs_enabled.setChecked(False)
    label = form.rcs_thrust.parentWidget().layout().labelForField(form.rcs_thrust)
    assert form.sc_thrust.isEnabled() and form.rcs_thrust.isHidden() and label.isHidden()
    form.rcs_enabled.setChecked(True)
    assert not label.isHidden()
    assert form.tcm_delay.value() == 3.5 and form.min_tcm.value() == 1.25
    assert form.nbody_method.isChecked() and form.nbody_method.value() == "multiple_shooting"
    assert form.nbody_threads.value() == 6 and not form.merge_moons.isChecked() and form.nbody_burns.isChecked()
    assert not hasattr(form, "geopotential")                # the gravity field is always that of Principia
    assert form.nbody_max_iter.value() == 120 and form.nbody_stall_iters.value() == 4
    assert form.nbody_stall_dv.value() == 3.5 and form.nbody_max_rejected.value() == 3
    assert form.get_config().nbody_max_rejected == 3
    form.nbody_max_rejected.setValue(0)        # no limit: the special text, 0 in the configuration
    assert form.nbody_max_rejected.text() == tr("form.max_rejected_none") and form.get_config().nbody_max_rejected == 0
    form.nbody_max_rejected.setValue(3)
    assert form.threads_info.text().startswith("→ 6 wątków (")
    # Texts set after the panel is built must not widen it beyond its assigned width.
    form.nbody_threads.setValue(0)
    for page in (form, form.nbody_page):
        assert page.widget().minimumSizeHint().width() <= page.minimumWidth() == form.minimumWidth()
    form.nbody_threads.setValue(6)
    form.nbody_threads.setValue(0)
    assert "rdzenie" in form.threads_info.text()
    form.nbody_threads.setValue(6)
    assert form.sc_thrust.isEnabled()
    # Impulsive manoeuvres: of the section's rows only the probe name stays, the others are hidden with their labels.
    box = form.sections["vehicle"].box.layout()
    shown = lambda: [row for row in range(box.rowCount()) if box.isRowVisible(row)]
    before = shown()
    form.nbody_burns.setChecked(False)
    assert form.get_config().nbody_burns == "impulse"
    assert shown() == [box.getWidgetPosition(form.probe_name)[0]]
    form.nbody_burns.setChecked(True)
    assert shown() == before and len(before) > 10 and form.sc_thrust.isEnabled()
    # The stage data only greyed out while the probe performs the escape.
    engine = form.escape_engine.currentIndex()
    form.escape_engine.setCurrentIndex(form.escape_engine.findData("probe"))
    assert shown() == before and not form.stage_thrust.isEnabled()
    form.escape_engine.setCurrentIndex(engine)
    assert form.get_config() == cfg


def test_resonance_cells(app, monkeypatch):
    """k:n resonance in the sequence table: only legs from a planet to itself, flight time from k:n
    (day fields locked), saving to the config and reading it back."""
    from hermes.astro import bodies
    from hermes.gui.sequence_table import ResonanceDialog

    cfg = MissionConfig.load(presets_dir() / "01_merkury_1969.json")
    cfg.legs[2].resonance, cfg.legs[4].resonance = [2, 3, 10.0], [4, 5, 15.0]
    form = MissionForm()
    form.set_config(cfg)
    assert form.get_config() == cfg
    res = [form.table.cellWidget(r, form.table.COL_RES) for r in range(form.table.rowCount())]
    assert [b.isEnabled() for b in res] == [False, False, True, True, True, False]
    assert res[2].text() == "2:3" and "± 10 d" in res[2].toolTip() and res[3].text() == "k:n" and res[0].text() == "—"
    lo, hi = (form.table.cellWidget(2, c) for c in (form.table.COL_TOF_MIN, form.table.COL_TOF_MAX))
    assert not lo.isEnabled() and lo.value() == pytest.approx(3 * bodies.SIDEREAL_DAYS["mercury"] - 10, abs=0.5)
    assert form.table.cellWidget(3, form.table.COL_TOF_MIN).isEnabled()
    # Edit dialog: disabling resonance restores the day range.
    dlg = ResonanceDialog("mercury", [2, 3, 10.0])
    assert "263.9" in dlg.info.text() or "253.9" in dlg.info.text()
    # Three lines (ratio with k/n, revolutions, flight time with the period), numbers in bold; the window
    # 30% larger than its size hint.
    lines = dlg.info.text().split("<br>")
    assert len(lines) == 3 and "<b>2:3</b>" in lines[0] and "<b>0.667</b>" in lines[0]
    assert "<b>2</b>" in lines[1] and "<b>3</b>" in lines[1] and lines[2].count("<b>") == 2
    assert dlg.width() == round(1.3 * dlg.sizeHint().width())
    dlg.enabled.setChecked(False)
    assert dlg.value() is None
    monkeypatch.setattr(ResonanceDialog, "exec", lambda self: True)
    monkeypatch.setattr(ResonanceDialog, "value", lambda self: [4, 5, 8.0])
    form.table.edit_resonance(res[3])
    assert form.get_config().legs[3].resonance == [4, 5, 8.0]
    assert not form.table.cellWidget(3, form.table.COL_TOF_MAX).isEnabled()
    # Changing the body: the leg is no longer resonant, the value does not reach the config.
    form.table.cellWidget(3, form.table.COL_BODY).setCurrentIndex(form.table.cellWidget(3, form.table.COL_BODY).findData("venus"))
    assert not form.table.cellWidget(2, form.table.COL_RES).isEnabled()
    assert form.get_config().legs[2].resonance is None and form.get_config().legs[3].resonance is None
    assert form.get_config().validate() == []


def test_fields_table_covers_config(app):
    """Every configuration setting has its place in the form: a widget in FIELDS or a column of the sequence
    table (LEG_LABELS), and every label is translated (the settings comparison shows them)."""
    from dataclasses import fields

    from hermes.mission.config import OptimizerSettings
    from hermes.gui.compare_dialog import row_labels, settings_rows
    from hermes.gui.form_fields import FIELDS, LEG_LABELS

    names = {f.name for f in fields(MissionConfig) if f.name != "optimizer"}
    names |= {f"optimizer.{f.name}" for f in fields(OptimizerSettings)}
    assert names == set(FIELDS) | {"legs", "target"}
    assert {f.name for f in fields(Leg)} == set(LEG_LABELS)
    form = MissionForm()
    for name, (widget, _) in FIELDS.items():
        assert form._widget(widget) is not None, name

    cfg = MissionConfig.load(list_presets()[0][1])
    other = MissionConfig.load(list_presets()[0][1])
    other.legs[1].dsm = False
    rows = settings_rows([("a", cfg), ("b", other)])
    assert [key for key, _, diff in rows if diff] == ["legs.2.dsm"]
    labels = row_labels([key for key, *_ in rows])
    assert labels["include_departure_burn"] == "Wliczaj impuls ucieczki do Δv"
    assert labels["optimizer.pop"] == "Osobników na wyspę" and labels["legs.2.dsm"] == "Odcinek 2: DSM"
    assert labels["target"] == "Cel" and labels["legs.1.tof_days"] == "Odcinek 1: Czas lotu [d]"
    # Two fields in one form row (stall: Δv and iterations) are told apart by the field name.
    assert labels["nbody_stall_iters"].endswith("(nbody_stall_iters)")
    assert not any(label == key for key, label in labels.items())


def test_launcher_dv_label(app):
    """Under the launch v∞ fields: the launcher's escape burn from the parking orbit for v∞ min and max."""
    from hermes.astro import bodies
    from hermes.conic.model import hyperbolic_burn
    from hermes.i18n import tr
    form = MissionForm()
    form.set_config(MissionConfig(legs=[Leg("earth", [150, 300])], target="mars", vinf_launch_kms=[0.0, 5.6],
                                  departure_alt_km=190.0))
    earth = bodies.CATALOG["earth"]
    rp = earth.radius + 190e3
    expected = [tr("form.launcher_dv", dv=hyperbolic_burn(v, earth.mu, rp)) for v in (0.0, 5600.0)]
    assert [label.text() for label in form.launch_dv] == expected and "4569" in expected[1]
    form.dep_alt.setValue(300.0)   # the labels follow the parking orbit
    assert form.launch_dv[1].text() != expected[1]


def test_target_orbit_info(app):
    """Under the target orbit fields: PE and AP altitudes and the period, updated with the fields and the target."""
    cfg = MissionConfig.load(presets_dir() / "01_merkury_1969.json")
    cfg.target_periapsis_alt_km, cfg.target_e = 200.0, 0.0
    form = MissionForm()
    form.set_config(cfg)
    text = form.target_orbit_info.text()
    assert "PE 200 km" in text and "AP 200 km" in text and "0 d 01 h" in text       # low circular orbit of Mercury
    form.target_e.setValue(0.5)
    assert "PE 200 km" in form.target_orbit_info.text() and "AP 5 479 km" in form.target_orbit_info.text()


def test_sun_orbit_target_rows(app):
    """Orbit around the Sun after the last flyby: only its two rows shown, the perihelion also in AU and km, the last
    sequence row is a flyby."""
    cfg = MissionConfig.load(presets_dir() / "10_parker_solar_probe_2018.json")
    form = MissionForm()
    form.set_config(cfg)
    rows = form._target_rows
    visible = {key: [form._target_form.isRowVisible(r) for r in rows[key]] for key in rows}
    assert visible == {"orbit": [False] * 3, "flyby": [False], "sun_orbit": [True, True]}
    assert "0.0459 AU" in form.target_perihelion_info.text() and "6.86" in form.target_perihelion_info.text()
    n = form.table.rowCount()
    assert form.table.verticalHeaderItem(n - 1).text() == tr("form.flyby_n", n=n - 1)
    form.target_sun_incl.setValue(24.0)
    form.target_perihelion.setValue(62.0)
    back = form.get_config()
    assert (back.target_perihelion_rsun, back.target_sun_inclination_deg) == (62.0, 24.0)
    form.target_sun_incl.setValue(-1.0)
    assert form.get_config().target_sun_inclination is None


def test_sections_collapse(app):
    """Every section of the form can be collapsed; the state is remembered for the next form. The Plan sections are
    on the form's own page, the N-body sections on ``nbody_page``."""
    form = MissionForm()
    assert list(form.sections) == ["sequence", "launch", "target", "conic", "optimizer", "vehicle", "tcm", "model"]
    for keys, page in ((form.PLAN_SECTIONS, form), (form.NBODY_SECTIONS, form.nbody_page)):
        assert all(page.widget().isAncestorOf(form.sections[key]) for key in keys)
    section = form.sections["target"]
    assert section.expanded and not section.box.isHidden() and section.button.text()
    section.button.click()
    assert not section.expanded and section.box.isHidden()
    again = MissionForm()
    assert not again.sections["target"].expanded and again.sections["launch"].expanded
    again.sections["target"].button.click()
    assert MissionForm().sections["target"].expanded
    # Fields next to the section titles stay visible when the section is collapsed.
    again = MissionForm()
    for key, field in (("optimizer", again.rounds), ("model", again.nbody_max_iter), ("model", again.nbody_method),
                       ("vehicle", again.nbody_burns)):
        section = again.sections[key]
        section.button.setChecked(False)
        assert section.header.isAncestorOf(field)
        assert field.isVisibleTo(section) and not section.box.isVisibleTo(section)



def test_reset_of_simulation_settings(app):
    """Reset sets exactly the four simulation settings to the defaults; it is locked when they have them and while the
    form is locked, and loading a mission updates it."""
    from hermes.mission.config import SIMULATION_DEFAULTS
    assert SIMULATION_DEFAULTS == {"ephemeris": "principia", "nbody_merge_moons": True, "nbody_burns": "finite",
                                   "nbody_burn_direction": "frenet"}
    form = MissionForm()
    others = {"ephemeris": "de440", "nbody_merge_moons": False, "nbody_burns": "impulse",
              "nbody_burn_direction": "inertial"}
    form.set_config(MissionConfig(**SIMULATION_DEFAULTS))
    assert not form.btn_reset.isEnabled()
    for name, value in others.items():                      # each of them alone, changed in its field
        form.set_values({name: value})
        assert form.btn_reset.isEnabled(), name
        form.btn_reset.click()
        assert getattr(form.get_config(), name) == SIMULATION_DEFAULTS[name] and not form.btn_reset.isEnabled()
    cfg = MissionConfig(**others, spacecraft_mass_kg=2000.0, nbody_method="multiple_shooting", nbody_merged_cruise=False)
    form.set_config(cfg)
    assert form.btn_reset.isEnabled()
    form.set_enabled(False)
    assert not form.btn_reset.isEnabled()
    form.set_enabled(True)
    before, changes = form.get_config().to_dict(), []
    form.changed.connect(lambda: changes.append(1))
    form.btn_reset.click()
    assert form.get_config().to_dict() == {**before, **SIMULATION_DEFAULTS} and changes
    form.set_enabled(False)
    form.set_enabled(True)
    assert not form.btn_reset.isEnabled()


def test_range_rows_aligned(app):
    """Every two-field row is as wide as a single field of the form, its two fields equally wide."""
    form = MissionForm()
    for section in form.sections.values():
        section.button.setChecked(True)
    for page in (form, form.nbody_page):
        page.resize(form.minimumWidth() + 100, 3000)
        page.show()
    app.processEvents()
    # (first field, second field, a single field of the same section)
    rows = [("launch_from", "launch_to", "dep_alt"), ("vinf_min", "vinf_max", "dep_alt"),
            ("eta_min", "eta_max", "ephemeris"), ("rp_min", "rp_max", "ephemeris"),
            ("ratio_min", "ratio_max", "ephemeris"),
            ("sade_ftol", "sade_xtol", "islands"),
            ("nbody_stall_dv", "nbody_stall_iters", "nbody_subproblem_iter")]
    for names in rows:
        a, b, single = (getattr(form, name) for name in names)
        row = a.parentWidget()
        assert abs(a.width() - b.width()) <= 1, names
        assert (row.x(), row.width()) == (single.x(), single.width()), names
        assert a.x() == 0 and b.geometry().right() == row.width() - 1, names
    form.hide()
    form.nbody_page.hide()


def test_section_headers_aligned(app):
    """The headers line up although the section titles differ in width: they start at the same x in their sections
    and their fields are equally wide; neither page needs a horizontal scrollbar. Distant moons as
    barycentres is right below the faster Δv optimization."""
    form = MissionForm()
    for page in (form, form.nbody_page):
        page.resize(form.minimumWidth() + 100, 600)
        page.show()
    app.processEvents()
    fields = [(form.sections[key], field.parentWidget())
              for key, field in (("optimizer", form.rounds), ("model", form.nbody_max_iter))]
    x = {field.mapTo(section, field.rect().topLeft()).x() for section, field in fields}
    assert len(x) == 1 and fields[0][1].width() == fields[1][1].width()
    vehicle, burns = form.sections["vehicle"], form.nbody_burns
    assert burns.mapTo(vehicle, burns.rect().topLeft()).x() in x
    model = form.sections["model"].box.layout()
    row = lambda widget: model.getWidgetPosition(widget)[0]
    assert row(form.merge_moons) == row(form.merged_cruise) + 1
    for page in (form, form.nbody_page):
        assert not page.horizontalScrollBar().isVisible()      # the panel is as wide as the headers need
        page.hide()


def test_rcs_has_no_escape_option(app):
    form = MissionForm()
    assert set(form.rcs_kinds) == {"tcm", "dsm", "pe_burn", "arrival"}


def test_toggle_buttons(app):
    """On/off settings as buttons: checked = on (accent colour), unchecked = off (danger colour, the "toggle" style
    property); the tooltip ends with the active state, updated on every toggle."""
    from hermes.gui.toggle import OFF_MARK, ON_MARK, ToggleButton
    from hermes.i18n import tr
    form = MissionForm()
    form.set_config(MissionConfig())
    for name in ("nbody_method", "rcs_enabled", "merge_moons", "nbody_burns", "dep_burn", "warm_start"):
        assert isinstance(getattr(form, name), ToggleButton) and getattr(form, name).property("toggle")
    button = form.nbody_method
    button.setChecked(False)
    assert form.get_config().nbody_method == "sequential"
    assert button.text() == f"{tr('form.multiple_shooting')} {OFF_MARK}"
    assert button.toolTip().endswith(tr("common.toggle_off", state=tr("form.multiple_shooting_off")))
    button.click()
    assert button.isChecked() and form.get_config().nbody_method == "multiple_shooting"
    assert button.text() == f"{tr('form.multiple_shooting')} {ON_MARK}"      # ✓ when on, ✕ when off
    assert button.toolTip().startswith(tr("form.leg_leg_shooting_fast_few"))
    assert button.toolTip().endswith(tr("common.toggle_on", state=tr("form.multiple_shooting_on")))
    # Its natural width, not the width of the form's field column.
    assert button.sizePolicy().horizontalPolicy() == button.sizePolicy().Policy.Fixed


def test_two_line_label_in_one_line_elsewhere(app):
    """A form label broken into two lines is one line in the settings comparison."""
    from hermes.gui.form_fields import setting_label
    from hermes.i18n import tr
    assert "\n" in tr("form.max_tcm_skip") and "\n" not in setting_label("max_tcm_skip_increase_ms")


def test_sequence_table_width(app):
    """The sequence table is as wide as the widest other section (all expanded, as when the panel width is set),
    unless 5 digits in the day fields need more."""
    form = MissionForm()
    form.set_config(MissionConfig(nbody_burns="finite", escape_engine="stage", rcs_enabled=True))   # every row shown
    for section in form.sections.values():
        section.button.setChecked(True)
    form._refresh_layouts()
    others = max(s.minimumSizeHint().width() for k, s in form.sections.items() if k != "sequence")
    seq = form.sections["sequence"].minimumSizeHint().width()
    assert form.table.minimumWidth() >= form.table.min_width()
    assert seq == others or form.table.minimumWidth() == form.table.min_width()


def test_combo_boxes_show_their_text(app):
    """The text field of a combo box reaches the arrow button and has room for the text at the width the box asks for,
    and in the sequence table's body column for every body, also in the active row (wider border)."""
    from PySide6.QtWidgets import QComboBox, QStyle, QStyleOptionComboBox

    from hermes.astro import bodies
    from hermes.gui.theme import apply_theme

    def spare(combo, width):
        """Room of the text field (less the 1 px the style leaves at each side) beyond the text [px]."""
        opt = QStyleOptionComboBox()
        combo.initStyleOption(opt)
        opt.rect.setWidth(width)
        field, button = (combo.style().subControlRect(QStyle.CC_ComboBox, opt, part, combo)
                         for part in (QStyle.SC_ComboBoxEditField, QStyle.SC_ComboBoxArrow))
        assert 0 <= button.left() - field.right() - 1 < 10
        return field.width() - 2 - combo.fontMetrics().horizontalAdvance(combo.currentText())

    apply_theme(app)
    form = MissionForm()
    combo = QComboBox()
    combo.addItem(bodies.body_name("arrokoth"))
    combo.ensurePolished()
    assert spare(combo, combo.sizeHint().width()) >= 0
    form.table.set_rows([["earth", 100.0, 400.0, True]] + [[key, 100.0, 400.0, True] for key in bodies.CATALOG])
    form.resize(520, 900)
    form.show()
    app.processEvents()
    for r in range(1, form.table.rowCount()):
        form.table.setCurrentCell(r, form.table.COL_BODY)
        combo = form.table.cellWidget(r, form.table.COL_BODY)
        assert combo.property("activeRow") and spare(combo, combo.width()) >= 0, combo.currentText()
    form.close()


def test_sequence_table_height(app):
    """The sequence table grows with the bodies up to MAX_ROWS rows without a scroll bar, more of them scroll; with a
    few rows it keeps its least height."""
    form = MissionForm()
    form.set_config(MissionConfig())
    form.resize(form.minimumWidth() + 20, 900)
    form.sections["sequence"].button.setChecked(True)
    form.show()
    table = form.table
    rows = table.rows()

    def shown(n):
        """(height, whether every row fits) with n bodies."""
        table.set_rows([["earth", 100.0, 400.0, True, False, None]] * (n - 1) + [rows[-1]])
        for _ in range(5):
            app.processEvents()
        return table.height(), table.verticalScrollBar().maximum() == 0

    full, fits = shown(table.MAX_ROWS)
    assert fits and full > table.MIN_HEIGHT
    assert shown(2) == (table.MIN_HEIGHT, True)
    assert shown(table.MAX_ROWS + 1) == (full, False)
    form.close()


def test_header_toggle_as_high_as_the_field(app):
    """The leg-by-leg build toggle has the top and bottom of the framed rounds field next to it, whichever of the two
    the font makes higher."""
    form = MissionForm()
    form.resize(form.minimumWidth() + 100, 600)
    form.show()
    frame, toggle, style = form.rounds.parentWidget(), form.growth, app.styleSheet()
    try:
        for sheet in ("QWidget { font-size: 9pt; }", "QWidget { font-size: 15pt; }",
                      "QPushButton { padding: 20px; }"):
            app.setStyleSheet(sheet)
            app.processEvents()
            a, b = frame.geometry(), toggle.geometry()
            assert (a.top(), a.bottom()) == (b.top(), b.bottom()), sheet
            assert a.height() == max(frame.sizeHint().height(), toggle.sizeHint().height()), sheet
    finally:
        app.setStyleSheet(style)
        form.hide()


def test_growth_button(app):
    """The leg-by-leg build: an on/off button next to the rounds in the optimizer section's title row (visible also
    when the section is collapsed), saved in the mission's optimizer settings."""
    form = MissionForm()
    form.set_config(MissionConfig())
    header = form.sections["optimizer"].header
    assert header.isAncestorOf(form.growth) and header.isAncestorOf(form.rounds)
    changes = []
    form.changed.connect(lambda: changes.append(1))
    for on in (False, True):
        form.growth.setChecked(on)
        assert form.get_config().optimizer.growth == on
    assert len(changes) == 2 and tr("form.growth_tip") in form.growth.toolTip()
    cfg = form.get_config()
    cfg.optimizer.growth = False
    form.set_config(cfg)
    assert not form.growth.isChecked()


def test_optimizer_settings(app):
    """The sade tolerances (edited as exponents) round-trip and reach the run's settings."""
    from hermes.mission.config import OptimizerSettings
    cfg = MissionConfig(optimizer=OptimizerSettings(sade_ftol=1e-8, sade_xtol=1e-5))
    form = MissionForm()
    form.set_config(cfg)
    assert form.sade_ftol.text() == "1e-8"
    back = form.get_config()
    assert back.optimizer.sade_ftol == pytest.approx(1e-8)
    assert back.optimizer.sade_xtol == pytest.approx(1e-5)
    run = form.optimizer_settings()
    assert run == back.optimizer and run.sade_ftol == pytest.approx(1e-8)
    # Mission files with the removed plan tolerance still load.
    assert MissionConfig.from_dict({**cfg.to_dict(), "planner_tolerance_m": 0.01}) == cfg


def test_wheel_needs_focus(app):
    """The wheel changes a field only when it has the focus; otherwise the scroll area around it scrolls and the field
    does not get the focus. Events through the window, as from the mouse."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QComboBox, QLineEdit, QScrollArea, QSlider, QSpinBox, QVBoxLayout, QWidget
    from hermes.gui import wheel_guard

    wheel_guard.install(app)
    wheel_guard.install(app)
    assert len(app.findChildren(wheel_guard.WheelGuard)) == 1
    spin, combo, editable, slider = QSpinBox(), QComboBox(), QComboBox(), QSlider(Qt.Horizontal)
    editable.setEditable(True)
    spin.setValue(50)
    slider.setValue(50)
    for box in (combo, editable):
        box.addItems([str(i) for i in range(100)])
        box.setCurrentIndex(50)
    values = {spin: spin.value, combo: combo.currentIndex, editable: editable.currentIndex, slider: slider.value}
    inner = QWidget()
    column = QVBoxLayout(inner)
    other = QLineEdit()
    for widget in (other, *values):
        column.addWidget(widget)
    column.addSpacing(2000)
    area = QScrollArea()
    area.setWidget(inner)
    area.resize(400, 400)
    area.show()
    area.activateWindow()
    app.processEvents()
    bar = area.verticalScrollBar()

    def wheel(field):
        bar.setValue(0)
        QTest.wheelEvent(area.windowHandle(), QPointF(field.mapTo(area, QPoint(12, field.height() // 2))), QPoint(0, -120))
        app.processEvents()

    for field, value in values.items():
        other.setFocus()
        wheel(field)
        assert value() == 50 and bar.value() > 0 and other.hasFocus(), field
        field.setFocus()
        wheel(field)
        assert value() != 50 and bar.value() == 0, field
    # The list of an open combo box scrolls, also without the focus on the box.
    other.setFocus()
    combo.showPopup()
    app.processEvents()
    popup = combo.view()
    window = popup.window()
    before = popup.verticalScrollBar().value()
    QTest.wheelEvent(window.windowHandle(), QPointF(popup.mapTo(window, QPoint(12, 12))), QPoint(0, -120))
    assert popup.verticalScrollBar().value() > before
    combo.hidePopup()
    area.close()
