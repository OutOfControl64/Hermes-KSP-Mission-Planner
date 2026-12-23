"""Mission form fields bound to the configuration: which widget shows which MissionConfig field, their labels, and
reading and writing a value in a widget. Used by the form (``MissionForm.get_config`` / ``set_config``) and the
settings comparison (``compare_dialog``)."""

from PySide6.QtCore import QDate
from PySide6.QtWidgets import QCheckBox, QComboBox, QDateEdit, QLineEdit

from hermes.gui.form_widgets import ToleranceSpin
from hermes.gui.toggle import ToggleButton
from hermes.i18n import N_, tr

# Form fields bound to the configuration: MissionConfig field ("optimizer.pop" for OptimizerSettings) ->
# (form widget attribute, a pair of them for a [min, max] range; label translation key). set_config/get_config
# and the labels of the settings comparison (compare_dialog) use this table; a new setting is added here and in
# the form section that builds its widget. The legs and the target are edited in the sequence table.
FIELDS = {
    "name": ("name", N_("form.name")),
    "probe_name": ("probe_name", N_("form.probe_name")),
    "launch_window": (("launch_from", "launch_to"), N_("form.launch_window")),
    "vinf_launch_kms": (("vinf_min", "vinf_max"), N_("form.launch_vinf")),
    "departure_alt_km": ("dep_alt", N_("form.parking_orbit")),
    "departure_min_inclination_deg": ("dep_min_incl", N_("form.parking_min_inclination")),
    "include_departure_burn": ("dep_burn", N_("form.include_escape_burn_dv")),
    "target_type": ("target_type", N_("form.target_type")),
    "target_periapsis_alt_km": ("target_alt", N_("form.periapsis_altitude")),
    "target_e": ("target_e", N_("form.eccentricity")),
    "target_inclination_deg": ("target_incl", N_("form.target_inclination")),
    "flyby_vinf_max_kms": ("flyby_vmax", N_("form.arrival_vinf_limit")),
    "target_perihelion_rsun": ("target_perihelion", N_("form.target_perihelion")),
    "target_sun_inclination_deg": ("target_sun_incl", N_("form.target_sun_inclination")),
    "ephemeris": ("ephemeris", N_("form.ephemerides")),
    "max_revs": ("max_revs", N_("form.max_revolutions")),
    "eta_bounds": (("eta_min", "eta_max"), N_("form.dsm_position_eta")),
    "flyby_rp_bounds": (("rp_min", "rp_max"), N_("form.flyby_periapsis_r")),
    "flyby_vinf_ratio_bounds": (("ratio_min", "ratio_max"), N_("form.vinf_change_pe")),
    "optimizer.islands": ("islands", N_("form.islands")),
    "optimizer.pop": ("pop", N_("form.individuals_per_island")),
    "optimizer.gen": ("gen", N_("form.generations_sade_run")),
    "optimizer.sade_ftol": ("sade_ftol", N_("form.sade_ftol")),
    "optimizer.sade_xtol": ("sade_xtol", N_("form.sade_xtol")),
    "optimizer.rounds": ("rounds", N_("form.rounds")),
    "optimizer.growth": ("growth", N_("form.growth")),
    "optimizer.seed": ("seed", N_("form.random_seed")),
    "nbody_method": ("nbody_method", N_("form.multiple_shooting")),
    "nbody_threads": ("nbody_threads", N_("form.n_body_threads")),
    "nbody_max_iter": ("nbody_max_iter", N_("form.n_body_iteration_limit")),
    "nbody_stall_dv": ("nbody_stall_dv", N_("form.stall_gain_below")),
    "nbody_max_rejected": ("nbody_max_rejected", N_("form.max_rejected")),
    "nbody_subproblem_iter": ("nbody_subproblem_iter", N_("form.subproblem_iter")),
    "nbody_stall_iters": ("nbody_stall_iters", N_("form.stall_gain_below")),
    "nbody_burns": ("nbody_burns", N_("form.finite_burns")),
    "nbody_merge_moons": ("merge_moons", N_("form.faster_flight_distant_moon_systems")),
    "nbody_merged_cruise": ("merged_cruise", N_("form.merged_cruise")),
    "nbody_burn_direction": ("burn_direction", N_("form.thrust_direction")),
    "spacecraft_mass_kg": ("sc_mass", N_("form.probe_mass")),
    "engine_thrust_n": ("sc_thrust", N_("form.probe_thrust")),
    "engine_isp_s": ("sc_isp", N_("form.probe_isp")),
    "escape_engine": ("escape_engine", N_("form.escape_performed")),
    "escape_mass_kg": ("stage_mass", N_("form.mass_escape")),
    "escape_thrust_n": ("stage_thrust", N_("form.stage_thrust")),
    "escape_isp_s": ("stage_isp", N_("form.stage_isp")),
    "rcs_enabled": ("rcs_enabled", N_("form.small_manoeuvres_rcs_thrusters")),
    "rcs_thrust_n": ("rcs_thrust", N_("form.rcs_thrust")),
    "rcs_isp_s": ("rcs_isp", N_("form.rcs_isp")),
    "rcs_max_dv_ms": ("rcs_max_dv", N_("form.max_dv_rcs_manoeuvre")),
    "rcs_max_burn_s": ("rcs_max_burn", N_("form.max_duration_rcs_manoeuvre")),
    "rcs_total_dv_ms": ("rcs_total", N_("form.total_rcs_dv_limit")),
    "rcs_maneuvers": ("rcs_kinds", N_("form.rcs_manoeuvres")),
    "tcm_delay_days": ("tcm_delay", N_("form.tcm_after_flyby")),
    "min_tcm_dv_ms": ("min_tcm", N_("form.min_tcm")),
    "max_tcm_skip_increase_ms": ("max_tcm_skip", N_("form.max_tcm_skip")),
}
# Labels of the leg settings (Leg fields, columns of the sequence table); the settings comparison shows them
# as "Leg 2: DSM" (keys "legs.2.dsm").
LEG_LABELS = {
    "body": N_("form.body"),
    "tof_days": N_("form.flight_time_d"),
    "dsm": N_("form.dsm"),
    "pe_burn": N_("form.pe_burn"),
    "resonance": N_("form.resonance"),
}


def setting_label(name):
    """Translated label of a configuration setting ("optimizer.pop", "legs.2.dsm"), or None."""
    if name in FIELDS:
        return " ".join(tr(FIELDS[name][1]).split("\n"))     # form labels broken into two lines: one line here
    if name == "target":
        return tr("form.target")
    parts = name.split(".")
    if len(parts) == 3 and parts[0] == "legs" and parts[2] in LEG_LABELS:
        return tr("form.leg_i_setting", i=parts[1], setting=tr(LEG_LABELS[parts[2]]))
    return None


def config_value(cfg, name):
    """Value of a FIELDS name ("optimizer.pop") in a MissionConfig."""
    obj = cfg
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def read_field(w):
    """Configuration value of a form widget (FIELDS)."""
    if isinstance(w, tuple):
        return [read_field(x) for x in w]
    if isinstance(w, dict):                  # {option: checkbox}: the checked options
        return [key for key, box in w.items() if box.isChecked()]
    if isinstance(w, QLineEdit):
        return w.text().strip()
    if isinstance(w, QCheckBox):
        return w.isChecked()
    if isinstance(w, ToggleButton):
        return w.value()
    if isinstance(w, QComboBox):
        return w.currentData()
    if isinstance(w, QDateEdit):
        return w.date().toString("yyyy-MM-dd") + w.time_of_day
    if isinstance(w, ToleranceSpin):
        return w.tolerance()
    return w.value()


def write_field(w, value):
    """Shows a configuration value in a form widget (FIELDS)."""
    if isinstance(w, tuple):
        for x, v in zip(w, value):
            write_field(x, v)
    elif isinstance(w, dict):
        for key, box in w.items():
            box.setChecked(key in value)
    elif isinstance(w, QLineEdit):
        w.setText(value)
    elif isinstance(w, QCheckBox):
        w.setChecked(value)
    elif isinstance(w, ToggleButton):
        w.setValue(value)
    elif isinstance(w, QComboBox):
        w.setCurrentIndex(w.findData(value))
    elif isinstance(w, QDateEdit):
        w.setDate(QDate.fromString(value[:10], "yyyy-MM-dd"))
    elif isinstance(w, ToleranceSpin):
        w.setTolerance(value)
    else:
        w.setValue(value)
