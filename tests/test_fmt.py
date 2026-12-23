"""Formatting times and numbers (hermes.i18n.fmt)."""


def test_fmt_duration():
    from hermes.i18n.fmt import fmt_duration, fmt_offset
    assert fmt_duration(94.04) == "94 d 00 h 58 min"
    assert fmt_duration(0.99999) == "1 d 00 h 00 min"  # rounding does not give "60 min"
    assert fmt_duration(1 / 24 + 5 / 1440) == "0 d 01 h 05 min"
    assert fmt_offset(-2160) == "0 d 00 h 36 min przed PE"
    assert fmt_offset(3600, "impulsie") == "0 d 01 h 00 min po impulsie"
    assert fmt_offset(-3282.4, precise=True) == "0 d 00 h 54 min 42 s przed PE"


def test_fmt_num_and_runtime():
    from hermes.i18n.fmt import fmt_num, fmt_runtime
    assert fmt_num(1723554.04, 1) == "1 723 554.0"
    assert fmt_num(-12.4) == "-12"
    assert fmt_runtime(42.4) == "42 s"
    assert fmt_runtime(185) == "3 min 05 s"
    assert fmt_runtime(3725) == "1 h 02 min"


def test_fmt_elapsed_and_planner_offsets():
    """The "t initial" field of the Principia planner: from the end of the previous maneuver, with tenths
    of a second."""
    from types import SimpleNamespace

    from hermes.report.nbody_events import planner_line, planner_offsets
    from hermes.i18n.fmt import fmt_delay, fmt_elapsed

    assert fmt_elapsed(13_159_630.7374) == "152 d 07 h 27 min 10.7 s"
    assert fmt_elapsed(59.96) == "0 d 00 h 01 min 00.0 s"
    assert fmt_delay(1.5) == "0 d 01 h 30 min" and fmt_delay(49.0) == "2 d 01 h 00 min"
    day = 86400.0
    esc = SimpleNamespace(name={"key": "escape", "body": "earth"}, finite=True, t_start=10.0, duration=449.11,
                          t=10.0 + 224.555 / day)
    tcm = SimpleNamespace(name={"key": "tcm", "n": 1, "body": "venus"}, finite=True, t_start=20.0, duration=0.43, t=20.0)
    dsm = SimpleNamespace(name={"key": "dsm", "n": 1, "leg": 2, "from": "venus", "to": "mercury"}, finite=False, t_start=None, duration=0.0, t=30.0)
    offsets = planner_offsets([dsm, esc, tcm])            # execution order, not list order
    assert id(esc) not in offsets and planner_line(offsets, esc) is None
    dt, k, name = offsets[id(tcm)]
    assert abs(dt - (10 * day - 449.11)) < 1e-4 and k == 1 and name == "Impuls ucieczki"
    dt, k, name = offsets[id(dsm)]
    assert abs(dt - (10 * day - 0.43)) < 1e-4 and k == 2 and name == "TCM po przelocie 1"
    assert planner_line(offsets, tcm) == ("planer Principii: t initial 9 d 23 h 52 min 30.9 s  "
                                          "(Time base: End of manœuvre #1 - Impuls ucieczki)")
