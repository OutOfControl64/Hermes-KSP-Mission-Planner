"""Formatting of dates, durations and numbers in the application language, for the reports, logs and views."""

from datetime import datetime, timedelta

from hermes.i18n import tr


J2000_DATE = datetime(2000, 1, 1)  # MJD2000 = 0


def _precise(when):
    """Date with seconds and tenths of a second (rounded to 0.1 s) - maneuver times to enter in the
    planner."""
    when = when + timedelta(milliseconds=50)
    return when.strftime("%Y-%m-%d %H:%M:%S") + f".{when.microsecond // 100_000}"


def fmt_date(mjd2000, precise=False, seconds=False):
    """UTC date; precise=True: with seconds and tenths of a second; seconds=True: to the second (truncated)."""
    # Computed by hand: str(pk.epoch) on Windows does not handle dates before 1970.
    when = J2000_DATE + timedelta(days=float(mjd2000))
    if precise:
        return _precise(when) + " UTC"
    if seconds:
        return (when + timedelta(milliseconds=1)).strftime("%Y-%m-%d %H:%M:%S") + " UTC"
    return when.strftime("%Y-%m-%d %H:%M") + " UTC"


def fmt_game_date(mjd2000_tt, precise=False):
    """Date as the game counts it: game_epoch + UT, no leap seconds (TT calendar), to the second.

    Seconds are truncated, not rounded - like the game clock (10:45:33.6 is "10:45:33"); 1 ms of margin
    for rounding error when converting dates entered by hand. precise=True: with tenths of a
    second (rounded to 0.1 s) - maneuver times to enter in the Principia planner."""
    if precise:
        return _precise(J2000_DATE + timedelta(days=float(mjd2000_tt))) + tr("report.game_time")
    when = J2000_DATE + timedelta(days=float(mjd2000_tt), milliseconds=1)
    return when.replace(microsecond=0).strftime("%Y-%m-%d %H:%M:%S") + tr("report.game_time")


def fmt_met(seconds, precise=False):
    """Time since launch like the KSP mission clock: "T+ 12 d 03:04:05" (before launch "T- …"), seconds truncated.
    precise=True: with tenths of a second, rounded to 0.1 s ("T+ 0 d 01:29:10.2")."""
    if precise:
        ds_total = round(abs(seconds) * 10)
        d, rest = divmod(ds_total, 864_000)
        h, rest = divmod(rest, 36_000)
        m, rest = divmod(rest, 600)
        return f"T{'-' if seconds < 0 else '+'} {d} d {h:02d}:{m:02d}:{rest // 10:02d}.{rest % 10}"
    total = int(abs(seconds) + 1e-3)
    d, rest = divmod(total, 86400)
    h, rest = divmod(rest, 3600)
    m, s = divmod(rest, 60)
    return f"T{'-' if seconds < 0 else '+'} {d} d {h:02d}:{m:02d}:{s:02d}"


def fmt_duration(days):
    """Duration as "X d HH h MM min" (rounded to the minute, unsigned)."""
    minutes = round(abs(days) * 1440)
    d, rest = divmod(minutes, 1440)
    h, m = divmod(rest, 60)
    return f"{d} d {h:02d} h {m:02d} min"


def fmt_offset(seconds, ref="PE", precise=False):
    """Time relative to an event: "0 d 00 h 36 min before Pe" / "… after Pe".
    precise=True: to the second ("0 d 00 h 36 min 07 s before PE")."""
    span = fmt_span(seconds) if precise else fmt_duration(seconds / 86400.0)
    return tr("report.span_before_ref" if seconds < 0 else "report.span_after_ref", span=span, ref=ref)


def fmt_span(seconds):
    """Duration to the second, unsigned: "0 d 00 h 36 min 07 s"."""
    total = round(abs(seconds))
    d, rest = divmod(total, 86400)
    h, rest = divmod(rest, 3600)
    m, s = divmod(rest, 60)
    return f"{d} d {h:02d} h {m:02d} min {s:02d} s"


def fmt_delay(hours):
    """Correction delay in hours as "0 d 01 h 30 min" (to the minute)."""
    return fmt_duration(hours / 24.0)


def fmt_elapsed(seconds):
    """Interval like the "t initial" field in the Principia planner: "152 d 07 h 27 min 10.7 s" (with tenths of a second)."""
    ds_total = round(abs(seconds) * 10)
    d, rest = divmod(ds_total, 864_000)
    h, rest = divmod(rest, 36_000)
    m, rest = divmod(rest, 600)
    return f"{'-' if seconds < 0 else ''}{d} d {h:02d} h {m:02d} min {rest // 10:02d}.{rest % 10} s"


def fmt_seconds(seconds):
    """Maneuver duration in seconds: "449.1 s"."""
    return f"{seconds:.1f} s"


def fmt_num(x, decimals=0):
    """Number with spaces between thousands: "1 723 554.0". We format the number itself, not the whole
    text, because replacing commas in the text also ate the commas of the sentence."""
    return f"{x:,.{decimals}f}".replace(",", " ")


def fmt_runtime(seconds):
    """Computation time: "42 s", "3 min 05 s", "1 h 02 min"."""
    total = round(max(seconds, 0.0))
    if total < 60:
        return f"{total} s"
    if total < 3600:
        return f"{total // 60} min {total % 60:02d} s"
    return f"{total // 3600} h {total % 3600 // 60:02d} min"
