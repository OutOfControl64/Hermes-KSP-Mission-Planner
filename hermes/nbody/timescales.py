"""Time scales: TT (integrator, Principia files), UTC (Hermes and pykep dates) and the game's UT."""


import numpy as np

from hermes.i18n import tr
from hermes.nbody.constants import DAY


# Leap seconds: (MJD2000 of the start of validity, TAI − UTC [s]).
_LEAP = [(-10227.0, 10), (-10045.0, 11), (-9861.0, 12), (-9496.0, 13), (-9131.0, 14), (-8766.0, 15),
         (-8400.0, 16), (-8035.0, 17), (-7670.0, 18), (-7305.0, 19), (-6758.0, 20), (-6393.0, 21),
         (-6028.0, 22), (-5297.0, 23), (-4383.0, 24), (-3652.0, 25), (-3287.0, 26), (-2740.0, 27),
         (-2375.0, 28), (-2010.0, 29), (-1461.0, 30), (-914.0, 31), (-365.0, 32), (2192.0, 33),
         (3288.0, 34), (4565.0, 35), (5660.0, 36), (6210.0, 37)]
_UTC_1958, _UTC_1961 = -15340.0, -14244.0   # 1958-01-01 (TAI − UTC = 0), 1961-01-01 (1.4228 s)


def tt_minus_utc(t):
    """TT − UTC [s] for time t [MJD2000].

    Exact from 1972 (leap seconds); in 1958-1971 UTC had a variable second length,
    approximated linearly here (error below 0.5 s).
    """
    if t >= _LEAP[0][0]:
        k = int(np.searchsorted([d for d, _ in _LEAP], t, side="right")) - 1
        return 32.184 + _LEAP[k][1]
    if t >= _UTC_1961:
        return 32.184 + 1.4228 + (10.0 - 1.4228) * (t - _UTC_1961) / (_LEAP[0][0] - _UTC_1961)
    return 32.184 + 1.4228 * max(0.0, t - _UTC_1958) / (_UTC_1961 - _UTC_1958)


def utc_to_tt(t):
    return t + tt_minus_utc(t) / DAY


def tt_to_utc(t):
    return t - tt_minus_utc(t - 69.2 / DAY) / DAY


def game_epoch(system):
    """The moment UT = 0 in the game [MJD2000 TT]: "game_epoch" from the Principia file (RSS: 1951-01-01)."""
    if system.game_epoch is None:
        raise ValueError(tr("nbody.principia_initial_state_file_does"))
    return system.game_epoch


def ut_to_tt(ut, system):
    """Game time UT [s] -> MJD2000 TT. Principia counts game time in the TT scale from game_epoch."""
    return game_epoch(system) + ut / DAY


def tt_to_ut(t, system):
    return (t - game_epoch(system)) * DAY
