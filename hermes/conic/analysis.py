"""Quantities derived from a conic-model trajectory for the plan, plots and scenes.

  Resonance, resonance - probe and planet revolutions on a leg from a planet back to the same planet,
  nearest_ratio - their nearest simple ratio (also used for the n-body recomputation's legs).

Not to be confused with the required k:n resonance of the mission settings (``MissionConfig.resonance``),
which the model enforces through the leg's flight time.
"""

from dataclasses import dataclass
from fractions import Fraction

from hermes.astro import frames


@dataclass
class Resonance:
    craft: float               # probe revolutions around the Sun on the leg
    planet: float              # planet revolutions in the same time
    ratio: Fraction            # nearest simple ratio probe : planet


def nearest_ratio(craft, planet, max_den=10):
    """Nearest simple ratio craft : planet with the denominator (planet revolutions) ≤ max_den."""
    return Fraction(craft / planet).limit_denominator(max_den)


def resonance(udp, leg_index, leg):
    """Probe and planet revolutions on a leg from a planet to the same planet (None for other legs).

    Probe revolutions = time / Keplerian orbit period: before the DSM from the velocity after departure
    or flyby, after the DSM from the velocity after the burn. Open orbit: None."""
    if leg.origin != leg.target:
        return None
    parts = [(leg.t_start, leg.t_dsm, leg.r_start, leg.v_out),
             (leg.t_dsm, leg.t_end, leg.r_dsm, leg.v_dsm_after)] if leg.dsm else \
            [(leg.t_start, leg.t_end, leg.r_start, leg.v_out)]
    craft = 0.0
    for t0, t1, r, v in parts:
        o = frames.helio_orbit(r, v)
        if not o.period:
            return None
        craft += (t1 - t0) * 86400 / o.period
    planet = leg.tof / udp.planets[leg_index].period(leg.t_start)
    return Resonance(craft, planet, nearest_ratio(craft, planet))
