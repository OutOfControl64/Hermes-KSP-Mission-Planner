"""Reference frames and heliocentric orbits as texts for the report, plots and the window.

The frames themselves (``FRAMES``: translation keys of the name and of the Principia counterpart) and the
transformations between them are defined in ``hermes.astro.frames``; this module translates and formats them.
"""

from hermes.astro.frames import FRAMES
from hermes.i18n import tr
from hermes.nbody.constants import AU


def frame_info(frame):
    """(name, Principia description) in the app language, for a FRAMES key or a ready-made pair
    (keys, or texts already translated - those pass unchanged)."""
    pair = frame if isinstance(frame, (tuple, list)) else FRAMES[frame]
    return tr(pair[0]), tr(pair[1])


def frame_name(key):
    """Frame name from FRAMES in the app language."""
    return tr(FRAMES[key][0])


def body_nonrotating(body_label):
    """Principia: <planet>-centred inertial (origin at the planet, axes fixed relative to the stars)."""
    return (f"{body_label}-centred inertial",
            tr("frame.principia_body_centred_inertial_frame",
               body=body_label))


def body_sun_orbit(body_label):
    """Principia: <planet>–Sun orbit (origin at the planet, axes rotate with its motion around the Sun)."""
    return (f"{body_label}–Sun orbit",
            tr("frame.principia_body_sun_orbit_frame", body=body_label))


def fmt_distance(m, compact=False):
    """Distance from the Sun: AU and million km, e.g. "0.545 AU (81.6 mln km)"."""
    if compact:
        return tr("frame.au_au_mkm_million_km_2", au=m / AU, mkm=m / 1e9)
    return tr("frame.au_au_mkm_million_km", au=m / AU, mkm=m / 1e9)


def helio_orbit_text(o, short=False):
    """Heliocentric orbit (``hermes.astro.frames.HelioOrbit``) as texts: (apoapsis, periapsis), or with
    ``short`` one line with pe, ap and both inclinations."""
    ap = fmt_distance(o.ap) if o.ap else tr("common.open_orbit")
    if short:
        return tr("frame.pe_pe_ap_ap_i",
                  pe=fmt_distance(o.pe), ap=ap, i_sun=o.i_sun, i_ecl=o.i_ecliptic)
    return ap, fmt_distance(o.pe)
