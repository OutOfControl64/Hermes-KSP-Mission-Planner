"""Basic definitions of the n-body model without heyoka: units, event bodies, Principia names (the interruption:
``hermes.cancel``)."""

AU = 1.495978707e11
DAY = 86400.0

# Bodies at which we detect periapsis (flybys and mission targets): those of ``astro.bodies.CATALOG`` (the ones a
# system has). The event of a body off the sequence has weight 0, so the flight does not depend on this list.
EVENT_BODIES = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto", "Ceres",
                "Vesta", "Pallas", "Psyche", "Ida", "Eros", "Ryugu", "Arrokoth"]
# The probe + two perturbed particles (±δ) for each velocity axis.
N_PARTICLES = 7


def principia_name(key):
    """Body key in Hermes -> name in the Principia files ("earth" -> "Earth")."""
    return key.capitalize()
