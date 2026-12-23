"""Interruption of long computations, shared by every package: ``Cancelled`` (raised when the user stops a
computation) and ``AnyEvent`` (a stop that is set when any of several events is)."""


class Cancelled(Exception):
    """Cancelled by the user."""


class AnyEvent:
    """Set when any of the given events is set (None is skipped)."""

    def __init__(self, *events):
        self.events = [e for e in events if e is not None]

    def is_set(self):
        return any(e.is_set() for e in self.events)
