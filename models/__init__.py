"""Domain models package for the Emergency Room Patient Queue project."""

from .patient import MAX_PRIORITY, MIN_PRIORITY, PRIORITY_LABELS, Patient, validate_priority

__all__ = [
    "Patient",
    "PRIORITY_LABELS",
    "MIN_PRIORITY",
    "MAX_PRIORITY",
    "validate_priority",
]
