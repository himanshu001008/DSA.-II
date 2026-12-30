"""Patient domain model for the Emergency Room Patient Queue project.

Defines the Patient class, priority constants, validation helpers, and
readable string representations used across all queue implementations.
"""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any


# Mapping of numeric priority levels to human-readable triage labels.
# Smaller integer values represent greater medical urgency.
PRIORITY_LABELS: dict[int, str] = {
    1: "Critical",
    2: "High",
    3: "Medium",
    4: "Low",
}

MIN_PRIORITY = 1
MAX_PRIORITY = 4


def validate_priority(priority: int) -> int:
    """Validate that priority is an integer between 1 and 4 (inclusive).

    Args:
        priority: Integer urgency level (1=Critical .. 4=Low).

    Returns:
        The validated integer priority.

    Raises:
        TypeError: If priority is not an integer (booleans are rejected).
        ValueError: If priority is outside the range 1..4.
    """
    # In Python, bool is a subclass of int (isinstance(True, int) == True),
    # so we explicitly reject booleans before checking integer type.
    if isinstance(priority, bool) or not isinstance(priority, int):
        raise TypeError(
            f"Priority must be an integer between {MIN_PRIORITY} and {MAX_PRIORITY}, "
            f"got {type(priority).__name__}."
        )

    if not (MIN_PRIORITY <= priority <= MAX_PRIORITY):
        raise ValueError(
            f"Priority must be between {MIN_PRIORITY} (Critical) and "
            f"{MAX_PRIORITY} (Low), got {priority}."
        )

    return priority


def _validate_non_empty_text(value: str, field_name: str) -> str:
    """Validate that a text field is a non-empty string and trim whitespace."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string, got {type(value).__name__}.")

    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty or whitespace.")

    return cleaned


def _validate_arrival_time(arrival_time: int | float | str | datetime) -> int | float | str | datetime:
    """Validate arrival_time as a non-negative finite number, non-empty string, or datetime."""
    if isinstance(arrival_time, bool):
        raise TypeError("arrival_time cannot be a boolean.")

    if isinstance(arrival_time, (int, float)):
        if math.isnan(arrival_time) or math.isinf(arrival_time):
            raise ValueError("arrival_time must be a finite number.")
        if arrival_time < 0:
            raise ValueError(f"arrival_time cannot be negative, got {arrival_time}.")
        return arrival_time

    if isinstance(arrival_time, str):
        cleaned = arrival_time.strip()
        if not cleaned:
            raise ValueError("arrival_time string cannot be empty.")
        return cleaned

    if isinstance(arrival_time, datetime):
        return arrival_time

    raise TypeError(
        "arrival_time must be a non-negative number, non-empty string, or datetime, "
        f"got {type(arrival_time).__name__}."
    )


def _validate_arrival_sequence(arrival_sequence: int) -> int:
    """Validate that arrival_sequence is a positive integer (>= 1)."""
    if isinstance(arrival_sequence, bool) or not isinstance(arrival_sequence, int):
        raise TypeError(
            f"arrival_sequence must be a positive integer, got {type(arrival_sequence).__name__}."
        )
    if arrival_sequence < 1:
        raise ValueError(
            f"arrival_sequence must be >= 1 to preserve arrival order, got {arrival_sequence}."
        )
    return arrival_sequence


class Patient:
    """Represents a single patient waiting in the emergency room queue.

    Attributes:
        patient_id: Unique identifier for the patient (e.g., 'P001').
        name: Full name of the patient.
        priority: Triage urgency level (1=Critical, 2=High, 3=Medium, 4=Low).
        arrival_time: Time the patient arrived (number, timestamp string, or datetime).
        arrival_sequence: Unique positive integer preserving exact arrival order.
    """

    # Auto-incrementing counter used when arrival_sequence is not explicitly provided.
    _next_sequence: int = 1

    def __init__(
        self,
        patient_id: str,
        name: str,
        priority: int,
        arrival_time: int | float | str | datetime,
        arrival_sequence: int | None = None,
    ) -> None:
        """Initialize and validate a new Patient record."""
        self.patient_id: str = _validate_non_empty_text(patient_id, "patient_id")
        self.name: str = _validate_non_empty_text(name, "name")
        self._priority: int = validate_priority(priority)
        self.arrival_time: int | float | str | datetime = _validate_arrival_time(arrival_time)

        if arrival_sequence is None:
            self.arrival_sequence: int = Patient._next_sequence
            Patient._next_sequence += 1
        else:
            validated_seq = _validate_arrival_sequence(arrival_sequence)
            self.arrival_sequence = validated_seq
            # Ensure future auto-generated sequences stay strictly greater and unique.
            if validated_seq >= Patient._next_sequence:
                Patient._next_sequence = validated_seq + 1

    @property
    def priority(self) -> int:
        """Return the patient's numeric priority (1..4)."""
        return self._priority

    @priority.setter
    def priority(self, new_priority: int) -> None:
        """Validate and update the patient's numeric priority."""
        self._priority = validate_priority(new_priority)

    @property
    def priority_label(self) -> str:
        """Return the human-readable label for the current priority."""
        return PRIORITY_LABELS[self._priority]

    @property
    def triage_key(self) -> tuple[int, int]:
        """Return the comparison tuple used by priority queues.

        Smaller priority number means higher urgency. When priorities are equal,
        a smaller arrival_sequence breaks ties in FIFO (arrival) order.
        """
        return (self._priority, self.arrival_sequence)

    @classmethod
    def reset_sequence_counter(cls, start: int = 1) -> None:
        """Reset the automatic arrival_sequence generator (useful in tests/simulations)."""
        validated_start = _validate_arrival_sequence(start)
        cls._next_sequence = validated_start

    def to_dict(self) -> dict[str, Any]:
        """Convert the patient record to a dictionary for display or logging."""
        return {
            "patient_id": self.patient_id,
            "name": self.name,
            "priority": self._priority,
            "priority_label": self.priority_label,
            "arrival_time": self.arrival_time,
            "arrival_sequence": self.arrival_sequence,
        }

    def __lt__(self, other: object) -> bool:
        """Compare two patients by urgency, breaking ties by arrival_sequence."""
        if not isinstance(other, Patient):
            return NotImplemented
        return self.triage_key < other.triage_key

    def __eq__(self, other: object) -> bool:
        """Check value equality across all patient attributes."""
        if not isinstance(other, Patient):
            return NotImplemented
        return (
            self.patient_id == other.patient_id
            and self.name == other.name
            and self._priority == other._priority
            and self.arrival_time == other.arrival_time
            and self.arrival_sequence == other.arrival_sequence
        )

    def __str__(self) -> str:
        """Return a readable single-line summary for UI and logs."""
        return (
            f"[P{self._priority} - {self.priority_label}] "
            f"{self.name} (ID: {self.patient_id}, "
            f"Arrived: {self.arrival_time}, Seq: #{self.arrival_sequence})"
        )

    def __repr__(self) -> str:
        """Return an unambiguous developer representation."""
        return (
            f"Patient(patient_id={self.patient_id!r}, name={self.name!r}, "
            f"priority={self._priority!r}, arrival_time={self.arrival_time!r}, "
            f"arrival_sequence={self.arrival_sequence!r})"
        )
