"""Heap-Based Priority Queue implementation for the Emergency Room Patient Queue project.

This module implements a Min-Heap Priority Queue using Python's built-in `heapq`
module. Heap entries are stored as tuples of `(priority, arrival_sequence, patient_id)`
so that:
    1. Smaller priority numbers represent higher urgency (1 = Critical .. 4 = Low).
    2. Equal priorities break ties by smaller `arrival_sequence` (FIFO order).
    3. `Patient` objects are never compared directly inside the heap.

Priority updates are handled via **lazy invalidation**: updating a patient's
priority updates the active patient record and pushes a new tuple onto the heap,
while outdated heap entries are skipped and discarded when they reach the top.
"""

from __future__ import annotations

import heapq

from algorithms.simple_queue import EmptyQueueError, PatientNotFoundError
from models.patient import Patient, validate_priority


class HeapPriorityQueue:
    """Min-Heap Priority Queue backed by Python's `heapq` with lazy invalidation.

    Heap Entry Format:
        (priority, arrival_sequence, patient_id)

    Complexity Summary (where n = active patients, h = total heap entries = n + stale):
        - Space Complexity: O(h) = O(n + u), where u is the number of priority updates
          whose outdated entries have not yet been popped.
        - enqueue: O(log h) time
        - dequeue: O(log h) amortized time (each stale entry is popped at most once)
        - peek: O(1) amortized time (O(k log h) if k stale entries sit at the top)
        - update_priority: O(log h) time (lazy invalidation pushes one new tuple)
        - is_empty: O(1) time
        - size: O(1) time
        - display_queue: O(n log n) time (sorts active patients without mutating heap)
    """

    def __init__(self) -> None:
        """Initialize an empty Min-Heap Priority Queue.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        # Min-heap storing (priority, arrival_sequence, patient_id) tuples only.
        self._heap: list[tuple[int, int, str]] = []
        # Map of currently waiting patients: patient_id -> Patient.
        self._active_patients: dict[str, Patient] = {}

        # Counters tracking Python-level operations (stale discards / updates).
        self.comparisons: int = 0
        self.shifts_or_swaps: int = 0

    def _discard_stale_top(self) -> None:
        """Remove outdated entries from the top of the min-heap.

        An entry `(entry_priority, entry_seq, patient_id)` is valid only if:
            - `patient_id` is still in `self._active_patients` (not yet treated), AND
            - its `priority` and `arrival_sequence` match the active `Patient`.

        Time Complexity: O(k log h) where k is the number of stale entries at the root;
            O(log h) amortized per operation across the lifetime of the queue.
        Space Complexity: O(1) auxiliary space.
        """
        while self._heap:
            entry_priority, entry_seq, patient_id = self._heap[0]
            patient = self._active_patients.get(patient_id)
            self.comparisons += 1
            if (
                patient is not None
                and patient.priority == entry_priority
                and patient.arrival_sequence == entry_seq
            ):
                return
            # Stale entry from a previous priority update or completed treatment: discard it.
            heapq.heappop(self._heap)
            self.shifts_or_swaps += 1

    def enqueue(self, patient: Patient) -> None:
        """Insert a patient into the min-heap.

        Stores `(patient.priority, patient.arrival_sequence, patient.patient_id)`
        so `heapq` never compares `Patient` objects directly.

        Args:
            patient: Validated Patient instance to add.

        Raises:
            TypeError: If `patient` is not a Patient instance.
            ValueError: If a patient with the same `patient_id` is already waiting.

        Time Complexity: O(log h), where h is the current heap size.
        Space Complexity: O(1) auxiliary space per insert; O(h) total stored.
        """
        if not isinstance(patient, Patient):
            raise TypeError(f"Expected a Patient instance, got {type(patient).__name__}.")

        if patient.patient_id in self._active_patients:
            raise ValueError(
                f"Patient with ID '{patient.patient_id}' is already in the queue."
            )

        self._active_patients[patient.patient_id] = patient
        entry = (patient.priority, patient.arrival_sequence, patient.patient_id)
        heapq.heappush(self._heap, entry)
        self.shifts_or_swaps += 1

    def dequeue(self) -> Patient:
        """Remove and return the highest-urgency patient (smallest priority, earliest arrival).

        Skips any invalidated entries from prior priority updates so a patient
        can never be treated twice.

        Returns:
            The highest-priority waiting Patient.

        Raises:
            EmptyQueueError: If no active patients are waiting.

        Time Complexity: O(log h) amortized (each inserted/updated entry is popped at most once).
        Space Complexity: O(1) auxiliary space.
        """
        if self.is_empty():
            raise EmptyQueueError(
                "Cannot dequeue: the Heap Priority Queue is empty."
            )

        self._discard_stale_top()
        _, _, patient_id = heapq.heappop(self._heap)
        self.shifts_or_swaps += 1
        patient = self._active_patients.pop(patient_id)

        # Clear any remaining stale entries once the queue has been fully drained.
        if not self._active_patients:
            self._heap.clear()

        return patient

    def peek(self) -> Patient:
        """Return the highest-urgency patient without removing them.

        Discards any stale entries at the root before returning the active
        patient.

        Returns:
            The highest-priority waiting Patient.

        Raises:
            EmptyQueueError: If no active patients are waiting.

        Time Complexity: O(1) when the root is valid; O(log h) amortized with lazy invalidation.
        Space Complexity: O(1) auxiliary space.
        """
        if self.is_empty():
            raise EmptyQueueError("Cannot peek: the Heap Priority Queue is empty.")

        self._discard_stale_top()
        _, _, patient_id = self._heap[0]
        return self._active_patients[patient_id]

    def update_priority(self, patient_id: str, new_priority: int) -> Patient:
        """Update a waiting patient's priority using lazy invalidation.

        Updates `patient.priority` in `self._active_patients` and pushes a new
        heap entry `(new_priority, arrival_sequence, patient_id)`. The old entry
        remains in the heap as a stale marker and is ignored if reached later.

        Args:
            patient_id: ID of the active patient to update.
            new_priority: New integer priority (1..4).

        Returns:
            The updated Patient instance.

        Raises:
            TypeError: If `new_priority` is not an integer.
            ValueError: If `new_priority` is outside 1..4.
            PatientNotFoundError: If `patient_id` is not currently waiting.

        Time Complexity: O(log h) for `heapq.heappush` plus O(1) dict lookup.
        Space Complexity: O(1) extra heap entry added per priority change.
        """
        validated_priority = validate_priority(new_priority)

        patient = self._active_patients.get(patient_id)
        if patient is None:
            raise PatientNotFoundError(
                f"Patient '{patient_id}' was not found in the Heap Priority Queue."
            )

        if patient.priority == validated_priority:
            return patient

        patient.priority = validated_priority
        new_entry = (patient.priority, patient.arrival_sequence, patient.patient_id)
        heapq.heappush(self._heap, new_entry)
        self.shifts_or_swaps += 1
        return patient

    def is_empty(self) -> bool:
        """Return True if no active patients are waiting, False otherwise.

        Uses `self._active_patients` so stale heap entries do not cause false negatives.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        return len(self._active_patients) == 0

    def size(self) -> int:
        """Return the number of active patients currently waiting.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        return len(self._active_patients)

    def display_queue(self) -> list[Patient]:
        """Return active waiting patients in exact treatment order without mutating the heap.

        Sorts active patients using the key `(priority, arrival_sequence, patient_id)`
        so `Patient` instances are never compared directly. Returns `[]` when empty.

        Time Complexity: O(n log n), where n is the number of active patients.
        Space Complexity: O(n) for the returned sorted snapshot list.
        """
        if self.is_empty():
            return []

        return sorted(
            self._active_patients.values(),
            key=lambda p: (p.priority, p.arrival_sequence, p.patient_id),
        )

    def reset_metrics(self) -> None:
        """Reset operation cost counters to zero.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        self.comparisons = 0
        self.shifts_or_swaps = 0

    def __len__(self) -> int:
        """Support Python's built-in len(queue) in O(1) time."""
        return self.size()

    def __str__(self) -> str:
        """Return a readable string representation of the heap queue in treatment order.

        Time Complexity: O(n log n)
        Space Complexity: O(n)
        """
        if self.is_empty():
            return "HeapPriorityQueue: [Empty]"

        ordered_patients = self.display_queue()
        lines = [f"HeapPriorityQueue - {self.size()} patient(s):"]
        for index, patient in enumerate(ordered_patients, start=1):
            lines.append(f"  {index}. {patient}")
        return "\n".join(lines)
