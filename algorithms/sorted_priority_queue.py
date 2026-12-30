"""Sorted-List Priority Queue implementation for the Emergency Room Patient Queue project.

This module maintains patients inside a standard Python `list` in ascending
triage order: smaller priority numbers (1 = Critical) come before larger ones
(4 = Low), and ties in priority are broken by `arrival_sequence` (FIFO order).

No `heapq` or built-in priority queue utilities are used; insertion and
repositioning are implemented manually.
"""

from __future__ import annotations

from algorithms.simple_queue import EmptyQueueError, PatientNotFoundError
from models.patient import Patient, validate_priority


class SortedPriorityQueue:
    """Priority Queue backed by a manually sorted Python list.

    Index 0 always holds the highest-urgency patient (smallest priority number,
    and earliest arrival_sequence among ties).

    Complexity Summary:
        - Space Complexity: O(n), where n is the number of waiting patients.
        - enqueue: O(n) worst/average time (O(1) best case when appended at end)
        - dequeue: O(n) time (popping index 0 shifts remaining n - 1 elements)
        - peek: O(1) time
        - update_priority: O(n) time (linear search + shifting to new sorted spot)
        - is_empty: O(1) time
        - size: O(1) time
        - display_queue: O(n) time
    """

    def __init__(self) -> None:
        """Initialize an empty Sorted-List Priority Queue.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        # List kept sorted in ascending order of patient.triage_key:
        # (priority, arrival_sequence).
        self._queue: list[Patient] = []
        # Track active patient IDs for O(1) duplicate detection.
        self._active_ids: set[str] = set()

        # Operation counters for benchmarking and educational comparison.
        self.comparisons: int = 0
        self.shifts_or_swaps: int = 0

    def enqueue(self, patient: Patient) -> None:
        """Insert a patient into the list at their sorted priority position.

        Uses manual insertion-sort shifting from the rear of the list:
        1. Priority 1 comes before 2, 3, and 4.
        2. Equal priorities stay in FIFO order because shifting stops as soon as
           the preceding patient has an equal or smaller triage_key.

        Args:
            patient: Validated Patient instance to insert.

        Raises:
            TypeError: If `patient` is not a Patient instance.
            ValueError: If a patient with the same `patient_id` is already waiting.

        Time Complexity:
            - Best Case: O(1) when the new patient belongs at the very end.
            - Average / Worst Case: O(n) due to shifting up to n elements right.
        Space Complexity: O(1) auxiliary space; O(n) total stored.
        """
        if not isinstance(patient, Patient):
            raise TypeError(f"Expected a Patient instance, got {type(patient).__name__}.")

        if patient.patient_id in self._active_ids:
            raise ValueError(
                f"Patient with ID '{patient.patient_id}' is already in the queue."
            )

        # Append placeholder slot at the end, then shift larger keys right.
        self._queue.append(patient)
        idx = len(self._queue) - 1
        target_key = patient.triage_key

        while idx > 0:
            self.comparisons += 1
            if self._queue[idx - 1].triage_key > target_key:
                self._queue[idx] = self._queue[idx - 1]
                self.shifts_or_swaps += 1
                idx -= 1
            else:
                break

        self._queue[idx] = patient
        self._active_ids.add(patient.patient_id)

    def dequeue(self) -> Patient:
        """Remove and return the highest-urgency patient (index 0).

        Returns:
            The Patient with the smallest priority number (and earliest arrival
            if tied).

        Raises:
            EmptyQueueError: If the queue is empty.

        Time Complexity: O(n), because removing index 0 shifts n - 1 elements left.
        Space Complexity: O(1) auxiliary space.
        """
        if self.is_empty():
            raise EmptyQueueError(
                "Cannot dequeue: the Sorted-List Priority Queue is empty."
            )

        patient = self._queue.pop(0)
        self.shifts_or_swaps += len(self._queue)
        self._active_ids.remove(patient.patient_id)
        return patient

    def peek(self) -> Patient:
        """Return the highest-urgency patient without removing them.

        Returns:
            The Patient at index 0.

        Raises:
            EmptyQueueError: If the queue is empty.

        Time Complexity: O(1) (direct index 0 lookup).
        Space Complexity: O(1) auxiliary space.
        """
        if self.is_empty():
            raise EmptyQueueError(
                "Cannot peek: the Sorted-List Priority Queue is empty."
            )

        return self._queue[0]

    def update_priority(self, patient_id: str, new_priority: int) -> Patient:
        """Change a waiting patient's priority and reposition them in sorted order.

        Preserves the patient's original `arrival_sequence` and `arrival_time`,
        so equal-priority ties continue to respect original arrival order.

        Args:
            patient_id: ID of the patient to update.
            new_priority: New integer priority (1..4).

        Returns:
            The updated Patient instance.

        Raises:
            TypeError: If `new_priority` is not an integer.
            ValueError: If `new_priority` is outside 1..4.
            PatientNotFoundError: If `patient_id` is not in the queue.

        Time Complexity: O(n) (linear search + shifting to the new sorted position).
        Space Complexity: O(1) auxiliary space.
        """
        validated_priority = validate_priority(new_priority)

        found_idx = -1
        for idx, patient in enumerate(self._queue):
            self.comparisons += 1
            if patient.patient_id == patient_id:
                found_idx = idx
                break

        if found_idx == -1:
            raise PatientNotFoundError(
                f"Patient '{patient_id}' was not found in the Sorted-List Priority Queue."
            )

        patient = self._queue[found_idx]
        old_priority = patient.priority
        if old_priority == validated_priority:
            return patient

        patient.priority = validated_priority
        target_key = patient.triage_key
        idx = found_idx

        # If priority became more urgent (smaller number), shift patient left.
        if idx > 0:
            self.comparisons += 1
            if self._queue[idx - 1].triage_key > target_key:
                while idx > 0:
                    self.comparisons += 1
                    if self._queue[idx - 1].triage_key > target_key:
                        self._queue[idx] = self._queue[idx - 1]
                        self.shifts_or_swaps += 1
                        idx -= 1
                    else:
                        break
                self._queue[idx] = patient
                return patient

        # Otherwise (priority became less urgent), shift patient right if needed.
        last_idx = len(self._queue) - 1
        while idx < last_idx:
            self.comparisons += 1
            if self._queue[idx + 1].triage_key < target_key:
                self._queue[idx] = self._queue[idx + 1]
                self.shifts_or_swaps += 1
                idx += 1
            else:
                break

        self._queue[idx] = patient
        return patient

    def is_empty(self) -> bool:
        """Return True if the queue contains no patients, False otherwise.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        return len(self._queue) == 0

    def size(self) -> int:
        """Return the number of patients currently in the queue.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        return len(self._queue)

    def display_queue(self) -> list[Patient]:
        """Return a shallow copy of waiting patients in treatment order.

        Returns an empty list safely when the queue is empty.

        Time Complexity: O(n)
        Space Complexity: O(n) for the returned snapshot list.
        """
        return list(self._queue)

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
        """Return a readable string representation of the sorted queue.

        Time Complexity: O(n)
        Space Complexity: O(n)
        """
        if self.is_empty():
            return "SortedPriorityQueue: [Empty]"

        lines = [f"SortedPriorityQueue - {self.size()} patient(s):"]
        for index, patient in enumerate(self._queue, start=1):
            lines.append(f"  {index}. {patient}")
        return "\n".join(lines)
