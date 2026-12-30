"""Simple FIFO Queue implementation for the Emergency Room Patient Queue project.

This module implements a First-In, First-Out (FIFO) queue using Python's
`collections.deque`. Patients are always treated strictly in arrival order,
ignoring medical priority. This serves as the baseline against which the
Sorted-List Priority Queue and Heap-Based Priority Queue are compared.
"""

from __future__ import annotations

from collections import deque

from models.patient import Patient, validate_priority


class EmptyQueueError(IndexError):
    """Raised when trying to dequeue or peek from an empty queue."""


class PatientNotFoundError(LookupError):
    """Raised when a patient_id cannot be found in the queue."""


class SimpleQueue:
    """FIFO patient queue backed by `collections.deque`.

    Complexity Summary:
        - Space Complexity: O(n), where n is the number of waiting patients
          (stored in the deque and an auxiliary set of active patient IDs).
        - enqueue: O(1) time
        - dequeue: O(1) time
        - peek: O(1) time
        - is_empty: O(1) time
        - size: O(1) time
        - display_queue: O(n) time (returns a snapshot list of all patients)
        - update_priority: O(n) time (linear search; order remains strictly FIFO)
    """

    def __init__(self) -> None:
        """Initialize an empty FIFO queue.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        # Doubly-ended queue supports O(1) append at the right and popleft at the left.
        self._queue: deque[Patient] = deque()
        # Track active patient IDs for O(1) duplicate checks.
        self._active_ids: set[str] = set()

        # Operation counters used for comparing algorithmic cost across queues.
        self.comparisons: int = 0
        self.shifts_or_swaps: int = 0

    def enqueue(self, patient: Patient) -> None:
        """Add a patient to the rear of the FIFO queue.

        Patients are appended in exact arrival order without checking priority.

        Args:
            patient: Validated Patient instance to add.

        Raises:
            TypeError: If `patient` is not a Patient instance.
            ValueError: If a patient with the same `patient_id` is already waiting.

        Time Complexity: O(1) amortized (deque append + set lookup/insert).
        Space Complexity: O(1) extra space per patient; O(n) total stored.
        """
        if not isinstance(patient, Patient):
            raise TypeError(f"Expected a Patient instance, got {type(patient).__name__}.")

        if patient.patient_id in self._active_ids:
            raise ValueError(
                f"Patient with ID '{patient.patient_id}' is already in the queue."
            )

        self._queue.append(patient)
        self._active_ids.add(patient.patient_id)

    def dequeue(self) -> Patient:
        """Remove and return the patient at the front of the queue (earliest arrival).

        Medical priority is intentionally ignored because this is a strict FIFO queue.

        Returns:
            The Patient who has been waiting the longest.

        Raises:
            EmptyQueueError: If the queue is empty.

        Time Complexity: O(1) (deque popleft + set removal).
        Space Complexity: O(1) auxiliary space.
        """
        if self.is_empty():
            raise EmptyQueueError("Cannot dequeue: the Simple Queue is empty.")

        patient = self._queue.popleft()
        self._active_ids.remove(patient.patient_id)
        return patient

    def peek(self) -> Patient:
        """Return the front patient without removing them from the queue.

        Returns:
            The Patient currently at the front of the queue.

        Raises:
            EmptyQueueError: If the queue is empty.

        Time Complexity: O(1) (direct index access to index 0 of deque).
        Space Complexity: O(1) auxiliary space.
        """
        if self.is_empty():
            raise EmptyQueueError("Cannot peek: the Simple Queue is empty.")

        return self._queue[0]

    def update_priority(self, patient_id: str, new_priority: int) -> Patient:
        """Update a waiting patient's priority value without changing FIFO position.

        In a Simple Queue, medical priority does not alter treatment order;
        the patient stays at their original arrival position.

        Args:
            patient_id: ID of the patient whose priority should change.
            new_priority: New integer priority (1..4).

        Returns:
            The updated Patient instance.

        Raises:
            ValueError: If `new_priority` is out of range (1..4).
            TypeError: If `new_priority` is not an integer.
            PatientNotFoundError: If `patient_id` is not in the queue.

        Time Complexity: O(n) due to linear scan through the deque.
        Space Complexity: O(1) auxiliary space.
        """
        validated_priority = validate_priority(new_priority)

        for patient in self._queue:
            self.comparisons += 1
            if patient.patient_id == patient_id:
                patient.priority = validated_priority
                return patient

        raise PatientNotFoundError(
            f"Patient '{patient_id}' was not found in the Simple Queue."
        )

    def is_empty(self) -> bool:
        """Return True if the queue contains no patients, False otherwise.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        return len(self._queue) == 0

    def size(self) -> int:
        """Return the number of patients currently waiting in the queue.

        Time Complexity: O(1)
        Space Complexity: O(1)
        """
        return len(self._queue)

    def display_queue(self) -> list[Patient]:
        """Return a list of waiting patients in exact FIFO treatment order.

        Returns a shallow copy so callers cannot mutate the internal deque.
        Returns an empty list safely when the queue is empty.

        Time Complexity: O(n), where n is the number of waiting patients.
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
        """Return a readable string representation of the queue contents.

        Time Complexity: O(n)
        Space Complexity: O(n)
        """
        if self.is_empty():
            return "SimpleQueue (FIFO): [Empty]"

        lines = [f"SimpleQueue (FIFO) - {self.size()} patient(s):"]
        for index, patient in enumerate(self._queue, start=1):
            lines.append(f"  {index}. {patient}")
        return "\n".join(lines)
