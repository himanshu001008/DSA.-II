"""Comprehensive pytest suite for SimpleQueue (FIFO)."""

from __future__ import annotations

import pytest

from algorithms.simple_queue import EmptyQueueError, PatientNotFoundError, SimpleQueue
from models.patient import Patient


@pytest.fixture(autouse=True)
def _reset_patient_sequence() -> None:
    """Ensure deterministic arrival_sequence numbers in every test."""
    Patient.reset_sequence_counter(1)


def test_01_normal_patient_arrival() -> None:
    """1. Normal patient arrival adds the patient and updates size/peek."""
    queue = SimpleQueue()
    p1 = Patient("P1", "Alice", 3, "09:00")

    queue.enqueue(p1)

    assert queue.is_empty() is False
    assert queue.size() == 1
    assert queue.peek().patient_id == "P1"
    assert [p.patient_id for p in queue.display_queue()] == ["P1"]


def test_02_single_patient_treatment() -> None:
    """2. Single patient treatment dequeues that patient and empties the queue."""
    queue = SimpleQueue()
    p1 = Patient("P1", "Alice", 2, "09:05")
    queue.enqueue(p1)

    treated = queue.dequeue()

    assert treated.patient_id == "P1"
    assert queue.is_empty() is True
    assert queue.size() == 0
    assert queue.display_queue() == []


def test_03_empty_queue_dequeue() -> None:
    """3. Dequeuing from an empty SimpleQueue raises EmptyQueueError."""
    queue = SimpleQueue()

    with pytest.raises(EmptyQueueError):
        queue.dequeue()


def test_04_empty_queue_peek() -> None:
    """4. Peeking an empty SimpleQueue raises EmptyQueueError."""
    queue = SimpleQueue()

    with pytest.raises(EmptyQueueError):
        queue.peek()


def test_05_multiple_patients_different_priorities() -> None:
    """5. SimpleQueue ignores priority and treats strictly in FIFO arrival order."""
    queue = SimpleQueue()
    queue.enqueue(Patient("P1", "Low Patient", 4, "09:00"))
    queue.enqueue(Patient("P2", "Medium Patient", 3, "09:02"))
    queue.enqueue(Patient("P3", "High Patient", 2, "09:04"))
    queue.enqueue(Patient("P4", "Critical Patient", 1, "09:06"))

    treated_ids = [queue.dequeue().patient_id for _ in range(4)]

    # Expected: strictly arrival order ["P1", "P2", "P3", "P4"]
    assert treated_ids == ["P1", "P2", "P3", "P4"]


def test_06_multiple_patients_equal_priorities() -> None:
    """6. Equal priorities are treated in arrival order."""
    queue = SimpleQueue()
    for idx in range(1, 5):
        queue.enqueue(Patient(f"P{idx}", f"Patient {idx}", 2, f"09:0{idx}"))

    treated_ids = [queue.dequeue().patient_id for _ in range(4)]

    assert treated_ids == ["P1", "P2", "P3", "P4"]


def test_07_critical_patient_arriving_last() -> None:
    """7. Critical patient arriving last still waits behind earlier arrivals in FIFO."""
    queue = SimpleQueue()
    queue.enqueue(Patient("P1", "Maya", 4, "09:00"))
    queue.enqueue(Patient("P2", "Noah", 3, "09:03"))
    queue.enqueue(Patient("P3", "Liam", 2, "09:05"))
    queue.enqueue(Patient("P4", "Elena", 1, "09:08"))

    assert queue.peek().patient_id == "P1"
    treated_ids = [queue.dequeue().patient_id for _ in range(4)]
    assert treated_ids == ["P1", "P2", "P3", "P4"]


def test_08_priority_update_low_to_critical() -> None:
    """8. Updating Low -> Critical updates metadata without reordering FIFO queue."""
    queue = SimpleQueue()
    queue.enqueue(Patient("P1", "Maya", 4, "09:00"))
    queue.enqueue(Patient("P2", "Noah", 2, "09:02"))
    queue.enqueue(Patient("P3", "Liam", 4, "09:04"))

    updated = queue.update_priority("P3", 1)

    assert updated.priority == 1
    assert [p.patient_id for p in queue.display_queue()] == ["P1", "P2", "P3"]


def test_09_priority_update_critical_to_low() -> None:
    """9. Updating Critical -> Low updates metadata without moving patient back in FIFO."""
    queue = SimpleQueue()
    queue.enqueue(Patient("P1", "Elena", 1, "09:00"))
    queue.enqueue(Patient("P2", "Noah", 2, "09:02"))
    queue.enqueue(Patient("P3", "Liam", 3, "09:04"))

    updated = queue.update_priority("P1", 4)

    assert updated.priority == 4
    assert [p.patient_id for p in queue.display_queue()] == ["P1", "P2", "P3"]


def test_10_treatment_after_priority_update() -> None:
    """10. Treating patients after priority update still follows FIFO order."""
    queue = SimpleQueue()
    queue.enqueue(Patient("P1", "Maya", 4, "09:00"))
    queue.enqueue(Patient("P2", "Noah", 3, "09:02"))
    queue.enqueue(Patient("P3", "Elena", 4, "09:04"))

    queue.update_priority("P3", 1)
    first = queue.dequeue()
    second = queue.dequeue()
    third = queue.dequeue()

    assert [first.patient_id, second.patient_id, third.patient_id] == ["P1", "P2", "P3"]
    assert third.priority == 1
    with pytest.raises(PatientNotFoundError):
        queue.update_priority("P3", 2)


def test_11_duplicate_patient_id_handling() -> None:
    """11. Duplicate active patient IDs are rejected; ID can be reused after treatment."""
    queue = SimpleQueue()
    queue.enqueue(Patient("P1", "Alice", 2, "09:00"))

    with pytest.raises(ValueError, match="already in the queue"):
        queue.enqueue(Patient("P1", "Alice Duplicate", 1, "09:01"))

    queue.dequeue()
    queue.enqueue(Patient("P1", "Alice Return", 3, "10:00"))
    assert queue.size() == 1


def test_12_invalid_priority_input() -> None:
    """12. Out-of-range and non-integer priorities raise ValueError / TypeError."""
    queue = SimpleQueue()
    queue.enqueue(Patient("P1", "Alice", 2, "09:00"))

    for bad_value in (0, 5, -2):
        with pytest.raises(ValueError):
            Patient("P2", "Bob", bad_value, "09:01")
        with pytest.raises(ValueError):
            queue.update_priority("P1", bad_value)

    for bad_type in ("1", 1.5, True, None):
        with pytest.raises(TypeError):
            Patient("P2", "Bob", bad_type, "09:01")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            queue.update_priority("P1", bad_type)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        queue.enqueue("not-a-patient")  # type: ignore[arg-type]


def test_13_large_number_of_patients() -> None:
    """13. 1,000 patients enqueue and dequeue in exact FIFO order without data loss."""
    queue = SimpleQueue()
    total = 1000

    for i in range(total):
        priority = (i % 4) + 1
        queue.enqueue(Patient(f"P-{i:04d}", f"Patient {i}", priority, i))

    assert queue.size() == total
    treated_ids = [queue.dequeue().patient_id for _ in range(total)]

    assert treated_ids == [f"P-{i:04d}" for i in range(total)]
    assert queue.is_empty() is True


def test_14_all_patients_treated_and_queue_becomes_empty() -> None:
    """14. After treating all patients, queue reports empty and rejects further dequeues."""
    queue = SimpleQueue()
    for i in range(1, 5):
        queue.enqueue(Patient(f"P{i}", f"Name {i}", i, f"09:0{i}"))

    while not queue.is_empty():
        queue.dequeue()

    assert queue.is_empty() is True
    assert queue.size() == 0
    assert queue.display_queue() == []
    with pytest.raises(EmptyQueueError):
        queue.dequeue()
    with pytest.raises(EmptyQueueError):
        queue.peek()


def test_15_fifo_ordering_for_equal_priorities() -> None:
    """15. Patients sharing identical priority and timestamp follow arrival sequence."""
    queue = SimpleQueue()
    queue.enqueue(Patient("P1", "First", 2, "10:00"))
    queue.enqueue(Patient("P2", "Second", 2, "10:00"))
    queue.enqueue(Patient("P3", "Third", 2, "10:00"))

    treated_ids = [queue.dequeue().patient_id for _ in range(3)]
    assert treated_ids == ["P1", "P2", "P3"]
