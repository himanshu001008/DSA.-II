"""Comprehensive pytest suite for HeapPriorityQueue (heapq + lazy invalidation)."""

from __future__ import annotations

import random

import pytest

from algorithms.heap_priority_queue import HeapPriorityQueue
from algorithms.simple_queue import EmptyQueueError, PatientNotFoundError
from algorithms.sorted_priority_queue import SortedPriorityQueue
from models.patient import Patient


@pytest.fixture(autouse=True)
def _reset_patient_sequence() -> None:
    """Ensure deterministic arrival_sequence numbers in every test."""
    Patient.reset_sequence_counter(1)


def test_01_normal_patient_arrival() -> None:
    """1. Normal patient arrival adds the patient and updates size/peek."""
    queue = HeapPriorityQueue()
    p1 = Patient("P1", "Alice", 3, "09:00")

    queue.enqueue(p1)

    assert queue.is_empty() is False
    assert queue.size() == 1
    assert queue.peek().patient_id == "P1"
    assert [p.patient_id for p in queue.display_queue()] == ["P1"]


def test_02_single_patient_treatment() -> None:
    """2. Single patient treatment dequeues that patient and empties the heap."""
    queue = HeapPriorityQueue()
    queue.enqueue(Patient("P1", "Alice", 2, "09:05"))

    treated = queue.dequeue()

    assert treated.patient_id == "P1"
    assert queue.is_empty() is True
    assert queue.size() == 0
    assert queue.display_queue() == []


def test_03_empty_queue_dequeue() -> None:
    """3. Dequeuing from an empty HeapPriorityQueue raises EmptyQueueError."""
    queue = HeapPriorityQueue()

    with pytest.raises(EmptyQueueError):
        queue.dequeue()


def test_04_empty_queue_peek() -> None:
    """4. Peeking an empty HeapPriorityQueue raises EmptyQueueError."""
    queue = HeapPriorityQueue()

    with pytest.raises(EmptyQueueError):
        queue.peek()


def test_05_multiple_patients_different_priorities() -> None:
    """5. Smaller priority numbers (1=Critical) are always treated before larger ones."""
    queue = HeapPriorityQueue()
    queue.enqueue(Patient("P1", "Low", 4, "09:00"))
    queue.enqueue(Patient("P2", "Medium", 3, "09:02"))
    queue.enqueue(Patient("P3", "High", 2, "09:04"))
    queue.enqueue(Patient("P4", "Critical", 1, "09:06"))

    treated_ids = [queue.dequeue().patient_id for _ in range(4)]

    # Expected: P4 (1), P3 (2), P2 (3), P1 (4)
    assert treated_ids == ["P4", "P3", "P2", "P1"]


def test_06_multiple_patients_equal_priorities() -> None:
    """6. Equal priorities are treated in arrival order."""
    queue = HeapPriorityQueue()
    for idx in range(1, 5):
        queue.enqueue(Patient(f"P{idx}", f"Patient {idx}", 2, f"09:0{idx}"))

    treated_ids = [queue.dequeue().patient_id for _ in range(4)]

    assert treated_ids == ["P1", "P2", "P3", "P4"]


def test_07_critical_patient_arriving_last() -> None:
    """7. Critical patient arriving last preempts all waiting lower-priority patients."""
    queue = HeapPriorityQueue()
    queue.enqueue(Patient("P1", "Maya", 4, "09:00"))
    queue.enqueue(Patient("P2", "Noah", 3, "09:03"))
    queue.enqueue(Patient("P3", "Liam", 2, "09:05"))
    queue.enqueue(Patient("P4", "Elena", 1, "09:08"))

    assert queue.peek().patient_id == "P4"
    treated_ids = [queue.dequeue().patient_id for _ in range(4)]
    assert treated_ids == ["P4", "P3", "P2", "P1"]


def test_08_priority_update_low_to_critical() -> None:
    """8. Escalating Low -> Critical moves patient to front while keeping sequence order."""
    queue = HeapPriorityQueue()
    queue.enqueue(Patient("P1", "Maya (Seq1)", 4, "09:00"))
    queue.enqueue(Patient("P2", "Noah (Seq2)", 2, "09:02"))
    queue.enqueue(Patient("P3", "Elena (Seq3)", 1, "09:04"))

    queue.update_priority("P1", 1)

    assert queue.size() == 3
    assert queue.peek().patient_id == "P1"
    assert [p.patient_id for p in queue.display_queue()] == ["P1", "P3", "P2"]


def test_09_priority_update_critical_to_low() -> None:
    """9. Downgrading Critical -> Low moves patient behind higher-priority patients."""
    queue = HeapPriorityQueue()
    queue.enqueue(Patient("P1", "Elena (Seq1)", 1, "09:00"))
    queue.enqueue(Patient("P2", "Noah (Seq2)", 2, "09:02"))
    queue.enqueue(Patient("P3", "Liam (Seq3)", 3, "09:04"))
    queue.enqueue(Patient("P4", "Maya (Seq4)", 4, "09:06"))

    queue.update_priority("P1", 4)

    assert queue.size() == 4
    assert queue.peek().patient_id == "P2"
    assert [p.patient_id for p in queue.display_queue()] == ["P2", "P3", "P1", "P4"]


def test_10_treatment_after_priority_update() -> None:
    """10. Repeated priority updates never cause a patient to be treated twice."""
    queue = HeapPriorityQueue()
    queue.enqueue(Patient("P1", "Maya", 4, "09:00"))
    queue.enqueue(Patient("P2", "Noah", 2, "09:02"))
    queue.enqueue(Patient("P3", "Liam", 3, "09:04"))

    # Bounce P1 priority 4 -> 1 -> 4 to generate multiple stale heap entries.
    queue.update_priority("P1", 1)
    assert queue.peek().patient_id == "P1"
    queue.update_priority("P1", 4)
    queue.update_priority("P3", 1)

    treated = [queue.dequeue().patient_id for _ in range(3)]

    assert treated == ["P3", "P2", "P1"]
    assert queue.is_empty() is True
    with pytest.raises(PatientNotFoundError):
        queue.update_priority("P1", 2)


def test_11_duplicate_patient_id_handling() -> None:
    """11. Duplicate active patient IDs are rejected; ID can be reused after treatment."""
    queue = HeapPriorityQueue()
    queue.enqueue(Patient("P1", "Alice", 2, "09:00"))

    with pytest.raises(ValueError, match="already in the queue"):
        queue.enqueue(Patient("P1", "Alice Duplicate", 1, "09:01"))

    queue.dequeue()
    queue.enqueue(Patient("P1", "Alice Return", 1, "10:00"))
    assert queue.size() == 1


def test_12_invalid_priority_input() -> None:
    """12. Out-of-range and non-integer priorities raise ValueError / TypeError."""
    queue = HeapPriorityQueue()
    queue.enqueue(Patient("P1", "Alice", 2, "09:00"))

    for bad_value in (0, 5, -1):
        with pytest.raises(ValueError):
            Patient("P2", "Bob", bad_value, "09:01")
        with pytest.raises(ValueError):
            queue.update_priority("P1", bad_value)

    for bad_type in ("1", 2.5, False, None):
        with pytest.raises(TypeError):
            Patient("P2", "Bob", bad_type, "09:01")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            queue.update_priority("P1", bad_type)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        queue.enqueue("not-a-patient")  # type: ignore[arg-type]


def test_13_large_number_of_patients() -> None:
    """13. 1,000 patients + updates match SortedPriorityQueue exactly."""
    heap_q = HeapPriorityQueue()
    sorted_q = SortedPriorityQueue()
    rng = random.Random(999)
    total = 1000

    for i in range(total):
        prio = rng.randint(1, 4)
        seq = i + 1
        pid = f"P-{i:04d}"
        heap_q.enqueue(Patient(pid, f"Patient {i}", prio, i, arrival_sequence=seq))
        sorted_q.enqueue(Patient(pid, f"Patient {i}", prio, i, arrival_sequence=seq))

    # Apply 100 priority updates on both queues
    for i in range(0, total, 10):
        new_p = rng.randint(1, 4)
        heap_q.update_priority(f"P-{i:04d}", new_p)
        sorted_q.update_priority(f"P-{i:04d}", new_p)

    assert heap_q.size() == total
    heap_order = [heap_q.dequeue().patient_id for _ in range(total)]
    sorted_order = [sorted_q.dequeue().patient_id for _ in range(total)]

    assert heap_order == sorted_order
    assert heap_q.is_empty() is True


def test_14_all_patients_treated_and_queue_becomes_empty() -> None:
    """14. After treating all patients, heap is empty and rejects further dequeues."""
    queue = HeapPriorityQueue()
    for p_val, pid in [(4, "P1"), (1, "P2"), (3, "P3"), (2, "P4")]:
        queue.enqueue(Patient(pid, f"Name {pid}", p_val, "09:00"))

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
    """15. Equal-priority patients follow arrival sequence; heap stores tuples only."""
    queue = HeapPriorityQueue()
    queue.enqueue(Patient("P1", "Crit-1", 1, "10:00"))   # seq 1
    queue.enqueue(Patient("P2", "High-1", 2, "10:00"))   # seq 2
    queue.enqueue(Patient("P3", "Crit-2", 1, "10:00"))   # seq 3
    queue.enqueue(Patient("P4", "High-2", 2, "10:00"))   # seq 4
    queue.enqueue(Patient("P5", "Low-1", 4, "10:00"))    # seq 5
    queue.enqueue(Patient("P6", "Crit-3", 1, "10:00"))   # seq 6

    # Ensure no Patient object is stored inside the heap tuples.
    assert all(
        isinstance(item, tuple) and len(item) == 3 and isinstance(item[2], str)
        for item in queue._heap
    )

    treated_ids = [queue.dequeue().patient_id for _ in range(6)]
    assert treated_ids == ["P1", "P3", "P6", "P2", "P4", "P5"]
