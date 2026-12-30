# Complexity Analysis & Technical Report: Emergency Room Patient Queue

**Course:** Data Structures and Algorithms II (B.Tech CSE — 2nd Year)  
**Project Title:** Emergency Room Patient Queue  
**Topic:** Queues and Priority Queues  

---

## 1. Problem Statement

In a hospital emergency room (ER), patients arrive continuously with vastly different medical needs. A patient experiencing cardiac arrest or severe trauma cannot wait behind patients with minor sprains or mild fevers just because they arrived later. If the ER relies on a standard First-In, First-Out (FIFO) queue, critical patients suffer dangerous delays. On the other hand, maintaining strict priority order can become slow if the underlying data structure performs excessive element shifting as the waiting room grows.

This case study models and compares three queue architectures—**Simple Queue (FIFO)**, **Sorted-List Priority Queue**, and **Heap-Based Priority Queue**—to evaluate both their **clinical triage correctness** and their **asymptotic and empirical performance**.

---

## 2. Project Objectives

1. Model ER patients cleanly with `patient_id`, `name`, `priority` (`1`–`4`), `arrival_time`, and a unique `arrival_sequence`.
2. Enforce medical urgency (`1 = Critical` is highest urgency; `4 = Low` is lowest) while preserving strict FIFO arrival order among patients with equal priority.
3. Implement and compare three modular queue implementations (`SimpleQueue`, `SortedPriorityQueue`, `HeapPriorityQueue`) behind a uniform set of operations (`enqueue`, `dequeue`, `peek`, `is_empty`, `size`, `display_queue`, `update_priority`).
4. Handle edge cases safely, including empty queues, duplicate patient IDs, invalid priorities, urgent late arrivals, and dynamic priority updates.
5. Verify correctness through an automated `pytest` suite (15 test scenarios × 3 implementations = 45 tests).
6. Benchmark runtime across input sizes `100` to `10,000`, visualize trends with Matplotlib, and build an interactive Streamlit ER dashboard.

---

## 3. Explanation of the Emergency Room Scenario

Every patient entering the ER is assigned a triage priority level from `1` to `4`:

| Priority Level | Label | Clinical Example |
| :---: | :--- | :--- |
| **1** | Critical | Cardiac arrest, severe trauma, anaphylaxis, stroke symptoms |
| **2** | High | Chest pressure, deep laceration, suspected fracture |
| **3** | Medium | Moderate fever, asthma flare, migraine |
| **4** | Low | Minor sprain, sore throat, skin rash |

### Core Triage Rules
- **Smaller priority value = higher urgency**: Priority `1` is treated before `2`, `3`, and `4`.
- **Fairness on ties**: When two or more patients share the same priority, the patient with the smaller `arrival_sequence` (who arrived earlier) is treated first.
- **Dynamic condition changes**: A waiting patient's condition may deteriorate (e.g., `4 -> 1`) or stabilize (`2 -> 4`), requiring `update_priority(patient_id, new_priority)` while preserving their original `arrival_sequence` for tie-breaking.

In our 16-patient ER simulation (`models/er_simulation.py`), `ER-201` (Minor Sprain, Priority `4`) and `ER-203` (Mild Dizziness, Priority `4`) arrive before `ER-205` (Cardiac Arrest, Priority `1`). Both Priority Queues treat `ER-205` at position **#2** (average Critical rank **#3.4**), whereas the Simple FIFO Queue delays `ER-205` until position **#5** (average Critical rank **#8.6**).

---

## 4. Data Structures Used

1. **Simple Queue (`algorithms/simple_queue.py`)**
   - Backed by Python's `collections.deque` (a doubly-linked block queue) and a `set` (`_active_ids`) for $O(1)$ duplicate-ID checks.
2. **Sorted-List Priority Queue (`algorithms/sorted_priority_queue.py`)**
   - Backed by a Python dynamic array (`list`) kept manually sorted in ascending order of `triage_key = (priority, arrival_sequence)`, plus `_active_ids` (`set`) for duplicate detection.
3. **Heap-Based Priority Queue (`algorithms/heap_priority_queue.py`)**
   - Backed by Python's `heapq` binary min-heap storing 3-tuples `(priority, arrival_sequence, patient_id)`, paired with a dictionary (`_active_patients: dict[str, Patient]`) for $O(1)$ patient lookup, duplicate checks, and **lazy invalidation** on priority updates.

---

## 5. Algorithm Working Principles

### 5.1 Simple Queue (FIFO)
- New patients are always appended to the rear of the `deque`.
- `dequeue()` always removes from the front (`popleft()`), completely ignoring `priority`.
- `update_priority()` scans the deque to update the `Patient.priority` attribute without changing the patient's queue position.

### 5.2 Sorted-List Priority Queue
- Maintains an invariant that `self._queue[0]` is always the most urgent patient (smallest `priority`, smallest `arrival_sequence` on ties).
- `enqueue()` appends the patient at the end and shifts any predecessors with a strictly larger `triage_key` one slot to the right (manual insertion-sort step), stopping at `<=` so equal priorities stay in FIFO order.
- `update_priority()` locates the patient via linear scan, updates `priority` (preserving `arrival_sequence`), and shifts the patient left (if priority became more urgent) or right (if less urgent).

### 5.3 Heap-Based Priority Queue (with Lazy Invalidation)
- Maintains the min-heap property on tuples `(priority, arrival_sequence, patient_id)`. Because `patient_id` is unique and compared as a string before any `Patient` object could be reached, `Patient` instances are never compared directly inside the heap.
- `update_priority()` updates `patient.priority` inside `_active_patients` and pushes a fresh tuple `(new_priority, arrival_sequence, patient_id)` onto the heap in $O(\log h)$ time rather than searching and re-heapifying the array.
- Before `peek()` or `dequeue()` returns a patient, `_discard_stale_top()` checks whether the root tuple's `patient_id` is still active and matches both its current `priority` and `arrival_sequence`. Outdated entries are popped and ignored, ensuring no patient is ever treated twice.

---

## 6. Pseudocode for All Three Algorithms

### 6.1 Simple Queue (FIFO)
```text
Enqueue(Q, patient):
    if patient.id in Q.active_ids: raise Error
    Q.deque.append_right(patient)
    Q.active_ids.add(patient.id)

Dequeue(Q):
    if Q.deque is empty: raise EmptyQueueError
    patient <- Q.deque.pop_left()
    Q.active_ids.remove(patient.id)
    return patient

Peek(Q):
    if Q.deque is empty: raise EmptyQueueError
    return Q.deque[0]
```

### 6.2 Sorted-List Priority Queue
```text
Enqueue(SL, patient):
    if patient.id in SL.active_ids: raise Error
    SL.list.append(patient)
    i <- length(SL.list) - 1
    while i > 0 and SL.list[i - 1].key > patient.key:
        SL.list[i] <- SL.list[i - 1]
        i <- i - 1
    SL.list[i] <- patient
    SL.active_ids.add(patient.id)

Dequeue(SL):
    if SL.list is empty: raise EmptyQueueError
    patient <- remove_first_or_tail(SL.list)   // O(1) if tail-sorted, O(n) at index 0
    SL.active_ids.remove(patient.id)
    return patient

Peek(SL):
    if SL.list is empty: raise EmptyQueueError
    return highest_priority_end(SL.list)
```

### 6.3 Heap-Based Priority Queue (Lazy Invalidation)
```text
DiscardStaleTop(H):
    while H.heap is not empty:
        (p, seq, pid) <- H.heap[0]
        active <- H.active_patients.get(pid)
        if active != null and active.priority == p and active.arrival_sequence == seq:
            return
        heap_pop(H.heap)

Enqueue(H, patient):
    if patient.id in H.active_patients: raise Error
    H.active_patients[patient.id] <- patient
    heap_push(H.heap, (patient.priority, patient.arrival_sequence, patient.patient_id))

Dequeue(H):
    if H.active_patients is empty: raise EmptyQueueError
    DiscardStaleTop(H)
    (_, _, pid) <- heap_pop(H.heap)
    return H.active_patients.pop(pid)

Peek(H):
    if H.active_patients is empty: raise EmptyQueueError
    DiscardStaleTop(H)
    (_, _, pid) <- H.heap[0]
    return H.active_patients[pid]

UpdatePriority(H, pid, new_priority):
    patient <- H.active_patients.get(pid)
    if patient == null: raise PatientNotFoundError
    patient.priority <- new_priority
    heap_push(H.heap, (new_priority, patient.arrival_sequence, pid))
```

---

## 7. Time Complexity

Assuming a `deque` for the Simple Queue, a sorted list (with tail removal) for the Sorted-List Priority Queue, and a binary heap for the Heap-Based Priority Queue:

| Operation | Simple Queue (FIFO) | Sorted-List Priority Queue | Heap-Based Priority Queue |
| :--- | :---: | :---: | :---: |
| **Enqueue** | $O(1)$ | $O(n)$ | $O(\log n)$ |
| **Dequeue** | $O(1)$ | $O(1)$ *(Note 1)* | $O(\log n)$ *(amortized with lazy invalidation)* |
| **Peek** | $O(1)$ | $O(1)$ | $O(1)$ *(amortized $O(\log n)$ if stale entries sit on top)* |
| **is_empty / size** | $O(1)$ | $O(1)$ | $O(1)$ |

> **Note 1 (Ascending vs. Descending Sorted List):** Storing a sorted list in *descending* urgency order puts the highest-priority patient at index `-1`, making `pop()` $O(1)$. In `algorithms/sorted_priority_queue.py`, we store the list in *ascending* order so index `0` is Priority `1` (matching `display_queue()` directly), which makes `pop(0)` $O(n)$ in theory—though CPython's C `memmove` keeps it fast up to medium $n$.

### Costs of Priority Updates and Display Operations
Priority updates and queue-display operations carry their own distinct costs:
- **Priority Update (`update_priority`)**:
  - **Simple Queue**: $O(n)$ linear scan to find the patient and update metadata (no reordering occurs).
  - **Sorted-List Priority Queue**: $O(n)$ to locate the patient and shift elements to their new sorted index.
  - **Heap-Based Priority Queue**: $O(\log h)$ (where $h = n + u$ is the total heap size including $u$ outdated entries from prior updates) because lazy invalidation does an $O(1)$ dictionary lookup and one $O(\log h)$ `heappush`.
- **Display Queue (`display_queue`)**:
  - **Simple Queue**: $O(n)$ to copy the deque into a display list.
  - **Sorted-List Priority Queue**: $O(n)$ to copy the already-sorted list.
  - **Heap-Based Priority Queue**: $O(n \log n)$ because a binary heap only guarantees partial (parent-child) ordering, so producing a fully sorted snapshot of all $n$ active patients without mutating `_heap` requires sorting `_active_patients.values()`.

---

## 8. Space Complexity

| Algorithm | Auxiliary Space | Explanation |
| :--- | :---: | :--- |
| **Simple Queue (FIFO)** | $O(n)$ | Stores $n$ `Patient` references in `deque` and $n$ IDs in `_active_ids`. |
| **Sorted-List Priority Queue** | $O(n)$ | Stores $n$ `Patient` references in a single Python `list` and $n$ IDs in `_active_ids`. |
| **Heap-Based Priority Queue** | $O(n + u)$ | Stores $n$ active patients in `_active_patients` plus $n + u$ tuples in `_heap`, where $u$ is the count of unpopped stale entries created by `update_priority`. When the queue drains to empty, `_heap.clear()` resets $u$ to `0`. |

---

## 9. Advantages and Disadvantages

### Simple Queue (FIFO)
- **Advantages:** Simplest to implement; $O(1)$ `enqueue`, `dequeue`, and `peek`; minimal memory and zero comparison/shifting overhead.
- **Disadvantages:** Completely unsuitable for medical triage because Critical patients wait behind earlier Low-priority arrivals; priority updates cannot change treatment order.

### Sorted-List Priority Queue
- **Advantages:** Enforces correct triage order and FIFO ties; waiting list is always sorted so `display_queue()` takes $O(n)$ and `peek()` takes $O(1)$.
- **Disadvantages:** $O(n)$ insertion (and $O(n)$ `update_priority`) causes $O(n^2)$ total runtime under large batch arrivals, making it slow at scale (`2,217.68 ms` to enqueue `10,000` patients).

### Heap-Based Priority Queue
- **Advantages:** Scales logarithmically ($O(\log n)$) for both `enqueue` and `dequeue`, and $O(\log h)$ for `update_priority` via lazy invalidation; handles `10,000` patients in `8.12 ms` total while delivering the exact same triage order as the Sorted-List PQ.
- **Disadvantages:** `display_queue()` requires $O(n \log n)$ sorting for full-queue UI rendering; lazy invalidation temporarily retains stale tuples in memory until they reach the heap root.

---

## 10. Test Case Descriptions

Automated tests are implemented using `pytest` in `tests/test_simple_queue.py`, `tests/test_sorted_priority_queue.py`, and `tests/test_heap_priority_queue.py` (15 test cases per algorithm, **45 total tests, all passing**):

1. **`test_01_normal_patient_arrival`**: Verifies `enqueue()` increases `size()` to `1`, sets `is_empty()` to `False`, and `peek()` returns the patient.
2. **`test_02_single_patient_treatment`**: Verifies `dequeue()` returns the single patient and leaves the queue empty.
3. **`test_03_empty_queue_dequeue`**: Verifies `dequeue()` on an empty queue raises `EmptyQueueError`.
4. **`test_04_empty_queue_peek`**: Verifies `peek()` on an empty queue raises `EmptyQueueError`.
5. **`test_05_multiple_patients_different_priorities`**: Verifies FIFO returns arrival order `[P1, P2, P3, P4]`, while both Priority Queues return `[P4, P3, P2, P1]`.
6. **`test_06_multiple_patients_equal_priorities`**: Verifies equal-priority patients are treated strictly in arrival order.
7. **`test_07_critical_patient_arriving_last`**: Verifies a `Critical (1)` patient arriving last immediately becomes `peek()` and is treated first in both Priority Queues (but waits last in FIFO).
8. **`test_08_priority_update_low_to_critical`**: Verifies escalating `Low -> Critical` moves the patient ahead of lower-urgency patients while respecting original `arrival_sequence` against other Critical patients.
9. **`test_09_priority_update_critical_to_low`**: Verifies downgrading `Critical -> Low` moves the patient behind Priority `2` and `3` patients.
10. **`test_10_treatment_after_priority_update`**: Verifies correct treatment order after updates (including bouncing `4 -> 1 -> 4` in `HeapPriorityQueue` so stale entries never cause duplicate treatment) and `PatientNotFoundError` after removal.
11. **`test_11_duplicate_patient_id_handling`**: Verifies duplicate active `patient_id` raises `ValueError`, and allows re-admission after `dequeue()`.
12. **`test_12_invalid_priority_input`**: Verifies `ValueError` for integers outside `1..4` and `TypeError` for non-integers (`str`, `float`, `bool`, `None`) or non-`Patient` enqueue inputs.
13. **`test_13_large_number_of_patients`**: Enqueues `1,000` patients with random priorities (plus `100` updates on the PQs) and verifies exact FIFO order for `SimpleQueue` and identical sorted `(priority, arrival_sequence)` order for `SortedPriorityQueue` and `HeapPriorityQueue`.
14. **`test_14_all_patients_treated_and_queue_becomes_empty`**: Drains all patients and confirms `is_empty() == True`, `size() == 0`, `display_queue() == []`, and `EmptyQueueError` on further calls.
15. **`test_15_fifo_ordering_for_equal_priorities`**: Tests interleaved arrivals with identical timestamps and verifies strict `arrival_sequence` tie-breaking (plus asserting `HeapPriorityQueue._heap` contains only `(int, int, str)` tuples).

---

## 11. Benchmarking Methodology

Benchmarks are implemented in `benchmarking/benchmark.py` and executed cleanly without any Streamlit rendering overhead:
- **Timer:** `time.perf_counter()` for high-resolution wall-clock timing.
- **Input Sizes:** $N \in \{100, 500, 1000, 5000, 10000\}$ patients.
- **Repetitions:** Each `(N, Algorithm)` pair was run across **3 repetitions** and averaged.
- **Workload Equivalence:** A deterministic seeded payload (`random.Random`) generated identical `(patient_id, name, priority, arrival_time, arrival_sequence)` tuples for all three algorithms. `Patient` objects were constructed **outside** the timed loops so object creation time did not bias queue measurements.
- **Operations Measured:** $N$ `enqueue` calls, $N$ `peek` calls on the full queue of size $N$, and $N$ `dequeue` calls until empty. Results were exported to `reports/benchmark_results.csv`.

---

## 12. Benchmark Results

Actual observed results from `python3 -m benchmarking.benchmark` (averaged over 3 repetitions):

| N | Algorithm | Enqueue (ms) | Peek (ms) | Dequeue (ms) | Total (ms) | Comparisons | Shifts / Swaps |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | Simple Queue (FIFO) | 0.0095 | 0.0058 | 0.0095 | 0.0248 | 0 | 0 |
| 100 | Sorted-List Priority Queue | 0.1905 | 0.0050 | 0.0140 | 0.2095 | 1,997 | 6,850 |
| 100 | Heap-Based Priority Queue | 0.0171 | 0.0148 | 0.0306 | 0.0625 | 200 | 200 |
| 500 | Simple Queue (FIFO) | 0.0359 | 0.0268 | 0.0459 | 0.1087 | 0 | 0 |
| 500 | Sorted-List Priority Queue | 4.3699 | 0.0250 | 0.0744 | 4.4692 | 45,672 | 169,924 |
| 500 | Heap-Based Priority Queue | 0.0744 | 0.0716 | 0.1686 | 0.3146 | 1,000 | 1,000 |
| 1,000 | Simple Queue (FIFO) | 0.0721 | 0.0535 | 0.0992 | 0.2248 | 0 | 0 |
| 1,000 | Sorted-List Priority Queue | 19.2892 | 0.0518 | 0.1821 | 19.5231 | 189,291 | 687,793 |
| 1,000 | Heap-Based Priority Queue | 0.1556 | 0.1470 | 0.3570 | 0.6596 | 2,000 | 2,000 |
| 5,000 | Simple Queue (FIFO) | 0.4102 | 0.2605 | 0.4906 | 1.1613 | 0 | 0 |
| 5,000 | Sorted-List Priority Queue | 540.4290 | 0.2799 | 1.7603 | 542.4692 | 4,719,705 | 17,212,207 |
| 5,000 | Heap-Based Priority Queue | 0.9664 | 0.7468 | 2.0728 | 3.7861 | 10,000 | 10,000 |
| 10,000 | Simple Queue (FIFO) | 0.7274 | 0.5639 | 1.0061 | 2.2974 | 0 | 0 |
| 10,000 | Sorted-List Priority Queue | 2217.6797 | 0.5658 | 5.5923 | 2223.8378 | 18,812,819 | 68,797,821 |
| 10,000 | Heap-Based Priority Queue | 1.8291 | 1.6142 | 4.6779 | 8.1211 | 20,000 | 20,000 |

### Why Observed Results Can Differ from Theoretical Complexity
1. **C Extensions vs. Python Bytecode:** `collections.deque` and `heapq` execute their core operations in compiled C, while `SortedPriorityQueue.enqueue` runs manual element shifts inside Python `while` loops. This widens the gap at $N = 10{,}000$ (`2,217.68 ms` vs. `1.83 ms` for Heap).
2. **C `memmove` in `list.pop(0)`:** `SortedPriorityQueue.dequeue` uses `list.pop(0)`, which shifts contiguous memory pointers in C `memmove`. Because of CPU cache locality and fast C memory copies, `SortedPriorityQueue.dequeue` actually beat `HeapPriorityQueue.dequeue` up to $N = 5{,}000$ (`1.76 ms` vs. `2.07 ms`) before the quadratic $O(N^2)$ curve overtook at $N = 10{,}000$ (`5.59 ms` vs. `4.68 ms`).
3. **Constant Overhead in `peek()`:** Although `peek()` is $O(1)$ for all three structures, `HeapPriorityQueue.peek()` validates `_discard_stale_top()` in Python (`1.61 ms` for `10,000` peeks vs. `0.56 ms` for direct indexing in Simple Queue and Sorted-List PQ).

---

## 13. Graph Interpretations

Generated via `python3 -m benchmarking.visualization`:

1. **Enqueue Time Comparison (`reports/enqueue_comparison.png`):**
   - `Sorted-List Priority Queue` rises steeply as a classic parabola ($O(N^2)$ total for $N$ insertions), climbing from `19.29 ms` at $N=1{,}000$ to `540.43 ms` at $N=5{,}000$ (a ~28× jump for 5× input) and `2,217.68 ms` at $N=10{,}000$ (~4.1× jump for 2× input).
   - Both `Simple Queue` (`0.73 ms` at $N=10{,}000$) and `Heap-Based Priority Queue` (`1.83 ms` at $N=10{,}000$) hug the horizontal axis nearly linearly ($O(N)$ vs. $O(N \log N)$).
2. **Dequeue Time Comparison (`reports/dequeue_comparison.png`):**
   - `Simple Queue` scales linearly and stays lowest (`1.01 ms` at $N=10{,}000$).
   - `Sorted-List Priority Queue` remains slightly faster than `Heap` up to $N=5{,}000$ due to C `memmove`, then curves upward past `Heap` at $N=10{,}000$ (`5.59 ms` vs. `4.68 ms`), clearly showing the crossover point where $O(N^2)$ beats $O(N \log N)$'s constant factor.
3. **Overall Performance Comparison (`reports/overall_performance_comparison.png`):**
   - The left line chart shows total time (`Enqueue + Peek + Dequeue`) dominated entirely by Sorted-List's $O(N^2)$ insertion cost (`2,223.84 ms` vs. `8.12 ms` for Heap and `2.30 ms` for Simple Queue at $N=10{,}000$).
   - The right bar breakdown at $N = 10{,}000$ highlights that **Heap-Based Priority Queue is ~274× faster overall than Sorted-List Priority Queue** while providing identical medical triage accuracy.

---

## 14. Edge Cases and Limitations

- **Empty Queue Handling:** Calling `dequeue()` or `peek()` on an empty queue raises `EmptyQueueError` safely; `display_queue()` returns `[]`.
- **Duplicate Patient IDs & Invalid Priorities:** Active duplicate IDs raise `ValueError`; invalid priority values (`<1` or `>4`) raise `ValueError`, and non-integer/boolean priorities raise `TypeError`.
- **Lazy Invalidation Memory Growth:** In `HeapPriorityQueue`, calling `update_priority()` repeatedly on the same waiting patients without draining the queue leaves stale tuples in `_heap` ($O(n + u)$ space) until those entries reach the root or the queue empties. For systems with millions of updates and few removals, periodic heap compaction (rebuilding via `heapq.heapify` when stale entries exceed `2n`) can bound space strictly to $O(n)$.
- **Starvation of Low-Priority Patients:** In a real ER with continuous Critical/High arrivals, Priority `4` (Low) patients could wait indefinitely in any strict priority queue. A production enhancement would apply *priority aging* (incrementing urgency after a maximum wait threshold).

---

## 15. Final Conclusion and Recommendation

1. **Simple Queue (FIFO)** is fastest in raw constant time ($O(1)$ per operation), **but clinically unsafe** for emergency rooms because it treats minor ailments before life-threatening emergencies.
2. **Sorted-List Priority Queue** produces correct triage and equal-priority FIFO ordering, **but degrades quadratically ($O(n)$ per insert/update)** as patient volume grows.
3. **Heap-Based Priority Queue (Min-Heap with Lazy Invalidation)** is the **recommended solution** for real-world hospital ER triage systems: it guarantees 100% accurate urgency prioritization and FIFO tie-breaking while scaling cleanly at $O(\log n)$ for arrivals, priority updates, and patient treatments.
