"""Benchmarking engine for comparing the three ER patient queue implementations.

Measures average execution time (via `time.perf_counter()`) and tracked operation
counts across input sizes [100, 500, 1000, 5000, 10000] for:
    - Simple Queue (FIFO)
    - Sorted-List Priority Queue
    - Heap-Based Priority Queue

Operations benchmarked on equivalent pre-generated patient workloads:
    - Enqueue (N insertions)
    - Peek (N inspections on a queue of size N)
    - Dequeue (N removals until empty)

No Streamlit code is imported or executed here.
"""

from __future__ import annotations

import csv
from pathlib import Path
import random
import time
from typing import Any

from algorithms import HeapPriorityQueue, SimpleQueue, SortedPriorityQueue
from models.patient import Patient

DEFAULT_SIZES: tuple[int, ...] = (100, 500, 1000, 5000, 10000)
DEFAULT_REPETITIONS: int = 3

ALGORITHM_FACTORIES: dict[str, type[Any]] = {
    "Simple Queue (FIFO)": SimpleQueue,
    "Sorted-List Priority Queue": SortedPriorityQueue,
    "Heap-Based Priority Queue": HeapPriorityQueue,
}

THEORETICAL_COMPLEXITY: list[dict[str, str]] = [
    {
        "Algorithm": "Simple Queue (FIFO)",
        "Enqueue (1 op / N ops)": "O(1) / O(N)",
        "Peek (1 op / N ops)": "O(1) / O(N)",
        "Dequeue (1 op / N ops)": "O(1) / O(N)",
        "Space": "O(N)",
    },
    {
        "Algorithm": "Sorted-List Priority Queue",
        "Enqueue (1 op / N ops)": "O(N) / O(N^2)",
        "Peek (1 op / N ops)": "O(1) / O(N)",
        "Dequeue (1 op / N ops)": "O(N) / O(N^2)",
        "Space": "O(N)",
    },
    {
        "Algorithm": "Heap-Based Priority Queue",
        "Enqueue (1 op / N ops)": "O(log N) / O(N log N)",
        "Peek (1 op / N ops)": "O(1) / O(N)",
        "Dequeue (1 op / N ops)": "O(log N) / O(N log N)",
        "Space": "O(N)",
    },
]

OBSERVED_VS_THEORETICAL_EXPLANATION: str = (
    "Why observed timings can differ from textbook Big-O curves:\n"
    "1. C-level vs. Python-level execution: `collections.deque` (Simple Queue) and "
    "`heapq` (Heap PQ) execute their core loops in compiled C, whereas "
    "`SortedPriorityQueue.enqueue` runs manual element shifts in Python bytecode.\n"
    "2. C `memmove` in `list.pop(0)`: `SortedPriorityQueue.dequeue` uses Python's "
    "`list.pop(0)`, which shifts pointers via C `memmove`. For smaller N (100-1000), "
    "contiguous CPU-cache-friendly `memmove` can appear faster than O(log N) `heapq` "
    "calls before O(N^2) growth overtakes at large N.\n"
    "3. Constant factors & Python overhead: Function-call, tuple-allocation, and "
    "attribute-lookup overhead dominate at N=100, masking asymptotic log N vs. 1 differences.\n"
    "4. Garbage collection & OS scheduling: Background OS tasks and Python GC cycles "
    "introduce slight variance, which is why multiple repetitions are averaged."
)


def _generate_equivalent_payload(size: int, seed: int) -> list[tuple[str, str, int, int, int]]:
    """Create deterministic patient tuples shared across all three algorithms."""
    rng = random.Random(seed)
    return [
        (f"B-{idx:05d}", f"Patient {idx}", rng.randint(1, 4), idx, idx + 1)
        for idx in range(size)
    ]


def _build_patients(payload: list[tuple[str, str, int, int, int]]) -> list[Patient]:
    """Instantiate independent Patient objects outside timed sections."""
    return [
        Patient(
            patient_id=pid,
            name=name,
            priority=priority,
            arrival_time=arrival_time,
            arrival_sequence=seq,
        )
        for pid, name, priority, arrival_time, seq in payload
    ]


def run_benchmarks(
    sizes: tuple[int, ...] | list[int] = DEFAULT_SIZES,
    repetitions: int = DEFAULT_REPETITIONS,
    base_seed: int = 42,
) -> list[dict[str, Any]]:
    """Benchmark SimpleQueue, SortedPriorityQueue, and HeapPriorityQueue.

    Args:
        sizes: Sequence of patient counts to test.
        repetitions: Number of repeated trials averaged per (size, algorithm).
        base_seed: Seed for reproducible random priority workloads.

    Returns:
        List of result dictionaries sorted by size and algorithm.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1.")

    results: list[dict[str, Any]] = []

    for size in sizes:
        if size < 1:
            raise ValueError(f"Input size must be >= 1, got {size}.")

        # Accumulate measurements across repetitions for each algorithm.
        accum: dict[str, dict[str, float]] = {
            algo_name: {
                "enqueue_ms": 0.0,
                "peek_ms": 0.0,
                "dequeue_ms": 0.0,
                "total_ms": 0.0,
                "comparisons": 0.0,
                "shifts_or_swaps": 0.0,
            }
            for algo_name in ALGORITHM_FACTORIES
        }

        for rep in range(repetitions):
            payload = _generate_equivalent_payload(size, seed=base_seed + size + rep)

            for algo_name, factory in ALGORITHM_FACTORIES.items():
                queue = factory()
                patients = _build_patients(payload)

                # 1. Benchmark N Enqueue operations
                t0 = time.perf_counter()
                for patient in patients:
                    queue.enqueue(patient)
                t1 = time.perf_counter()

                # 2. Benchmark N Peek operations on queue of size N
                t2 = time.perf_counter()
                for _ in range(size):
                    queue.peek()
                t3 = time.perf_counter()

                # 3. Benchmark N Dequeue operations until empty
                t4 = time.perf_counter()
                while not queue.is_empty():
                    queue.dequeue()
                t5 = time.perf_counter()

                enq_ms = (t1 - t0) * 1000.0
                peek_ms = (t3 - t2) * 1000.0
                deq_ms = (t5 - t4) * 1000.0

                accum[algo_name]["enqueue_ms"] += enq_ms
                accum[algo_name]["peek_ms"] += peek_ms
                accum[algo_name]["dequeue_ms"] += deq_ms
                accum[algo_name]["total_ms"] += enq_ms + peek_ms + deq_ms
                accum[algo_name]["comparisons"] += queue.comparisons
                accum[algo_name]["shifts_or_swaps"] += queue.shifts_or_swaps

        for algo_name, totals in accum.items():
            avg_enq = totals["enqueue_ms"] / repetitions
            avg_peek = totals["peek_ms"] / repetitions
            avg_deq = totals["dequeue_ms"] / repetitions
            avg_total = totals["total_ms"] / repetitions
            results.append(
                {
                    "size": size,
                    "repetitions": repetitions,
                    "algorithm": algo_name,
                    "enqueue_ms": round(avg_enq, 4),
                    "peek_ms": round(avg_peek, 4),
                    "dequeue_ms": round(avg_deq, 4),
                    "total_ms": round(avg_total, 4),
                    "avg_enqueue_us": round((avg_enq * 1000.0) / size, 4),
                    "avg_peek_us": round((avg_peek * 1000.0) / size, 4),
                    "avg_dequeue_us": round((avg_deq * 1000.0) / size, 4),
                    "comparisons": int(round(totals["comparisons"] / repetitions)),
                    "shifts_or_swaps": int(round(totals["shifts_or_swaps"] / repetitions)),
                }
            )

    return results


def save_results_to_csv(
    results: list[dict[str, Any]],
    csv_path: str | Path = Path("reports/benchmark_results.csv"),
) -> Path:
    """Save benchmark result rows to a CSV file."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        raise ValueError("Cannot save empty benchmark results.")

    fieldnames = list(results[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    return path


def load_results_from_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Load previously saved benchmark rows from CSV with numeric types restored."""
    path = Path(csv_path)
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "size": int(row["size"]),
                    "repetitions": int(row["repetitions"]),
                    "algorithm": row["algorithm"],
                    "enqueue_ms": float(row["enqueue_ms"]),
                    "peek_ms": float(row["peek_ms"]),
                    "dequeue_ms": float(row["dequeue_ms"]),
                    "total_ms": float(row["total_ms"]),
                    "avg_enqueue_us": float(row["avg_enqueue_us"]),
                    "avg_peek_us": float(row["avg_peek_us"]),
                    "avg_dequeue_us": float(row["avg_dequeue_us"]),
                    "comparisons": int(row["comparisons"]),
                    "shifts_or_swaps": int(row["shifts_or_swaps"]),
                }
            )
    return rows


def format_results_table(results: list[dict[str, Any]]) -> str:
    """Format benchmark results into a readable console table."""
    header = (
        f"{'N':>6} | {'Algorithm':<26} | {'Enqueue(ms)':>11} | "
        f"{'Peek(ms)':>9} | {'Dequeue(ms)':>11} | {'Total(ms)':>10} | "
        f"{'Comparisons':>11} | {'Shifts/Swaps':>12}"
    )
    divider = "-" * len(header)
    lines = [header, divider]

    for row in results:
        lines.append(
            f"{row['size']:>6} | {row['algorithm']:<26} | "
            f"{row['enqueue_ms']:>11.4f} | {row['peek_ms']:>9.4f} | "
            f"{row['dequeue_ms']:>11.4f} | {row['total_ms']:>10.4f} | "
            f"{row['comparisons']:>11,d} | {row['shifts_or_swaps']:>12,d}"
        )
    return "\n".join(lines)


def format_theoretical_table() -> str:
    """Format theoretical time and space complexity summary."""
    header = (
        f"{'Algorithm':<26} | {'Enqueue (1/N)':<20} | "
        f"{'Peek (1/N)':<12} | {'Dequeue (1/N)':<20} | {'Space':<6}"
    )
    divider = "-" * len(header)
    lines = [header, divider]
    for row in THEORETICAL_COMPLEXITY:
        lines.append(
            f"{row['Algorithm']:<26} | {row['Enqueue (1 op / N ops)']:<20} | "
            f"{row['Peek (1 op / N ops)']:<12} | {row['Dequeue (1 op / N ops)']:<20} | "
            f"{row['Space']:<6}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print("Running ER Queue Benchmarks (N = 100, 500, 1000, 5000, 10000)...")
    benchmark_rows = run_benchmarks()
    saved_csv = save_results_to_csv(benchmark_rows)

    print("\n=== Theoretical Complexity Comparison ===")
    print(format_theoretical_table())

    print("\n=== Observed Benchmark Results (Averaged Across Repetitions) ===")
    print(format_results_table(benchmark_rows))
    print(f"\nSaved CSV results to: {saved_csv}")
    print(f"\n{OBSERVED_VS_THEORETICAL_EXPLANATION}")
