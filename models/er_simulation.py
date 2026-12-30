"""Realistic Emergency Room simulation engine for comparing queue algorithms.

Defines a 16-patient emergency room scenario and runs the exact same sequence
of events (empty-queue checks, arrivals, urgent arrivals, priority updates, and
treatments) independently through:
    1. Simple Queue (FIFO)
    2. Sorted-List Priority Queue
    3. Heap-Based Priority Queue

Captures the waiting queue snapshot after every operation so the dashboard and
tests can inspect step-by-step behavior and compare FIFO vs. priority triage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from algorithms import (
    EmptyQueueError,
    HeapPriorityQueue,
    PatientNotFoundError,
    SimpleQueue,
    SortedPriorityQueue,
)
from models.patient import PRIORITY_LABELS, Patient


ALGORITHM_ORDER: tuple[str, ...] = (
    "Simple Queue (FIFO)",
    "Sorted-List Priority Queue",
    "Heap-Based Priority Queue",
)


@dataclass(frozen=True)
class SimulationStep:
    """Single scripted event in the realistic ER simulation."""

    step_number: int
    action: str  # "empty_check", "arrive", "urgent_arrive", "update_priority", "treat"
    description: str
    patient_id: str | None = None
    name: str | None = None
    priority: int | None = None
    arrival_time: str | None = None
    arrival_sequence: int | None = None
    new_priority: int | None = None


def build_realistic_er_scenario() -> tuple[list[dict[str, Any]], list[SimulationStep]]:
    """Build a 16-patient ER arrival dataset and 37-step operational script.

    Includes:
        - Empty-queue safety check before any arrivals.
        - Low-priority patients arriving before Critical patients.
        - Multiple patients sharing identical priorities (1, 2, 3, and 4).
        - Interleaved arrival orders and urgent mid-shift Critical arrivals.
        - Priority escalations and downgrades while patients are waiting.
        - Post-drain empty-queue check after all 16 patients are treated.
    """
    patient_records: list[dict[str, Any]] = [
        {"patient_id": "ER-201", "name": "Maya Lin (Minor Sprain)", "priority": 4, "arrival_time": "08:00", "arrival_sequence": 1, "note": "Low priority arrives first"},
        {"patient_id": "ER-202", "name": "Noah Brooks (Moderate Fever)", "priority": 3, "arrival_time": "08:03", "arrival_sequence": 2, "note": "Medium priority"},
        {"patient_id": "ER-203", "name": "Liam Carter (Mild Dizziness)", "priority": 4, "arrival_time": "08:05", "arrival_sequence": 3, "note": "Later escalates Low -> Critical"},
        {"patient_id": "ER-204", "name": "Arjun Patel (Chest Pressure)", "priority": 2, "arrival_time": "08:07", "arrival_sequence": 4, "note": "First High priority"},
        {"patient_id": "ER-205", "name": "Elena Rostova (Cardiac Arrest)", "priority": 1, "arrival_time": "08:09", "arrival_sequence": 5, "note": "Urgent Critical after Low patients"},
        {"patient_id": "ER-206", "name": "Ava Fernandez (Asthma Flare)", "priority": 3, "arrival_time": "08:11", "arrival_sequence": 6, "note": "Later escalates Medium -> High"},
        {"patient_id": "ER-207", "name": "Lucas Moreau (Deep Laceration)", "priority": 2, "arrival_time": "08:13", "arrival_sequence": 7, "note": "Equal High priority (after ER-204)"},
        {"patient_id": "ER-208", "name": "Sophia Kim (Severe Trauma)", "priority": 1, "arrival_time": "08:16", "arrival_sequence": 8, "note": "Urgent Critical arrival"},
        {"patient_id": "ER-209", "name": "Ethan Wright (Sore Throat)", "priority": 4, "arrival_time": "08:19", "arrival_sequence": 9, "note": "Equal Low priority"},
        {"patient_id": "ER-210", "name": "Zara Ali (Migraine)", "priority": 3, "arrival_time": "08:21", "arrival_sequence": 10, "note": "Equal Medium priority"},
        {"patient_id": "ER-211", "name": "Omar Hassan (High BP Spike)", "priority": 2, "arrival_time": "08:24", "arrival_sequence": 11, "note": "Later stabilizes High -> Low"},
        {"patient_id": "ER-212", "name": "Chloe Bennett (Anaphylaxis)", "priority": 1, "arrival_time": "08:26", "arrival_sequence": 12, "note": "Urgent Critical arrival"},
        {"patient_id": "ER-213", "name": "Daniel Cho (Skin Rash)", "priority": 4, "arrival_time": "08:29", "arrival_sequence": 13, "note": "Equal Low priority"},
        {"patient_id": "ER-214", "name": "Priya Nair (Suspected Fracture)", "priority": 2, "arrival_time": "08:32", "arrival_sequence": 14, "note": "Equal High priority"},
        {"patient_id": "ER-215", "name": "Marcus Vance (Stroke Symptoms)", "priority": 1, "arrival_time": "08:35", "arrival_sequence": 15, "note": "Urgent Critical arrival"},
        {"patient_id": "ER-216", "name": "Hannah Weber (Ear Infection)", "priority": 3, "arrival_time": "08:38", "arrival_sequence": 16, "note": "Final arrival (Medium)"},
    ]

    steps: list[SimulationStep] = []
    step_num = 1

    def add_step(
        action: str,
        description: str,
        record: dict[str, Any] | None = None,
        patient_id: str | None = None,
        new_priority: int | None = None,
    ) -> None:
        nonlocal step_num
        if record is not None:
            steps.append(
                SimulationStep(
                    step_number=step_num,
                    action=action,
                    description=description,
                    patient_id=record["patient_id"],
                    name=record["name"],
                    priority=record["priority"],
                    arrival_time=record["arrival_time"],
                    arrival_sequence=record["arrival_sequence"],
                )
            )
        else:
            steps.append(
                SimulationStep(
                    step_number=step_num,
                    action=action,
                    description=description,
                    patient_id=patient_id,
                    new_priority=new_priority,
                )
            )
        step_num += 1

    # 1. Initial empty queue check
    add_step("empty_check", "Check empty ER queue before shift starts (safe EmptyQueueError handling).")

    # 2. First wave of 6 arrivals (Low & Medium before High & Critical)
    for idx in range(6):
        rec = patient_records[idx]
        act = "urgent_arrive" if rec["priority"] == 1 else "arrive"
        add_step(
            act,
            f"Patient {rec['patient_id']} ({rec['name']}) arrives with Priority {rec['priority']} ({PRIORITY_LABELS[rec['priority']]}).",
            record=rec,
        )

    # 3. Priority escalation while ALL 6 patients are waiting in all 3 queues
    add_step(
        "update_priority",
        "ER-203 (Liam Carter, Seq #3) deteriorates: priority escalated from 4 (Low) to 1 (Critical).",
        patient_id="ER-203",
        new_priority=1,
    )

    # 4. Treat 2 patients
    add_step("treat", "Doctor treats next selected patient (#1).")
    add_step("treat", "Doctor treats next selected patient (#2).")

    # 5. Second wave: arrivals ER-207 .. ER-211 + urgent arrival ER-208
    for idx in range(6, 11):
        rec = patient_records[idx]
        act = "urgent_arrive" if rec["priority"] == 1 else "arrive"
        add_step(
            act,
            f"Patient {rec['patient_id']} ({rec['name']}) arrives with Priority {rec['priority']} ({PRIORITY_LABELS[rec['priority']]}).",
            record=rec,
        )

    # 6. Escalate ER-206 (Medium -> High) and stabilize ER-211 (High -> Low)
    add_step(
        "update_priority",
        "ER-206 (Ava Fernandez, Seq #6) worsens: priority updated from 3 (Medium) to 2 (High).",
        patient_id="ER-206",
        new_priority=2,
    )
    add_step(
        "update_priority",
        "ER-211 (Omar Hassan, Seq #11) stabilizes: priority downgraded from 2 (High) to 4 (Low).",
        patient_id="ER-211",
        new_priority=4,
    )

    # 7. Treat 2 more patients
    add_step("treat", "Doctor treats next selected patient (#3).")
    add_step("treat", "Doctor treats next selected patient (#4).")

    # 8. Third wave: arrivals ER-212 .. ER-216 (including urgent Critical ER-212 & ER-215)
    for idx in range(11, 16):
        rec = patient_records[idx]
        act = "urgent_arrive" if rec["priority"] == 1 else "arrive"
        add_step(
            act,
            f"Patient {rec['patient_id']} ({rec['name']}) arrives with Priority {rec['priority']} ({PRIORITY_LABELS[rec['priority']]}).",
            record=rec,
        )

    # 9. Treat remaining 12 patients until all 16 are treated
    for treat_idx in range(5, 17):
        add_step("treat", f"Doctor treats next selected patient (#{treat_idx}).")

    # 10. Post-drain empty queue check
    add_step("empty_check", "Final check after all patients are treated (verifies empty queue handling).")

    return patient_records, steps


def _format_waiting_snapshot(queue_obj: Any) -> str:
    """Format a compact snapshot of the waiting queue after an operation."""
    waiting = queue_obj.display_queue()
    if not waiting:
        return "[Empty]"
    return " -> ".join(f"{p.patient_id}(P{p.priority})" for p in waiting)


def run_realistic_er_simulation() -> dict[str, Any]:
    """Execute the identical 16-patient ER simulation across all three algorithms.

    Returns:
        Dictionary containing:
            - arrival_sequence: list of patient arrival dicts
            - step_logs: list of per-operation dicts with queue snapshots per algorithm
            - treatment_sequences: dict mapping algorithm name -> ordered list of treated dicts
            - comparison_summary: dict highlighting FIFO vs. priority-based differences
            - explanations: dict explaining why each algorithm produced its result
    """
    patient_records, steps = build_realistic_er_scenario()

    queues: dict[str, Any] = {
        "Simple Queue (FIFO)": SimpleQueue(),
        "Sorted-List Priority Queue": SortedPriorityQueue(),
        "Heap-Based Priority Queue": HeapPriorityQueue(),
    }
    treatment_sequences: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ALGORITHM_ORDER
    }
    step_logs: list[dict[str, Any]] = []

    for step in steps:
        outcomes: dict[str, str] = {}
        snapshots: dict[str, str] = {}

        for algo_name in ALGORITHM_ORDER:
            q = queues[algo_name]

            if step.action == "empty_check":
                try:
                    q.dequeue()
                    outcomes[algo_name] = "Unexpectedly dequeued"
                except EmptyQueueError:
                    outcomes[algo_name] = "Handled EmptyQueueError safely"

            elif step.action in ("arrive", "urgent_arrive"):
                patient = Patient(
                    patient_id=step.patient_id,  # type: ignore[arg-type]
                    name=step.name,              # type: ignore[arg-type]
                    priority=step.priority,      # type: ignore[arg-type]
                    arrival_time=step.arrival_time,  # type: ignore[arg-type]
                    arrival_sequence=step.arrival_sequence,
                )
                q.enqueue(patient)
                outcomes[algo_name] = f"Enqueued {patient.patient_id} (P{patient.priority})"

            elif step.action == "update_priority":
                try:
                    updated = q.update_priority(
                        step.patient_id,  # type: ignore[arg-type]
                        step.new_priority,  # type: ignore[arg-type]
                    )
                    outcomes[algo_name] = (
                        f"Updated {updated.patient_id} -> P{updated.priority}"
                    )
                except PatientNotFoundError:
                    outcomes[algo_name] = (
                        f"Skipped ({step.patient_id} already treated)"
                    )

            elif step.action == "treat":
                try:
                    treated = q.dequeue()
                    treatment_sequences[algo_name].append(
                        {
                            "Treat Order": len(treatment_sequences[algo_name]) + 1,
                            "Patient ID": treated.patient_id,
                            "Name": treated.name,
                            "Final Priority": f"{treated.priority} - {treated.priority_label}",
                            "Priority Value": treated.priority,
                            "Arrival Time": treated.arrival_time,
                            "Arrival Seq": treated.arrival_sequence,
                        }
                    )
                    outcomes[algo_name] = (
                        f"Treated {treated.patient_id} (P{treated.priority})"
                    )
                except EmptyQueueError:
                    outcomes[algo_name] = "EmptyQueueError"

            snapshots[algo_name] = _format_waiting_snapshot(q)

        step_logs.append(
            {
                "Step": step.step_number,
                "Action": step.action,
                "Description": step.description,
                "Outcomes": outcomes,
                "Waiting Queues": snapshots,
            }
        )

    # Analyze differences between FIFO and Priority-Based treatment
    fifo_ids = [row["Patient ID"] for row in treatment_sequences["Simple Queue (FIFO)"]]
    sorted_ids = [
        row["Patient ID"] for row in treatment_sequences["Sorted-List Priority Queue"]
    ]
    heap_ids = [
        row["Patient ID"] for row in treatment_sequences["Heap-Based Priority Queue"]
    ]

    fifo_critical_positions = [
        row["Treat Order"]
        for row in treatment_sequences["Simple Queue (FIFO)"]
        if row["Priority Value"] == 1
    ]
    pq_critical_positions = [
        row["Treat Order"]
        for row in treatment_sequences["Heap-Based Priority Queue"]
        if row["Priority Value"] == 1
    ]

    avg_fifo_crit = sum(fifo_critical_positions) / len(fifo_critical_positions)
    avg_pq_crit = sum(pq_critical_positions) / len(pq_critical_positions)

    # First critical arrival (ER-205) wait comparison
    er205_fifo_rank = fifo_ids.index("ER-205") + 1
    er205_pq_rank = heap_ids.index("ER-205") + 1

    comparison_summary = {
        "total_patients": len(patient_records),
        "total_steps": len(steps),
        "sorted_and_heap_identical": sorted_ids == heap_ids,
        "fifo_matches_priority": fifo_ids == heap_ids,
        "fifo_avg_critical_rank": round(avg_fifo_crit, 2),
        "pq_avg_critical_rank": round(avg_pq_crit, 2),
        "er205_fifo_rank": er205_fifo_rank,
        "er205_pq_rank": er205_pq_rank,
        "metrics": {
            algo: {
                "comparisons": queues[algo].comparisons,
                "shifts_or_swaps": queues[algo].shifts_or_swaps,
            }
            for algo in ALGORITHM_ORDER
        },
        "highlights": [
            (
                f"Both Sorted-List PQ and Heap PQ produced the exact same treatment "
                f"order across all {len(patient_records)} patients: {sorted_ids == heap_ids}."
            ),
            (
                f"Average treatment position for Critical (P1) patients was "
                f"#{round(avg_pq_crit, 2)} in Priority Queues vs. #{round(avg_fifo_crit, 2)} in FIFO."
            ),
            (
                f"Urgent arrival ER-205 (Cardiac Arrest, P1) arrived after 4 non-critical "
                f"patients: treated #{er205_pq_rank} in Priority Queues vs. #{er205_fifo_rank} in FIFO."
            ),
            (
                "When ER-203 deteriorated from Low (P4) to Critical (P1) at Step 8, "
                "both Priority Queues promoted ER-203 ahead of ER-204 (P2) and ER-205 (P1, Seq #5) "
                "because ER-203's original arrival sequence (#3) was earlier; FIFO ignored the urgency change."
            ),
        ],
    }

    explanations = {
        "Simple Queue (FIFO)": (
            "Simple Queue uses strict First-In, First-Out ordering via `collections.deque`. "
            "It enqueues and dequeues in O(1) time without inspecting `priority`. As a result, "
            "early Low-priority arrivals (ER-201, ER-202, ER-203) are treated before Cardiac Arrest "
            "patient ER-205, and priority escalations do not move patients forward."
        ),
        "Sorted-List Priority Queue": (
            "Sorted-List Priority Queue keeps a Python `list` sorted by `(priority, arrival_sequence)`. "
            "Every insertion and priority update shifts elements manually in O(n) time, and `dequeue()` "
            "pops index 0 in O(n) time. Critical patients (P1) immediately jump ahead of P2-P4 patients, "
            "while equal-priority patients preserve original FIFO `arrival_sequence`."
        ),
        "Heap-Based Priority Queue": (
            "Heap-Based Priority Queue stores `(priority, arrival_sequence, patient_id)` tuples in a "
            "`heapq` min-heap and uses lazy invalidation on `update_priority`. It achieves O(log h) "
            "enqueue, update, and amortized dequeue while guaranteeing the exact same clinical "
            "treatment order and FIFO tie-breaking as the Sorted-List Priority Queue."
        ),
    }

    return {
        "arrival_sequence": patient_records,
        "step_logs": step_logs,
        "treatment_sequences": treatment_sequences,
        "comparison_summary": comparison_summary,
        "explanations": explanations,
    }
