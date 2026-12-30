"""Streamlit dashboard for the Emergency Room Patient Queue DSA II case study.

Compares three independent data structures on identical patient input data:
    1. Simple Queue (FIFO)
    2. Sorted-List Priority Queue
    3. Heap-Based Priority Queue

All algorithm logic resides in `algorithms/` and `models/`; this module handles
presentation, user interaction, simulation state, and live comparison charts.
"""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from algorithms import (
    EmptyQueueError,
    HeapPriorityQueue,
    PatientNotFoundError,
    SimpleQueue,
    SortedPriorityQueue,
)
from benchmarking.benchmark import OBSERVED_VS_THEORETICAL_EXPLANATION, run_benchmarks
from benchmarking.visualization import (
    plot_dequeue_comparison,
    plot_enqueue_comparison,
    plot_overall_comparison,
)
from models.er_simulation import run_realistic_er_simulation
from models.patient import PRIORITY_LABELS, Patient

# ---------------------------------------------------------------------------
# Constants & Styling Configuration
# ---------------------------------------------------------------------------

ALGORITHM_NAMES: tuple[str, ...] = (
    "Simple Queue (FIFO)",
    "Sorted-List Priority Queue",
    "Heap-Based Priority Queue",
)

PRIORITY_OPTIONS: dict[str, int] = {
    "1 - Critical": 1,
    "2 - High": 2,
    "3 - Medium": 3,
    "4 - Low": 4,
}

COMPLEXITY_ROWS: list[dict[str, str]] = [
    {
        "Algorithm": "Simple Queue (FIFO)",
        "Backing Structure": "collections.deque",
        "Enqueue": "O(1)",
        "Dequeue": "O(1)",
        "Peek": "O(1)",
        "Update Priority": "O(n) (no reorder)",
        "Space": "O(n)",
        "Triage Aware": "No (strict arrival order)",
    },
    {
        "Algorithm": "Sorted-List Priority Queue",
        "Backing Structure": "Sorted Python list",
        "Enqueue": "O(n)",
        "Dequeue": "O(n)",
        "Peek": "O(1)",
        "Update Priority": "O(n)",
        "Space": "O(n)",
        "Triage Aware": "Yes (Priority + FIFO ties)",
    },
    {
        "Algorithm": "Heap-Based Priority Queue",
        "Backing Structure": "heapq Min-Heap + dict",
        "Enqueue": "O(log h)",
        "Dequeue": "O(log h) amortized",
        "Peek": "O(1) / O(log h) amort.",
        "Update Priority": "O(log h) (lazy invalidation)",
        "Space": "O(n + u)",
        "Triage Aware": "Yes (Priority + FIFO ties)",
    },
]

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    header[data-testid="stHeader"] {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp li, .stApp label,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stCaptionContainer"] p,
    [data-testid="stMarkdownContainer"] p {
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #F4F8FD;
        border-right: 1px solid #DBEAFE;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #0F172A;
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #0F4C81;
    }
    /* Crisp light-mode inputs and dropdowns */
    .stTextInput input,
    .stNumberInput input,
    .stTextArea textarea,
    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
    }
    /* Primary and secondary buttons with guaranteed contrast */
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        border-radius: 8px;
        font-weight: 600;
    }
    button[data-testid="stBaseButton-primary"],
    button[data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: #2563EB !important;
        border: 1px solid #1D4ED8 !important;
        color: #FFFFFF !important;
    }
    button[data-testid="stBaseButton-primary"] p,
    button[data-testid="stBaseButton-primaryFormSubmit"] p {
        color: #FFFFFF !important;
    }
    button[data-testid="stBaseButton-secondary"],
    button[data-testid="stBaseButton-secondaryFormSubmit"] {
        background-color: #FFFFFF !important;
        border: 1px solid #93C5FD !important;
        color: #0F4C81 !important;
    }
    button[data-testid="stBaseButton-secondary"] p,
    button[data-testid="stBaseButton-secondaryFormSubmit"] p {
        color: #0F4C81 !important;
    }
    .hospital-banner {
        background: linear-gradient(135deg, #0F4C81 0%, #1D4ED8 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 12px rgba(29, 78, 216, 0.12);
    }
    .hospital-banner h1 {
        color: #FFFFFF !important;
        font-size: 1.65rem;
        margin: 0 0 0.25rem 0;
    }
    .hospital-banner p {
        color: #DBEAFE !important;
        margin: 0;
        font-size: 0.95rem;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-top: 4px solid #2563EB;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 6px rgba(15, 76, 129, 0.05);
        margin-bottom: 0.75rem;
    }
    .kpi-card.critical {
        border-top-color: #DC2626;
        background-color: #FFFBFB;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #475569;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F4C81;
        margin-top: 0.2rem;
    }
    .kpi-card.critical .kpi-value {
        color: #B91C1C;
    }
    .section-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 1rem;
        color: #0F172A;
    }
    .section-card p, .section-card strong, .section-card div {
        color: #0F172A;
    }
    .critical-pill {
        display: inline-block;
        background-color: #FEE2E2;
        color: #B91C1C;
        border: 1px solid #FCA5A5;
        font-weight: 700;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.8rem;
    }
</style>
"""


# ---------------------------------------------------------------------------
# Queue Factory & Session State Helpers
# ---------------------------------------------------------------------------

def _create_queue_instances() -> dict[str, Any]:
    """Instantiate independent queue objects for all three algorithms."""
    return {
        "Simple Queue (FIFO)": SimpleQueue(),
        "Sorted-List Priority Queue": SortedPriorityQueue(),
        "Heap-Based Priority Queue": HeapPriorityQueue(),
    }


def _init_session_state() -> None:
    """Initialize Streamlit session state cleanly on first load."""
    if "queues" not in st.session_state:
        Patient.reset_sequence_counter()
        st.session_state.queues = _create_queue_instances()
        st.session_state.treatment_histories = {name: [] for name in ALGORITHM_NAMES}
        st.session_state.active_algorithm = "Heap-Based Priority Queue"
        st.session_state.arrival_events = []  # Shared patient arrival records
        st.session_state.update_events = []   # Shared priority change records
        st.session_state.next_sequence = 1
        st.session_state.next_patient_num = 101
        st.session_state.confirm_reset = False
        st.session_state.status_message = None


def _reset_simulation() -> None:
    """Clear all queues, logs, and counters for a fresh simulation."""
    Patient.reset_sequence_counter()
    st.session_state.queues = _create_queue_instances()
    st.session_state.treatment_histories = {name: [] for name in ALGORITHM_NAMES}
    st.session_state.arrival_events = []
    st.session_state.update_events = []
    st.session_state.next_sequence = 1
    st.session_state.next_patient_num = 101
    st.session_state.confirm_reset = False
    st.session_state.status_message = ("info", "Simulation reset. All queues are now empty.")


def _enqueue_patient_across_all(
    patient_id: str,
    name: str,
    priority: int,
    arrival_time: str | None = None,
) -> tuple[bool, str]:
    """Add an independent Patient copy with identical input data to all 3 queues."""
    clean_id = patient_id.strip()
    clean_name = name.strip()
    timestamp = arrival_time or datetime.now().strftime("%H:%M:%S")
    sequence = st.session_state.next_sequence

    # Prevent duplicate IDs across active queues or previously submitted arrivals.
    existing_ids = {event["patient_id"] for event in st.session_state.arrival_events}
    if clean_id in existing_ids:
        return False, f"Patient ID '{clean_id}' already exists in this simulation."

    # Validate before mutating any queue state.
    try:
        copies = {
            algo_name: Patient(
                patient_id=clean_id,
                name=clean_name,
                priority=priority,
                arrival_time=timestamp,
                arrival_sequence=sequence,
            )
            for algo_name in ALGORITHM_NAMES
        }
    except (TypeError, ValueError) as exc:
        return False, str(exc)

    for algo_name, queue_obj in st.session_state.queues.items():
        queue_obj.enqueue(copies[algo_name])

    st.session_state.arrival_events.append(
        {
            "patient_id": clean_id,
            "name": clean_name,
            "priority": priority,
            "arrival_time": timestamp,
            "arrival_sequence": sequence,
        }
    )
    st.session_state.next_sequence += 1
    st.session_state.next_patient_num += 1
    return True, (
        f"Added {clean_name} ({clean_id}) with priority {priority} "
        f"({PRIORITY_LABELS[priority]}) to all three independent queues."
    )


def _load_sample_patients() -> int:
    """Load a realistic set of ER triage cases demonstrating priority vs FIFO."""
    samples = [
        ("Routine Sprain - Maya Lin", 4),
        ("Chest Discomfort - Arjun Patel", 2),
        ("Mild Fever - Noah Brooks", 3),
        ("Cardiac Arrest - Elena Rostova", 1),
        ("Fractured Wrist - Liam Carter", 2),
        ("Severe Trauma - Sophia Kim", 1),
    ]
    added_count = 0
    base_time = datetime.now()
    for offset, (sample_name, sample_prio) in enumerate(samples):
        pid = f"P-{st.session_state.next_patient_num}"
        arrival_str = base_time.strftime("%H:%M:") + f"{(base_time.second + offset) % 60:02d}"
        ok, _ = _enqueue_patient_across_all(pid, sample_name, sample_prio, arrival_str)
        if ok:
            added_count += 1
    return added_count


def _replay_comparison_on_shared_data() -> dict[str, dict[str, Any]]:
    """Run all 3 algorithms from scratch on identical recorded patient input data."""
    arrivals = st.session_state.arrival_events
    updates = st.session_state.update_events
    results: dict[str, dict[str, Any]] = {}

    for algo_name, factory in (
        ("Simple Queue (FIFO)", SimpleQueue),
        ("Sorted-List Priority Queue", SortedPriorityQueue),
        ("Heap-Based Priority Queue", HeapPriorityQueue),
    ):
        queue = factory()

        t_enq_start = time.perf_counter()
        for event in arrivals:
            patient = Patient(
                patient_id=event["patient_id"],
                name=event["name"],
                priority=event["priority"],
                arrival_time=event["arrival_time"],
                arrival_sequence=event["arrival_sequence"],
            )
            queue.enqueue(patient)
        t_enq_end = time.perf_counter()

        t_upd_start = time.perf_counter()
        for upd in updates:
            try:
                queue.update_priority(upd["patient_id"], upd["new_priority"])
            except PatientNotFoundError:
                pass
        t_upd_end = time.perf_counter()

        peek_patient = None
        t_peek_start = time.perf_counter()
        if not queue.is_empty():
            peek_patient = queue.peek()
        t_peek_end = time.perf_counter()

        treatment_order: list[str] = []
        t_deq_start = time.perf_counter()
        while not queue.is_empty():
            treated = queue.dequeue()
            treatment_order.append(
                f"{treated.patient_id} ({treated.name} - P{treated.priority})"
            )
        t_deq_end = time.perf_counter()

        results[algo_name] = {
            "enqueue_ms": (t_enq_end - t_enq_start) * 1000.0,
            "update_ms": (t_upd_end - t_upd_start) * 1000.0,
            "peek_ms": (t_peek_end - t_peek_start) * 1000.0,
            "dequeue_ms": (t_deq_end - t_deq_start) * 1000.0,
            "total_ms": (
                (t_enq_end - t_enq_start)
                + (t_upd_end - t_upd_start)
                + (t_deq_end - t_deq_start)
            ) * 1000.0,
            "comparisons": queue.comparisons,
            "shifts_or_swaps": queue.shifts_or_swaps,
            "first_selected": str(peek_patient) if peek_patient else "None (Empty)",
            "treatment_order": treatment_order,
        }

    return results


# ---------------------------------------------------------------------------
# UI Rendering Helpers
# ---------------------------------------------------------------------------

def _highlight_critical_rows(row: pd.Series) -> list[str]:
    """Highlight Critical (Priority 1) patient rows in the waiting queue table."""
    if str(row.get("Priority", "")).startswith("1"):
        return [
            "background-color: #FEE2E2; color: #991B1B; font-weight: 700;"
            for _ in row
        ]
    return ["" for _ in row]


def _render_overview_section(active_algo: str) -> None:
    """Section 1: Overview KPI cards and live queue status."""
    st.subheader("1. Overview")
    active_queue = st.session_state.queues[active_algo]
    waiting_patients = active_queue.display_queue()
    treated_list = st.session_state.treatment_histories[active_algo]

    total_patients = len(st.session_state.arrival_events)
    waiting_count = active_queue.size()
    treated_count = len(treated_list)
    critical_count = sum(1 for p in waiting_patients if p.priority == 1)

    if active_queue.is_empty():
        queue_status = "Empty"
    elif critical_count > 0:
        queue_status = f"Critical Alert ({critical_count})"
    elif waiting_count >= 5:
        queue_status = "High Load"
    else:
        queue_status = "Normal"

    cols = st.columns(5)
    cards = [
        ("Total Patients", str(total_patients), False),
        ("Waiting Patients", str(waiting_count), False),
        ("Patients Treated", str(treated_count), False),
        ("Critical Patients", str(critical_count), critical_count > 0),
        ("Queue Status", queue_status, critical_count > 0),
    ]
    for col, (label, value, is_critical) in zip(cols, cards):
        card_cls = "kpi-card critical" if is_critical else "kpi-card"
        with col:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_add_patient_section() -> None:
    """Section 2: Add Patient intake form."""
    st.subheader("2. Add Patient")
    default_id = f"P-{st.session_state.next_patient_num}"

    with st.form("add_patient_form", clear_on_submit=True):
        col1, col2, col3 = st.columns([1.2, 2.0, 1.4])
        with col1:
            patient_id = st.text_input(
                "Patient ID",
                value=default_id,
                placeholder="e.g., P-101",
            )
        with col2:
            patient_name = st.text_input(
                "Patient Name",
                placeholder="Enter full name",
            )
        with col3:
            priority_label = st.selectbox(
                "Priority",
                options=list(PRIORITY_OPTIONS.keys()),
                index=2,
            )

        btn_col1, btn_col2 = st.columns([1, 1.5])
        with btn_col1:
            submitted = st.form_submit_button(
                "Add Patient", type="primary", width="stretch"
            )
        with btn_col2:
            load_samples = st.form_submit_button(
                "Load Sample ER Wave", width="stretch"
            )

    if submitted:
        ok, msg = _enqueue_patient_across_all(
            patient_id=patient_id,
            name=patient_name,
            priority=PRIORITY_OPTIONS[priority_label],
        )
        st.session_state.status_message = ("success" if ok else "error", msg)
        st.rerun()

    if load_samples:
        count = _load_sample_patients()
        st.session_state.status_message = (
            "success",
            f"Loaded {count} sample ER patients across all three independent queues.",
        )
        st.rerun()


def _render_patient_queue_section(active_algo: str) -> None:
    """Section 3: Waiting patients table with Critical highlighting."""
    st.subheader(f"3. Patient Queue — {active_algo}")
    active_queue = st.session_state.queues[active_algo]
    waiting = active_queue.display_queue()

    if not waiting:
        st.info("The waiting queue is currently empty. Add a patient to begin triage.")
        return

    critical_waiting = [p for p in waiting if p.priority == 1]
    if critical_waiting:
        critical_names = ", ".join(f"{p.name} ({p.patient_id})" for p in critical_waiting)
        st.warning(f"Critical Priority Alert: {critical_names}")

    rows = [
        {
            "Position": idx,
            "Patient ID": patient.patient_id,
            "Name": patient.name,
            "Priority": f"{patient.priority} - {patient.priority_label}",
            "Arrival Time": patient.arrival_time,
            "Sequence #": patient.arrival_sequence,
        }
        for idx, patient in enumerate(waiting, start=1)
    ]
    df = pd.DataFrame(rows)
    styled_df = df.style.apply(_highlight_critical_rows, axis=1)
    st.dataframe(styled_df, width="stretch", hide_index=True)


def _render_treat_patient_section(active_algo: str) -> None:
    """Section 4: Peek next patient, treat button, and treatment history."""
    st.subheader("4. Treat Next Patient")
    active_queue = st.session_state.queues[active_algo]
    history = st.session_state.treatment_histories[active_algo]

    left_col, right_col = st.columns([1.15, 1.85])

    with left_col:
        if active_queue.is_empty():
            st.markdown(
                """
                <div class="section-card">
                    <strong>Next Selected Patient:</strong><br/>
                    No patients currently waiting.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button("Treat Next Patient", disabled=True, width="stretch")
        else:
            next_patient = active_queue.peek()
            badge_html = (
                '<span class="critical-pill">CRITICAL</span>'
                if next_patient.priority == 1
                else f"<strong>P{next_patient.priority} ({next_patient.priority_label})</strong>"
            )
            st.markdown(
                f"""
                <div class="section-card">
                    <div style="font-size:0.82rem;color:#475569;">Selected by {active_algo}</div>
                    <div style="font-size:1.15rem;font-weight:700;color:#0F4C81;margin:0.25rem 0;">
                        {next_patient.name} ({next_patient.patient_id})
                    </div>
                    <div>Priority: {badge_html} &nbsp;|&nbsp; Arrived: {next_patient.arrival_time}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("Treat Next Patient", type="primary", width="stretch"):
                try:
                    treated = active_queue.dequeue()
                    history.append(
                        {
                            "Order": len(history) + 1,
                            "Patient ID": treated.patient_id,
                            "Name": treated.name,
                            "Priority": f"{treated.priority} - {treated.priority_label}",
                            "Arrival Time": treated.arrival_time,
                            "Treated At": datetime.now().strftime("%H:%M:%S"),
                            "Algorithm": active_algo,
                        }
                    )
                    st.session_state.status_message = (
                        "success",
                        f"Treated {treated.name} ({treated.patient_id}) using {active_algo}.",
                    )
                except EmptyQueueError as exc:
                    st.session_state.status_message = ("warning", str(exc))
                st.rerun()

    with right_col:
        st.markdown(f"**Treatment History ({active_algo})**")
        if not history:
            st.info("No patients have been treated under this algorithm yet.")
        else:
            hist_df = pd.DataFrame(history)
            st.dataframe(hist_df, width="stretch", hide_index=True)


def _render_priority_update_section(active_algo: str) -> None:
    """Section 6: Search patient by ID and update priority / queue position."""
    st.subheader("6. Priority Update")
    active_queue = st.session_state.queues[active_algo]
    waiting = active_queue.display_queue()

    if not waiting:
        st.info("No waiting patients available for priority updates.")
        return

    waiting_map = {p.patient_id: p for p in waiting}

    with st.form("priority_update_form"):
        col1, col2, col3 = st.columns([1.4, 1.4, 1.2])
        with col1:
            search_id = st.text_input(
                "Search Patient ID",
                placeholder="Type ID (e.g., P-101) or pick at right",
            )
        with col2:
            selected_from_list = st.selectbox(
                "Or Select Waiting Patient",
                options=[f"{p.patient_id} — {p.name} (P{p.priority})" for p in waiting],
            )
        with col3:
            new_prio_label = st.selectbox(
                "New Priority",
                options=list(PRIORITY_OPTIONS.keys()),
                index=0,
            )

        sync_all = st.checkbox(
            "Apply update to all three independent queues (recommended for fair comparison)",
            value=True,
        )
        update_clicked = st.form_submit_button("Update Priority", type="primary")

    if update_clicked:
        target_id = search_id.strip() if search_id.strip() else selected_from_list.split(" — ")[0]
        new_priority = PRIORITY_OPTIONS[new_prio_label]

        if target_id not in waiting_map:
            st.session_state.status_message = (
                "error",
                f"Patient '{target_id}' is not currently waiting in {active_algo}.",
            )
            st.rerun()

        old_pos = [p.patient_id for p in waiting].index(target_id) + 1
        targets = (
            list(st.session_state.queues.items())
            if sync_all
            else [(active_algo, active_queue)]
        )

        updated_queues: list[str] = []
        for q_name, q_obj in targets:
            try:
                q_obj.update_priority(target_id, new_priority)
                updated_queues.append(q_name)
            except PatientNotFoundError:
                # Patient may already have been treated in another independent queue.
                pass

        if sync_all:
            st.session_state.update_events.append(
                {"patient_id": target_id, "new_priority": new_priority}
            )

        new_waiting = active_queue.display_queue()
        new_pos = [p.patient_id for p in new_waiting].index(target_id) + 1
        st.session_state.status_message = (
            "success",
            f"Updated {target_id} to {new_prio_label}. "
            f"Position in {active_algo}: #{old_pos} -> #{new_pos}.",
        )
        st.rerun()


def _render_comparison_section() -> None:
    """Section 7: Complexity table, identical-input replay comparison, and charts."""
    st.subheader("7. Algorithm Comparison")

    st.markdown("**Theoretical Time & Space Complexity**")
    st.dataframe(pd.DataFrame(COMPLEXITY_ROWS), width="stretch", hide_index=True)

    arrivals = st.session_state.arrival_events
    if not arrivals:
        st.info(
            "Add patients (or click 'Load Sample ER Wave' in Section 2) to compare "
            "all three algorithms on your live patient input data."
        )
    else:
        st.markdown(
            f"**Live Dataset Comparison ({len(arrivals)} shared patient arrival(s), "
            f"{len(st.session_state.update_events)} priority update(s))**"
        )
        replay = _replay_comparison_on_shared_data()

        perf_rows = [
            {
                "Algorithm": algo,
                "First Selected (Peek)": data["first_selected"],
                "Enqueue (ms)": round(data["enqueue_ms"], 4),
                "Dequeue (ms)": round(data["dequeue_ms"], 4),
                "Peek (ms)": round(data["peek_ms"], 5),
                "Total (ms)": round(data["total_ms"], 4),
                "Comparisons": data["comparisons"],
                "Shifts / Swaps": data["shifts_or_swaps"],
            }
            for algo, data in replay.items()
        ]
        st.dataframe(pd.DataFrame(perf_rows), width="stretch", hide_index=True)

        # Side-by-side treatment order table on identical input data
        max_len = max(len(d["treatment_order"]) for d in replay.values())
        order_rows = []
        for idx in range(max_len):
            row = {"Treat #": idx + 1}
            for algo in ALGORITHM_NAMES:
                seq = replay[algo]["treatment_order"]
                row[algo] = seq[idx] if idx < len(seq) else "-"
            order_rows.append(row)
        st.markdown("**Treatment Order Comparison (Identical Patient Input)**")
        st.dataframe(pd.DataFrame(order_rows), width="stretch", hide_index=True)

        # Bar chart of live dataset performance
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), facecolor="white")
        short_names = ["Simple\n(FIFO)", "Sorted-List\nPQ", "Heap\nPQ"]
        totals = [replay[a]["total_ms"] for a in ALGORITHM_NAMES]
        ops = [replay[a]["comparisons"] + replay[a]["shifts_or_swaps"] for a in ALGORITHM_NAMES]
        colors = ["#93C5FD", "#3B82F6", "#1D4ED8"]

        ax1.bar(short_names, totals, color=colors, edgecolor="#0F4C81")
        ax1.set_title("Total Execution Time (ms)", color="#0F4C81", fontweight="bold")
        ax1.set_ylabel("Milliseconds")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.set_facecolor("white")

        ax2.bar(short_names, ops, color=colors, edgecolor="#0F4C81")
        ax2.set_title("Tracked Comparisons + Shifts/Swaps", color="#0F4C81", fontweight="bold")
        ax2.set_ylabel("Operations")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.set_facecolor("white")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Scaling Performance Benchmark (Synthetic ER Load)**")
    max_n = st.select_slider(
        "Maximum Patient Batch Size (N)",
        options=[500, 1000, 5000, 10000],
        value=1000,
    )
    if st.button("Run Scaling Benchmark", type="secondary"):
        sizes = [s for s in (100, 500, 1000, 5000, 10000) if s <= max_n]
        bench_rows = run_benchmarks(sizes=sizes, repetitions=3)
        bench_df = pd.DataFrame(bench_rows)
        st.dataframe(bench_df, width="stretch", hide_index=True)

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig_enq = plot_enqueue_comparison(bench_rows)
            st.pyplot(fig_enq)
            plt.close(fig_enq)
        with col_g2:
            fig_deq = plot_dequeue_comparison(bench_rows)
            st.pyplot(fig_deq)
            plt.close(fig_deq)

        fig_all = plot_overall_comparison(bench_rows)
        st.pyplot(fig_all)
        plt.close(fig_all)

        st.info(OBSERVED_VS_THEORETICAL_EXPLANATION)


def _render_er_simulation_section() -> None:
    """Realistic 16-patient ER simulation comparing all 3 algorithms step-by-step."""
    st.subheader("Realistic Hospital ER Simulation (16 Patients)")
    st.caption(
        "Runs the exact same 37-step emergency room event sequence (empty checks, "
        "arrivals, urgent critical preemptions, equal-priority ties, and priority "
        "updates) independently through all three algorithms."
    )

    sim = run_realistic_er_simulation()
    summary = sim["comparison_summary"]

    # 1. Patient Arrival Sequence
    st.markdown("#### 1. Patient Arrival Sequence (16 Sample Patients)")
    arrival_rows = [
        {
            "Seq #": rec["arrival_sequence"],
            "Patient ID": rec["patient_id"],
            "Name & Condition": rec["name"],
            "Initial Priority": f"{rec['priority']} - {PRIORITY_LABELS[rec['priority']]}",
            "Arrival Time": rec["arrival_time"],
            "Scenario Note": rec["note"],
        }
        for rec in sim["arrival_sequence"]
    ]
    arrival_df = pd.DataFrame(arrival_rows)
    st.dataframe(
        arrival_df.style.apply(
            lambda row: [
                "background-color: #FEE2E2; color: #991B1B; font-weight: 700;"
                for _ in row
            ]
            if str(row.get("Initial Priority", "")).startswith("1")
            else ["" for _ in row],
            axis=1,
        ),
        width="stretch",
        hide_index=True,
    )

    # 2. Treatment Sequence for Each Algorithm
    st.markdown("#### 2. Treatment Sequence Comparison")
    treat_rows = []
    for idx in range(summary["total_patients"]):
        row: dict[str, Any] = {"Treat #": idx + 1}
        for algo in ALGORITHM_NAMES:
            entry = sim["treatment_sequences"][algo][idx]
            row[algo] = (
                f"{entry['Patient ID']} — {entry['Name']} "
                f"(P{entry['Priority Value']}, Seq #{entry['Arrival Seq']})"
            )
        treat_rows.append(row)
    st.dataframe(pd.DataFrame(treat_rows), width="stretch", hide_index=True)

    # 3. Waiting Queue After Each Operation
    st.markdown("#### 3. Waiting Queue After Each Operation")
    step_logs = sim["step_logs"]
    selected_step_num = st.slider(
        "Inspect Operation Step",
        min_value=1,
        max_value=len(step_logs),
        value=8,
        help="Step 8 demonstrates ER-203 escalating from Low (P4) to Critical (P1) while waiting.",
    )
    current_step = step_logs[selected_step_num - 1]
    st.markdown(
        f"""
        <div class="section-card">
            <strong>Step {current_step['Step']} ({current_step['Action']}):</strong>
            {current_step['Description']}
        </div>
        """,
        unsafe_allow_html=True,
    )
    step_cols = st.columns(3)
    for col, algo in zip(step_cols, ALGORITHM_NAMES):
        with col:
            st.markdown(f"**{algo}**")
            st.caption(f"Outcome: {current_step['Outcomes'][algo]}")
            st.code(current_step["Waiting Queues"][algo], language=None)

    with st.expander("View Complete 37-Step Waiting Queue Trace"):
        trace_rows = [
            {
                "Step": log["Step"],
                "Action": log["Action"],
                "Event": log["Description"],
                "FIFO Queue": log["Waiting Queues"]["Simple Queue (FIFO)"],
                "Sorted-List PQ": log["Waiting Queues"]["Sorted-List Priority Queue"],
                "Heap PQ": log["Waiting Queues"]["Heap-Based Priority Queue"],
            }
            for log in step_logs
        ]
        st.dataframe(pd.DataFrame(trace_rows), width="stretch", hide_index=True)

    # 4. Differences Between FIFO and Priority-Based Treatment
    st.markdown("#### 4. Differences Between FIFO and Priority-Based Treatment")
    diff_cols = st.columns(4)
    diff_cards = [
        ("Sorted == Heap Parity", "Yes (100% Match)" if summary["sorted_and_heap_identical"] else "Mismatch", False),
        ("Avg Critical Rank (PQ)", f"#{summary['pq_avg_critical_rank']}", False),
        ("Avg Critical Rank (FIFO)", f"#{summary['fifo_avg_critical_rank']}", True),
        ("Cardiac Arrest ER-205 Rank", f"PQ #{summary['er205_pq_rank']} vs FIFO #{summary['er205_fifo_rank']}", True),
    ]
    for col, (label, val, is_warn) in zip(diff_cols, diff_cards):
        cls = "kpi-card critical" if is_warn else "kpi-card"
        with col:
            st.markdown(
                f"""
                <div class="{cls}">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value" style="font-size:1.25rem;">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    for bullet in summary["highlights"]:
        st.markdown(f"- {bullet}")

    # 5. Explanation of Why Each Algorithm Produces Its Result
    st.markdown("#### 5. Why Each Algorithm Produces Its Result")
    exp_cols = st.columns(3)
    for col, algo in zip(exp_cols, ALGORITHM_NAMES):
        with col:
            m = summary["metrics"][algo]
            st.markdown(
                f"""
                <div class="section-card">
                    <strong>{algo}</strong><br/>
                    <span style="font-size:0.85rem;color:#475569;">
                        Comparisons: {m['comparisons']} | Shifts/Swaps: {m['shifts_or_swaps']}
                    </span>
                    <p style="margin-top:0.5rem;margin-bottom:0;font-size:0.9rem;">
                        {sim['explanations'][algo]}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Sidebar & Main Entry Point
# ---------------------------------------------------------------------------

def _render_sidebar() -> str:
    """Render sidebar navigation, Algorithm Selection (5), and Reset Simulation (8)."""
    with st.sidebar:
        st.markdown("## 🏥 ER Queue Console")
        st.caption("DSA II Case Study — Queues & Priority Queues")

        nav_page = st.radio(
            "Navigation",
            options=[
                "Full Dashboard",
                "Overview & Queue",
                "Add & Update Patient",
                "Treat Next Patient",
                "ER Simulation (16 Patients)",
                "Algorithm Comparison",
            ],
            index=0,
        )

        st.divider()
        st.markdown("### 5. Algorithm Selection")
        selected_algo = st.radio(
            "Active Triage Algorithm",
            options=list(ALGORITHM_NAMES),
            index=list(ALGORITHM_NAMES).index(st.session_state.active_algorithm),
        )
        st.session_state.active_algorithm = selected_algo

        st.caption(
            f"Waiting in **{selected_algo}**: "
            f"**{st.session_state.queues[selected_algo].size()}** | "
            f"Treated: **{len(st.session_state.treatment_histories[selected_algo])}**"
        )

        st.divider()
        st.markdown("### 8. Reset Simulation")
        if not st.session_state.confirm_reset:
            if st.button("Reset Simulation", width="stretch"):
                st.session_state.confirm_reset = True
                st.rerun()
        else:
            st.warning("Are you sure you want to clear all queues and history?")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Confirm Reset", type="primary", width="stretch"):
                    _reset_simulation()
                    st.rerun()
            with c2:
                if st.button("Cancel", width="stretch"):
                    st.session_state.confirm_reset = False
                    st.rerun()

    return nav_page


def main() -> None:
    """Configure page layout and render the Emergency Room Patient Queue dashboard."""
    st.set_page_config(
        page_title="Emergency Room Patient Queue",
        page_icon="🏥",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    nav_page = _render_sidebar()
    active_algo = st.session_state.active_algorithm

    st.markdown(
        f"""
        <div class="hospital-banner">
            <h1>Emergency Room Patient Queue Management</h1>
            <p>Active Algorithm: <strong>{active_algo}</strong> &nbsp;|&nbsp;
               Priority Scale: 1 = Critical, 2 = High, 3 = Medium, 4 = Low</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.status_message:
        level, text = st.session_state.status_message
        getattr(st, level)(text)
        st.session_state.status_message = None

    if nav_page == "Full Dashboard":
        _render_overview_section(active_algo)
        st.divider()
        _render_add_patient_section()
        st.divider()
        _render_patient_queue_section(active_algo)
        st.divider()
        _render_treat_patient_section(active_algo)
        st.divider()
        _render_priority_update_section(active_algo)
        st.divider()
        _render_er_simulation_section()
        st.divider()
        _render_comparison_section()
    elif nav_page == "Overview & Queue":
        _render_overview_section(active_algo)
        st.divider()
        _render_patient_queue_section(active_algo)
    elif nav_page == "Add & Update Patient":
        _render_add_patient_section()
        st.divider()
        _render_priority_update_section(active_algo)
    elif nav_page == "Treat Next Patient":
        _render_overview_section(active_algo)
        st.divider()
        _render_treat_patient_section(active_algo)
    elif nav_page == "ER Simulation (16 Patients)":
        _render_er_simulation_section()
    elif nav_page == "Algorithm Comparison":
        _render_comparison_section()


if __name__ == "__main__":
    main()
