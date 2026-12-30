"""Matplotlib visualization module for Emergency Room Patient Queue benchmarks.

Generates clean, publication-ready charts comparing:
    1. Enqueue time vs. input size (N)
    2. Dequeue time vs. input size (N)
    3. Overall performance comparison (Total runtime curve + N=max breakdown)

Can be executed standalone (reads/runs benchmarks and saves PNGs to `reports/`)
or imported to obtain Matplotlib `Figure` objects without any Streamlit coupling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from benchmarking.benchmark import (
    ALGORITHM_FACTORIES,
    load_results_from_csv,
    run_benchmarks,
    save_results_to_csv,
)

# Consistent white-and-blue hospital dashboard color palette.
ALGORITHM_STYLES: dict[str, dict[str, Any]] = {
    "Simple Queue (FIFO)": {
        "color": "#64748B",
        "linestyle": "--",
        "marker": "o",
        "linewidth": 2.2,
    },
    "Sorted-List Priority Queue": {
        "color": "#3B82F6",
        "linestyle": "-",
        "marker": "s",
        "linewidth": 2.4,
    },
    "Heap-Based Priority Queue": {
        "color": "#0F4C81",
        "linestyle": "-",
        "marker": "^",
        "linewidth": 2.6,
    },
}


def _group_by_algorithm(
    results: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group benchmark rows by algorithm name sorted by input size N."""
    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in ALGORITHM_FACTORIES}
    for row in results:
        algo = row["algorithm"]
        if algo in grouped:
            grouped[algo].append(row)
    for algo in grouped:
        grouped[algo].sort(key=lambda r: r["size"])
    return grouped


def _style_axis(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    """Apply consistent clean hospital theme styling to a Matplotlib axis."""
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, color="#0F4C81", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color="#334155", fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, color="#334155", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")


def plot_enqueue_comparison(
    results: list[dict[str, Any]],
    save_path: str | Path | None = None,
) -> Figure:
    """Generate line chart comparing Enqueue time vs. input size N."""
    grouped = _group_by_algorithm(results)
    fig, ax = plt.subplots(figsize=(8.0, 4.8), facecolor="#FFFFFF")

    for algo_name, rows in grouped.items():
        if not rows:
            continue
        style = ALGORITHM_STYLES[algo_name]
        sizes = [r["size"] for r in rows]
        times = [r["enqueue_ms"] for r in rows]
        ax.plot(sizes, times, label=algo_name, markersize=6, **style)

    _style_axis(
        ax,
        title="Enqueue Time Comparison (N Insertions)",
        xlabel="Number of Patients (N)",
        ylabel="Average Time (ms)",
    )
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#DBEAFE")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def plot_dequeue_comparison(
    results: list[dict[str, Any]],
    save_path: str | Path | None = None,
) -> Figure:
    """Generate line chart comparing Dequeue time vs. input size N."""
    grouped = _group_by_algorithm(results)
    fig, ax = plt.subplots(figsize=(8.0, 4.8), facecolor="#FFFFFF")

    for algo_name, rows in grouped.items():
        if not rows:
            continue
        style = ALGORITHM_STYLES[algo_name]
        sizes = [r["size"] for r in rows]
        times = [r["dequeue_ms"] for r in rows]
        ax.plot(sizes, times, label=algo_name, markersize=6, **style)

    _style_axis(
        ax,
        title="Dequeue Time Comparison (N Removals)",
        xlabel="Number of Patients (N)",
        ylabel="Average Time (ms)",
    )
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#DBEAFE")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def plot_overall_comparison(
    results: list[dict[str, Any]],
    save_path: str | Path | None = None,
) -> Figure:
    """Generate 2-panel overall performance chart (Total vs N, and max-N breakdown)."""
    grouped = _group_by_algorithm(results)
    fig, (ax_total, ax_bar) = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor="#FFFFFF")

    # Panel 1: Total execution time (Enqueue + Peek + Dequeue) vs N
    for algo_name, rows in grouped.items():
        if not rows:
            continue
        style = ALGORITHM_STYLES[algo_name]
        sizes = [r["size"] for r in rows]
        totals = [r["total_ms"] for r in rows]
        ax_total.plot(sizes, totals, label=algo_name, markersize=6, **style)

    _style_axis(
        ax_total,
        title="Overall Runtime (Enqueue + Peek + Dequeue)",
        xlabel="Number of Patients (N)",
        ylabel="Total Time (ms)",
    )
    ax_total.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#DBEAFE", fontsize=8.5)

    # Panel 2: Operation breakdown at the largest benchmarked N
    max_n = max(r["size"] for r in results)
    max_rows = {
        r["algorithm"]: r for r in results if r["size"] == max_n
    }
    algo_names = [name for name in ALGORITHM_FACTORIES if name in max_rows]
    x_positions = list(range(len(algo_names)))
    bar_width = 0.25

    enq_vals = [max_rows[a]["enqueue_ms"] for a in algo_names]
    peek_vals = [max_rows[a]["peek_ms"] for a in algo_names]
    deq_vals = [max_rows[a]["dequeue_ms"] for a in algo_names]

    ax_bar.bar(
        [x - bar_width for x in x_positions],
        enq_vals,
        width=bar_width,
        label="Enqueue",
        color="#1D4ED8",
    )
    ax_bar.bar(
        x_positions,
        peek_vals,
        width=bar_width,
        label="Peek",
        color="#93C5FD",
    )
    ax_bar.bar(
        [x + bar_width for x in x_positions],
        deq_vals,
        width=bar_width,
        label="Dequeue",
        color="#0F4C81",
    )

    _style_axis(
        ax_bar,
        title=f"Operation Cost Breakdown at N = {max_n:,}",
        xlabel="Algorithm",
        ylabel="Time (ms)",
    )
    short_labels = ["Simple\n(FIFO)", "Sorted-List\nPQ", "Heap\nPQ"]
    ax_bar.set_xticks(x_positions)
    ax_bar.set_xticklabels(short_labels[: len(algo_names)])
    ax_bar.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#DBEAFE", fontsize=8.5)

    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def generate_all_charts(
    results: list[dict[str, Any]],
    output_dir: str | Path = Path("reports"),
) -> dict[str, Path]:
    """Generate and save all three benchmark Matplotlib graphs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "enqueue": out_dir / "enqueue_comparison.png",
        "dequeue": out_dir / "dequeue_comparison.png",
        "overall": out_dir / "overall_performance_comparison.png",
    }

    fig_enq = plot_enqueue_comparison(results, save_path=paths["enqueue"])
    plt.close(fig_enq)

    fig_deq = plot_dequeue_comparison(results, save_path=paths["dequeue"])
    plt.close(fig_deq)

    fig_all = plot_overall_comparison(results, save_path=paths["overall"])
    plt.close(fig_all)

    return paths


if __name__ == "__main__":
    csv_file = Path("reports/benchmark_results.csv")
    if csv_file.exists():
        rows = load_results_from_csv(csv_file)
    else:
        rows = run_benchmarks()
        save_results_to_csv(rows, csv_file)

    saved_charts = generate_all_charts(rows, output_dir=Path("reports"))
    for chart_name, chart_path in saved_charts.items():
        print(f"Generated {chart_name} chart: {chart_path}")
