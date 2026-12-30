# Emergency Room Patient Queue (DSA II Case Study)

**Topic:** Queues and Priority Queues  
**Language & Tools:** Python, Streamlit, Matplotlib, Pandas, Pytest  

This B.Tech CSE 2nd-year Data Structures and Algorithms II case study simulates a hospital emergency room triage system and compares three queue implementations on identical patient workloads:

1. **Simple Queue (FIFO)** (`algorithms/simple_queue.py`) — `collections.deque`
2. **Sorted-List Priority Queue** (`algorithms/sorted_priority_queue.py`) — manually sorted Python `list`
3. **Heap-Based Priority Queue** (`algorithms/heap_priority_queue.py`) — `heapq` Min-Heap with lazy invalidation

---

## Triage Rules

- Priority levels: `1 = Critical`, `2 = High`, `3 = Medium`, `4 = Low`.
- Smaller priority numbers represent higher medical urgency (`1` is treated before `2`, `3`, and `4`).
- Patients with equal priority are treated in arrival order (`arrival_sequence` tie-breaking).

---

## Project Structure

```text
Emergency-Room-Patient-Queue/
├── app.py                              # Streamlit hospital dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── algorithms/
│   ├── __init__.py
│   ├── simple_queue.py                 # FIFO Queue (collections.deque)
│   ├── sorted_priority_queue.py        # Sorted-List Priority Queue
│   └── heap_priority_queue.py          # Min-Heap Priority Queue (heapq + lazy invalidation)
├── models/
│   ├── __init__.py
│   ├── patient.py                      # Validated Patient domain model
│   └── er_simulation.py                # 16-patient, 37-step ER comparison simulation
├── tests/
│   ├── test_simple_queue.py            # 15 pytest cases for SimpleQueue
│   ├── test_sorted_priority_queue.py   # 15 pytest cases for SortedPriorityQueue
│   └── test_heap_priority_queue.py     # 15 pytest cases for HeapPriorityQueue
├── benchmarking/
│   ├── benchmark.py                    # perf_counter() benchmarks + CSV export
│   └── visualization.py                # Matplotlib scaling & breakdown charts
└── reports/
    ├── complexity_analysis.md          # Complete 15-section DSA complexity report
    ├── benchmark_results.csv           # Measured benchmark output
    ├── enqueue_comparison.png
    ├── dequeue_comparison.png
    └── overall_performance_comparison.png
```

---

## Setup & Installation

```bash
cd Emergency-Room-Patient-Queue
pip install -r requirements.txt
```

---

## How to Run

### 1. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

### 2. Run the Automated Pytest Suite (45 Tests)
```bash
python3 -m pytest -v
```

### 3. Run Benchmarks & Generate Matplotlib Graphs
```bash
python3 -m benchmarking.benchmark
python3 -m benchmarking.visualization
```

---

## Complexity Quick Reference

| Algorithm | Enqueue | Dequeue | Peek | Update Priority | Display Queue | Space |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Simple Queue (FIFO)** | $O(1)$ | $O(1)$ | $O(1)$ | $O(n)$ *(no reorder)* | $O(n)$ | $O(n)$ |
| **Sorted-List Priority Queue** | $O(n)$ | $O(1)$ *(tail pop)* / $O(n)$ *(front pop)* | $O(1)$ | $O(n)$ | $O(n)$ | $O(n)$ |
| **Heap-Based Priority Queue** | $O(\log n)$ | $O(\log n)$ *(amortized)* | $O(1)$ *(amortized)* | $O(\log h)$ *(lazy invalidation)* | $O(n \log n)$ | $O(n + u)$ |

For full algorithm pseudocode, observed benchmarks across `N = 100..10,000`, graph interpretations, and recommendations, see [reports/complexity_analysis.md](reports/complexity_analysis.md).
