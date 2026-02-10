# Optimal Trade Execution Under Liquidity Impact with Memory

This project implements a **dynamic programming** solution to compute a trading schedule that **maximizes total executed shares** over a fixed number of periods, under a **liquidity-impact model with memory**. The schedule is then evaluated on historical intraday volume (e.g., TSLA) by scoring execution in 10-minute windows against actual market volume.

## Setup

### Requirements

- Python 3.8+
- NumPy
- Pandas
- Matplotlib

Install dependencies:

```bash
pip install numpy pandas matplotlib
```

### Data

Place `TSLA.csv` in the project root (same directory as `trade_execution.py`). The script expects minute-level OHLCV data with a specific layout: first 8 columns, with row index 2 used as column names (Dates, Open, Close, High, Low, Value, Volume, Number Ticks). Dates in format `%m/%d/%y %H:%M`.

### Running

From the project root:

```bash
python trade_execution.py
```

This will:

1. Compute the optimal schedule for `N=100000`, `T=10`, `alpha=0.001`, `pi=0.5`.
2. Load TSLA data, build 12×10-minute blocks for the first 2 hours of each day, and report the average block score over the first half of days.
3. Search over a grid of `pi` values and save a plot `score_vs_pi.png`.

You can also import and use the functions directly:

```python
from trade_execution import (
    optimal_schedule_buckets,
    simulate_schedule,
    load_tsla_minute_data,
    day_blocks_list_of_lists,
    score_first_half,
    find_optimal_pi,
)
```

---

## Modeling Decisions

### Objective

We **assume** the goal is to maximize **total number of shares executed** over `T` periods, subject to planning a schedule that sums to `N` and to the market’s execution constraint (liquidity impact).

### Schedule and Execution Rules

- **Planned schedule:** `(n_0, n_1, ..., n_{T-1})` with `n_i ≥ 0`, `∑_{i=0}^{T-2} n_i ≤ N`, and `n_{T-1} = N - (quantity already planned through T-2)` so that the full `N` is allocated.
- **Execution:** At period `i`, we do **not** assume we get `n_i`; we get a **fill** that depends on recent activity.

### Liquidity Impact with Memory

We **choose** to model execution as follows:

1. **State variable (memory):**  
   `M_0 = 0` and  
   `M_{i+1} = ⌈0.1·M_i + 0.9·n_i⌉`.  
   So `M` is a smoothed measure of recent planned size, with strong weight on the current step.

2. **Fill at step i:**  
   `S_i = ⌈max(0, 1 - α·M_{i+1}^π)·n_i⌉`.  
   So we assume a **fill factor** `(1 - α·M^π)` that decreases as `M` increases, with parameters `α > 0` (small) and `0 < π < 1`.

**Why model liquidity this way?**

- **Memory (0.1·M + 0.9·n):** Impact is **persistent**: recent order flow should matter. The 90/10 split makes the current period dominant while retaining a carry-over of past activity, in line with temporary market impact and partial recovery. A purely period-by-period model would ignore that trading in the previous period reduces available liquidity in the next.

- **Power-law in M:** The term `M^π` with `π ∈ (0,1)` gives **sublinear** growth of impact in “effective” activity. That captures the idea that each additional unit of recent flow has a smaller marginal effect on fill, which is consistent with many empirical impact models. The ceiling on executed shares keeps the formulation discrete and implementable.

- **α and π:** `α` scales overall sensitivity to activity; `π` controls the curvature. Together they yield a simple, stable execution rule that we can optimize over with DP.

### Algorithm: Forward DP with Pruning

- **State:** We use either `(R, M, B)` (remaining to execute, memory, planning budget) or `(cum_planned, bucketed_M)` with `M` bucketed to limit state space.
- **Actions:** Planned amounts `n_t` at each step, discretized (e.g. step size 1000) and with bucketing of `M` (e.g. 100) so the number of states stays manageable.
- **Recursion:** Forward over `t = 0..T-2`; at `t = T-1` the remaining quantity is forced. We keep the best total executed shares for each state and backpointers to recover the optimal schedule. No recursion in the implementation—pure iterative loops.

**Why DP:** The problem has overlapping subproblems (same `(cum, M)` reachable by different paths) and optimal substructure (best continuation from a state is independent of how we got there). DP is the natural choice to maximize total executed shares over the horizon.

### Historical Score (TSLA)

We **assume** we want to measure how well the computed 10-period schedule fits real liquidity by comparing it to the **first 2 hours** of each trading day, split into **12 intervals of 10 minutes**. For each such block we have minute volumes `(V_0,...,V_9)`. We **define** the block score as  
`∑_i min(S_i, V_i/100)`,  
i.e. we cap our execution in each minute at 1% of that minute’s market volume. The **total score** is the **average** of these block scores over the **first 12 blocks** of each day, over the **first half** of the sample (e.g. first 150 days). This gives a single number that rewards schedules that align with when the market actually traded.

---

## Results

- **Default parameters:** `N = 100000`, `T = 10`, `α = 0.001`, `π = 0.5`.
- **Optimal schedule (example run):** The DP (e.g. `optimal_schedule_buckets` with `step_n=1000`, `m_bucket=100`) produces a planned schedule that typically **alternates** larger and smaller planned amounts (e.g. ~12k, ~11k, …) so that the impact memory `M` does not grow too large and hurt fill. Total executed shares are close to `N` (e.g. ~98%+ depending on parameters).
- **TSLA score:** On the first half of days and first 12 blocks per day, the average block score (with the 1% volume cap) is on the order of **~16k–24k** (depending on `pi` and data); the exact number depends on your `TSLA.csv` and date range.
- **Choice of π:** A grid search over `π ∈ [0.3, 0.75)` (e.g. step 0.03) shows that the **total score is not monotonic** in `π`: the DP’s *total executed shares* tend to decrease as `π` increases (higher impact curvature), but the **score** is about alignment with market volume, so the score-maximizing `π` can lie in the interior (e.g. around 0.42–0.45 in some runs). The script saves `score_vs_pi.png` to inspect this.

---

## File Overview

| File | Purpose |
|------|--------|
| `trade_execution.py` | Core logic: `simulate_schedule`, `dp_iterative`, `optimal_schedule_buckets`, data loading, `day_blocks_list_of_lists`, `score_first_half`, `find_optimal_pi`, and a `__main__` pipeline. |
| `README.md` | This file: setup, modeling decisions, results. |
| `TSLA.csv` | Minute-level data (user-provided). |

Optional: keep `Financial_Programming_Project_1.ipynb` as the original exploratory notebook; `trade_execution.py` is the standalone, project-style implementation.
