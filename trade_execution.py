"""
Optimal trade execution under liquidity impact with memory.

This module computes a trading schedule that maximizes the total number of shares
executed over T periods, under a liquidity-impact model where recent trading
activity reduces fill rates (impact with memory). It then evaluates the schedule
against historical intraday volume (e.g., TSLA) by scoring execution against
market volume in 10-minute windows.
"""

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Assumptions
# -----------------------------------------------------------------------------
# We assume:
# - A total of N shares must be traded over T time periods.
# - We choose a planned schedule (n_0, ..., n_{T-1}) with sum n_i = N and
#   n_{T-1} = N - (quantity already planned for steps 0..T-2).
# - The market does not allow full execution: executed quantity at step i is
#   S_i = ceil((1 - alpha * M^pi) * n_i), where M is an "impact memory" updated
#   as M <- ceil(0.1*M + 0.9*n_i). Thus higher recent activity reduces fill.
# - alpha > 0 (small) and 0 < pi < 1 are model parameters.
#
# Rationale for the liquidity model:
# - Memory (0.1*M + 0.9*n_i): we assume impact is persistent so that recent
#   order flow matters; the 90/10 split makes the current step dominant while
#   retaining a carry-over of past activity, which is consistent with observed
#   temporary impact and partial recovery.
# - Fill factor (1 - alpha*M^pi): we assume fill rate decreases as a
#   power of "effective" recent activity M. Sublinear pi (<1) captures
#   diminishing marginal impact of additional volume; alpha scales sensitivity.
#   Together this yields a parsimonious, numerically stable execution model.
# -----------------------------------------------------------------------------


def simulate_schedule(n, N, T, alpha, pi):
    """
    Simulate executed shares for a given planned schedule under the impact model.

    State variable M is updated each step as M = ceil(0.1*M + 0.9*n_i).
    Executed shares at step i: S_i = ceil(max(0, 1 - alpha*M^pi) * n_i).
    The last planned amount n_{T-1} is set to the remaining target after step T-2.

    Returns:
        n_final: planned schedule (possibly with last element adjusted).
        S: array of length T of executed shares per period.
    """
    n = np.array(n, dtype=int).copy()
    S = np.zeros(T, dtype=int)
    M = 0
    total = 0
    for i in range(T):
        M = math.ceil(0.1 * M + 0.9 * n[i])
        factor = max(0.0, 1.0 - alpha * (M ** pi))
        S[i] = int(math.ceil(factor * n[i]))
        total += S[i]
        if i == T - 2:
            n[i + 1] = max(0, int(N - total))
    return n, S


def next_state(R, M, B, n, alpha, pi):
    """
    One-step transition: from state (R, M, B) and action n, compute
    (R', S, M', B') where S is executed shares, M' is updated memory, B' is
    remaining planning budget. Used inside the DP.
    """
    M1 = math.ceil(0.1 * M + 0.9 * n)
    factor = max(0.0, 1.0 - alpha * (M1 ** pi))
    S = int(math.ceil(factor * n))
    R1 = max(0, R - S)
    B1 = max(0, B - n)
    return R1, S, M1, B1


def dp_iterative(N, T, alpha, pi, action_step=500, verbose=False):
    """
    Forward iterative dynamic programming for optimal execution schedule.

    State at time t: (R, M, B) = remaining shares to execute, impact memory,
    and remaining planning budget for steps 0..T-2. We maximize total executed
    shares. Actions are planned amounts n_t in [0, B] discretized by action_step
    to keep runtime tractable. We keep backpointers to recover the optimal
    schedule. The last period is forced to consume the remaining target.

    Returns:
        plan: planned schedule (n_0, ..., n_{T-1}).
        S: executed shares from simulating that plan.
        best_total: total executed shares.
    """
    layers = []
    layer0 = {(N, 0, N): (0, None, None)}
    layers.append(layer0)

    for t in range(T - 1):
        current = layers[-1]
        next_layer = {}

        for (R, M, B), (sold_so_far, prev_state, prev_action) in current.items():
            if R == 0:
                R1, S, M1, B1 = next_state(R, M, B, 0, alpha, pi)
                new_sold = sold_so_far + S
                current_state = (R1, M1, B1)
                if current_state not in next_layer or new_sold > next_layer[current_state][0]:
                    next_layer[current_state] = (new_sold, (R, M, B), 0)
                continue

            if B == 0:
                R1, S, M1, B1 = next_state(R, M, B, 0, alpha, pi)
                new_sold = sold_so_far + S
                current_state = (R1, M1, B1)
                if current_state not in next_layer or new_sold > next_layer[current_state][0]:
                    next_layer[current_state] = (new_sold, (R, M, B), 0)
                continue

            candidates = list(range(0, B + 1, action_step))
            if candidates[-1] != B:
                candidates.append(B)

            for n in candidates:
                R1, S, M1, B1 = next_state(R, M, B, n, alpha, pi)
                new_sold = sold_so_far + S
                current_state = (R1, M1, B1)
                if current_state not in next_layer or new_sold > next_layer[current_state][0]:
                    next_layer[current_state] = (new_sold, (R, M, B), n)

        if verbose:
            print(f"After decision t={t}, states kept: {len(next_layer)}")
        layers.append(next_layer)

    last_layer = layers[-1]
    best_total = -1
    best_terminal_state = None

    for (R, M, B), (sold_so_far, prev_state, prev_action) in last_layer.items():
        n_last = max(0, N - sold_so_far)
        M1 = math.ceil(0.1 * M + 0.9 * n_last)
        factor = max(0.0, 1.0 - alpha * (M1 ** pi))
        s_last = int(math.ceil(factor * n_last))
        total = sold_so_far + s_last
        if total > best_total:
            best_total = total
            best_terminal_state = (R, M, B)

    plan = [0] * T
    current_state = best_terminal_state
    for t in range(T - 2, -1, -1):
        _, prev_state, prev_action = layers[t + 1][current_state]
        plan[t] = prev_action
        current_state = prev_state

    sold_terminal = layers[-1][best_terminal_state][0]
    plan[-1] = max(0, N - sold_terminal)

    assert sum(plan[:-1]) <= N, "Planning budget violated"

    plan_sim, S = simulate_schedule(plan, N, T, alpha, pi)
    return plan_sim, S, best_total


def optimal_schedule_buckets(N=100000, T=10, alpha=0.001, pi=0.5, step_n=1000, m_bucket=100):
    """
    DP with state pruning via bucketed M: state (cum_planned, bucketed_M).
    Uses exact M for transitions but buckets M for the state key to limit
    state explosion. Expands t = 0..T-2; at T-1 the residual is forced.

    Returns:
        n_plan: optimal planned schedule.
        S: executed shares from simulating that plan.
        total_traded: sum(S).
    """
    layers = []
    layer0 = {(0, 0): (0, 0, None, None)}
    layers.append(layer0)

    for t in range(T - 1):
        curr = layers[-1]
        nxt = {}
        for (cum, Mb), (sold, M_exact, prev_key, chosen_n) in curr.items():
            remaining = N - cum
            for n in range(0, remaining + 1, step_n):
                M_new = math.ceil(0.1 * M_exact + 0.9 * n)
                factor = max(0.0, 1.0 - alpha * (M_new ** pi))
                S_t = math.ceil(factor * n)
                sold_new = sold + S_t
                cum_new = cum + n
                Mb_new = (M_new // m_bucket) * m_bucket

                key = (cum_new, Mb_new)
                if key not in nxt or sold_new > nxt[key][0]:
                    nxt[key] = (sold_new, M_new, (cum, Mb), n)
        layers.append(nxt)

    final_candidates = {}
    for (cum, Mb), (sold, M_exact, prev_key, chosen_n) in layers[-1].items():
        n_last = N - sold
        M_new = math.ceil(0.1 * M_exact + 0.9 * n_last)
        factor = max(0.0, 1.0 - alpha * (M_new ** pi))
        S_last = math.ceil(factor * n_last)
        sold_new = sold + S_last
        key = (N, (M_new // m_bucket) * m_bucket)
        if key not in final_candidates or sold_new > final_candidates[key][0]:
            final_candidates[key] = (sold_new, M_new, (cum, Mb), n_last)

    end_key, end_val = max(final_candidates.items(), key=lambda kv: kv[1][0])
    total_traded, _, prev_key, n_last = end_val

    n_plan = [0] * T
    n_plan[-1] = n_last
    key = prev_key
    for t in range(T - 1, 0, -1):
        sold, M_exact, prev_key2, n_t = layers[t][key]
        n_plan[t - 1] = n_t
        key = prev_key2

    _, S = simulate_schedule(n_plan, N, T, alpha, pi)
    return n_plan, S, sum(S)


# -----------------------------------------------------------------------------
# Data loading and scoring (historical volume)
# -----------------------------------------------------------------------------


def load_tsla_minute_data(csv_path="TSLA.csv"):
    """
    Load and clean TSLA minute-level data. Expects CSV with header rows;
    first 8 columns are kept; row index 2 is used as column names.
    Returns a DataFrame indexed by datetime with numeric OHLCV columns.
    """
    df = pd.read_csv(csv_path, low_memory=False)
    df1 = df.iloc[:, :8]
    df2 = df1.loc[3:].reset_index(drop=True)
    column_name = df1.loc[2].tolist()
    df2.columns = column_name
    df3 = df2.dropna()
    df3.loc[:, "Dates"] = pd.to_datetime(df3["Dates"], format="%m/%d/%y %H:%M")
    df3.set_index("Dates", inplace=True)
    mydata = df3.copy()
    for col, dtype in [
        ("Open", "float"), ("Close", "float"), ("High", "float"), ("Low", "float"),
        ("Value", "float"), ("Volume", "int"), ("Number Ticks", "int"),
    ]:
        mydata[col] = mydata[col].astype(dtype)
    return mydata


def day_blocks_list_of_lists(mydata):
    """
    Split the first 2 hours (09:30--11:29) of each trading day into 12 blocks
    of 10 minutes. Each block has 10 minute-level volumes.
    Returns list of length num_days, each element a list of 12 lists of length 10.
    """
    out = []
    for day in mydata.index.normalize().unique():
        start = pd.Timestamp(f"{day} 09:30")
        end = pd.Timestamp(f"{day} 11:29")
        intraday = mydata.loc[start:end, "Volume"]
        idx = pd.date_range(start, end, freq="1min")
        v = intraday.reindex(idx).fillna(0.0).to_numpy()
        if v.size != 120:
            continue
        blocks = v.reshape(12, 10)
        out.append([list(blocks[b]) for b in range(12)])
    return out


def score_first_half(S10, blocks_per_day):
    """
    Score a 10-period schedule S10 against historical volume.
    Per block: sum_i min(S_i, V_i/100) (cap execution at 1% of market volume per minute).
    Returns the mean score over the first half of trading days and all 12 blocks per day.
    """
    D = len(blocks_per_day)
    D_half = D // 2
    S10 = np.asarray(S10, dtype=float)
    scores = []
    for d in range(D_half):
        for b in range(12):
            V10 = np.asarray(blocks_per_day[d][b], dtype=float)
            score_block = np.minimum(S10, V10 / 100.0).sum()
            scores.append(score_block)
    return float(np.mean(scores))


def find_optimal_pi(N=100000, T=10, alpha=0.001, blocks_per_day=None, pi_grid=None, step_n=1000, m_bucket=100):
    """
    Search over pi to maximize the total score (DP schedule evaluated on first-half blocks).
    If pi_grid is None, uses np.arange(0.3, 0.75, 0.03). Returns (opt_pi, scores_by_pi, pi_grid).
    """
    if blocks_per_day is None:
        mydata = load_tsla_minute_data()
        blocks_per_day = day_blocks_list_of_lists(mydata)
    if pi_grid is None:
        pi_grid = np.arange(0.3, 0.75, 0.03)
    total_scores = np.zeros(pi_grid.size)
    for i in range(pi_grid.size):
        n_star, S_star, _ = optimal_schedule_buckets(
            N=N, T=T, alpha=alpha, pi=pi_grid[i], step_n=step_n, m_bucket=m_bucket
        )
        total_scores[i] = score_first_half(S_star, blocks_per_day)
    opt_idx = np.argmax(total_scores)
    return float(pi_grid[opt_idx]), total_scores, pi_grid


# -----------------------------------------------------------------------------
# Main: run optimal schedule and evaluation
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # Default parameters (can be overridden for different alpha/pi)
    alpha = 1e-3
    pi = 0.5
    N = 100_000
    T = 10

    print("Computing optimal schedule (DP with bucketing)...")
    n_plan, S_star, total_traded = optimal_schedule_buckets(
        N=N, T=T, alpha=alpha, pi=pi, step_n=1000, m_bucket=100
    )
    print("Planned n_t:", n_plan)
    print("Executed S_t:", S_star.tolist())
    print("Total traded:", total_traded, "out of N =", N)

    try:
        print("\nLoading TSLA data and building first-2h blocks...")
        mydata = load_tsla_minute_data()
        blocks = day_blocks_list_of_lists(mydata)
        mean_score = score_first_half(S_star, blocks)
        print("Average block score (first half of days):", mean_score)

        print("\nSearching for pi that maximizes total score...")
        opt_pi, scores, pis = find_optimal_pi(blocks_per_day=blocks)
        print("Optimal pi (coarse grid):", opt_pi)
        plt.figure(figsize=(8, 4))
        plt.plot(pis, scores, marker="o")
        plt.xlabel("pi")
        plt.ylabel("Total score")
        plt.title("Total score vs. liquidity exponent pi")
        plt.tight_layout()
        plt.savefig("score_vs_pi.png", dpi=150)
        plt.close()
        print("Plot saved as score_vs_pi.png")
    except FileNotFoundError as e:
        print("\nTSLA.csv not found; skipping data loading and score. Place TSLA.csv in the project root to run full pipeline.")
    except Exception as e:
        print("\nError during data/score step:", e)
