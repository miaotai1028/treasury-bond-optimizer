"""
efficient_frontier.py
----------------------
Sweeps the tracking-error budget (te_max_bp) across a range and records the best
achievable active return at each TE level. This traces out the efficient frontier:
the marginal return you get for each extra bp of tracking error risk you're willing
to take. Useful for picking a sensible TE limit for your actual mandate -- if the
frontier goes flat early, taking on more TE isn't buying you more return given your
current views, and the optimizer is telling you your views are too sparse/small to
use a big risk budget (this is exactly what we saw in the single-run example).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from optimizer import run_optimization


def sweep_frontier(te_grid_bp=None, active_weight_bound: float = 0.05):
    if te_grid_bp is None:
        te_grid_bp = np.linspace(1, 60, 25)

    records = []
    for te in te_grid_bp:
        try:
            _, summary = run_optimization(
                risk_aversion=0.0, te_max_bp=te, active_weight_bound=active_weight_bound
            )
            records.append({
                "te_max_bp": te,
                "realized_te_bp": summary["realized_tracking_error_bp"],
                "active_return_bp": summary["realized_active_return_bp"],
                "info_ratio": summary["implied_info_ratio"],
            })
        except RuntimeError:
            continue
    return pd.DataFrame(records)


def plot_frontier(frontier: pd.DataFrame, save_path: str):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(frontier["realized_te_bp"], frontier["active_return_bp"],
            marker="o", markersize=4, linewidth=1.8, color="#2C5F8A")
    ax.set_xlabel("Tracking error (bp, annualized)")
    ax.set_ylabel("Active return (bp)")
    ax.set_title("Active return vs. tracking error\n(efficient frontier given current views)")
    ax.set_ylim(0, max(frontier["active_return_bp"].max() * 1.3, 1.0))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved frontier plot to {save_path}")


if __name__ == "__main__":
    frontier = sweep_frontier()
    pd.set_option("display.width", 120)
    print(frontier.round(3))
    plot_frontier(frontier, "/home/claude/bond_optimizer/frontier.png")
