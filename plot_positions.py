"""
plot_positions.py
-------------------
Visualizes the optimizer output: portfolio weight vs. benchmark weight per bucket,
grouped by issuer, so you can see at a glance where the optimizer is over/underweight.
"""

import numpy as np
import matplotlib.pyplot as plt
from optimizer import run_optimization

ISSUER_COLORS = {
    "UST": "#1f4e79",
    "Germany": "#2c2c2c",
    "Netherlands": "#d97706",
    "Belgium": "#b91c1c",
    "France": "#0369a1",
}


def plot_positions(results, save_path: str):
    results = results.sort_values(["issuer", "maturity"])
    labels = [f"{row.issuer}\n{row.maturity}Y" for row in results.itertuples()]
    x = np.arange(len(results))
    width = 0.38

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width/2, results["benchmark_weight"] * 100, width,
           label="Benchmark weight", color="#9ca3af")
    bar_colors = [ISSUER_COLORS.get(issuer, "#6b7280") for issuer in results["issuer"]]
    ax.bar(x + width/2, results["portfolio_weight"] * 100, width,
           label="Portfolio weight", color=bar_colors, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Weight (%)")
    ax.set_title("Portfolio weight vs. benchmark weight, by bucket")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved positions plot to {save_path}")


if __name__ == "__main__":
    results, summary = run_optimization(risk_aversion=0.0, te_max_bp=15.0, active_weight_bound=0.05)
    print(summary)
    plot_positions(results, "/home/claude/bond_optimizer/positions.png")
