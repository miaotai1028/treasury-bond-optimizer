"""
demo_full_constraints.py
-------------------------
Reproduces the constraint set from your Bloomberg PORT screenshot on top of
this repo's toy universe:

  Goal:        Maximize Information Ratio
  Turnover:    <= 20% vs. the initial/current portfolio
  OAD:         portfolio duration == 1.0x benchmark duration (duration-neutral)
  KRD 5/10/20/30Y: portfolio KRD within +/-1.5yrs of benchmark KRD at each tenor
               (using the "absolute band" convention -- see the note in
               constraints.py::krd_band_constraints if your screen actually
               means a ratio, not a band)
  Security Properties: issuer aggregate bounds (Germany 30-60%, Netherlands
               10-30%, Belgium/France 0-20%, UST 0.5x-1.5x its own benchmark
               weight) -- see universe.py::issuer_bounds_placeholder
  Long only:   already enforced by default in optimizer.py

Run: python3 demo_full_constraints.py
"""

import numpy as np
import pandas as pd

from universe import buckets, KRD_COLUMNS, issuer_bounds_placeholder
from optimizer import run_optimization_max_ir
import constraints as c

pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

# Each entry: f(x, buckets) -> list[cvxpy constraint]
extra_constraint_builders = [
    lambda x, b: c.turnover_constraint(x, b, max_turnover=0.20),
    lambda x, b: c.oad_match_constraint(x, b, min_ratio=1.0, max_ratio=1.0),
    lambda x, b: c.krd_band_constraints(x, b, KRD_COLUMNS, max_active_years=1.5),
    lambda x, b: c.issuer_aggregate_constraints(x, b, issuer_bounds_placeholder),
]

results, summary, frontier = run_optimization_max_ir(
    te_grid_bp=np.linspace(1.0, 50.0, 25),
    active_weight_bound=0.05,
    long_only=True,
    extra_constraint_builders=extra_constraint_builders,
)

print("=== Max-IR summary (best point on the TE-return frontier) ===")
for k, v in summary.items():
    print(f"  {k}: {v}")

print("\n=== Bucket-level results at the IR-maximizing TE level ===")
print(results.sort_values("active_weight", ascending=False))

print("\n=== Frontier scanned (te_max_bp -> info_ratio) ===")
print(frontier)
