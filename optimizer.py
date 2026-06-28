"""
optimizer.py
------------
The actual optimization problem: maximize active return minus a risk penalty,
subject to a tracking error cap and position constraints, using active weights
(portfolio weight - benchmark weight) as the decision variable.

    max_x   x' mu  -  lambda * x' Sigma x
    s.t.    sum(x) == 0                      (fully invested, no net long/short vs benchmark)
            sqrt(x' Sigma x) <= TE_max        (tracking error cap)
            x_min <= x <= x_max               (active weight bounds per bucket)
            w = b + x  must stay >= 0         (no shorting the actual position, if long-only)

We solve this with cvxpy. Note cvxpy wants a convex problem -- the TE constraint
sqrt(x'Sigma x) <= TE_max is convex (it's a norm constraint, Sigma is PSD), so this is fine
to pass directly as a constraint, rather than just penalizing risk in the objective.
"""

import numpy as np
import pandas as pd
import cvxpy as cp

from universe import buckets
from factor_model import build_bucket_covariance


def run_optimization(
    risk_aversion: float = 0.0,
    te_max_bp: float = 50.0,
    active_weight_bound: float = 0.05,
    long_only: bool = True,
    idio_vol_bp: float = 5.0,
):
    """
    Parameters
    ----------
    risk_aversion : lambda in the objective. Set to 0 to just maximize return subject to
        the TE constraint (common in practice -- let the TE cap do the risk control, rather
        than also penalizing risk in the objective, which would double-count it).
    te_max_bp : tracking error ceiling, in bp of annualized active return std dev.
    active_weight_bound : max absolute active weight (over/underweight) per bucket.
    long_only : if True, enforces portfolio weight w = b + x >= 0 (can't short the bond
        outright, only underweight it relative to benchmark).
    idio_vol_bp : idiosyncratic vol assumption passed through to the factor model.
    """
    n = len(buckets)
    mu = buckets["expected_return_bp"].values          # bp of expected excess return
    b = buckets["benchmark_weight"].values              # benchmark weights
    Sigma = build_bucket_covariance(idio_vol_bp=idio_vol_bp).values  # bp^2 units

    x = cp.Variable(n)  # active weights

    objective_terms = mu @ x
    if risk_aversion > 0:
        objective_terms = objective_terms - risk_aversion * cp.quad_form(x, Sigma)
    objective = cp.Maximize(objective_terms)

    constraints = [
        cp.sum(x) == 0,                                   # active weights net to zero
        cp.quad_form(x, Sigma) <= te_max_bp ** 2,          # tracking error cap (variance form)
        x >= -active_weight_bound,
        x <= active_weight_bound,
    ]
    if long_only:
        constraints.append(b + x >= 0)

    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)

    if problem.status == "optimal_inaccurate":
        # CLARABEL can struggle right at the boundary of a tight TE constraint;
        # SCS tends to be more robust on these near-degenerate corners.
        problem.solve(solver=cp.SCS, eps=1e-9)

    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Optimization did not converge: status = {problem.status}")

    active_weights = pd.Series(x.value, index=buckets.index, name="active_weight")
    portfolio_weights = (buckets["benchmark_weight"] + active_weights).rename("portfolio_weight")

    realized_te = np.sqrt(active_weights.values @ Sigma @ active_weights.values)
    realized_active_return = mu @ active_weights.values

    results = pd.concat([
        buckets[["issuer", "maturity", "benchmark_weight", "expected_return_bp"]],
        active_weights,
        portfolio_weights,
    ], axis=1)

    summary = {
        "status": problem.status,
        "realized_tracking_error_bp": realized_te,
        "realized_active_return_bp": realized_active_return,
        "implied_info_ratio": realized_active_return / realized_te if realized_te > 0 else np.nan,
    }
    return results, summary


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

    results, summary = run_optimization(risk_aversion=0.0, te_max_bp=50.0, active_weight_bound=0.05)

    print("=== Optimization summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n=== Bucket-level results ===")
    print(results.sort_values("active_weight", ascending=False))
