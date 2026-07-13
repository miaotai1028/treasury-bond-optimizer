"""
optimizer.py
------------
The actual optimization problem: maximize active return minus a risk penalty,
subject to a tracking error cap and position constraints, using active weights
(portfolio weight - benchmark weight) as the decision variable.

    max_x   x' mu - lambda * x' Sigma x
    s.t.    sum(x) == 0                    (fully invested, no net long/short vs benchmark)
            sqrt(x' Sigma x) <= TE_max      (tracking error cap)
            x_min <= x <= x_max             (active weight bounds per bucket)
            w = b + x must stay >= 0        (no shorting the actual position, if long-only)
            + any extra constraints supplied via `extra_constraint_builders`
              (turnover, OAD match, KRD bands, issuer aggregate bounds -- see
              constraints.py)

We solve this with cvxpy. Note cvxpy wants a convex problem -- the TE constraint
sqrt(x'Sigma x) <= TE_max is convex (it's a norm constraint, Sigma is PSD), so this is fine
to pass directly as a constraint, rather than just penalizing risk in the objective.

This file also provides `run_optimization_max_ir`, which approximates PORT's
"Maximize Information Ratio" goal by scanning the TE-return frontier and
picking the point with the best realized IR -- see its docstring for why that
approach is used instead of a single QP.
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
    extra_constraint_builders: list = None,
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
    extra_constraint_builders : optional list of functions with signature
        f(x, buckets) -> list[cvxpy constraint], e.g. from constraints.py:
            [lambda x, b: constraints.oad_match_constraint(x, b),
             lambda x, b: constraints.krd_band_constraints(x, b, universe.KRD_COLUMNS),
             lambda x, b: constraints.turnover_constraint(x, b, max_turnover=0.20),
             lambda x, b: constraints.issuer_aggregate_constraints(x, b, universe.issuer_bounds_placeholder)]
        Each builder is called with the live cvxpy variable `x` and the
        buckets dataframe, and its returned constraints are appended to the
        problem, so they're just as "real" as the built-in TE cap and bounds.
    """
    n = len(buckets)
    mu = buckets["expected_return_bp"].values  # bp of expected excess return
    b = buckets["benchmark_weight"].values  # benchmark weights
    Sigma = build_bucket_covariance(idio_vol_bp=idio_vol_bp).values  # bp^2 units

    x = cp.Variable(n)  # active weights

    objective_terms = mu @ x
    if risk_aversion > 0:
        objective_terms = objective_terms - risk_aversion * cp.quad_form(x, Sigma)
    objective = cp.Maximize(objective_terms)

    constraints = [
        cp.sum(x) == 0,  # active weights net to zero
        cp.quad_form(x, Sigma) <= te_max_bp ** 2,  # tracking error cap (variance form)
        x >= -active_weight_bound,
        x <= active_weight_bound,
    ]

    if long_only:
        constraints.append(b + x >= 0)

    if extra_constraint_builders:
        for builder in extra_constraint_builders:
            constraints += builder(x, buckets)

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


def run_optimization_max_ir(
    te_grid_bp=None,
    active_weight_bound: float = 0.05,
    long_only: bool = True,
    idio_vol_bp: float = 5.0,
    extra_constraint_builders: list = None,
    refine: bool = True,
):
    """
    Approximates PORT's "Maximize Information Ratio" goal.

    IR = active_return / TE is a ratio of a linear function over a convex
    norm, so it is not concave in x, and there is no single QP that maximizes
    it directly the way there is for "maximize return subject to a TE cap".

    The practical workaround (and, more or less, what's happening under the
    hood of PORT/Axioma too): solve the same QP repeatedly across a grid of TE
    caps -- this traces out the active-return efficient frontier, same idea
    as efficient_frontier.py -- then pick whichever point on that frontier has
    the best realized IR. Every other constraint you've configured (turnover,
    OAD match, KRD bands, issuer bounds) is enforced identically at every
    point on the frontier, since they're just passed through to
    run_optimization() unchanged at each TE level.

    Returns
    -------
    best_results, best_summary : same shape as run_optimization()'s outputs,
        for whichever TE level had the highest IR.
    frontier : DataFrame of (te_max_bp, info_ratio, active_return_bp, realized_te_bp)
        for every feasible grid point, so you can see how peaked/flat the IR
        curve is (a very flat curve near the max means the "optimal" TE choice
        isn't that meaningful -- lots of nearby TE levels are about as good).
    """
    if te_grid_bp is None:
        te_grid_bp = np.linspace(1.0, 50.0, 25)

    def _scan(grid):
        best_local = None
        rows = []
        for te in grid:
            try:
                results, summary = run_optimization(
                    risk_aversion=0.0,
                    te_max_bp=te,
                    active_weight_bound=active_weight_bound,
                    long_only=long_only,
                    idio_vol_bp=idio_vol_bp,
                    extra_constraint_builders=extra_constraint_builders,
                )
            except RuntimeError:
                continue  # infeasible at this TE (can happen once turnover/OAD/
                          # KRD/issuer constraints are tight enough to need more room)
            ir = summary["implied_info_ratio"]
            rows.append((te, ir, summary["realized_active_return_bp"], summary["realized_tracking_error_bp"]))
            if best_local is None or (not np.isnan(ir) and ir > best_local[1]):
                best_local = (te, ir, results, summary)
        return best_local, rows

    best, rows = _scan(te_grid_bp)
    if best is None:
        raise RuntimeError(
            "No feasible point found anywhere on the TE grid -- the extra "
            "constraints (turnover/OAD/KRD/issuer bounds) may be infeasible "
            "even at the largest TE tried."
        )

    if refine and len(te_grid_bp) > 1:
        step = te_grid_bp[1] - te_grid_bp[0]
        fine_grid = np.linspace(max(0.1, best[0] - step), best[0] + step, 15)
        best_fine, fine_rows = _scan(fine_grid)
        rows += fine_rows
        if best_fine is not None and best_fine[1] > best[1]:
            best = best_fine

    best_te, best_ir, best_results, best_summary = best
    frontier = pd.DataFrame(
        sorted(rows, key=lambda r: r[0]),
        columns=["te_max_bp", "info_ratio", "active_return_bp", "realized_te_bp"],
    )
    return best_results, best_summary, frontier


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

    results, summary = run_optimization(risk_aversion=0.0, te_max_bp=50.0, active_weight_bound=0.05)
    print("=== Optimization summary (fixed TE cap) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n=== Bucket-level results ===")
    print(results.sort_values("active_weight", ascending=False))
