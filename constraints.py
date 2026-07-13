"""
constraints.py
--------------
Additional portfolio-construction constraints beyond the base active-weight
bounds and TE cap already in optimizer.py. Modeled on a standard
institutional optimizer's constraint set -- turnover, duration match,
key-rate duration bands, issuer/country aggregate limits -- i.e. what you'd
configure as rows in Bloomberg PORT's Constraints / Security Properties tabs.

Each function takes the cvxpy active-weight variable `x` (x = portfolio
weight - benchmark weight, same convention as optimizer.py) and the buckets
dataframe, and returns a list of cvxpy constraints to append to the problem.
Import the ones you need into optimizer.py and add them to `constraints = [...]`.
"""

import numpy as np
import pandas as pd
import cvxpy as cp


def turnover_constraint(x, buckets, current_weight_col="current_weight", max_turnover=0.20):
    """
    Total absolute trading (portfolio weight change vs. the CURRENT portfolio,
    not the benchmark) must not exceed max_turnover. Mirrors PORT's
    "Turnover, Portfolio, Init. Portfolio, Max 20%" row.

    w = b + x                    (resulting portfolio weight)
    trade_i = w_i - w0_i         (i.e. (b_i + x_i) - w0_i)

    If universe.py's current_weight column is left at its default (== the
    benchmark weight, i.e. "no legacy book"), this reduces to sum(|x|), which
    is just gross active weight. If you have a real existing portfolio,
    overwrite universe.py's current_weight column with actual holdings first
    -- otherwise this constraint is checking turnover against the wrong
    starting point.
    """
    b = buckets["benchmark_weight"].values
    w0 = buckets[current_weight_col].values
    w = b + x
    return [cp.sum(cp.abs(w - w0)) <= max_turnover]


def oad_match_constraint(x, buckets, oad_col="oad", min_ratio=1.0, max_ratio=1.0):
    """
    Portfolio option-adjusted duration (OAD) relative to the benchmark's OAD.
    min_ratio == max_ratio == 1.0 reproduces PORT's "OAD, Portfolio,
    Benchmark, Min 1 Max 1" row -- i.e. duration-neutral vs. the benchmark
    (a very common overlay: take relative-value bets on the curve/spreads
    without also taking a directional rates view).
    """
    oad = buckets[oad_col].values
    b = buckets["benchmark_weight"].values
    benchmark_oad = b @ oad
    portfolio_oad = (b + x) @ oad
    return [
        portfolio_oad >= min_ratio * benchmark_oad,
        portfolio_oad <= max_ratio * benchmark_oad,
    ]


def krd_ratio_constraints(x, buckets, krd_cols, min_ratio, max_ratio):
    """
    RATIO convention: portfolio KRD in each tenor bucket must sit between
    min_ratio x and max_ratio x the benchmark's KRD in that same bucket.
    Use this if your PORT screen's "Min 1.5 Max 1.5" really is a literal
    multiple of benchmark KRD (i.e. deliberately running 1.5x the benchmark's
    curve exposure at that tenor point) rather than a bp/year deviation band.
    """
    b = buckets["benchmark_weight"].values
    out = []
    for col in krd_cols:
        krd = buckets[col].values
        benchmark_krd = b @ krd
        portfolio_krd = (b + x) @ krd
        out += [
            portfolio_krd >= min_ratio * benchmark_krd,
            portfolio_krd <= max_ratio * benchmark_krd,
        ]
    return out


def krd_band_constraints(x, buckets, krd_cols, max_active_years=1.5):
    """
    ABSOLUTE-BAND convention: portfolio KRD in each tenor bucket may deviate
    from the benchmark's KRD in that bucket by at most +/- max_active_years
    (a curve-risk budget expressed in years, e.g. "don't let the 10Y bucket's
    duration mismatch exceed 1.5yrs either way"). This is the more common
    real-world reading of a symmetric "1.5 / 1.5" KRD constraint, and is the
    default here -- use krd_ratio_constraints() instead if your screen is
    genuinely specifying a ratio, not a band. Worth confirming against your
    actual Bloomberg PORT setup which convention it's using before relying on
    this for a live constraint.
    """
    out = []
    for col in krd_cols:
        krd = buckets[col].values
        active_krd = x @ krd  # active (portfolio - benchmark) KRD contribution, in years
        out += [
            active_krd >= -max_active_years,
            active_krd <= max_active_years,
        ]
    return out


def issuer_aggregate_constraints(x, buckets, issuer_bounds):
    """
    Per-issuer (or per-country) aggregate weight bounds, mirroring PORT's
    Security Properties rows (e.g. DBR Govt 30-60%, NETHER Govt 10-30%).

    issuer_bounds: dict of issuer -> (min_w, max_w, relative_to_benchmark)
      - relative_to_benchmark=False: min_w/max_w are absolute portfolio
        weight bounds (e.g. 0.30 to 0.60 of the whole portfolio).
      - relative_to_benchmark=True: min_w/max_w are multiples of that
        issuer's *benchmark* weight (e.g. 0.5x to 1.5x its benchmark weight).
    See universe.py's `issuer_bounds_placeholder` for the expected format.
    """
    b = buckets["benchmark_weight"]
    out = []
    for issuer, (min_w, max_w, relative) in issuer_bounds.items():
        mask = (buckets["issuer"] == issuer).values
        if not mask.any():
            continue
        issuer_weight = cp.sum(b.values[mask] + x[mask])
        if relative:
            benchmark_issuer_weight = b.values[mask].sum()
            lo, hi = min_w * benchmark_issuer_weight, max_w * benchmark_issuer_weight
        else:
            lo, hi = min_w, max_w
        out += [issuer_weight >= lo, issuer_weight <= hi]
    return out
