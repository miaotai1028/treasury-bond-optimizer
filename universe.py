"""
universe.py
-----------
Defines the investable universe: each bucket is one (issuer, maturity) pair.

Each bucket carries the metadata the optimizer needs:
- DV01 / OAD (per 1 unit of notional, or per 100 face -- pick one convention and stay consistent)
- Key-rate duration (KRD) contribution at each of a fixed set of curve tenors,
  derived from OAD by linear interpolation between the two nearest tenor nodes.
- factor betas (rate factor, spread factor, FX factor)
- benchmark weight (what the index holds)
- current weight (what you actually hold today -- needed for turnover; defaults
  to the benchmark weight if you have no legacy book, see note below)
- expected excess return (your view -- carry/rolldown, mean reversion signal, discretionary)

This is deliberately just data. No optimization logic lives here, so you can
edit/extend the universe (add Italy, add 7Y points, etc.) without touching the
optimizer code.
"""

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# 1. Define the buckets
# ---------------------------------------------------------------------------
# Each row = one tradeable bucket. issuer + maturity uniquely identifies it.
# rate_factor: which rate-level factor this bucket loads on ('USD' or 'EUR')
# spread_factor: which spread factor it loads on (None for the benchmark issuer, e.g. Germany)
# fx_factor: which FX factor it loads on (None if hedged / home currency)

buckets = pd.DataFrame([
    # issuer, maturity, rate_factor, spread_factor, fx_factor
    ("UST", 5, "USD", None, None),
    ("UST", 10, "USD", None, None),
    ("UST", 20, "USD", None, None),
    ("UST", 30, "USD", None, None),
    ("Germany", 5, "EUR", None, "EURUSD"),
    ("Germany", 10, "EUR", None, "EURUSD"),
    ("Germany", 20, "EUR", None, "EURUSD"),
    ("Germany", 30, "EUR", None, "EURUSD"),
    ("Netherlands", 5, "EUR", "NL_spread", "EURUSD"),
    ("Netherlands", 10, "EUR", "NL_spread", "EURUSD"),
    ("Netherlands", 30, "EUR", "NL_spread", "EURUSD"),
    ("Belgium", 5, "EUR", "BE_spread", "EURUSD"),
    ("Belgium", 10, "EUR", "BE_spread", "EURUSD"),
    ("Belgium", 15, "EUR", "BE_spread", "EURUSD"),
    ("Belgium", 30, "EUR", "BE_spread", "EURUSD"),
    ("France", 5, "EUR", "FR_spread", "EURUSD"),
    ("France", 10, "EUR", "FR_spread", "EURUSD"),
    ("France", 30, "EUR", "FR_spread", "EURUSD"),
], columns=["issuer", "maturity", "rate_factor", "spread_factor", "fx_factor"])

buckets["bucket_id"] = buckets["issuer"] + "_" + buckets["maturity"].astype(str) + "Y"
buckets = buckets.set_index("bucket_id")

# ---------------------------------------------------------------------------
# 2. DV01 / OAD per bucket (placeholder values -- replace with real portfolio system's numbers)
# ---------------------------------------------------------------------------
# Convention here: DV01 per 100 notional, in EUR for EUR-curve bonds and USD for UST,
# i.e. price change for a 1bp parallel move, per 100 face value.
# "OAD" (option-adjusted duration) is used interchangeably with DV01 here --
# for a bullet govie with no embedded optionality, OAD and DV01-derived duration
# are the same thing for our purposes. Kept as two column names (`dv01`, `oad`)
# only because PORT-style screens label the constraint "OAD" specifically.
dv01_placeholder = {
    5: 0.045,
    10: 0.085,
    15: 0.115,
    20: 0.150,
    30: 0.190,
}
buckets["dv01"] = buckets["maturity"].map(dv01_placeholder)
buckets["oad"] = buckets["dv01"]  # alias -- see note above

# ---------------------------------------------------------------------------
# 2b. Key-rate duration (KRD) split, by linear interpolation to the nearest
#     tenor nodes -- mirrors PORT's "KRD 5Y / 10Y / 20Y / 30Y" constraint rows.
# ---------------------------------------------------------------------------
KRD_TENORS = (5, 10, 20, 30)


def _split_to_krd(maturity: float, value: float, tenors=KRD_TENORS) -> dict:
    """
    Allocate `value` (typically OAD) across the two nearest key-rate tenor
    nodes by linear interpolation on maturity. A bucket sitting exactly on a
    node gets 100% weight there; a bucket between two nodes (e.g. Belgium's
    15Y) splits proportionally (e.g. 50/50 between the 10Y and 20Y nodes).
    This is a simplification of true key-rate duration (which would come from
    bumping each par-curve node and repricing) but is a reasonable proxy when
    all you have is a single effective duration per bucket.
    """
    tenors = sorted(tenors)
    result = {t: 0.0 for t in tenors}
    if maturity <= tenors[0]:
        result[tenors[0]] = value
        return result
    if maturity >= tenors[-1]:
        result[tenors[-1]] = value
        return result
    for lo, hi in zip(tenors[:-1], tenors[1:]):
        if lo <= maturity <= hi:
            w_hi = (maturity - lo) / (hi - lo)
            result[lo] = value * (1 - w_hi)
            result[hi] = value * w_hi
            break
    return result


_krd = buckets.apply(lambda row: _split_to_krd(row["maturity"], row["oad"]), axis=1)
for t in KRD_TENORS:
    buckets[f"krd_{t}y"] = _krd.apply(lambda d: d[t])

KRD_COLUMNS = [f"krd_{t}y" for t in KRD_TENORS]

# ---------------------------------------------------------------------------
# 3. Benchmark weights (placeholder -- replace with actual index composition)
# ---------------------------------------------------------------------------
# Toy benchmark: market-cap-like weights, heavier in UST and Germany/France (larger issuers),
# lighter in Netherlands/Belgium. These should sum to 1.0.
benchmark_weights_placeholder = {
    "UST_5Y": 0.13, "UST_10Y": 0.11, "UST_20Y": 0.05, "UST_30Y": 0.05,
    "Germany_5Y": 0.10, "Germany_10Y": 0.09, "Germany_20Y": 0.03, "Germany_30Y": 0.03,
    "Netherlands_5Y": 0.03, "Netherlands_10Y": 0.025, "Netherlands_30Y": 0.015,
    "Belgium_5Y": 0.02, "Belgium_10Y": 0.02, "Belgium_15Y": 0.015, "Belgium_30Y": 0.01,
    "France_5Y": 0.11, "France_10Y": 0.10, "France_30Y": 0.06,
}
buckets["benchmark_weight"] = buckets.index.map(benchmark_weights_placeholder)
# Normalize defensively so this always sums to exactly 1.0 regardless of hand-typed placeholders
buckets["benchmark_weight"] = buckets["benchmark_weight"] / buckets["benchmark_weight"].sum()
assert abs(buckets["benchmark_weight"].sum() - 1.0) < 1e-9, "Benchmark weights must sum to 1"

# ---------------------------------------------------------------------------
# 3b. Current / initial portfolio weights -- needed for a turnover constraint.
# ---------------------------------------------------------------------------
# NOTE: this is a real assumption, not a cosmetic placeholder. Turnover is
# defined relative to what you *actually hold today*, which is not
# necessarily the benchmark. Defaulting current_weight = benchmark_weight
# means "assume we're starting from a clean, benchmark-tracking book" -- if
# you have an existing portfolio that has already drifted from the benchmark,
# replace this column with your real current holdings before using
# `turnover_constraint` in constraints.py, or the turnover number will be
# meaningless.
buckets["current_weight"] = buckets["benchmark_weight"]

# ---------------------------------------------------------------------------
# 4. Expected excess returns (personal views -- placeholder zeros except where there is a thesis)
# ---------------------------------------------------------------------------
# This is where carry/rolldown or z-score-driven view goes.
# Placeholder: small positive view on Netherlands (scarcity issuance), small negative on Belgium
# (supply pressure), zero elsewhere. Units: bp of excess return over the horizon.
expected_return_placeholder = {b: 0.0 for b in buckets.index}
expected_return_placeholder["Netherlands_30Y"] = 8.0  # bp, scarcity view
expected_return_placeholder["Belgium_15Y"] = -6.0  # bp, supply pressure view
expected_return_placeholder["France_10Y"] = -3.0  # bp, placeholder illustrative view
expected_return_placeholder["Germany_5Y"] = 2.0  # bp, placeholder illustrative view
buckets["expected_return_bp"] = buckets.index.map(expected_return_placeholder)

# ---------------------------------------------------------------------------
# 5. Issuer-level aggregate bounds -- mirrors PORT's "Security Properties" rows
#    (DBR Govt 30-60%, NETHER Govt 10-30%, RAGB/RFGB/BGB Govt 0-20%, etc).
# ---------------------------------------------------------------------------
# Format: issuer -> (min, max, relative_to_benchmark)
#   relative_to_benchmark=False -> min/max are absolute portfolio weight bounds
#   relative_to_benchmark=True  -> min/max are multiples of that issuer's benchmark weight
# These numbers are illustrative -- set them to match your actual mandate rules.
issuer_bounds_placeholder = {
    "Germany":     (0.30, 0.60, False),  # core holding, absolute band
    "Netherlands": (0.10, 0.30, False),
    "Belgium":     (0.00, 0.20, False),
    "France":      (0.00, 0.20, False),
    "UST":         (0.50, 1.50, True),   # 0.5x - 1.5x its own benchmark weight
}

if __name__ == "__main__":
    pd.set_option("display.width", 160)
    print(buckets)
