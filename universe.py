"""
universe.py
-----------
Defines the investable universe: each bucket is one (issuer, maturity) pair.
Each bucket carries the metadata the optimizer needs:
    - DV01 (per 1 unit of notional, or per 100 face -- pick one convention and stay consistent)
    - factor betas (rate factor, spread factor, FX factor)
    - benchmark weight (what the index holds)
    - expected excess return (your view -- carry/rolldown, mean reversion signal, discretionary)

This is deliberately just data. No optimization logic lives here, so you can edit/extend
the universe (add Italy, add 7Y points, etc.) without touching the optimizer code.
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
    # issuer,    maturity, rate_factor, spread_factor, fx_factor
    ("UST",       5,  "USD", None,        None),
    ("UST",      10,  "USD", None,        None),
    ("UST",      20,  "USD", None,        None),
    ("UST",      30,  "USD", None,        None),

    ("Germany",   5,  "EUR", None,        "EURUSD"),
    ("Germany",  10,  "EUR", None,        "EURUSD"),
    ("Germany",  20,  "EUR", None,        "EURUSD"),
    ("Germany",  30,  "EUR", None,        "EURUSD"),

    ("Netherlands", 5,  "EUR", "NL_spread", "EURUSD"),
    ("Netherlands", 10, "EUR", "NL_spread", "EURUSD"),
    ("Netherlands", 30, "EUR", "NL_spread", "EURUSD"),

    ("Belgium",   5,  "EUR", "BE_spread", "EURUSD"),
    ("Belgium",  10,  "EUR", "BE_spread", "EURUSD"),
    ("Belgium",  15,  "EUR", "BE_spread", "EURUSD"),
    ("Belgium",  30,  "EUR", "BE_spread", "EURUSD"),

    ("France",    5,  "EUR", "FR_spread", "EURUSD"),
    ("France",   10,  "EUR", "FR_spread", "EURUSD"),
    ("France",   30,  "EUR", "FR_spread", "EURUSD"),
], columns=["issuer", "maturity", "rate_factor", "spread_factor", "fx_factor"])

buckets["bucket_id"] = buckets["issuer"] + "_" + buckets["maturity"].astype(str) + "Y"
buckets = buckets.set_index("bucket_id")

# ---------------------------------------------------------------------------
# 2. DV01 per bucket (placeholder values -- replace with your portfolio system's numbers)
# ---------------------------------------------------------------------------
# Convention here: DV01 per 100 notional, in EUR for EUR-curve bonds and USD for UST,
# i.e. price change for a 1bp parallel move, per 100 face value.
# Roughly increasing with maturity -- replace with real figures.
dv01_placeholder = {
    5: 0.045,
    10: 0.085,
    15: 0.115,
    20: 0.150,
    30: 0.190,
}
buckets["dv01"] = buckets["maturity"].map(dv01_placeholder)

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
# 4. Expected excess returns (your views -- placeholder zeros except where you have a thesis)
# ---------------------------------------------------------------------------
# This is where carry/rolldown or your z-score-driven view goes.
# Placeholder: small positive view on Netherlands (scarcity thesis), small negative on Belgium
# (supply pressure), zero elsewhere. Units: bp of excess return over the horizon.
expected_return_placeholder = {b: 0.0 for b in buckets.index}
expected_return_placeholder["Netherlands_30Y"] = 8.0   # bp, scarcity view
expected_return_placeholder["Belgium_15Y"] = -6.0       # bp, supply pressure view
expected_return_placeholder["France_10Y"] = -3.0        # bp, placeholder illustrative view
expected_return_placeholder["Germany_5Y"] = 2.0          # bp, placeholder illustrative view
buckets["expected_return_bp"] = buckets.index.map(expected_return_placeholder)

if __name__ == "__main__":
    pd.set_option("display.width", 120)
    print(buckets)
