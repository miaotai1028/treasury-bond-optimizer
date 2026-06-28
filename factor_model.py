"""
factor_model.py
----------------
Builds the bucket-level covariance matrix Sigma from a small set of underlying risk factors,
rather than estimating covariance directly between all 18 buckets (which would need a lot of
clean historical data and would be numerically unstable given how correlated adjacent
maturities are).

Model:  r_i = beta_i' f + epsilon_i
        Sigma = B F B' + D

Where:
    F = covariance matrix of the factors themselves (small, e.g. 7x7)
    B = matrix of bucket betas to each factor   (18 x 7)
    D = diagonal matrix of idiosyncratic (bucket-specific) variances

This file has placeholder factor volatilities/correlations -- swap these for your empirical
estimates later. The *structure* (which bucket loads on which factor) comes from universe.py
and won't need to change when you plug in real numbers.
"""

import numpy as np
import pandas as pd
from universe import buckets

# ---------------------------------------------------------------------------
# 1. Define the factor list
# ---------------------------------------------------------------------------
RATE_FACTORS = ["USD", "EUR"]
SPREAD_FACTORS = ["NL_spread", "BE_spread", "FR_spread"]
FX_FACTORS = ["EURUSD"]
ALL_FACTORS = RATE_FACTORS + SPREAD_FACTORS + FX_FACTORS

# ---------------------------------------------------------------------------
# 2. Factor volatilities (placeholder, annualized, in bp for rate/spread factors,
#    in % for FX) -- replace with real estimates from historical data later.
# ---------------------------------------------------------------------------
factor_vol_placeholder = {
    "USD":        80.0,   # bp/year, parallel shift vol for USD rates
    "EUR":        70.0,   # bp/year, parallel shift vol for EUR rates
    "NL_spread":  8.0,    # bp/year, NL-Bund spread vol
    "BE_spread":  12.0,   # bp/year, BE-Bund spread vol (wider than NL -- more issuance/political noise)
    "FR_spread":  15.0,   # bp/year, FR-Bund spread vol
    "EURUSD":     8.0,    # % per year, FX vol
}

# ---------------------------------------------------------------------------
# 3. Factor correlation matrix (placeholder)
# ---------------------------------------------------------------------------
# Rough, sensible priors:
#  - USD and EUR rates: positively correlated (global rate cycles move together) but not 1:1
#  - Spread factors: weakly positively correlated with each other (common "EGB risk-off" beta),
#    NL/BE more correlated with each other than with FR (geographic/credit similarity)
#  - Spread factors roughly uncorrelated with rate level (spreads can widen/tighten in any rate regime)
#  - FX weakly correlated with EUR rates (rate differentials drive some FX moves)
factor_corr_placeholder = pd.DataFrame(
    np.array([
        # USD    EUR    NL_sp  BE_sp  FR_sp  EURUSD
        [1.00,  0.55,  0.00,  0.00,  0.00,  -0.10],   # USD
        [0.55,  1.00,  0.05,  0.05,  0.05,   0.15],   # EUR
        [0.00,  0.05,  1.00,  0.40,  0.35,   0.00],   # NL_spread
        [0.00,  0.05,  0.40,  1.00,  0.45,   0.00],   # BE_spread
        [0.00,  0.05,  0.35,  0.45,  1.00,   0.00],   # FR_spread
        [-0.10, 0.15,  0.00,  0.00,  0.00,   1.00],   # EURUSD
    ]),
    index=ALL_FACTORS, columns=ALL_FACTORS,
)

def build_factor_covariance(vols: dict = None, corr: pd.DataFrame = None) -> pd.DataFrame:
    """Combine vols + correlation into a factor covariance matrix F."""
    vols = vols or factor_vol_placeholder
    corr = corr if corr is not None else factor_corr_placeholder
    vol_vec = np.array([vols[f] for f in ALL_FACTORS])
    cov = corr.values * np.outer(vol_vec, vol_vec)
    return pd.DataFrame(cov, index=ALL_FACTORS, columns=ALL_FACTORS)


def build_beta_matrix(idio_vol_bp: float = 5.0) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build the bucket-by-factor beta matrix B, and the idiosyncratic vol vector.

    Beta convention:
      - rate_factor beta = bucket's DV01 (scaled) -- a parallel move in the relevant
        rate factor (in bp) moves the bucket's return by DV01 * move, in currency terms.
        Here we work in *bp of return* terms for simplicity: beta = 1.0 on its own rate
        factor (every bucket fully loads on its own curve's level factor), since the
        rate factor is already defined in the same currency/duration space as the bucket.
        Differences in actual sensitivity (5Y moves less in price than 30Y for the same
        yield change) are captured separately via DV01 when translating to P&L --
        see optimizer.py where DV01 scales bp-volatility into money terms.
      - spread_factor beta = 1.0 if the bucket loads on that spread factor, else 0
      - fx_factor beta = 1.0 if unhedged exposure to that FX factor, else 0 (set to 0 here
        since we assume FX-hedged EGB exposure -- flip to 1.0 per bucket if you run unhedged)
    """
    B = pd.DataFrame(0.0, index=buckets.index, columns=ALL_FACTORS)
    for bucket_id, row in buckets.iterrows():
        B.loc[bucket_id, row["rate_factor"]] = 1.0
        if pd.notna(row["spread_factor"]):
            B.loc[bucket_id, row["spread_factor"]] = 1.0
        # FX hedged by default -- see docstring. Toggle here if needed:
        # if pd.notna(row["fx_factor"]):
        #     B.loc[bucket_id, row["fx_factor"]] = 1.0

    idio_vol = pd.Series(idio_vol_bp, index=buckets.index)  # bp/year idiosyncratic vol per bucket
    return B, idio_vol


def build_bucket_covariance(idio_vol_bp: float = 5.0) -> pd.DataFrame:
    """
    Sigma = B F B' + D
    Returned in bp^2 units (i.e. sqrt(diagonal) gives annualized bp vol per bucket).
    """
    F = build_factor_covariance()
    B, idio_vol = build_beta_matrix(idio_vol_bp=idio_vol_bp)
    sigma_systematic = B.values @ F.values @ B.values.T
    D = np.diag(idio_vol.values ** 2)
    sigma = sigma_systematic + D
    return pd.DataFrame(sigma, index=buckets.index, columns=buckets.index)


if __name__ == "__main__":
    Sigma = build_bucket_covariance()
    vols = np.sqrt(np.diag(Sigma))
    print("Annualized bucket return vol (bp):")
    print(pd.Series(vols, index=Sigma.index).round(1))
    print("\nSample correlation between Netherlands_30Y and Germany_30Y:")
    corr_nl_de = Sigma.loc["Netherlands_30Y", "Germany_30Y"] / (
        np.sqrt(Sigma.loc["Netherlands_30Y", "Netherlands_30Y"]) *
        np.sqrt(Sigma.loc["Germany_30Y", "Germany_30Y"])
    )
    print(round(corr_nl_de, 3))
