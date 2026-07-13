"""
factor_model.py
----------------
Builds the bucket-level covariance matrix Sigma from a small set of underlying risk factors,
rather than estimating covariance directly between all 18 buckets (which would need a lot of
clean historical data and would be numerically unstable given how correlated adjacent
maturities are).

Model: r_i = beta_i' f + epsilon_i
Sigma = B F B' + D

Where:
  F = covariance matrix of the factors themselves (small, e.g. 7x7)
  B = matrix of bucket betas to each factor (18 x 7)
  D = diagonal matrix of idiosyncratic (bucket-specific) variances

This file has placeholder factor volatilities/correlations -- swap these for your empirical
estimates later. The *structure* (which bucket loads on which factor) comes from universe.py
and won't need to change when you plug in real numbers.
"""

import numpy as np
import pandas as pd

from universe import buckets

RATE_FACTORS = ["USD", "EUR"]
SPREAD_FACTORS = ["NL_spread", "BE_spread", "FR_spread"]
FX_FACTORS = ["EURUSD"]
ALL_FACTORS = RATE_FACTORS + SPREAD_FACTORS + FX_FACTORS

factor_vol_placeholder = {
    "USD": 80.0,
    "EUR": 70.0,
    "NL_spread": 8.0,
    "BE_spread": 12.0,
    "FR_spread": 15.0,
    "EURUSD": 8.0,
}

factor_corr_placeholder = pd.DataFrame(
    np.array([
        [1.00, 0.55, 0.00, 0.00, 0.00, -0.10],
        [0.55, 1.00, 0.05, 0.05, 0.05, 0.15],
        [0.00, 0.05, 1.00, 0.40, 0.35, 0.00],
        [0.00, 0.05, 0.40, 1.00, 0.45, 0.00],
        [0.00, 0.05, 0.35, 0.45, 1.00, 0.00],
        [-0.10, 0.15, 0.00, 0.00, 0.00, 1.00],
    ]),
    index=ALL_FACTORS, columns=ALL_FACTORS,
)


def build_factor_covariance(vols: dict = None, corr: pd.DataFrame = None) -> pd.DataFrame:
    vols = vols or factor_vol_placeholder
    corr = corr if corr is not None else factor_corr_placeholder
    vol_vec = np.array([vols[f] for f in ALL_FACTORS])
    cov = corr.values * np.outer(vol_vec, vol_vec)
    return pd.DataFrame(cov, index=ALL_FACTORS, columns=ALL_FACTORS)


def build_beta_matrix(idio_vol_bp: float = 5.0):
    B = pd.DataFrame(0.0, index=buckets.index, columns=ALL_FACTORS)
    for bucket_id, row in buckets.iterrows():
        B.loc[bucket_id, row["rate_factor"]] = 1.0
        if pd.notna(row["spread_factor"]):
            B.loc[bucket_id, row["spread_factor"]] = 1.0
    idio_vol = pd.Series(idio_vol_bp, index=buckets.index)
    return B, idio_vol


def build_bucket_covariance(idio_vol_bp: float = 5.0) -> pd.DataFrame:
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
