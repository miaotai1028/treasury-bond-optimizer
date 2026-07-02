"""
data_loader.py
--------------
Pulls real, publicly available market data to replace the placeholder dicts in
universe.py and factor_model.py. No API keys needed for any of this.

Sources used (all free, keyless):
    - US Treasury par yields (5/10/20/30Y)      -> FRED (DGS5, DGS10, DGS20, DGS30)
    - EUR risk-free curve (proxy for Bund)      -> ECB Data Portal, AAA-rated euro
                                                    area government bond spot curve
    - DE/FR/NL/BE 10Y yields (for spreads)      -> FRED (OECD "IRLTLT01" series)
    - EURUSD spot                               -> FRED (DEXUSEU)

Two things this deliberately does NOT try to source, because they need either a
paid feed or your own judgment call, not a public API:
    - benchmark_weight   -> needs an actual index provider (iBoxx / Bloomberg
                             Global Agg / FTSE WGBI). Public APIs don't publish
                             constituent weights.
    - expected_return_bp -> this *is* your alpha (carry/rolldown, mean-reversion,
                             discretionary view). See `spread_zscore()` below for
                             a starting point on the mean-reversion piece.

Known simplifications (read before trusting the output):
    1. DV01 here is a generic *par-bond* approximation (price=100, coupon=yield,
       reprice at yield +/- 0.5bp). It is NOT your OMS's real DV01 for the actual
       on-the-run ISIN, which trades away from par and has its own coupon/settle
       date. Swap in real portfolio-system DV01 as soon as you have it.
    2. NL/BE/FR spreads are estimated from a single 10Y OECD data point per
       country (monthly), then applied flat across all maturities of that
       issuer's buckets. Real curves aren't flat -- BE_15Y and BE_30Y do not
       actually share BE_5Y's spread vol. Fine as a first pass; get a real
       multi-tenor feed (Bloomberg/Refinitiv, or your OMS) to fix this properly.
    3. The ECB AAA curve is a euro-area composite (mostly Germany/Netherlands/
       Austria/Finland), not literally the German Bund curve. Close, not exact.
    4. OECD 10Y data is monthly, so spread-factor vol/corr is estimated at
       monthly frequency while USD/EUR level and EURUSD are estimated daily,
       and correlations are computed on a common monthly grid so all six
       factors are compared on the same dates.
"""

import numpy as np
import pandas as pd

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
ECB_API = "https://data-api.ecb.europa.eu/service/data/YC"


# ---------------------------------------------------------------------------
# 1. Raw data fetchers
# ---------------------------------------------------------------------------

def fetch_fred_series(series_ids, start="2015-01-01"):
    """Fetch one or more FRED series as a wide DataFrame indexed by date."""
    ids = ",".join(series_ids) if isinstance(series_ids, (list, tuple)) else series_ids
    url = f"{FRED_CSV}?id={ids}&cosd={start}"
    df = pd.read_csv(url)
    date_col = "observation_date" if "observation_date" in df.columns else "DATE"
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")  # FRED uses '.' for missing
    return df.dropna(how="all")


def fetch_ust_par_curve(start="2015-01-01"):
    """Daily UST par yields (%) for the maturities used in universe.py."""
    df = fetch_fred_series(["DGS5", "DGS10", "DGS20", "DGS30"], start=start)
    return df.rename(columns={"DGS5": 5, "DGS10": 10, "DGS20": 20, "DGS30": 30})


def fetch_eur_aaa_curve(start="2015-01-01"):
    """Daily euro-area AAA-rated government bond spot curve (%) from the ECB Data Portal."""
    key = "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_5Y+SR_10Y+SR_20Y+SR_30Y"
    url = f"{ECB_API}/{key}?format=csvdata&startPeriod={start}"
    raw = pd.read_csv(url)
    raw["TIME_PERIOD"] = pd.to_datetime(raw["TIME_PERIOD"])
    pivot = raw.pivot_table(index="TIME_PERIOD", columns="DATA_TYPE_FM", values="OBS_VALUE")
    pivot = pivot.rename(columns={"SR_5Y": 5, "SR_10Y": 10, "SR_20Y": 20, "SR_30Y": 30})
    pivot.index.name = "date"
    return pivot


def fetch_oecd_10y(start="2015-01-01"):
    """Monthly 10Y government bond yields (%) for DE/FR/NL/BE (OECD, via FRED)."""
    ids = {
        "Germany": "IRLTLT01DEM156N",
        "France": "IRLTLT01FRM156N",
        "Netherlands": "IRLTLT01NLM156N",
        "Belgium": "IRLTLT01BEM156N",
    }
    df = fetch_fred_series(list(ids.values()), start=start)
    return df.rename(columns={v: k for k, v in ids.items()})


def fetch_eurusd(start="2015-01-01"):
    """Daily EURUSD spot (FRED)."""
    df = fetch_fred_series(["DEXUSEU"], start=start)
    return df.rename(columns={"DEXUSEU": "EURUSD"})


# ---------------------------------------------------------------------------
# 2. DV01 -- generic par-bond approximation (see simplification #1 above)
# ---------------------------------------------------------------------------

def bond_price(yield_pct, maturity_years, coupon_pct, freq=2):
    """Price a bullet bond per 100 face value given a flat yield."""
    y = yield_pct / 100 / freq
    c = coupon_pct / 100 / freq * 100
    n = int(round(maturity_years * freq))
    cashflows = np.full(n, c)
    cashflows[-1] += 100
    discount = (1 + y) ** np.arange(1, n + 1)
    return float((cashflows / discount).sum())


def par_bond_dv01(yield_pct, maturity_years, freq=2, bump_bp=0.5):
    """DV01 per 100 face value: price change for a 1bp move, via central difference."""
    coupon_pct = yield_pct  # par bond: coupon set equal to yield
    up = bond_price(yield_pct + bump_bp / 100, maturity_years, coupon_pct, freq)
    dn = bond_price(yield_pct - bump_bp / 100, maturity_years, coupon_pct, freq)
    return (dn - up) / (2 * bump_bp)


# ---------------------------------------------------------------------------
# 3. Mean-reversion signal helper (for expected_return_bp)
# ---------------------------------------------------------------------------

def spread_zscore(spread_series: pd.Series, lookback: int = 24):
    """
    Z-score of the latest spread observation vs its own trailing history.
    `lookback` is in number of observations (24 monthly obs ~= 2 years for the
    OECD-based spread series this is meant to be used with).
    A large positive z-score = spread is historically wide -> potential tightening
    (long) view; large negative = spread is historically tight -> potential
    widening (short) view. This is a starting point, not a signal to trade blind.
    """
    window = spread_series.dropna().iloc[-lookback:]
    return (window.iloc[-1] - window.mean()) / window.std()


# ---------------------------------------------------------------------------
# 4. Empirical factor vols/correlations (replaces factor_model.py's placeholders)
# ---------------------------------------------------------------------------

def build_empirical_factor_data(start="2015-01-01"):
    """
    Returns (factor_vols: dict, factor_corr: DataFrame) in the same units/order
    factor_model.py expects: bp/year for rate & spread factors, % for FX.
    """
    ust_d = fetch_ust_par_curve(start)[10]
    eur_d = fetch_eur_aaa_curve(start)[10]
    fx_d = fetch_eurusd(start)["EURUSD"]
    oecd = fetch_oecd_10y(start)
    de = oecd["Germany"]
    spreads_m = pd.DataFrame({
        "NL_spread": oecd["Netherlands"] - de,
        "BE_spread": oecd["Belgium"] - de,
        "FR_spread": oecd["France"] - de,
    })

    # --- vols at each factor's native frequency ---
    usd_vol = (ust_d.diff() * 100).std() * np.sqrt(252)
    eur_vol = (eur_d.diff() * 100).std() * np.sqrt(252)
    fx_vol = fx_d.pct_change().std() * 100 * np.sqrt(252)
    spread_vol = (spreads_m.diff() * 100).std() * np.sqrt(12)

    vols = {
        "USD": usd_vol, "EUR": eur_vol, "EURUSD": fx_vol,
        "NL_spread": spread_vol["NL_spread"],
        "BE_spread": spread_vol["BE_spread"],
        "FR_spread": spread_vol["FR_spread"],
    }

    # --- correlations on a common monthly grid (see simplification #4) ---
    monthly_changes = pd.DataFrame({
        "USD": ust_d.resample("ME").last().diff() * 100,
        "EUR": eur_d.resample("ME").last().diff() * 100,
        "EURUSD": fx_d.resample("ME").last().pct_change() * 100,
    }).join(spreads_m.resample("ME").last().diff() * 100).dropna()

    corr = monthly_changes[["USD", "EUR", "NL_spread", "BE_spread", "FR_spread", "EURUSD"]].corr()
    return vols, corr


# ---------------------------------------------------------------------------
# 5. Assemble a real-data version of the buckets DataFrame from universe.py
# ---------------------------------------------------------------------------

def curve_yield_at(curve: pd.Series, maturity: float) -> float:
    """
    Linearly interpolate a yield curve (indexed by tenor in years) at an
    arbitrary maturity -- needed because buckets can sit between fetched
    curve points (e.g. Belgium's 15Y bucket vs a 5/10/20/30Y fetched grid).
    """
    tenors = np.array(sorted(curve.index))
    return float(np.interp(maturity, tenors, curve[tenors].values))


def build_universe_from_data(benchmark_weights: dict, expected_returns: dict, start="2015-01-01"):
    """
    Rebuilds the `buckets` DataFrame from universe.py with real DV01s, keeping
    the same structure/columns so it's a drop-in replacement.

    benchmark_weights / expected_returns are still supplied by you -- see the
    module docstring for why those can't be pulled from a free public API.
    """
    from universe import buckets as structure  # issuer/maturity/factor mapping only

    ust = fetch_ust_par_curve(start).iloc[-1]     # latest available yields
    eur = fetch_eur_aaa_curve(start).iloc[-1]
    oecd = fetch_oecd_10y(start).iloc[-1]

    freq_map = {"UST": 2, "Germany": 1, "Netherlands": 1, "Belgium": 1, "France": 1}
    # Use the relevant curve's yield at each bucket's maturity as the par-bond yield.
    # NL/BE/FR don't have their own multi-tenor public curve here, so we adjust the
    # EUR (Bund-proxy) curve yield by that issuer's latest 10Y spread -- flat across
    # maturities (see simplification #2).
    spread_10y = {
        "Netherlands": oecd["Netherlands"] - oecd["Germany"],
        "Belgium": oecd["Belgium"] - oecd["Germany"],
        "France": oecd["France"] - oecd["Germany"],
    }

    buckets = structure.copy()
    dv01s = []
    for bucket_id, row in buckets.iterrows():
        m = row["maturity"]
        if row["issuer"] == "UST":
            y = curve_yield_at(ust, m)
        elif row["issuer"] == "Germany":
            y = curve_yield_at(eur, m)
        else:
            y = curve_yield_at(eur, m) + spread_10y[row["issuer"]]
        dv01s.append(par_bond_dv01(y, m, freq=freq_map[row["issuer"]]))

    buckets["dv01"] = dv01s
    buckets["benchmark_weight"] = buckets.index.map(benchmark_weights)
    buckets["benchmark_weight"] = buckets["benchmark_weight"] / buckets["benchmark_weight"].sum()
    buckets["expected_return_bp"] = buckets.index.map(expected_returns).fillna(0.0)
    return buckets


if __name__ == "__main__":
    pd.set_option("display.width", 120)

    print("Fetching empirical factor data...")
    vols, corr = build_empirical_factor_data()
    print("\nEmpirical factor vols (bp/yr, or % for EURUSD):")
    print(pd.Series(vols).round(1))
    print("\nEmpirical factor correlation matrix:")
    print(corr.round(2))

    print("\nRebuilding universe with real DV01s...")
    # Reuse the placeholder benchmark/return dicts from universe.py until you
    # have a real index feed and your own view -- only DV01 and the factor
    # model get upgraded to real data here.
    from universe import benchmark_weights_placeholder, expected_return_placeholder
    buckets = build_universe_from_data(benchmark_weights_placeholder, expected_return_placeholder)
print(buckets[["issuer", "maturity", "dv01", "benchmark_weight", "expected_return_bp"]].to_string())
