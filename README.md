# UST + EGB Relative Value Optimizer

A benchmark-relative (active-weight) mean-variance optimizer for a universe of
US Treasuries and European government bonds, using a factor model for the
covariance matrix. Built to be extended with real DV01s, real benchmark
weights, and real historical covariance.

## Files

| File | What it does |
|---|---|
| `universe.py` | Defines the investable universe: every (issuer, maturity) bucket, its DV01, its benchmark weight, and your expected-return view. **This is the file you edit most often.** |
| `factor_model.py` | Builds the bucket-by-bucket covariance matrix from a small set of underlying factors (rate level per currency, spread per issuer, FX) rather than estimating it directly. Swap this for empirical covariance later -- see "Swapping in real data" below. |
| `optimizer.py` | The actual optimization: maximizes active return subject to a tracking error cap and position bounds. Uses `cvxpy`. |
| `efficient_frontier.py` | Sweeps the tracking-error budget and plots the best achievable active return at each level -- this is how you pick a sensible TE limit for a real mandate. |
| `plot_positions.py` | Bar chart of portfolio weight vs. benchmark weight per bucket, so you can see at a glance where the optimizer has taken active positions. |

Run any file directly to see its output, e.g. `python3 optimizer.py`.

## The math, in one place

Decision variable: **active weight** $x_i$ = portfolio weight $-$ benchmark
weight, for each bucket $i$. We optimize active weights rather than absolute
weights because the objective is explicitly benchmark-relative.

$$\max_x \;\; x^\top \mu \;-\; \lambda \, x^\top \Sigma x$$

subject to

- $\sum_i x_i = 0$ — fully invested, active weights net to zero against the benchmark
- $\sqrt{x^\top \Sigma x} \le TE_{max}$ — tracking error cap
- $-b_i \le x_i \le active\_bound$ if long-only — can't go net short an actual bond, only underweight it to zero
- $|x_i| \le active\_bound$ — per-bucket active weight cap, to prevent the optimizer concentrating everything into 1-2 highly-correlated buckets

In the current setup `risk_aversion (lambda)` defaults to 0, meaning risk
control is done entirely through the hard TE cap rather than also penalizing
variance in the objective. This is deliberate -- doing both at once
double-counts risk aversion and makes the TE cap's meaning ambiguous. If you
want a "soft" risk preference *within* the TE-feasible region (e.g. prefer
lower-risk solutions among those that are similarly good on return), set
`risk_aversion > 0`.

### The factor model
decompose relative factors: level rate, slop, curvature, spread,liquidity etc.
Rather than estimating covariance directly between e.g. UST_30Y and
Belgium_15Y (noisy, needs lots of clean aligned history, and gets worse the
more buckets you add), we decompose each bucket's return into a small number
of common factors:

$$r_i = \beta_{i,\text{rate}} f_{\text{rate}} + \beta_{i,\text{spread}} f_{\text{spread}} + \epsilon_i$$

$$\Sigma = B F B^\top + D$$

- $F$ = covariance of the ~6 underlying factors (small, easy to estimate well)
- $B$ = each bucket's loading on each factor (mostly 0/1 given the structure -- a UST bucket loads 1.0 on the USD rate factor and 0 on everything EUR/spread-related)
- $D$ = idiosyncratic (bucket-specific) variance not explained by the factors

This is the same logic as the **landspread structure** in your DSL/Bund/OLO
trade: the NL leg vs. Bund isolates the NL spread factor, the Bund vs. OLO leg
isolates the BE spread factor, and the rate-level factor cancels out in both
legs because they're duration-matched. The optimizer is doing the same
decomposition, just simultaneously across the whole universe instead of one
hand-built pair at a time.

## What's a placeholder right now (and needs real numbers)

Everything market-data-related in `universe.py` and `factor_model.py` is a
placeholder, clearly marked in comments:

1. **DV01s** — currently a rough function of maturity only. Replace
   `dv01_placeholder` with actual DV01s per bucket from your portfolio system.
2. **Benchmark weights** — currently invented numbers that sum to 1. Replace
   with actual index composition (Bloomberg/iBoxx EGBI or whatever benchmark
   your mandate uses).
3. **Expected returns (`expected_return_bp`)** — this is where your views go:
   carry/rolldown, z-score-driven mean reversion signals from your dashboard,
   or discretionary calls like the NL scarcity thesis. Currently only 4 of 18
   buckets have a nonzero view; this is realistic (you won't have a strong
   view on every single bucket) but means the optimizer can't use much of any
   TE budget beyond ~5bp before the per-bucket bound binds instead — see the
   efficient frontier output for what this looks like in practice.
4. **Factor volatilities and correlations** — currently sensible-looking
   guesses, not fitted to data.

## Swapping in real historical data later

with real time series:

1. Compute historical bucket-level returns for each (issuer, maturity) pair.
2. Either:
   - **(a) Fit the factor model properly**: regress each bucket's returns on
     your chosen factors (rate level per curve, spread per issuer) to get
     real betas instead of the 0/1 placeholders, and compute $F$ as the
     empirical covariance of the factors themselves. Keep `build_beta_matrix`'s
     *structure* (which bucket loads on which factor) — just replace the
     values.
   - **(b) Skip the factor model entirely** and compute the empirical
     bucket-by-bucket covariance matrix directly (`returns_df.cov()`), then
     feed that straight into `optimizer.py` in place of
     `build_bucket_covariance()`'s output. The optimizer code doesn't care
     where $\Sigma$ comes from — this is exactly why the two are kept in
     separate files.
3. Sanity-check the resulting correlations look sensible (e.g. adjacent
   maturities on the same curve should be 0.9+ correlated; spread factors
   across issuers should be lower).

## Known rough edges

- The solver (`CLARABEL`) occasionally throws an `optimal_inaccurate` warning
  at very tight TE budgets (the constraint boundary becomes near-degenerate).
  The code automatically retries with `SCS` in that case, and the resulting
  numbers are correct (verified: realized TE matches the requested cap to 3
  decimal places) — the warning is solver chatter, not a wrong answer. If it
  bothers you, install ECOS (`pip install ecos`) for a solver that tends not
  to hit this edge case.
- FX is currently modeled as fully hedged (EGB FX betas are defined but set
  to 0 in `build_beta_matrix`). If you ever run an unhedged sleeve, flip the
  commented-out lines in that function.
- Sovereign credit ratings drift over time (e.g. France's rating path over
  the last decade) — don't hardcode rating buckets into the universe
  structure; treat rating as metadata you check periodically, not a fixed
  category.
