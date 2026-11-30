# Plan: longer-horizon risk test (written before any result was computed, 30 Nov 2026)

**Question.** Are the SORA risk lines (VaR) still reliable at 5, 20 and 60 business days, and does the GARCH volatility model
still help there? (At 1 day it was the best-calibrated method, but it was chosen after looking at the same days.)

**What is already known from these data** (so this is not a blind test): the 1-day VaR results, the point-forecast race at
1 / 20 / 60 days (the random walk has the smallest error), and the 20-day VaR of the direct-forecast models without GARCH.

## Fixed choices

| Choice | Value |
|---|---|
| Models | RW (no drift), M0, M1 (SOFR + FX, no break, no MAS stance) |
| Estimation | daily ECM by OLS on a rolling window of 500 days; 8 lags of dr (the BIC choice of `run_m1.py`) |
| Volatility, `normal` | constant variance, Gaussian shocks (the proposal's Vasicek assumption): the benchmark |
| Volatility, `garch` | GARCH(1,1)-t on the window's residuals, re-estimated every 20 origins, filtered daily |
| Forecast | 5,000 day-by-day simulated paths from each origin; the VaR is a quantile of the paths |
| SOFR and FX in M1 | not known in advance: daily (SOFR change, FX return) pairs are drawn from the window, demeaned (no trend assumed) |
| Targets | the SORA level 5, 20 and 60 days ahead, and the average of SORA over the next 60 days (`avg60`) |
| Origins | every day for the loss comparison; every h days (first origin = first possible) for the breach tests |
| Seed | 2027 |

## Scoring, in order of importance

1. **Primary:** quantile (tick) loss of the **up** tail at **95%** (rates rise = the REIT borrower's risk), for the 4 targets.
   * family A (12 tests): `garch` better than `normal`, for each model and target;
   * family B (12 tests): under `garch`, M0 vs RW, M1 vs RW and M1 vs M0, for each target.
   One-sided tests that the second is better. Overlapping origins: Newey-West t with h - 1 lags, p-value from a simulated
   reference distribution with the same overlap and sample size. Holm correction within each family, 5%.
2. **Secondary (descriptive, no claims):** the down tail, the 99% level, breach counts with the exact binomial test on
   non-overlapping origins, the breach rate over all origins, and the RMSE of the path mean.

Whatever comes out is reported. A pass at 60 days is weak evidence (about 12 separate periods): the power of the breach test
is printed next to it. One year is **not** tested (about 2 separate periods); a 1-year REIT figure is a scenario.

## Not allowed after seeing the results

Changing the models, window, lags, number of targets, the primary tail / level, or the correction. Any extra run is labelled
as exploratory.
