# Plan: S-REIT interest-cost scenarios (Proposal 4.8; written before any REIT result was computed, 19 Dec 2026)

**Question.** If SORA follows the paths the three models simulate, how much would each REIT's interest bill change over the
next year, and does the choice of model change the answer an investor or regulator would act on?

**Status of the numbers.** A one-year horizon cannot be validated with these data (about two separate years; see
`PLAN_HORIZONS.md`). At 60 days the random walk's bands were far too wide and M0 / M1 expected SORA to stay too high.
So every figure here is a **scenario**, not a validated cost-at-risk, and the spread between models is part of the answer.

## REITs
Six SGX REITs, mostly Singapore property, debt mostly in SGD, hedging from about 50% to 80% fixed: Frasers Centrepoint Trust,
CapitaLand Integrated Commercial Trust, Suntec REIT, Keppel REIT, Alpha Integrated REIT, Far East Hospitality Trust.
Data: `data/sreits.csv`, every figure with its document, page and status; figures not confirmed in the REIT's own filing are
flagged and reported as such.

## Rates
| Choice | Value |
|---|---|
| Models | RW, M0, M1 (as `PLAN_HORIZONS.md`: 8 lags, 500-day window, no break, no MAS stance) |
| Shocks | `garch` (GARCH(1,1)-t) primary; `normal` (the proposal's Vasicek) for comparison |
| Paths | 10,000 daily paths over 252 business days from the last date of the data |
| SOFR in M1 | drawn from its recent history (primary); plus scenarios hold / +100 bp / -100 bp over 3 months |
| Loan rate | SGD floating loans reprice on compounded SORA: proxied by the average of SORA over the previous 63 business days |

## From rates to cost (per REIT, per path)
* Change in the year's interest = floating SGD debt x (average over the year of the 63-day SORA average - its value today).
  Floating SGD debt = total borrowings x share in SGD x (1 - share fixed or hedged).
* Held fixed for the year: the debt, the hedges, the loan margins. Debt that matures and is refinanced is NOT repriced
  (stated as a limitation; it would add to the cost when rates rise).
* Reported per REIT and model: mean, 95th and 99th percentile of the change in interest (S$ m), the same as % of
  distributable income (about the % change in DPU), and the interest coverage ratio at the 95th percentile.

## Check against the REITs' own numbers
Every REIT must disclose how +100 bp changes its distributions. The same +100 bp, put through the formula above, should give a
similar figure. Differences are reported, with the likely reason (e.g. the REIT counts non-SGD floating debt).

## Not allowed after seeing the results
Changing the REITs, the models, the horizon, the loan-rate proxy or the formula. Extra runs are labelled exploratory.
