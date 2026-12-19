# sora

SSEF 2027: is the classical Vasicek short-rate model misspecified for SORA? (Blueprint v8c)
M0 = classical Vasicek (constant long-run mean). M1 = the long-run level moves with SOFR and USD/SGD (error-correction form).

## Quick start

```
pip install -r requirements.txt
python run_m0.py              # M0: gate, calibration, forecasts      -> results/m0/
python run_m1.py              # M1: gate, ECM, valid tests, race      -> results/m1/   (about 30 s; --fast for 8 s)
python run_m1.py --policy slope   # M1 with the MAS policy stance in the anchor -> results/m1_policy_slope/
python run_backtest.py        # VaR backtest RW vs M0 vs M1            -> results/backtest/ (about 10 s; --report for the text)
python run_density.py         # predictive-density validation RW vs M0 vs M1 -> results/density/ (a few seconds)
python run_evt.py             # EVT tail validation of the M0 / M1 residuals  -> results/evt/ (about 1 min; --fast for 15 s)
python run_evt.py --filter garch  # the same on GARCH(1,1)-t filtered residuals (conditional EVT) -> results/evt_garch/
# run_backtest.py / run_density.py / run_evt.py also take --policy slope (M1 with the MAS stance)
python run_horizons.py        # simulated-path VaR at 5 / 20 / 60 days and the 60-day average -> results/horizons/ (about 3 min)
python run_sreit.py           # S-REIT one-year interest-cost SCENARIOS from data/sreits.csv -> results/sreit/
python run_validation.py      # size and power of the tests on simulated data -> results/validation/ (prints its own time estimate; --fast ~10 s)
python check_data.py          # health check of the three data files (exit code 1 on any FAIL)
python -m pytest              # all tests
```

Refreshing the data needs MAS API keys: copy `.env.example` to `.env`, fill it in (it is git-ignored), then
`python update_all.py` (add `--dry-run` to fetch and validate without writing). Keys must never be committed.

## Layout

| Path | Role |
|---|---|
| `ssef/loaders.py` | All loaders (SORA, SOFR, USD/SGD, MAS policy statements), the as-of SOFR merge on publication dates, the MAS policy stance (`make_stance`), `build_dataset`, data checks |
| `ssef/ols.py` | The one OLS routine (HAC, nested F, delta method). M0 is M1 with columns dropped |
| `ssef/m0.py` | M0: calibration (AR(1) + p lagged changes, the same M0 as the ECM), structural parameters, delta-method CIs, exact simulator (forecasts live in `race.py`) |
| `ssef/gate.py` | M0 gate: ADF/KPSS, `adf_gate` (c1 with bootstrap CI; `p=0` is the pure AR(1)) |
| `ssef/report.py` | M0 plain-language report (headline is the bootstrap view when the gate fails) |
| `ssef/restricted_ecm.py` | M1 error-correction regression, level shift, optional MAS policy stance in the anchor, lag selection; M0 = the same regression with columns dropped |
| `ssef/cointegration.py` | M1 gate: unit roots, Engle-Granger over lags/trend, Gregory-Hansen, slope stability |
| `ssef/nested.py` | Bootstrap tests valid with an I(1) regressor (anchor test, ECM cointegration test, policy-stance test) |
| `ssef/race.py` | Random walk vs M0 vs M1 at 1/20/60 days, bootstrap Clark-West |
| `ssef/backtest.py` | VaR backtest (Proposal 4.7): 95/99% VaR of the SORA level from RW/M0/M1 (normal, historical, EVT-GPD tails), Kupiec, Christoffersen, tick-loss head-to-head (Giacomini-White), power |
| `ssef/density.py` | Predictive-density validation (Proposal 4.7): PIT of the VaR backtest's predictive distributions, KS, Berkowitz, bias / width / serial dependence / clustering, tail shares |
| `ssef/evt.py` | EVT validation (Proposal 4.6): mean-excess plot, GPD fit by threshold with bootstrap KS, threshold rule, M0 vs M1 tail difference, episode concentration |
| `ssef/garch.py` | GARCH(1,1) with Student-t errors for the residuals: fit, filter, one-day volatility forecast, simulator (used by the conditional VaR, PIT and EVT) |
| `ssef/paths.py` | Day-by-day simulated paths of RW / M0 / M1 (Gaussian or GARCH-t) and the longer-horizon VaR test of `PLAN_HORIZONS.md` |
| `ssef/sreit.py` | S-REIT step (Proposal 4.8, `PLAN_SREIT.md`): loan-rate change from simulated SORA paths, extra interest per REIT, check against each REIT's own +100 bp disclosure |
| `ssef/fast_boot.py` | The bootstrap tests of `nested.py` with the same numbers (tested) about 5-7x faster: the B pseudo-samples are generated together |
| `ssef/validate_tests.py` | Validation of the validation: size and power of the classical / HAC / bootstrap F tests, Engle-Granger, the ECM bootstrap gate and CUSUM on simulated data with known truth (spurious, M0, M0 + level shift, M1 with chosen beta1 and speed) |
| `ssef/noise.py`, `ssef/simulate.py`, `ssef/robustness.py` | M1 noise checks, scenarios, sensitivity (lags, start date, window, month-end calendar effects) |
| `ssef/provenance.py` | Run provenance: data hashes, versions, seeds, git commit -> `run_info.json` |
| `ssef/validate.py`, `check_data.py` | Data validation |
| `run_m0.py`, `run_m1.py`, `run_backtest.py`, `run_density.py`, `run_evt.py`, `run_validation.py` | Reproducible drivers (`run_validation.py` is opt-in, slow) |
| `updaters/`, `update_all.py` | Data refresh from MAS and the NY Fed (see `data/README.md`) |
| `data/` | The three daily series, the MAS policy statements, and their data dictionary (`data/README.md`) |
| `tests/` | `test_m0.py`, `test_m1.py`, `test_policy.py`, `test_garch.py`, `test_paths.py`, `test_sreit.py`, `test_backtest.py`, `test_density.py`, `test_evt.py`, `test_fast_boot.py`, `test_validate_tests.py`, `test_run_validation.py`, `test_data.py` |
| `README_M1.md` | M1 notes and open decisions |

## Conventions

* One observation = one step of `dt = 1/252` year (business days; weekends not stretched).
* SOFR is used only after its publication date (`strict` by default); FX return `z > 0` means the SGD weakened.
* The linear Gaussian models allow negative rates.
* Every random step is seeded; every run writes `run_info.json` with the data hashes and the git commit.

## MAS policy stance (`run_m1.py --policy slope|all`)

* Proposal 4.3.2 lets the anchor move with SOFR and exchange-rate pressure. The realised daily FX return z is mostly noise;
  MAS sets the exchange-rate path through the slope of the S$NEER band, so `--policy` adds that stance to the anchor:
  r* = alpha + beta1 SOFR + beta2 STANCE. STANCE = running sum of the MAS actions in `data/MAS_policy_statements.csv`
  (`slope`: slope changes, the primary coding; `all`: slope + re-centring). The coding was fixed before the stance was
  estimated, but AFTER the 2025 break had been seen in these data: it is not pre-registered.
* M0 drops the stance with SOFR and FX (H0: beta1 = beta2 = 0). `nested.policy_test` asks the narrower question: does the
  stance add anything once SOFR is in (bootstrap, null = M1 without the stance)?
* No look-ahead: a statement counts from the day after it is published (`--sofr-lag same-day`: from its own day). The dates
  come from MAS, not from the data, so unlike the Gregory-Hansen break the stance can enter the out-of-sample race.
* In a rolling window where the stance never changes its effect cannot be estimated: the race then sets it to 0 for that
  origin (needs 20 rows on each side of the latest stance, `race.MIN_POLICY_OBS`).
* Gates: Engle-Granger and Gregory-Hansen use SOFR only; with `--policy` the no-break gate is the ECM bootstrap test, which
  includes the stance as a level term.
* With the stance BIC picks other lags (5, not 8), so M0 changes too: use `--p 8` to compare with the run without it.
* **The bootstrap p of the stance (0.002) is not evidence that MAS policy is the driver.** Placebo checks
  (`policy_placebo.csv`, `policy_rivals.csv`, `policy_leave_one_out.csv`): many made-up step series fit as well, and a linear
  trend or one step in 2025 fits better. Treat the stance as an exploratory description.
* Policy file: rows checked against MAS's list of past decisions (30 Nov 2026), Oct 2025 - Oct 2026 also against the statements.

## VaR backtest (`run_backtest.py`)

* Same models, data, lags and rolling window as the race; only the predictive distribution around the point forecast is new.
* VaR = quantile of the SORA **level** h days ahead. `up` = rates rise (the S-REIT borrower's risk), `down` = rates fall.
* Three tails per model: `normal` (the Vasicek Gaussian assumption), `hs` (window residual quantile), `evt` (GPD above the top
  10% of the window's standardised residuals, PWM fit; `--gpd mle` for maximum likelihood).
* Horizons > 1 day use non-overlapping origins (overlapping hits break the Kupiec/Christoffersen distributions), so h = 20
  has only ~37 points: the power table shows how little such a test can detect.
* Head-to-head uses the quantile (tick) loss with a Giacomini-White test, valid for nested models under a rolling window.
* Two conditional methods at h = 1 (`ssef/garch.py`; `--no-conditional` skips them): `garch` = t quantile scaled by the
  GARCH(1,1)-t volatility forecast of the window's residuals; `cevt` = GPD tail of the GARCH-filtered residuals
  (McNeil-Frey conditional EVT). The GARCH is re-estimated every 20 origins (`--refit`), filtered daily, window data only.
  `backtest_conditional_vs_unconditional.csv` tests whether they beat `normal` / `evt` on tick loss for the same model.
* Not used at h > 1: the window then holds overlapping h-day residuals, for which a daily GARCH is not the right model.

## Longer horizons (`run_horizons.py`, design fixed in `PLAN_HORIZONS.md`)

* VaR of SORA 5 / 20 / 60 days ahead and of its 60-day average, from 5,000 simulated daily paths per origin.
* Read BOTH tails. SORA fell from 3.77% to 1.72% over the test period, so at 60 days no model has more than a stray
  up-tail breach and the primary (up-tail) loss mostly rewards a NARROW band. In the down tail the 95% line is crossed at 60 days on
  about 21% (M0) and 35% (M1) of origins instead of 5%: M0 and M1 expect SORA to stay too high. RW is crossed on 0%: too wide.
* RW is too wide because daily SORA moves partly reverse: the variance of SORA's 60-day change is about a fifth of
  that of a random walk with the same daily moves. The plain RW ignores this; M0 and M1 carry 8 lags. So "M0 / M1 beat RW" in the up tail is not
  evidence for a fixed or SOFR-driven mean (exploratory: RW with the same 8 lags has the lowest down-tail loss at all four
  targets and, unlike M0 / M1, a 60-day RMSE no worse than RW).
* The p-values of the primary table are too optimistic beyond 5 days: the loss differences stay correlated beyond the
  overlap (up to 0.8 at 20 days), which the reference distribution of the plan does not include.

## S-REIT scenarios (`run_sreit.py`, design fixed in `PLAN_SREIT.md`, data in `data/sreits.csv`)

* Six SGX REITs, mostly Singapore property. Every figure comes from the REIT's own filing (document, page, basis in the CSV),
  collected and checked by AI agents on 19 Dec 2026, NOT yet spot-checked by a person (`verified = agent`).
* The SGD share of debt is not published by FCT, CICT or Suntec: it is ASSUMED equal to their Singapore share of assets /
  income. Suntec's own +100 bp figure covers all borrowings (fixed too), and Alpha Integrated gives none, so they cannot be checked.
* Check: our +100 bp cost matches the REITs' own disclosures within 0.2 pp of distributable income for the other four. This
  tests the debt data and the formula, not the rate models.
* One-year results are SCENARIOS: the random walk gives about four times the 95th-percentile rise of M0 / M1, and the
  60-day test showed the random walk's bands far too wide and M0 / M1 biased high. Report the range between models.

## Density validation (`run_density.py`)

* Uses exactly the predictive distributions of the VaR backtest (same models, window, origins); the question is whether the
  WHOLE distribution is right, with every held-out point instead of the ~8 breaches of a 99% VaR.
* PIT = predictive cdf of the outcome, uniform if the model is right. `normal` = Vasicek Gaussian, `empirical` = window residuals.
  `z = Phi^-1(PIT)` is iid N(0,1): `mean_z < 0` forecasts run above outcomes; `sd_z < 1` distribution too wide (risk overstated).
* Tests: KS (uniform), Berkowitz LR (mean 0, sd 1, no AR(1)), Ljung-Box on z and z^2, tail shares against 5% / 1%.
* Horizons > 1 use non-overlapping origins; h = 20 leaves ~37 points, too few for the tests to say much.
* `normal` / `empirical` use a constant scale (window residual sd), so volatility clustering is rejected by construction;
  `garch` (h = 1) is the conditional predictive cdf of the VaR backtest's `garch` method and fixes that part.

## EVT validation (`run_evt.py`)

* GPD fitted to the standardised M0 and M1 residuals (same sample; each divided by its own sd) above several thresholds, both tails.
* KS p-values by parametric bootstrap (the textbook p-value is invalid with estimated parameters); `choose_threshold` is a
  convention: lowest threshold with >= 30 exceedances and KS p >= 0.10.
* M0 vs M1: difference in the GPD shape and in the 99% quantile with a paired block-bootstrap interval.
* Episode check: exceedance clusters, share in the densest 120 days, and the fit without that window. A large change in xi
  means the tail rests on one episode (the 2022-2023 tightening).
* `--filter garch`: each model's residuals are divided by their own GARCH(1,1)-t volatility first (conditional EVT,
  McNeil-Frey). It shows how much of the tail is volatility clustering. A fitted xi near 0 does NOT rule out fat-tailed
  shocks: with ~128 exceedances a Student t with 5 df (true xi 0.2) gives xi <= 0.01 about a quarter of the time, and the
  GARCH itself estimates about 5 df.
* Not done: declustering (the GARCH filter is the alternative repair for dependent exceedances).

## Calendar effects (`run_m1.py`, `robust_calendar_*.csv`)

* Are SORA's big daily moves month-, quarter- or year-end liquidity effects? `calendar_moves` tabulates the moves by
  calendar position; `calendar_effects` refits the ECM with month-end / day-after-month-end dummies on the same sample.
* Reported as a robustness check, not part of M1: the dummies change kappa / beta1 / beta2 by almost nothing and the daily
  noise by < 0.1 bp, most moves above 40 bp are not at month-ends (they cluster in late 2022), and adding the dummies makes
  the out-of-sample forecasts worse (`calendar_race`).
