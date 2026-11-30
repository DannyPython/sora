# M1 package (ssef) - policy-anchored Vasicek in error-correction form

Scope: the M1 work only (ECM, valid nested test, cointegration gate, out-of-sample race, M1 noise, robustness).
EVT, VaR backtests, density checks and the M0 report are described in the main README; the S-REIT step is not built yet.

## Install and run

    pip install -r requirements.txt
    python run_m1.py            # full report, about 30 seconds, writes results/m1/
    python run_m1.py --fast     # fewer bootstrap draws, about 8 seconds
    python -m pytest            # all tests, about 5 minutes

Useful options: `--p 2` (fix the dr lags; default is the BIC choice), `--no-fx`, `--sofr-lag same-day`,
`--break-date 2025-04-14` (override the Gregory-Hansen date), `--policy slope` (MAS policy stance in the anchor, see the
main README), `--B 999`, `--window 500`, `--horizons 1 20 60`.

## Layout (the whole project is now one package, `ssef/`; see the main README for the M0 files)

| File | Role |
|---|---|
| `ssef/loaders.py` | All loaders, as-of SOFR merge on publication dates, `build_dataset`, data checks |
| `ssef/ols.py` | ONE OLS routine `fit_ols`; HAC covariance; nested F; delta-method SE |
| `ssef/restricted_ecm.py` | M1 error-correction regression; M0 = the same regression with columns dropped (`nested_columns`, `ols.subset`); lag selection |
| `ssef/cointegration.py` | Gate: unit roots, Engle-Granger over lags and trend, Gregory-Hansen, slope stability |
| `ssef/nested.py` | Valid tests with an I(1) regressor: bootstrap anchor test and ECM cointegration test (PSS/BDM type) |
| `ssef/race.py` | Random walk vs M0 vs M1, h = 1/20/60, Clark-West with bootstrap p-values |
| `ssef/noise.py` | Noise diagnostics, standardised residuals, Gaussian/bootstrap draws |
| `ssef/simulate.py` | Scenario simulation (hold / up / down SOFR) |
| `ssef/robustness.py` | Lag grid, start-date sensitivity, race window grid, stance placebo / rival checks, month-end calendar check |
| `ssef/provenance.py` | Data hashes, versions, seeds, git commit -> `run_info.json` |
| `run_m1.py` | Driver: plain-language report + tables in `results/m1/` |
| `tests/test_m1.py`, `conftest.py` | Tests (OLS vs statsmodels, no look-ahead, recovery, size/power of the bootstrap tests, mutation-checked) |

## Conventions and decisions to confirm

* Time step: one observation = 1/252 year. kappa = -ln(1 + a) / dt, where a is the coefficient on r(t-1) in the ECM.
* SOFR timing: `--sofr-lag strict` (default) uses a SOFR value only on dates AFTER its publication date. It differs from the
  updater convention on most days; the Blueprint leaves the lag open.
* z = daily USD/SGD return, SGD per USD, so z > 0 means the SGD weakened. Verify against the MAS series.
* dr lags: BIC choice (8 on the current data; residuals are white from 8). The reviewer's "one or two lags" leave
  autocorrelated residuals (Ljung-Box p ~ 0).
* The break date is estimated by Gregory-Hansen from the same data: tests that condition on it are exploratory.
  Gregory-Hansen's own critical values account for the search; the conditional bootstrap p-values do not.
* The linear Gaussian model allows negative rates (Blueprint 5.5).

## Still open (needs a decision or someone else's work)

* The S-REIT repricing-gap step. (VaR backtests, conditional GARCH-t VaR and conditional EVT: done, see the main README.)
* **Rotate the two MAS API keys that are in the git history** (the updaters no longer contain keys, but the old
  commits still do), then put the new ones in `.env`.
* Anchor variable: adding forward points would make CIP hold by construction; settle with the mentor first. The MAS policy
  stance (`--policy`) was tried and fails its placebo checks (a linear trend or one 2025 step fits better, see the main
  README): exploratory only, not the main M1.
* Which MAS field is the SORA series (overnight vs compounded): `python updaters/update_sora.py --inspect`.
