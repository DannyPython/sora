"""S-REIT interest-cost scenarios (Proposal 4.8; the fixed design is PLAN_SREIT.md).

1. Rate paths: ssef.paths simulates SORA for one year from the last date of the data (RW / M0 / M1, GARCH-t or Gaussian).
2. Loan rate: SGD floating loans reprice on compounded SORA, proxied by the average of SORA over the previous 63 business
   days (about three months), so a rate move reaches the interest bill with a lag.
3. Cost: change in the year's interest = floating SGD debt x (average over the year of that loan rate - its value today).
   Debt, hedges and margins are held fixed; refinanced debt is not repriced. Real-world (P) paths, no risk premium.

These are SCENARIOS: a one-year horizon cannot be validated with five years of data (PLAN_HORIZONS.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import garch as G
from . import paths as P

H_YEAR = 252
LOAN_WINDOW = 63
REQUIRED = ("total_borrowings_sgd_m", "pct_debt_sgd", "pct_fixed_debt", "distributable_income_sgd_m", "icr_x",
            "avg_cost_of_debt_pct")


# ------------------------------------------------------------------ REIT data
def load_reits(path) -> pd.DataFrame:
    """data/sreits.csv: one row per REIT (ticker, name, the REQUIRED numbers, the REIT's own +100 bp DPU sensitivity, and
    their sources). Percentages in percent, money in S$ million."""
    df = pd.read_csv(path, comment="#").set_index("ticker")
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    bad = df[list(REQUIRED)].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{path}: missing values for {list(df.index[bad])}")
    for c in ("pct_debt_sgd", "pct_fixed_debt"):
        if not df[c].between(0, 100).all():
            raise ValueError(f"{path}: {c} must be a percentage between 0 and 100")
    return df


def floating_sgd_debt(reits: pd.DataFrame) -> pd.Series:
    """S$ m of SGD debt that reprices with SORA: total x SGD share x (1 - fixed or hedged share)."""
    return reits["total_borrowings_sgd_m"] * reits["pct_debt_sgd"] / 100 * (1 - reits["pct_fixed_debt"] / 100)


# ------------------------------------------------------------------ rates
def loan_rate_change(history, paths, window: int = LOAN_WINDOW) -> np.ndarray:
    """(n_paths,) average over the simulated year of the backward `window`-day mean of SORA, minus today's value of that
    mean (percentage points). history: SORA up to today (percent), at least `window` values; paths: (n_paths, H)."""
    hist = np.asarray(history, float)[-window:]
    if len(hist) < window:
        raise ValueError(f"need at least {window} days of history")
    n, H = paths.shape
    full = np.concatenate([np.broadcast_to(hist, (n, window)), paths], axis=1)
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(full, axis=1)], axis=1)
    ref = (c[:, window + 1:] - c[:, 1:H + 1]) / window          # mean of the `window` days ending on each simulated day
    return ref.mean(axis=1) - hist.mean()


def rate_scenarios(df: pd.DataFrame, models=P.MODELS, methods=P.METHODS, H: int = H_YEAR, n_paths: int = 10_000,
                   p: int = 8, window: int = 500, seed: int = 2027, sofr_shocks=(None, 0.0, 1.0, -1.0)):
    """{(model, method, sofr): (n_paths,) change of the loan rate in percentage points} from the last date of df, plus the
    GARCH fits. sofr: None = SOFR drawn from its history; a number = SOFR moved by that many points over 63 days, then
    held (M1 only; 0.0 = SOFR held where it is)."""
    D = P.Daily(df, p, window)
    T = len(D.r) - 1
    out, fits = {}, {}
    for mi, model in enumerate(models):
        st = D.state(model, T)
        if "garch" in methods:
            fits[model] = G.fit_garch_t(st.resid)
        for method in methods:
            for k, shock in enumerate(sofr_shocks if model == "m1" else (None,)):
                x_path = None if shock is None else st.x + shock * np.minimum(np.arange(1, H + 1) / LOAN_WINDOW, 1.0)
                rng = np.random.default_rng([seed, mi, P.METHODS.index(method), k])
                paths = P.simulate(st, H, n_paths, rng, method, fits.get(model), x_path)
                out[(model, method, "drawn" if shock is None else f"{shock:+.0f}pp")] = loan_rate_change(D.r, paths)
    return out, fits


# ------------------------------------------------------------------ cost
def cost_table(reits: pd.DataFrame, scen: dict, probs=(0.95, 0.99)) -> pd.DataFrame:
    """One row per (REIT, model, method, sofr): change in the year's interest (S$ m) at the mean and the percentiles
    `probs` (rate rises), the same as % of distributable income, and the interest coverage at the first percentile."""
    fl = floating_sgd_debt(reits)
    rows = []
    for (model, method, sofr), dr in scen.items():
        q = {"mean": float(np.mean(dr))} | {f"p{int(pr * 100)}": float(np.quantile(dr, pr)) for pr in probs}
        for tk, r in reits.iterrows():
            interest = r["total_borrowings_sgd_m"] * r["avg_cost_of_debt_pct"] / 100     # approximate annual interest
            ebitda = r["icr_x"] * interest                                               # implied by ICR = EBITDA / interest
            row = {"ticker": tk, "model": model, "method": method, "sofr": sofr, "floating_sgd_debt_sgd_m": fl[tk]}
            for k, v in q.items():
                cost = fl[tk] * v / 100                                     # S$ m: debt x change in rate
                row[f"rate_change_pp_{k}"] = v
                row[f"extra_interest_sgd_m_{k}"] = cost
                row[f"pct_of_distributable_income_{k}"] = cost / r["distributable_income_sgd_m"] * 100
            row[f"icr_at_p{int(probs[0] * 100)}"] = ebitda / (interest + row[f"extra_interest_sgd_m_p{int(probs[0] * 100)}"])
            rows.append(row)
    return pd.DataFrame(rows)


def check_against_reits(reits: pd.DataFrame) -> pd.DataFrame:
    """Our formula with a +100 bp parallel move against each REIT's own disclosed +100 bp effect on distributions."""
    ours = floating_sgd_debt(reits) * 1.0 / 100 / reits["distributable_income_sgd_m"] * 100
    out = pd.DataFrame({"ours_pct_of_distributable_income": -ours})
    if "dpu_change_per_100bps_pct" in reits:
        out["reit_disclosed_pct"] = reits["dpu_change_per_100bps_pct"]
        out["ratio_ours_to_reit"] = out["ours_pct_of_distributable_income"] / out["reit_disclosed_pct"]
    return out
