"""Sensitivity of the M1 conclusions to the choices that drive them (Blueprint Sec. 12: one rate cycle in
five years, so start date, window, lag length and break handling must all be varied)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import cointegration as C
from . import restricted_ecm
from .loaders import build_dataset
from .ols import exclusion_f, exclusion_wald_hac, fit_ols, subset
from .race import run_race


def spec_grid(df: pd.DataFrame, ps=(0, 1, 2, 5), qs=(0, 1), with_z: bool = True, break_date=None) -> pd.DataFrame:
    """M0-vs-M1 exclusion test (every SOFR and FX column) for several lag choices. Classical and HAC p-values are
    shown ONLY to expose how fast the apparent significance moves; the valid p-value is the bootstrap one
    (nested.anchor_test)."""
    rows = []
    for p in ps:
        for q in qs:
            m = restricted_ecm.fit_ecm(df, p, q, with_z, break_date=break_date)
            drop = restricted_ecm.nested_columns(m.fit.names)
            f = exclusion_f(m.fit, subset(m.fit, drop))
            h = exclusion_wald_hac(m.fit, drop)
            rows.append({"p_dr_lags": p, "q_dx_lags": q, "n": m.fit.n, "a": m.a, "t_a": m.fit.tstat("r_lag"),
                         "kappa": m.kappa, "beta1_longrun": m.beta1, "F_anchor": f["F"],
                         "p_classical": f["p_classical"], "p_HAC": h["p_hac_F"]})
    return pd.DataFrame(rows)


def start_date_sensitivity(r, sofr, z, starts, p: int = 2, q: int = 0, gh_lags: int = 5, gh_sim: int = 0,
                           policy=None, stance_kind: str = "slope", strict: bool = True) -> pd.DataFrame:
    """Re-run the gate and the ECM on shorter windows (later start dates). With `policy` the ECM includes the MAS stance
    (dropped automatically when it does not change in a window)."""
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in starts:
            d = build_dataset(r[r.index >= pd.Timestamp(s)], sofr, z, strict, policy, stance_kind)
            eg_c = C.engle_granger(d.r, d.x, lags=[], trends=("c",)).iloc[0]
            eg_ct = C.engle_granger(d.r, d.x, lags=[], trends=("ct",)).iloc[0]
            gh = C.gregory_hansen(d.r, d.x, "C", gh_lags, n_sim=gh_sim, dates=d.index, step=2)
            m = restricted_ecm.fit_ecm(d, p, q, True)
            rows.append({"start": pd.Timestamp(s).date(), "n": len(d), "EG_p_const(BIC)": eg_c["p_value"],
                         "EG_p_trend(BIC)": eg_ct["p_value"], "GH_C_stat": gh["stat"],
                         "GH_break": gh["break_date"].date(), "GH_p": gh.get("p_value", np.nan),
                         "slope_r_on_x": C.slope_stability(d, windows=())["full"], "a": m.a, "kappa": m.kappa,
                         "beta1_longrun": m.beta1} | ({"beta2_policy": m.beta2_policy} if policy is not None else {}))
    return pd.DataFrame(rows)


def month_end_flags(index) -> tuple[np.ndarray, np.ndarray]:
    """(last SORA date of each month, first SORA date after it) as 0/1 arrays. Calendar facts, known in advance.
    A date is a month-end when the next date is in another month; the final date of the sample only when the next
    business day is (the sample can stop mid-month)."""
    d = pd.DatetimeIndex(index)
    nxt = d[1:].append(pd.DatetimeIndex([d[-1] + pd.offsets.BDay(1)]))
    last = (nxt.to_period("M") != d.to_period("M")).astype(float)
    return last, np.r_[0.0, last[:-1]]


def calendar_moves(df: pd.DataFrame) -> pd.DataFrame:
    """Daily SORA moves by calendar position: are the big jumps month-, quarter- or year-end effects?"""
    d = df["r"].diff().dropna() * 1e4
    last, after = month_end_flags(d.index)
    last, after = last.astype(bool), after.astype(bool)
    q_end = last & d.index.month.isin([3, 6, 9, 12])
    cats = {"month-end": last, "day after month-end": after, "quarter-end": q_end, "year-end": last & (d.index.month == 12),
            "other days": ~(last | after)}
    rows = [{"calendar_day": k, "n": int(m.sum()), "mean_dr_bp": float(d[m].mean()), "mean_abs_dr_bp": float(d[m].abs().mean()),
             "share_abs_dr_over_20bp": float((d[m].abs() > 20).mean()), "n_abs_dr_over_40bp": int((d[m].abs() > 40).sum())}
            for k, m in cats.items()]
    return pd.DataFrame(rows)


def calendar_effects(df: pd.DataFrame, p: int, q: int = 0, with_z: bool = True) -> pd.DataFrame:
    """The ECM with and without month-end / day-after-month-end dummies (same sample): do the dummies change kappa,
    beta1 or beta2? t-statistics are classical (the dummies are stationary, so they are fine)."""
    y, X = restricted_ecm.design(df, p, q, with_z)
    last, after = month_end_flags(X.index)
    rows = []
    for spec, XX in (("base", X), ("+calendar", X.assign(month_end=last, after_month_end=after))):
        f = fit_ols(y, XX)
        a = f.c("r_lag")
        row = {"spec": spec, "kappa": float(-np.log(1 + a) * 252) if -1 < a < 0 else np.nan,
               "beta1": -f.c("x_lag") / a, "s_eps_bp": float(np.sqrt(f.s2) * 1e4)}
        if "m_lag" in XX:
            row["beta2_policy_pp"] = -f.c("m_lag") / a * 100
        if spec != "base":
            row |= {"coef_month_end_bp": f.c("month_end") * 1e4, "t_month_end": f.tstat("month_end"),
                    "coef_after_month_end_bp": f.c("after_month_end") * 1e4, "t_after_month_end": f.tstat("after_month_end")}
        rows.append(row)
    return pd.DataFrame(rows).set_index("spec")


def race_window_grid(df, windows=(250, 500, 750), horizons=(1, 20, 60), with_z: bool = True, p: int = 2,
                     q: int = 0) -> pd.DataFrame:
    rows = []
    for w in windows:
        if w + p + max(horizons) + 50 >= len(df):
            continue
        s = run_race(df, horizons, w, with_z, B=0, p=p, q=q)["summary"]
        for h in horizons:
            rows.append({"window": w, "h": h, "n_oos": int(s.loc[h, "n_oos"]), "rmse_rw_bp": s.loc[h, "rmse_rw_bp"],
                         "rmse_m0_bp": s.loc[h, "rmse_m0_bp"], "rmse_m1_bp": s.loc[h, "rmse_m1_bp"]})
    return pd.DataFrame(rows)
