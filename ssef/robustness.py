"""Sensitivity of the M1 conclusions to the choices that drive them (Blueprint Sec. 12: one rate cycle in
five years, so start date, window, lag length and break handling must all be varied)."""
from __future__ import annotations

import itertools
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


# ------------------------------------------------------------------ is the MAS stance more than "some step function"?
def _stance_fit(df, m, p, q, with_z, break_date=None) -> tuple[float, float, float]:
    """(F of the stance column, beta1, long-run beta2 per unit in pp) with the stance replaced by m."""
    f = restricted_ecm.fit_ecm(df.assign(m=m), p, q, with_z, break_date=break_date)
    F = exclusion_f(f.fit, subset(f.fit, ["m_lag"]))["F"]
    return F, f.beta1, f.beta2_policy * 100


def _steps(n: int, pos, signs) -> np.ndarray:
    m = np.zeros(n)
    for i, v in zip(pos, signs):
        m[i:] += v
    return m


def stance_placebo(df: pd.DataFrame, p: int, q: int = 0, with_z: bool = True, n_sim: int = 500, seed: int = 2027) -> pd.DataFrame:
    """How special are the MAS moves? The F of the stance (given SOFR) against the F of made-up step series:
      same_signs     the same moves in the same order, at random dates
      shuffled       the same moves in random order, at random dates
      sign_patterns  the real move dates, every +/- pattern (exact enumeration)
    'p' = share of made-up series that fit at least as well as the real one. nested.policy_test holds the stance fixed
    and asks whether r is unrelated to it; it does NOT ask whether any other step series would do as well, and on a
    drifting SORA - SOFR gap most step series get a small bootstrap p. Read the two together."""
    m0 = restricted_ecm.stance_array(df)
    if m0 is None:
        raise ValueError("stance_placebo needs a policy stance column 'm' that changes in the sample")
    n = len(df)
    pos0 = np.flatnonzero(np.diff(m0) != 0) + 1
    signs = np.diff(m0)[pos0 - 1]
    F0 = _stance_fit(df, m0, p, q, with_z)[0]
    rng = np.random.default_rng(seed)
    pats = [np.abs(signs) * np.array(s) for s in itertools.product((-1.0, 1.0), repeat=len(signs))]
    rows = []
    for name in ("same_signs", "shuffled", "sign_patterns"):
        F = []
        for k in range(len(pats) if name == "sign_patterns" else n_sim):
            if name == "sign_patterns":
                pos, sg = pos0, pats[k]
            else:
                pos = np.sort(rng.choice(np.arange(20, n - 20), len(signs), replace=False))
                sg = signs if name == "same_signs" else rng.permutation(signs)
            F.append(_stance_fit(df, _steps(n, pos, sg), p, q, with_z)[0])
        F = np.array(F)
        hit = int(np.sum(F >= F0 - 1e-9))
        # sign_patterns enumerates every pattern, the real one (and its mirror image) included; the others are sampled
        pv = hit / len(F) if name == "sign_patterns" else (1 + hit) / (len(F) + 1)
        rows.append({"placebo": name, "n": len(F), "F_real": F0, "F_median": float(np.median(F)),
                     "F_q95": float(np.quantile(F, 0.95)), "p": float(pv)})
    return pd.DataFrame(rows).set_index("placebo")


def stance_rivals(df: pd.DataFrame, p: int, q: int = 0, with_z: bool = True) -> pd.DataFrame:
    """The stance against one-parameter rivals in the same place in the ECM: a linear trend, and one single step at each
    move date. Same number of coefficients, so the F values compare directly."""
    m0 = restricted_ecm.stance_array(df)
    n = len(df)
    pos0 = np.flatnonzero(np.diff(m0) != 0) + 1
    cands = {"MAS stance": m0, "linear trend": np.arange(n) / 252.0}
    cands |= {f"one step {df.index[i]:%Y-%m-%d}": _steps(n, [i], [1.0]) for i in pos0 if 20 <= i <= n - 20}
    return pd.DataFrame({k: dict(zip(("F", "beta1", "beta2_pp"), _stance_fit(df, v, p, q, with_z)))
                         for k, v in cands.items()}).T.rename_axis("anchor_term")


def stance_leave_one_out(df: pd.DataFrame, p: int, q: int = 0, with_z: bool = True) -> pd.DataFrame:
    """Drop one MAS move at a time: does beta1 / beta2 rest on a single move?"""
    m0 = restricted_ecm.stance_array(df)
    pos0 = np.flatnonzero(np.diff(m0) != 0) + 1
    signs = np.diff(m0)[pos0 - 1]
    rows = {"none": _stance_fit(df, m0, p, q, with_z)}
    for j, i in enumerate(pos0):
        keep = np.arange(len(pos0)) != j
        rows[f"{df.index[i]:%Y-%m-%d} ({signs[j]:+.0f})"] = _stance_fit(df, _steps(len(df), pos0[keep], signs[keep]), p, q, with_z)
    return pd.DataFrame({k: dict(zip(("F", "beta1", "beta2_pp"), v)) for k, v in rows.items()}).T.rename_axis("dropped_move")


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
    beta1 or beta2? t-statistics are HAC: the daily noise is strongly heteroskedastic (ARCH)."""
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
            t = dict(zip(f.names, f.coef / f.hac_se()))
            row |= {"coef_month_end_bp": f.c("month_end") * 1e4, "t_month_end": t["month_end"],
                    "coef_after_month_end_bp": f.c("after_month_end") * 1e4, "t_after_month_end": t["after_month_end"]}
        rows.append(row)
    return pd.DataFrame(rows).set_index("spec")


def calendar_race(df: pd.DataFrame, p: int, q: int = 0, with_z: bool = True, window: int = 500) -> pd.DataFrame:
    """One-day rolling forecasts of M0 and M1 with and without the target day's month-end dummies (known in advance):
    the in-sample month-end effect only matters if it forecasts. RMSE in bp and the Clark-West t of adding the dummies."""
    from .race import _rolling, clark_west
    with_z = with_z and "z" in df
    R = df["r"].to_numpy() * 100
    X, names, s = restricted_ecm.origin_design(R, df["x"].to_numpy() * 100, df["z"].to_numpy() * 100 if with_z else None,
                                               p, q, with_z)
    last, after = month_end_flags(df.index)
    D = np.column_stack([np.r_[last[1:], 0.0], np.r_[after[1:], 0.0]])[s:]
    m0 = [i for i, nm in enumerate(names) if nm not in restricted_ecm.nested_columns(names)]
    rows, Rs = {}, R[s:]
    for nm, X_ in (("m0", X[:, m0]), ("m1", X)):
        T, f0 = _rolling(Rs, X_, 1, window)
        f1 = _rolling(Rs, np.column_stack([X_, D]), 1, window)[1]
        act = Rs[T + 1]
        rows[nm] = {"rmse_base_bp": float(np.sqrt(np.mean((act - f0) ** 2)) * 100),
                    "rmse_calendar_bp": float(np.sqrt(np.mean((act - f1) ** 2)) * 100),
                    "cw_t": clark_west(act, f0, f1, 1)}
    return pd.DataFrame(rows).T.rename_axis("model")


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
