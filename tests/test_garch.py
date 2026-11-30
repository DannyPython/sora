"""GARCH(1,1)-t (ssef/garch.py) and its use: conditional VaR (backtest), conditional PIT (density), conditional EVT input
(evt.garch_filter); plus the calendar robustness check and the policy stance in the backtest's rolling regressions."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ssef import backtest as bt
from ssef import density, evt, race, robustness
from ssef import garch as G

from test_m1 import sim_system
from test_policy import sim_policy_system


# ------------------------------------------------------------------ the model
def test_recursion_matches_a_plain_loop():
    e, _ = G.simulate_garch_t(80, 0.02, 0.1, 0.85, 6.0, seed=1)
    s2 = G.sigma2_path(e, 0.02, 0.1, 0.85)
    ref = [np.mean(e ** 2)]
    for t in range(1, 81):
        ref.append(0.02 + 0.1 * e[t - 1] ** 2 + 0.85 * ref[-1])
    assert s2 == pytest.approx(ref)
    fit = G.GarchT(0.02, 0.1, 0.85, 6.0, 0.0, 80, True)
    sig, nxt = fit.filter(e)
    assert sig == pytest.approx(np.sqrt(ref[:-1])) and nxt == pytest.approx(np.sqrt(ref[-1]))


def test_fit_recovers_known_parameters():
    fits = [G.fit_garch_t(G.simulate_garch_t(3000, 0.02, 0.10, 0.85, 6.0, seed=s)[0]) for s in range(3)]
    assert all(f.converged for f in fits)
    assert np.mean([f.alpha for f in fits]) == pytest.approx(0.10, abs=0.03)
    assert np.mean([f.beta for f in fits]) == pytest.approx(0.85, abs=0.05)
    assert np.mean([f.nu for f in fits]) == pytest.approx(6.0, abs=1.5)
    f = fits[0]
    assert f.omega > 0 and 0 < f.persistence < 1 and f.nu > 2


def test_fit_is_scale_free_and_warm_start_finds_the_same_optimum():
    e, _ = G.simulate_garch_t(800, 0.02, 0.10, 0.85, 6.0, seed=4)
    f1, f2 = G.fit_garch_t(e), G.fit_garch_t(e * 0.001)
    assert (f2.alpha, f2.beta, f2.nu) == pytest.approx((f1.alpha, f1.beta, f1.nu), rel=1e-3)
    assert f2.omega == pytest.approx(f1.omega * 1e-6, rel=1e-3)
    warm = G.fit_garch_t(e, start=G.GarchT(0.03, 0.2, 0.7, 8.0, 0.0, 0, True))
    assert warm.loglik == pytest.approx(f1.loglik, abs=1e-3)


def test_standardised_t_has_unit_variance_and_cdf_inverts_ppf():
    for nu in (3.5, 5.0, 30.0):
        q = G.t_ppf(np.array([0.01, 0.05, 0.5, 0.95, 0.99]), nu)
        assert G.t_cdf(q, nu) == pytest.approx([0.01, 0.05, 0.5, 0.95, 0.99])
        assert stats.t.var(nu) * (nu - 2) / nu == pytest.approx(1.0)
    assert G.t_ppf(0.99, 200.0) == pytest.approx(stats.norm.ppf(0.99), abs=0.02)      # large nu -> normal


def test_filter_removes_volatility_clustering():
    e, _ = G.simulate_garch_t(2000, 0.02, 0.15, 0.80, 6.0, seed=2)
    z, fit = G.standardise(e)
    from statsmodels.stats.diagnostic import acorr_ljungbox
    p_raw = float(acorr_ljungbox(e ** 2, lags=[10])["lb_pvalue"].iloc[0])
    p_flt = float(acorr_ljungbox(z ** 2, lags=[10])["lb_pvalue"].iloc[0])
    assert p_raw < 1e-6 and p_flt > 0.01


# ------------------------------------------------------------------ conditional VaR in the backtest
def garch_ecm_frame(n=1300, seed=3):
    """sim_system with GARCH(1,1)-t noise in r: the case the conditional methods are for."""
    df = sim_system(n, seed=seed)
    e, _ = G.simulate_garch_t(n, 0.03, 0.15, 0.82, 5.0, seed=seed)
    df["r"] = df["r"] + np.cumsum(e) * 0.0005
    return df


def test_conditional_var_has_no_lookahead():
    df = garch_ecm_frame(700, seed=5)
    base = bt.var_forecasts(df, 1, 250, True, 1, 0, levels=(0.95,), methods=(), conditional=True, refit=10)
    k = 600
    bumped = df.copy()
    bumped.iloc[k:, bumped.columns.get_loc("r")] += 0.01
    pert = bt.var_forecasts(bumped, 1, 250, True, 1, 0, levels=(0.95,), methods=(), conditional=True, refit=10)
    ok = pd.to_datetime(base["date"]) < df.index[k]
    assert set(base["method"]) == set(bt.CMETHODS)
    assert pert.loc[ok, "var"].to_numpy() == pytest.approx(base.loc[ok, "var"].to_numpy())
    assert not np.allclose(pert.loc[~ok, "var"], base.loc[~ok, "var"])


def test_conditional_methods_only_at_one_day_and_params_are_reported():
    df = garch_ecm_frame(600, seed=6)
    gp = {}
    fc20 = bt.var_forecasts(df, 20, 250, True, 1, 0, conditional=True)
    fc1 = bt.var_forecasts(df, 1, 250, True, 1, 0, conditional=True, garch_params=gp)
    assert not set(fc20["method"]) & set(bt.CMETHODS) and set(bt.CMETHODS) <= set(fc1["method"])
    assert set(gp) == {"rw", "m0", "m1"} and len(gp["m1"]) == int(np.ceil(fc1["date"].nunique() / bt.REFIT))
    assert gp["m1"]["origin"].isin(fc1["origin"]).all()


def test_garch_var_tracks_clustered_breaches_better_than_the_constant_one():
    df = garch_ecm_frame(1500, seed=7)
    fc = bt.var_forecasts(df, 1, 300, True, 1, 0, levels=(0.95,), methods=("normal",), conditional=True)
    cov = bt.coverage_table(fc).set_index(["model", "method", "tail"])
    for m in ("rw", "m0", "m1"):
        for tail in ("up", "down"):
            assert cov.loc[(m, "garch", tail), "LR_ind"] <= cov.loc[(m, "normal", tail), "LR_ind"] + 1e-9
    mt = bt.method_tick_test(fc, "normal", "garch")
    assert len(mt) == 6 and mt["p_alt_better"].between(0, 1).all()
    assert (mt["loss_garch_bp"] < mt["loss_normal_bp"]).mean() >= 0.5


def test_verdict_names_both_failures():
    hits = np.zeros(400, int)
    hits[100:140] = 1                                                 # far too many breaches AND all in one run
    fc = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=400), "h": 1, "model": "m0", "method": "normal",
                       "tail": "up", "level": 0.95, "hit": hits})
    assert bt.coverage_table(fc)["verdict"].iloc[0] == "fail: breach rate + clustering"


# ------------------------------------------------------------------ density and EVT
def test_garch_pit_only_at_one_day_and_inside_unit_interval():
    df = garch_ecm_frame(700, seed=8)
    pits1, _ = density.compute_pit(df, 1, 250, True, 1, 0, conditional=True)
    pits5, _ = density.compute_pit(df, 5, 250, True, 1, 0, conditional=True)
    assert ("m1", "garch") in pits1 and ("m1", "garch") not in pits5
    v = pits1[("m1", "garch")]
    assert np.all((v > 0) & (v < 1))
    t = density.density_table(pits1)
    assert set(t["predictive"]) == {"normal", "empirical", "garch"}


def test_evt_garch_filter_gives_unit_sd_series_and_parameters():
    df = garch_ecm_frame(900, seed=9)
    u = evt.standardised_residuals(df, 1, True)
    f, params = evt.garch_filter(u)
    assert set(f) == {"M0", "M1"} and list(params.index) == ["M0", "M1"]
    for m in f:
        assert f[m].index.equals(u[m].index) and f[m].std(ddof=1) == pytest.approx(1.0)
    assert (params["persistence"] < 1).all()


# ------------------------------------------------------------------ policy stance in the backtest = race
def test_backtest_point_forecasts_equal_the_race_with_the_stance():
    df = sim_policy_system(700, seed=13)
    r, x, z, m = (df[c].to_numpy() for c in ("r", "x", "z", "m"))
    fc = race.direct_forecasts(r, x, z, 1, 200, True, 1, 0, m)
    ps = bt.predictive_sets(r, x, z, 1, 200, True, 1, 0, 1, m)
    assert ps["T"] == pytest.approx(fc["T"])
    for key in ("m0", "m1"):
        assert ps["models"][key].f * ps["scale"] == pytest.approx(fc[key], rel=1e-9, abs=1e-12)


# ------------------------------------------------------------------ calendar check
def test_month_end_flags():
    idx = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-02-29", "2024-03-01"])
    last, after = robustness.month_end_flags(idx)
    assert list(last) == [0, 1, 0, 0, 1, 0] and list(after) == [0, 0, 1, 0, 0, 1]


def test_calendar_effects_finds_a_planted_day_after_month_end_drop():
    df = sim_system(1500, seed=14)
    _, after = robustness.month_end_flags(df.index)
    df["r"] = df["r"] - np.cumsum(after) * 0.0010 + np.cumsum(np.r_[0.0, after[:-1]]) * 0.0010   # -10 bp, then back
    cal = robustness.calendar_effects(df, 1, 0, True)
    assert list(cal.index) == ["base", "+calendar"]
    assert cal.loc["+calendar", "coef_after_month_end_bp"] == pytest.approx(-10, abs=2.5)
    assert cal.loc["+calendar", "t_after_month_end"] < -3
    moves = robustness.calendar_moves(df)
    assert set(moves["calendar_day"]) >= {"month-end", "day after month-end", "other days"}
