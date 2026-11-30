"""Simulated paths and the longer-horizon VaR test (ssef/paths.py), checked on cases with a known answer."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ssef import garch as G
from ssef import paths as P
from ssef.backtest import kupiec
from ssef.restricted_ecm import fit_ecm, nested_columns
from ssef.ols import subset

from test_m1 import sim_system

T3 = {"h5": (5, "level"), "avg10": (10, "avg")}


def rw_state(s=0.1, r=3.0, resid=None):
    return P.State({}, np.full(50, s) if resid is None else resid, s, r, 4.0, np.empty(0), np.zeros((50, 2)))


# ------------------------------------------------------------------ estimation
def test_states_match_the_ecm_fitted_on_the_same_window():
    df = sim_system(300, seed=1)
    D = P.Daily(df, 2, 200)
    T = 260
    m = fit_ecm(df.iloc[T - 200 + 1 - 3:T + 1], 2, 0, True)             # 3 = rows lost to the lags
    assert m.fit.n == 200
    st1, st0 = D.state("m1", T), D.state("m0", T)
    for nm, b in zip(m.fit.names, m.fit.coef):
        assert st1.coef[nm] * (0.01 if nm == "const" else 1.0) == pytest.approx(b, rel=1e-6, abs=1e-9)
    m0 = subset(m.fit, nested_columns(m.fit.names))
    assert set(st0.coef) == set(m0.names) and st0.s == pytest.approx(np.sqrt(m0.s2) * 100)
    assert st1.r == pytest.approx(df.r.iloc[T] * 100)
    assert st1.hist == pytest.approx(np.diff(df.r.to_numpy()[T - 2:T + 1])[::-1] * 100)
    assert st1.pool.mean(axis=0) == pytest.approx([0, 0], abs=1e-12)    # no trend assumed for SOFR / FX


# ------------------------------------------------------------------ simulator against formulas
def test_random_walk_paths_have_the_textbook_variances():
    Q = P.simulate(rw_state(), 20, 200_000, np.random.default_rng(1))
    assert P.target_values(Q, 20, "level").std() == pytest.approx(0.1 * np.sqrt(20), rel=0.01)
    h = 20                                                             # Var(average) = s^2 (h+1)(2h+1) / (6h)
    assert P.target_values(Q, h, "avg").std() == pytest.approx(0.1 * np.sqrt((h + 1) * (2 * h + 1) / (6 * h)), rel=0.01)
    assert np.quantile(Q[:, 4], 0.95) == pytest.approx(3 + 0.1 * np.sqrt(5) * stats.norm.ppf(0.95), abs=0.005)


def test_m0_and_m1_path_means_follow_the_recursion():
    coef = {"const": 0.06, "r_lag": -0.03, "dr_1": -0.2, "dr_2": 0.1}
    st = P.State(coef, np.ones(10), 0.05, 4.0, 5.0, np.array([0.3, -0.1]), np.zeros((10, 2)))
    r, h1, h2, exp = 4.0, 0.3, -0.1, []
    for _ in range(15):
        d = 0.06 - 0.03 * r - 0.2 * h1 + 0.1 * h2
        r, h1, h2 = r + d, d, h1
        exp.append(r)
    assert P.simulate(st, 15, 100_000, np.random.default_rng(2)).mean(axis=0) == pytest.approx(exp, abs=0.005)
    # M1 on a fixed SOFR path with no shocks: exact recursion, x_{i-1} and dx_i in the right places
    st1 = P.State({"const": 0.0, "r_lag": -0.1, "x_lag": 0.08, "dx0": 0.5, "z": 9.0}, np.ones(10), 0.0, 2.0, 3.0, np.empty(0),
                  np.zeros((10, 2)))
    got = P.simulate(st1, 3, 2, np.random.default_rng(0), x_path=[3.5, 3.5, 3.0])[0]
    r, x, exp = 2.0, 3.0, []
    for xn in (3.5, 3.5, 3.0):
        r = r - 0.1 * r + 0.08 * x + 0.5 * (xn - x)
        x = xn
        exp.append(r)
    assert got == pytest.approx(exp)


def test_m1_paths_carry_the_uncertainty_of_sofr():
    pool = np.column_stack([np.tile([0.2, -0.2], 50), np.zeros(100)])
    st = P.State({"r_lag": 0.0, "dx0": 1.0, "x_lag": 0.0}, np.ones(10), 0.0, 2.0, 3.0, np.empty(0), pool)
    Q = P.simulate(st, 10, 100_000, np.random.default_rng(3))
    assert Q[:, -1].std() == pytest.approx(0.2 * np.sqrt(10), rel=0.02)


def test_garch_paths_have_the_analytic_horizon_variance():
    e, _ = G.simulate_garch_t(400, 0.0005, 0.10, 0.85, 8.0, seed=4)
    g = G.GarchT(0.0005, 0.10, 0.85, 8.0, 0.0, 400, True)
    s2 = g.filter(e)[1] ** 2
    v = 0.0
    for _ in range(20):                                                # E sigma2_{t+1} = omega + (alpha + beta) E sigma2_t
        v += s2
        s2 = g.omega + g.persistence * s2
    Q = P.simulate(rw_state(resid=e), 20, 400_000, np.random.default_rng(5), "garch", g)
    assert Q[:, -1].var() == pytest.approx(v, rel=0.04)


# ------------------------------------------------------------------ the rolling forecasts
def test_no_lookahead_and_reproducible():
    df = sim_system(420, seed=6)
    kw = dict(p=2, window=200, n_paths=200, refit=10, targets=T3, every=7)
    a, _ = P.horizon_var(df, **kw)
    k = 340
    later = df.copy()
    later.iloc[k:] = later.iloc[k:] + 0.02
    b, _ = P.horizon_var(later, **kw)
    early = (a["origin"] < df.index[k]).to_numpy()
    cols = ["mean"] + [f"{t}_{L}" for t, L in P.QUANTS]
    assert np.array_equal(a.loc[early, cols], b.loc[early, cols])
    assert not np.allclose(a.loc[~early, cols], b.loc[~early, cols])
    pd.testing.assert_frame_equal(a, P.horizon_var(df, **kw)[0])


def test_realised_values_are_dated_correctly():
    df = sim_system(330, seed=7)
    fc, _ = P.horizon_var(df, p=1, window=250, n_paths=50, targets=T3, methods=("normal",), models=("rw",))
    pos = df.index.get_indexer(fc["origin"])
    for name, (h, kind) in T3.items():
        for i in np.flatnonzero(fc["target"] == name)[[0, -1]]:
            exp = df.r.iloc[pos[i] + h] if kind == "level" else df.r.iloc[pos[i] + 1:pos[i] + h + 1].mean()
            assert fc["actual"].iloc[i] == pytest.approx(exp)
    assert pos[fc["target"] == "h5"].max() == len(df) - 1 - 5            # every usable origin


def test_garch_var_is_calibrated_on_a_garch_random_walk():
    """Truth = random walk with GARCH-t noise: the 5-day 95% VaR of the RW-garch forecast should be crossed ~5% of days."""
    e, _ = G.simulate_garch_t(2300, 0.0004, 0.10, 0.86, 6.0, seed=8)
    df = sim_system(2300, seed=8)
    df["r"] = 0.03 + np.cumsum(e) / 100
    fc, _ = P.horizon_var(df, p=0, window=500, n_paths=1000, refit=40, models=("rw",), targets={"h5": (5, "level")}, every=5)
    g = fc[fc["method"] == "garch"]
    for tail in ("up", "down"):
        hit = g["actual"] > g["up_0.95"] if tail == "up" else g["actual"] < g["down_0.95"]
        assert kupiec(hit, 0.05)["p_binom"] > 0.01


# ------------------------------------------------------------------ inference
def test_overlap_reference_gives_the_right_size_where_the_normal_table_does_not():
    N, h = 300, 40
    ref = P.overlap_reference(N, h, 2000, seed=1)
    new = P.overlap_reference(N, h, 2000, seed=2)                        # fresh data under H0
    p = np.array([(1 + np.sum(ref >= t)) / 2001 for t in new])
    assert np.mean(p < 0.05) == pytest.approx(0.05, abs=0.02)
    assert np.mean(new > stats.norm.ppf(0.95)) > 0.10                    # the textbook critical value over-rejects


def test_holm_matches_a_hand_calculation():
    assert P.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_compare_finds_a_planted_better_forecast_and_counts_tests():
    rng = np.random.default_rng(9)
    rows = []
    for j in range(600):
        act = rng.normal(0, 0.01)
        for model in P.MODELS:
            for method in P.METHODS:
                q = 0.01 * stats.norm.ppf(0.95) if method == "garch" else 0.06          # normal: far too wide
                rows.append(("h5", 5, model, method, j, pd.Timestamp("2020-01-01") + pd.Timedelta(days=j), None, act, 0.0,
                             q, q, -q, -q))
    fc = pd.DataFrame(rows, columns=["target", "h", "model", "method", "j", "origin", "date", "actual", "mean"]
                      + [f"{t}_{L}" for t, L in P.QUANTS])
    c = P.compare(fc, n_ref=500)
    A, B = c[c["family"] == "A"], c[c["family"] == "B"]
    assert len(A) == 3 and len(B) == 3 and (A["p_holm"] < 0.05).all() and (B["p_second_better"] == 1).all()   # B: identical
    b = P.breaches(fc)
    assert (b["N_separate"] == 120).all() and (b["N_all"] == 600).all()
    g = b[(b["method"] == "garch") & (b["tail"] == "up") & (b["level"] == 0.95)]
    assert (g["p_binom"] > 0.01).all()


# ------------------------------------------------------------------ the driver (synthetic data: no SORA result is produced here)
def test_driver_writes_every_table_and_follows_the_plan(tmp_path):
    import run_horizons
    a = run_horizons.parse_args([])
    assert (a.p, a.window, a.n_paths, a.refit, a.every, a.seed) == (8, 500, 5000, 20, 1, 2027)          # PLAN_HORIZONS.md
    R = run_horizons.main(["--fast", "--out", str(tmp_path)], sim_system(800, seed=15))
    assert (R["primary"].groupby("family").size() == 12).all() and set(R["fc"]["target"]) == set(P.TARGETS)
    for f in ("headline", "primary", "secondary", "breaches", "errors", "power", "var_forecasts", "garch_params"):
        assert (tmp_path / f"{f}.csv").exists()
    assert pd.read_csv(tmp_path / "headline.csv").duplicated(["section", "metric"].copy()).sum() == 0
    assert "plan_sha256" in (tmp_path / "run_info.json").read_text()
