"""MAS policy stance in the M1 anchor: data file, timing (no look-ahead), the ECM column, the bootstrap tests, the race
and the simulator."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from ssef import fast_boot, loaders, nested, provenance, race, robustness, simulate
from ssef import restricted_ecm as ecm
from ssef.ols import fit_ols, subset

HAVE_POLICY = loaders.POLICY_CSV.exists()


# ------------------------------------------------------------------ helpers
def sim_policy_system(n=1200, a=-0.08, b1=0.6, b2=0.004, alpha=0.002, sigma=0.0008, seed=0, changes=None):
    """x: I(1) random walk; m: step series (cumulative stance); r follows an ECM around alpha + b1 x + b2 m."""
    rng = np.random.default_rng(seed)
    x = 0.02 + np.cumsum(rng.normal(0, 0.0006, n))
    z = rng.normal(0, 0.002, n)
    changes = {n // 5: 1, n // 3: 1, (2 * n) // 3: -1, (3 * n) // 4: -1} if changes is None else changes
    m = np.zeros(n)
    for i, v in changes.items():
        m[i:] += v
    r = np.empty(n)
    r[0] = alpha + b1 * x[0] + b2 * m[0]
    for i in range(1, n):
        anchor = alpha + b1 * x[i - 1] + b2 * m[i - 1]
        r[i] = r[i - 1] + a * (r[i - 1] - anchor) + sigma * rng.standard_normal()
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"r": r, "x": x, "z": z, "m": m}, index=idx)


def policy_frame(rows):
    """rows: (date, slope, centre)."""
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d, _, _ in rows], name="announced")
    return pd.DataFrame({"type": "scheduled", "slope": [s for _, s, _ in rows], "centre": [c for _, _, c in rows],
                         "width": 0, "verified": True, "summary": ""}, index=idx)


# ------------------------------------------------------------------ data file and timing
@pytest.mark.skipif(not HAVE_POLICY, reason="policy file not present")
def test_real_policy_file_loads():
    pol = loaders.load_policy()
    assert pol.index.is_monotonic_increasing and pol.index.is_unique
    assert pol[["slope", "centre", "width"]].isin((-1, 0, 1)).all().all()
    assert (pol["slope"] != 0).sum() >= 2                       # at least one move each way in the sample period


def test_load_policy_rejects_bad_codes_and_order(tmp_path):
    head = "Date,Type,Slope,Centre,Width,Verified,Summary\n"
    (tmp_path / "a.csv").write_text(head + "14/10/2021,scheduled,2,0,0,no,x\n")
    with pytest.raises(ValueError, match="-1, 0 or 1"):
        loaders.load_policy(tmp_path / "a.csv")
    (tmp_path / "b.csv").write_text(head + "14/10/2022,scheduled,1,0,0,no,x\n14/10/2021,scheduled,1,0,0,no,x\n")
    with pytest.raises(ValueError, match="increasing"):
        loaders.load_policy(tmp_path / "b.csv")
    (tmp_path / "c.csv").write_text(head + "14/10/2021,scheduled,1,0,0,yes,x\n25/01/2022,off-cycle,0,1,0,no,\n")
    pol = loaders.load_policy(tmp_path / "c.csv")
    assert list(pol["verified"]) == [True, False] and list(pol["slope"]) == [1, 0]


def test_stance_timing_and_codings():
    pol = policy_frame([("2024-01-10", 1, 0), ("2024-01-17", 0, 1), ("2024-02-01", -1, 0)])
    dates = pd.bdate_range("2024-01-02", "2024-02-09")
    strict = loaders.make_stance(pol, dates, "slope", strict=True)
    same = loaders.make_stance(pol, dates, "slope", strict=False)
    allc = loaders.make_stance(pol, dates, "all", strict=True)
    at = lambda s, d: s.loc[pd.Timestamp(d)]
    assert at(strict, "2024-01-09") == 0 and at(strict, "2024-01-10") == 0 and at(strict, "2024-01-11") == 1
    assert at(same, "2024-01-10") == 1                                  # same-day: usable on the announcement date
    assert at(strict, "2024-01-18") == 1 and at(allc, "2024-01-18") == 2  # re-centring counts only in 'all'
    assert at(strict, "2024-02-01") == 1 and at(strict, "2024-02-02") == 0 and at(allc, "2024-02-02") == 1
    for d, v in strict.items():                                         # every value uses statements before d only
        assert v == pol.loc[pol.index < d, "slope"].sum()
    with pytest.raises(ValueError):
        loaders.make_stance(pol, dates, "rates")


def test_build_dataset_adds_the_stance_known_before_each_date():
    pol = policy_frame([("2024-01-10", 1, 0)])
    dates = pd.bdate_range("2024-01-02", "2024-01-31")
    r = pd.Series(0.03, index=dates, name="r")
    sofr = pd.DataFrame({"sofr": 0.05, "pub_date": dates - pd.Timedelta(days=1)}, index=pd.DatetimeIndex(dates - pd.Timedelta(days=2)))
    df = loaders.build_dataset(r, sofr, None, True, pol, "slope")
    assert "m" in df and (df["m"] == loaders.make_stance(pol, df.index)).all()
    assert loaders.build_dataset(r, sofr).columns.tolist() == ["r", "x"]          # no policy -> unchanged


# ------------------------------------------------------------------ the ECM column
def test_stance_enters_the_anchor_and_is_recovered():
    ests = [ecm.fit_ecm(sim_policy_system(seed=s), 1, 0, True) for s in range(4)]
    m = ests[0]
    assert "m_lag" in m.fit.names and m.has_policy
    assert "m_lag" in ecm.nested_columns(m.fit.names)                     # M0 drops it (H0: beta1 = beta2 = 0)
    assert np.mean([e.beta2_policy for e in ests]) == pytest.approx(0.004, abs=0.001)
    assert np.mean([e.beta1 for e in ests]) == pytest.approx(0.6, abs=0.1)
    st = m.structural_table()
    assert "beta2_policy" in st.index and st.loc["beta2_policy", "estimate"] == pytest.approx(m.beta2_policy)


def test_m0_is_the_same_with_or_without_the_stance():
    df = sim_policy_system(600, seed=3)
    with_m = ecm.fit_ecm(df, 2, 0, True)
    without = ecm.fit_ecm(df.drop(columns="m"), 2, 0, True)
    m0a = subset(with_m.fit, ecm.nested_columns(with_m.fit.names))
    m0b = subset(without.fit, ecm.nested_columns(without.fit.names))
    assert m0a.names == m0b.names and m0a.coef == pytest.approx(m0b.coef) and m0a.n == m0b.n


def test_a_stance_that_never_changes_is_left_out():
    df = sim_policy_system(400, seed=4, changes={})
    assert ecm.stance_array(df) is None
    assert "m_lag" not in ecm.fit_ecm(df, 1, 0, True).fit.names


def test_origin_design_uses_the_stance_at_the_origin():
    df = sim_policy_system(200, seed=5)
    r, x, z, m = (df[c].to_numpy() for c in ("r", "x", "z", "m"))
    X, names, s = ecm.origin_design(r, x, z, 2, 0, True, m)
    T = 120
    assert names.index("m_lag") == 3 and X[T - s][3] == m[T]


# ------------------------------------------------------------------ bootstrap tests
def test_bootstrap_tests_restrict_the_stance():
    df = sim_policy_system(500, seed=6)
    assert "m_lag" in nested.anchor_test(df, 1, 0, True, B=9, seed=1)["restrict"]
    assert set(nested.cointegration_ecm_test(df, 1, 0, True, B=9, seed=1)["restrict"]) == {"r_lag", "x_lag", "m_lag"}
    assert nested.policy_test(df, 1, 0, True, B=9, seed=1)["restrict"] == ["m_lag"]
    with pytest.raises(ValueError):
        nested.policy_test(df.drop(columns="m"), 1, 0, True, B=9)


def test_policy_test_power_and_a_null_case():
    strong = nested.policy_test(sim_policy_system(1000, b2=0.004, seed=7), 1, 0, True, B=49, seed=2)
    assert strong["p_boot_F"] <= 0.04
    null = nested.policy_test(sim_policy_system(1000, b2=0.0, seed=8), 1, 0, True, B=49, seed=2)
    assert null["p_boot_F"] > 0.05


@pytest.mark.parametrize("which", ["anchor", "coint"])
def test_fast_boot_matches_nested_with_the_stance(which):
    df = sim_policy_system(400, seed=9)
    fast = (fast_boot.anchor_test if which == "anchor" else fast_boot.cointegration_ecm_test)(df, 2, 0, True, B=19, seed=4)
    slow = (nested.anchor_test if which == "anchor" else nested.cointegration_ecm_test)(df, 2, 0, True, B=19, seed=4)
    assert fast["restrict"] == slow["restrict"]
    for k in ("F", "t", "p_boot_F", "p_boot_t_left", "cv5_F"):
        assert fast[k] == pytest.approx(slow[k], rel=1e-7)


# ------------------------------------------------------------------ race
def test_rolling_drops_a_step_column_the_window_cannot_identify():
    rng = np.random.default_rng(0)
    n, h, w = 400, 1, 100
    R = np.cumsum(rng.normal(size=n)) * 0.1
    m = np.r_[np.zeros(250), np.ones(n - 250)]                       # one change at row 250
    X = np.column_stack([np.ones(n), R, m])
    T, f = race._rolling(R, X, h, w, steps=[2], min_obs=20)
    _, f_no_m = race._rolling(R, X[:, :2], h, w)
    ok = race.step_support(m, T, h, w, 20)
    assert (~ok).any() and ok.any()
    assert f[~ok] == pytest.approx(f_no_m[~ok])                       # unidentified: exactly the model without m
    for k in np.flatnonzero(ok)[[0, -1]]:                             # identified: plain OLS with m
        t = T[k]
        rows = np.arange(t - h - w + 1, t - h + 1)
        beta = np.linalg.lstsq(X[rows], R[rows + h], rcond=None)[0]
        assert f[k] == pytest.approx(X[t] @ beta, rel=1e-8)
    # support needs >= 20 rows on each side of the latest value inside the window
    t = T[np.flatnonzero(ok)[0]]
    assert (m[t - h - w + 1:t - h + 1] == 1).sum() == 20


def test_race_with_the_stance_does_not_look_ahead():
    df = sim_policy_system(600, seed=10)
    r, x, z, m = (df[c].to_numpy() for c in ("r", "x", "z", "m"))
    base = race.direct_forecasts(r, x, z, 5, 150, True, 2, 0, m)
    k = 450
    bumped = m.copy()
    bumped[k:] += 3.0                                                # an extra (future) MAS move
    pert = race.direct_forecasts(r, x, z, 5, 150, True, 2, 0, bumped)
    ok = base["T"] < k
    for key in ("rw", "m0", "m1"):
        assert pert[key][ok] == pytest.approx(base[key][ok])
    assert not np.allclose(pert["m1"][~ok], base["m1"][~ok])         # ... and it is used once it is known


def test_run_race_uses_the_stance_from_the_data():
    df = sim_policy_system(700, seed=11)
    with_m = race.run_race(df, (1, 10), window=200, B=0, p=1)["summary"]
    without = race.run_race(df.drop(columns="m"), (1, 10), window=200, B=0, p=1)["summary"]
    assert with_m["rmse_m0_bp"].to_numpy() == pytest.approx(without["rmse_m0_bp"].to_numpy())   # M0 untouched
    assert not np.allclose(with_m["rmse_m1_bp"], without["rmse_m1_bp"])


# ------------------------------------------------------------------ placebo checks
def test_placebo_tells_a_real_stance_from_an_irrelevant_one():
    real = sim_policy_system(1200, b2=0.006, seed=21, changes={150: 1, 400: -1, 600: 1, 800: 1, 1000: -1})
    pl = robustness.stance_placebo(real, 1, n_sim=60, seed=1)
    assert list(pl.index) == ["same_signs", "shuffled", "sign_patterns"] and pl["p"].between(0, 1).all()
    assert (pl["p"] < 0.10).all()
    assert pl.loc["sign_patterns", "n"] == 2 ** 5 and pl.loc["sign_patterns", "p"] >= 1 / 32      # the real one counts itself
    none = sim_policy_system(1200, b2=0.0, seed=22, changes={150: 1, 400: -1, 600: 1, 800: 1, 1000: -1})
    assert robustness.stance_placebo(none, 1, n_sim=60, seed=1).loc["same_signs", "p"] > 0.10


def test_rivals_and_leave_one_out_use_the_real_moves():
    df = sim_policy_system(1200, b2=0.006, seed=23, changes={150: 1, 400: -1, 600: 1, 1000: -1})
    rv = robustness.stance_rivals(df, 1)
    assert rv["F"].idxmax() == "MAS stance" and {"linear trend"} <= set(rv.index) and len(rv) == 6
    loo = robustness.stance_leave_one_out(df, 1)
    assert len(loo) == 5 and loo.loc["none", "F"] == pytest.approx(rv.loc["MAS stance", "F"])
    assert (loo["F"].iloc[1:] < loo["F"].iloc[0]).all()


def test_provenance_records_the_policy_file_only_when_it_is_used():
    df = sim_policy_system(200, seed=24)
    used = provenance.run_info(df, {})["data_sha256"]
    assert (loaders.POLICY_CSV.name in used) == HAVE_POLICY
    assert loaders.POLICY_CSV.name not in provenance.run_info(df.drop(columns="m"), {})["data_sha256"]


# ------------------------------------------------------------------ simulator
def test_simulate_ecm_with_the_stance_reproduces_one_fitted_step():
    df = sim_policy_system(500, seed=12)
    head = df.iloc[:-1]
    m = ecm.fit_ecm(head, 2, 0, True)
    m0 = dataclasses.replace(m, fit=dataclasses.replace(m.fit, s2=0.0))
    path = simulate.simulate_ecm(m0, head, [df["x"].iloc[-1]], [df["z"].iloc[-1]], n_paths=2, seed=1)
    _, X = ecm.design(df, 2, 0, True)
    assert path[:, 1] == pytest.approx(df["r"].iloc[-2] + float(X.iloc[-1].to_numpy() @ m.fit.coef))
    # a further MAS move on day 2 shifts day 3 by e * (change), nothing else changes
    xs = [df["x"].iloc[-1]] * 3
    hold = simulate.simulate_ecm(m0, head, xs, None, n_paths=1, seed=1)
    moved = simulate.simulate_ecm(m0, head, xs, None, n_paths=1, seed=1, m_path=[head["m"].iloc[-1]] * 1 + [head["m"].iloc[-1] - 1] * 2)
    assert moved[0, :3] == pytest.approx(hold[0, :3])
    assert moved[0, 3] - hold[0, 3] == pytest.approx(-m.fit.c("m_lag"))
