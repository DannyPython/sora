"""S-REIT scenario code (ssef/sreit.py, run_sreit.py), on MADE-UP REITs with known answers."""
import numpy as np
import pandas as pd
import pytest

from ssef import paths as P
from ssef import sreit

from test_m1 import sim_system

FAKE = pd.DataFrame({"ticker": ["AAA", "BBB"], "name": ["Fake A", "Fake B"],
                     "total_borrowings_sgd_m": [1000.0, 2000.0], "pct_debt_sgd": [100.0, 75.0],
                     "pct_fixed_debt": [60.0, 80.0], "distributable_income_sgd_m": [100.0, 150.0], "icr_x": [4.0, 3.0],
                     "avg_cost_of_debt_pct": [3.0, 3.5], "dpu_change_per_100bps_pct": [-4.0, -2.0], "verified": ["no", "no"]})


def write_fake(tmp_path, df=FAKE):
    f = tmp_path / "sreits.csv"
    df.to_csv(f, index=False)
    return f


def test_load_and_floating_debt(tmp_path):
    r = sreit.load_reits(write_fake(tmp_path))
    assert sreit.floating_sgd_debt(r).to_dict() == pytest.approx({"AAA": 400.0, "BBB": 300.0})
    with pytest.raises(ValueError):
        sreit.load_reits(write_fake(tmp_path, FAKE.assign(pct_fixed_debt=[60.0, 180.0])))
    with pytest.raises(ValueError):
        sreit.load_reits(write_fake(tmp_path, FAKE.drop(columns="icr_x")))
    with pytest.raises(ValueError):
        sreit.load_reits(write_fake(tmp_path, FAKE.assign(icr_x=[4.0, np.nan])))


def test_loan_rate_lags_a_jump():
    """SORA jumps by 1 point on day 1 and stays: the 63-day average climbs over 63 days, so its average over the
    year is below 1 point by exactly the lag."""
    hist, H, w = np.full(63, 2.0), 252, 63
    dr = sreit.loan_rate_change(hist, np.full((1, H), 3.0), w)
    ramp = np.minimum(np.arange(1, H + 1) / w, 1.0)
    assert dr[0] == pytest.approx(ramp.mean())
    assert sreit.loan_rate_change(hist, np.full((3, H), 2.0), w) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        sreit.loan_rate_change(np.ones(10), np.ones((1, H)), w)


def test_cost_table_arithmetic(tmp_path):
    r = sreit.load_reits(write_fake(tmp_path))
    scen = {("m0", "garch", "drawn"): np.r_[np.zeros(95), np.full(5, 2.0)]}            # 5% of paths: +2 points
    c = sreit.cost_table(r, scen).set_index("ticker")
    a = c.loc["AAA"]
    assert a["rate_change_pp_mean"] == pytest.approx(0.1)
    assert a["extra_interest_sgd_m_mean"] == pytest.approx(400 * 0.1 / 100)
    assert a["pct_of_distributable_income_mean"] == pytest.approx(0.4)
    assert a["extra_interest_sgd_m_p99"] == pytest.approx(8.0)                         # 400 x 2%
    # ICR: interest 30, EBITDA 120; p95 extra between 0 and 8 -> ICR between 120/38 and 4
    assert 120 / 38 <= a["icr_at_p95"] <= 4.0


def test_check_against_reits(tmp_path):
    ch = sreit.check_against_reits(sreit.load_reits(write_fake(tmp_path)))
    assert ch.loc["AAA", "ours_pct_of_distributable_income"] == pytest.approx(-4.0)    # 400 x 1% / 100
    assert ch.loc["BBB", "ours_pct_of_distributable_income"] == pytest.approx(-2.0)    # 300 x 1% / 150
    assert ch["ratio_ours_to_reit"].to_numpy() == pytest.approx([1.0, 1.0])


def test_rate_scenarios_shapes_and_sofr_shocks():
    df = sim_system(700, seed=3)
    scen, fits = sreit.rate_scenarios(df, n_paths=400, p=2, window=300)
    assert set(fits) == set(P.MODELS)
    keys = set(scen)
    assert {("rw", "garch", "drawn"), ("m1", "normal", "+1pp"), ("m1", "garch", "-1pp")} <= keys
    assert all(v.shape == (400,) for v in scen.values())
    up, down = scen[("m1", "garch", "+1pp")].mean(), scen[("m1", "garch", "-1pp")].mean()
    hold = scen[("m1", "garch", "+0pp")].mean()
    assert down < hold < up                                  # SOFR scenarios move SORA the way M1 says they should
    again, _ = sreit.rate_scenarios(df, n_paths=400, p=2, window=300)
    assert all(np.array_equal(scen[k], again[k]) for k in scen)


def test_driver_runs_on_fake_reits(tmp_path):
    import run_sreit
    R = run_sreit.main(["--fast", "--data", str(write_fake(tmp_path)), "--out", str(tmp_path / "out")], sim_system(700, seed=4))
    for f in ("headline.csv", "cost_scenarios.csv", "check_against_reits.csv", "garch_params.csv", "run_info.json"):
        assert (tmp_path / "out" / f).exists()
    assert len(R["cost"]) == 2 * len(R["scen"])
    assert "reits_sha256" in (tmp_path / "out" / "run_info.json").read_text()
