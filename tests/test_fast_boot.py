import time

import numpy as np
import pandas as pd
import pytest

from ssef import fast_boot, nested

from test_m1 import sim_system


def system(n=300, seed=1, shift=False):
    df = sim_system(n, seed=seed)
    return df, (df.index[n // 2] if shift else None)


def dgp_for(df, p=2, q=0, with_z=True, restrict=None, null="unit_root", bd=None):
    return nested.NullDGP(df, p, q, with_z, restrict, null, 10, bd)


# ------------------------------------------------------------------ the pseudo-samples
@pytest.mark.parametrize("p,q,with_z,bd_shift", [(2, 0, True, False), (0, 0, True, False), (3, 1, False, False), (2, 0, True, True)])
def test_paths_equal_the_draws_of_nested_for_the_same_seed(p, q, with_z, bd_shift):
    df, bd = system(shift=bd_shift)
    dgp = dgp_for(df, p, q, with_z, bd=bd)
    fast = fast_boot.paths(dgp, np.random.default_rng(7), 6)
    rng = np.random.default_rng(7)
    slow = np.stack([dgp.draw(rng) for _ in range(6)])
    assert fast.shape == slow.shape == (6, len(df))
    assert fast == pytest.approx(slow, rel=1e-9, abs=1e-12)
    assert np.all(fast[:, :dgp.s] == df["r"].to_numpy()[:dgp.s])               # the first values are the actual ones


def test_paths_keep_the_random_stream_in_step_with_nested():
    """After B fast draws the generator is where B slow draws would leave it: later draws stay comparable."""
    df, _ = system()
    dgp = dgp_for(df)
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    fast_boot.paths(dgp, a, 5)
    for _ in range(5):
        dgp.draw(b)
    assert a.integers(1 << 30) == b.integers(1 << 30)


# ------------------------------------------------------------------ the statistics
@pytest.mark.parametrize("restrict,tcol", [(None, "x_lag"), (["r_lag", "x_lag"], "r_lag")])
def test_batched_statistics_equal_the_one_at_a_time_ones(restrict, tcol):
    df, _ = system(seed=2)
    dgp = dgp_for(df, 2, 0, True, restrict)
    R = fast_boot.paths(dgp, np.random.default_rng(1), 8)
    y, X = fast_boot.design(dgp, R)
    F, t = fast_boot.stats_many(y, X, dgp.names, dgp.restrict, tcol)
    for b in range(8):
        f1, t1 = dgp.stats(R[b], dgp.restrict, tcol)
        assert (F[b], t[b]) == pytest.approx((f1, t1), rel=1e-7)


def test_design_matches_design_arrays_column_by_column():
    from ssef.restricted_ecm import design_arrays
    df, bd = system(shift=True)
    dgp = dgp_for(df, 3, 1, True, bd=bd)
    R = fast_boot.paths(dgp, np.random.default_rng(2), 3)
    y, X = fast_boot.design(dgp, R)
    for b in range(3):
        y1, X1, names, _ = design_arrays(R[b], dgp.x, dgp.z, 3, 1, True, dgp.shift)
        assert names == dgp.names
        assert y[b] == pytest.approx(y1) and X[b] == pytest.approx(X1)


# ------------------------------------------------------------------ the tests themselves
@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize("which", ["anchor", "ecm"])
def test_fast_tests_return_what_nested_returns(which, shift):
    df, bd = system(seed=4, shift=shift)
    kw = dict(p=2, q=0, with_z=True, B=40, block=10, seed=11, break_date=bd)
    if which == "anchor":
        a, b = nested.anchor_test(df, null="unit_root", **kw), fast_boot.anchor_test(df, null="unit_root", **kw)
    else:
        a, b = nested.cointegration_ecm_test(df, **kw), fast_boot.cointegration_ecm_test(df, **kw)
    assert set(a) == set(b)
    for k in ("F", "t", "p_boot_F", "p_boot_t_left", "p_boot_t_abs", "cv5_F", "cv5_t_left"):
        assert a[k] == pytest.approx(b[k], rel=1e-7), k
    assert a["F_boot"] == pytest.approx(b["F_boot"], rel=1e-7) and a["t_boot"] == pytest.approx(b["t_boot"], rel=1e-7)
    assert a["restrict"] == b["restrict"] and a["B"] == b["B"] == 40


def test_the_fitted_null_and_no_fx_variants_agree_too():
    df, _ = system(seed=5)
    a = nested.anchor_test(df, 1, 0, False, "fitted", 30, 10, 3)
    b = fast_boot.anchor_test(df, 1, 0, False, "fitted", 30, 10, 3)
    assert a["p_boot_F"] == b["p_boot_F"] and a["F_boot"] == pytest.approx(b["F_boot"], rel=1e-7)


def test_the_result_does_not_depend_on_the_chunk_size():
    df, _ = system(seed=6)
    kw = dict(df=df, p=2, q=0, with_z=True, restrict=None, null="unit_root", B=37, block=10, seed=9, break_date=None, tcol="x_lag")
    a, b = fast_boot.bootstrap(chunk=100, **kw), fast_boot.bootstrap(chunk=8, **kw)
    assert a["F_boot"] == pytest.approx(b["F_boot"], rel=1e-9) and a["p_boot_F"] == b["p_boot_F"]


def test_the_fast_version_is_faster():
    df, _ = system(n=700, seed=7)
    kw = dict(p=2, q=0, with_z=True, null="unit_root", B=60, block=10, seed=1)

    def best(f):
        out = []
        for _ in range(2):
            t = time.perf_counter()
            f(df, **kw)
            out.append(time.perf_counter() - t)
        return min(out)
    assert best(fast_boot.anchor_test) < best(nested.anchor_test) / 1.5
