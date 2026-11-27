"""Faster bootstrap tests, with the SAME numbers as nested.py.

nested.py draws the B pseudo-samples of a bootstrap one after another: every draw is a Python loop of ~1,300 steps,
so a test with B = 99 takes about 0.3 s, and run_validation.py runs three such tests on each of thousands of simulated
datasets. Here the B draws are generated TOGETHER (the recursion over time stays, but each step now updates all B
paths at once) and the F / t statistics of all draws are computed in batches. Nothing else changes:

  * the random numbers are consumed in the same order (block indices draw by draw), so for a given seed the pseudo-
    samples are the ones nested.py would have produced, up to floating-point rounding (~1e-12);
  * the statistics are the same formulas as nested._stats (normal equations, the same restriction);
  * the returned dictionaries have the same keys, so `anchor_test` / `cointegration_ecm_test` here are drop-in
    replacements (tests/test_fast_boot.py checks p-values, statistics and critical values against nested.py).

Use it when many bootstrap tests are needed (simulation studies); nested.py stays the reference implementation.
"""
from __future__ import annotations

import numpy as np

from . import nested

CHUNK = 100          # draws processed together: memory is about CHUNK * n * k * 8 bytes (about 13 MB for n = 1300, k = 13)


def paths(dgp: nested.NullDGP, rng, B: int) -> np.ndarray:
    """(B, n) pseudo r series satisfying H0; the first s values are the actual ones. Same stream of random numbers as
    calling dgp.draw(rng) B times."""
    m, p, s = len(dgp.y), dgp.p, dgp.s
    idx = np.stack([nested.block_idx(m, dgp.block, rng) for _ in range(B)])
    e = dgp.resid[idx]                                                  # (B, m) resampled residuals
    DR = np.empty((B, m + p))                                           # d r history, oldest first: DR[:, i:i + p] = dr_{i-p}..dr_{i-1}
    if p:
        DR[:, :p] = np.asarray(dgp.dr_pre[::-1], float)
    R = np.empty((B, len(dgp.r)))
    R[:, :s] = dgp.r[:s]
    r_prev = np.full(B, float(dgp.r[s - 1]))
    a0, fixed = dgp.a0, dgp.fixed
    phi_rev = np.ascontiguousarray(dgp.phi[::-1])                       # phi_k multiplies dr_{i-k}: reversed to match DR's order
    for i in range(m):
        dri = fixed[i] + a0 * r_prev + e[:, i]
        if p:
            dri = dri + DR[:, i:i + p] @ phi_rev
        r_prev = r_prev + dri
        R[:, s + i] = r_prev
        DR[:, p + i] = dri
    return R


def design(dgp: nested.NullDGP, R: np.ndarray):
    """(y, X) for every row of R: y is (B, m), X is (B, m, k), columns in dgp.names order (restricted_ecm.design_arrays)."""
    B, n = R.shape
    s = dgp.s
    idx = np.arange(s, n)
    m = len(idx)
    dr = np.concatenate([np.full((B, 1), np.nan), np.diff(R, axis=1)], axis=1)          # dr[:, j] = r_j - r_{j-1}
    dx = np.r_[np.nan, np.diff(dgp.x)]
    cols = []
    for nm in dgp.names:
        if nm == "const":
            c = np.ones((B, m))
        elif nm == "r_lag":
            c = R[:, idx - 1]
        elif nm == "x_lag":
            c = np.broadcast_to(dgp.x[idx - 1], (B, m))
        elif nm == "shift":
            c = np.broadcast_to(np.asarray(dgp.shift, float)[idx - 1], (B, m))
        elif nm == "m_lag":
            c = np.broadcast_to(dgp.m[idx - 1], (B, m))
        elif nm.startswith("dx"):
            c = np.broadcast_to(dx[idx - int(nm[2:])], (B, m))
        elif nm == "z":
            c = np.broadcast_to(dgp.z[idx], (B, m))
        elif nm.startswith("dr_"):
            c = dr[:, idx - int(nm[3:])]
        else:
            raise ValueError(f"unknown regressor {nm}")
        cols.append(c)
    return dr[:, idx], np.stack(cols, axis=2)


def stats_many(y: np.ndarray, X: np.ndarray, names, restrict, tcol: str = "r_lag"):
    """(F, t) for every row: F for dropping `restrict`, t of `tcol`. Batched version of nested._stats."""
    B, n, k = X.shape
    Xt = X.transpose(0, 2, 1)
    XtXi = np.linalg.inv(Xt @ X)
    b = np.einsum("bij,bj->bi", XtXi, np.einsum("bnk,bn->bk", X, y))
    e = y - np.einsum("bnk,bk->bn", X, b)
    rss = np.einsum("bn,bn->b", e, e)
    keep = [i for i, nm in enumerate(names) if nm not in restrict]
    Xr = X[:, :, keep]
    br = np.linalg.solve(Xr.transpose(0, 2, 1) @ Xr, np.einsum("bnk,bn->bk", Xr, y)[..., None])[..., 0]
    er = y - np.einsum("bnk,bk->bn", Xr, br)
    rssr = np.einsum("bn,bn->b", er, er)
    q = k - len(keep)
    F = ((rssr - rss) / q) / (rss / (n - k))
    i = names.index(tcol)
    t = b[:, i] / np.sqrt(rss / (n - k) * XtXi[:, i, i])
    return F, t


def bootstrap(df, p, q, with_z, restrict, null, B, block, seed, break_date, tcol="r_lag", chunk: int = CHUNK) -> dict:
    """Drop-in for nested._bootstrap."""
    dgp = nested.NullDGP(df, p, q, with_z, restrict, null, block, break_date)
    restrict = dgp.restrict
    F_obs, t_obs = nested._stats(dgp.y, dgp.X, dgp.names, restrict, tcol)
    rng = np.random.default_rng(seed)
    Fb, tb = np.empty(B), np.empty(B)
    for a in range(0, B, chunk):
        nb = min(chunk, B - a)
        y, X = design(dgp, paths(dgp, rng, nb))
        Fb[a:a + nb], tb[a:a + nb] = stats_many(y, X, dgp.names, restrict, tcol)
    return {"F": F_obs, "t": t_obs, "B": B, "null": null, "block": block, "restrict": restrict,
            "p_boot_F": float((1 + np.sum(Fb >= F_obs)) / (B + 1)),
            "p_boot_t_left": float((1 + np.sum(tb <= t_obs)) / (B + 1)),
            "p_boot_t_abs": float((1 + np.sum(np.abs(tb) >= abs(t_obs))) / (B + 1)),
            "cv5_F": float(np.quantile(Fb, 0.95)), "cv5_t_left": float(np.quantile(tb, 0.05)),
            "F_boot": Fb, "t_boot": tb}


def anchor_test(df, p: int = 2, q: int = 0, with_z: bool = True, null: str = "unit_root", B: int = 499,
                block: int = 10, seed: int = 2027, break_date=None) -> dict:
    """Same as nested.anchor_test (H0: M0 is enough), faster."""
    return bootstrap(df, p, q, with_z, None, null, B, block, seed, break_date, tcol="x_lag")


def cointegration_ecm_test(df, p: int = 2, q: int = 0, with_z: bool = True, B: int = 499, block: int = 10,
                           seed: int = 2027, break_date=None) -> dict:
    """Same as nested.cointegration_ecm_test (H0: no levels relation), faster."""
    return bootstrap(df, p, q, with_z, nested.levels_restriction(df, break_date), "unit_root", B, block, seed, break_date,
                     tcol="r_lag")
