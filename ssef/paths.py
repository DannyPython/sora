"""Day-by-day simulated paths and the longer-horizon VaR test (the fixed plan is PLAN_HORIZONS.md).

At every origin T the DAILY model is estimated on the last `window` days (targets up to r_T only), then simulated forward:

    RW : dr = e
    M0 : dr_i = c + a r_{i-1} + sum_k phi_k dr_{i-k} + e_i
    M1 : M0 + b x_{i-1} + d dx_i + g z_i        (restricted_ecm's columns, no break, no policy stance)

Shocks e: 'normal' = Gaussian with the window's residual sd; 'garch' = GARCH(1,1)-t of the window's residuals, whose
volatility is updated along every path. SOFR and FX are not known after T: M1's paths draw (dx, z) pairs of the window,
demeaned, so SOFR has no trend and its uncertainty is part of the risk (x_path fixes SOFR instead: a scenario).
The VaR of r_{T+h}, or of the average of r_{T+1..T+h}, is a quantile of the simulated values.
Computation is in percent. No look-ahead: nothing after T enters, and the random numbers depend only on (seed, T, model).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import garch as G
from .backtest import tick_loss
from .race import _nw_t
from .restricted_ecm import design_arrays, nested_columns

MODELS = ("rw", "m0", "m1")
METHODS = ("normal", "garch")
TARGETS = {"h5": (5, "level"), "h20": (20, "level"), "h60": (60, "level"), "avg60": (60, "avg")}
QUANTS = {("up", 0.95): 0.95, ("up", 0.99): 0.99, ("down", 0.95): 0.05, ("down", 0.99): 0.01}


# ------------------------------------------------------------------ the model at one origin
@dataclass(frozen=True)
class State:
    """A daily model estimated at one origin (percent)."""
    coef: dict                 # const, r_lag, x_lag, dx0, z, dr_1..dr_p (absent = 0)
    resid: np.ndarray          # window residuals in time order
    s: float                   # their sd, sqrt(RSS / (window - k))
    r: float
    x: float
    hist: np.ndarray           # dr_T, dr_{T-1}, ..., dr_{T-p+1}
    pool: np.ndarray           # (window, 2) demeaned (dx, z) pairs of the window


class Daily:
    """Window-by-window OLS of the daily ECM; state(model, T) is everything needed to simulate from origin T."""

    def __init__(self, df: pd.DataFrame, p: int = 8, window: int = 500):
        self.r, self.x, self.z = (df[c].to_numpy(float) * 100 for c in ("r", "x", "z"))
        self.p, self.window = p, window
        self.dr = np.r_[np.nan, np.diff(self.r)]
        self.dx = np.r_[np.nan, np.diff(self.x)]
        self.y, self.X, self.names, self.s0 = design_arrays(self.r, self.x, self.z, p, 0, True)
        drop = nested_columns(self.names)
        self.cols = {"m1": list(range(len(self.names))), "m0": [i for i, nm in enumerate(self.names) if nm not in drop]}

    def origins(self, hmin: int) -> np.ndarray:
        return np.arange(self.s0 + self.window - 1, len(self.r) - hmin)

    def state(self, model: str, T: int) -> State:
        rows = np.arange(T - self.window + 1, T + 1) - self.s0             # regression rows with targets r_{T-window+1..T}
        y = self.y[rows]
        if model == "rw":
            coef, e, k = {}, y, 0
        else:
            c = self.cols[model]
            b = np.linalg.lstsq(self.X[rows][:, c], y, rcond=None)[0]
            coef, e, k = dict(zip([self.names[i] for i in c], b)), y - self.X[rows][:, c] @ b, len(c)
        pool = np.column_stack([self.dx[T - self.window + 1:T + 1], self.z[T - self.window + 1:T + 1]])
        return State(coef, e, float(np.sqrt(e @ e / (self.window - k))), self.r[T], self.x[T],
                     self.dr[T - np.arange(self.p)] if self.p else np.empty(0), pool - pool.mean(axis=0))


# ------------------------------------------------------------------ simulation
def simulate(st: State, H: int, n_paths: int, rng, method: str = "normal", garch: G.GarchT | None = None,
             x_path=None) -> np.ndarray:
    """(n_paths, H) simulated r_{T+1..T+H} (percent). method 'garch' needs the GarchT of the window's residuals.
    x_path (H,): SOFR fixed on a scenario, FX return 0; None = SOFR and FX drawn from the window."""
    c = st.coef
    a, const, phi = c.get("r_lag", 0.0), c.get("const", 0.0), [c[f"dr_{k}"] for k in range(1, len(st.hist) + 1) if f"dr_{k}" in c]
    b, d, g = c.get("x_lag", 0.0), c.get("dx0", 0.0), c.get("z", 0.0)
    has_x = "x_lag" in c
    r, x = np.full(n_paths, st.r), np.full(n_paths, st.x)
    hist = [np.full(n_paths, v) for v in st.hist[:len(phi)]]
    out = np.empty((n_paths, H))
    if method == "garch":
        s2 = np.full(n_paths, garch.filter(st.resid)[1] ** 2)
        tscale = np.sqrt((garch.nu - 2.0) / garch.nu)
    for s in range(H):
        if method == "garch":
            e = np.sqrt(s2) * rng.standard_t(garch.nu, n_paths) * tscale
            s2 = garch.omega + garch.alpha * e ** 2 + garch.beta * s2
        elif method == "normal":
            e = st.s * rng.standard_normal(n_paths)
        else:
            raise ValueError(f"unknown method {method}")
        dr = const + a * r + e
        if has_x:
            if x_path is None:
                draw = st.pool[rng.integers(0, len(st.pool), n_paths)]
                dx, z = draw[:, 0], draw[:, 1]
            else:
                dx, z = x_path[s] - x, 0.0
            dr = dr + b * x + d * dx + g * z
            x = x + dx
        for k, ph in enumerate(phi):
            dr = dr + ph * hist[k]
        r = r + dr
        out[:, s] = r
        if hist:
            hist = [dr] + hist[:-1]
    return out


def target_values(paths: np.ndarray, h: int, kind: str) -> np.ndarray:
    return paths[:, h - 1] if kind == "level" else paths[:, :h].mean(axis=1)


def horizon_var(df: pd.DataFrame, p: int = 8, window: int = 500, n_paths: int = 5000, refit: int = 20, seed: int = 2027,
                models=MODELS, methods=METHODS, targets: dict = TARGETS, every: int = 1, progress=None):
    """(forecasts, garch table). forecasts: one row per (target, model, method, origin) with the path mean, the four
    quantiles and the realised value (decimals). Every `every`-th origin (1 = all, the plan)."""
    D = Daily(df, p, window)
    n, H, hmin = len(D.r), max(h for h, _ in targets.values()), min(h for h, _ in targets.values())
    fits: dict = {}
    rows, grows, t0 = [], [], time.time()
    Ts = D.origins(hmin)[::every]
    for j, T in enumerate(Ts):
        for mi, model in enumerate(models):
            st = D.state(model, T)
            if "garch" in methods and (j % refit == 0 or model not in fits):
                fits[model] = G.fit_garch_t(st.resid, start=fits.get(model))
                grows.append({"model": model, "origin": df.index[T], "a": st.coef.get("r_lag", np.nan)} | fits[model].as_dict())
            for method in methods:
                rng = np.random.default_rng([seed, int(T), mi, METHODS.index(method)])
                P = simulate(st, H, n_paths, rng, method, fits.get(model))
                for name, (h, kind) in targets.items():
                    if T + h >= n:
                        continue
                    v = target_values(P, h, kind)
                    act = D.r[T + h] if kind == "level" else D.r[T + 1:T + h + 1].mean()
                    q = np.quantile(v, list(QUANTS.values()))
                    rows.append((name, h, model, method, j, df.index[T], df.index[T + h], act / 100, v.mean() / 100, *(q / 100)))
        if progress is not None:
            progress(j + 1, len(Ts), time.time() - t0)
    cols = ["target", "h", "model", "method", "j", "origin", "date", "actual", "mean"] + [f"{t}_{L}" for t, L in QUANTS]
    return pd.DataFrame(rows, columns=cols), pd.DataFrame(grows)


# ------------------------------------------------------------------ inference with overlapping origins
def overlap_reference(N: int, h: int, n_sim: int = 4000, seed: int = 2027) -> np.ndarray:
    """Simulated Newey-West (h - 1 lags) t-statistics of a mean-zero series of length N with the dependence that h-day
    overlap creates (moving sum of h iid normals). Its tails are much fatter than N(0, 1) when N / h is small."""
    rng = np.random.default_rng([seed, N, h])
    out = np.empty(n_sim)
    for i in range(n_sim):
        c = np.cumsum(np.r_[0.0, rng.standard_normal(N + h - 1)])
        out[i] = _nw_t(c[h:] - c[:-h], h - 1)
    return out


def loss_test(d, h: int, ref: np.ndarray) -> tuple[float, float]:
    """(t, one-sided p) that E[d] > 0, d = loss of the first minus loss of the second forecast, overlapping origins.
    The HAC variance can fail (non-positive) in tiny samples: then p = 1 (no evidence)."""
    d = np.asarray(d, float)
    if not np.any(d != 0):
        return 0.0, 1.0
    with np.errstate(invalid="ignore"):
        t = _nw_t(d, h - 1)
    if not np.isfinite(t):
        return np.nan, 1.0
    return t, float((1 + np.sum(ref >= t)) / (len(ref) + 1))


def holm(p) -> np.ndarray:
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty(len(p))
    adj[o] = np.minimum(1.0, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return adj


def losses(fc: pd.DataFrame, tail: str, L: float) -> pd.DataFrame:
    """Tick loss in bp, index (target, origin), columns (model, method)."""
    tau = QUANTS[(tail, L)]
    g = fc.assign(loss=tick_loss(fc["actual"], fc[f"{tail}_{L}"], tau) * 1e4)
    return g.pivot(index=["target", "origin"], columns=["model", "method"], values="loss")


def compare(fc: pd.DataFrame, tail: str = "up", L: float = 0.95, n_ref: int = 4000, seed: int = 2027) -> pd.DataFrame:
    """Families A (garch vs normal, per model) and B (models against each other under garch) for one tail and level."""
    W = losses(fc, tail, L)
    refs, rows = {}, []
    for target in fc["target"].unique():
        w = W.loc[target].dropna()
        h, N = int(fc.loc[fc["target"] == target, "h"].iloc[0]), len(w)
        ref = refs.setdefault((N, h), overlap_reference(N, h, n_ref, seed))
        pairs = [("A", m, (m, "normal"), (m, "garch")) for m in MODELS]
        pairs += [("B", f"{b} vs {a}", (a, "garch"), (b, "garch")) for a, b in (("rw", "m0"), ("rw", "m1"), ("m0", "m1"))]
        for fam, lab, first, second in pairs:
            t, p = loss_test(w[first] - w[second], h, ref)
            rows.append({"family": fam, "target": target, "test": f"garch vs normal, {lab}" if fam == "A" else lab, "N": N,
                         "loss_first_bp": w[first].mean(), "loss_second_bp": w[second].mean(),
                         "gain_pct": (1 - w[second].mean() / w[first].mean()) * 100, "t": t, "p_second_better": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby("family")["p_second_better"].transform(lambda s: holm(s.to_numpy()))
    return out.sort_values("family", kind="stable").reset_index(drop=True)


def breaches(fc: pd.DataFrame) -> pd.DataFrame:
    """Breach counts on non-overlapping origins (every h-th, from the first) with the exact binomial test, and the
    breach rate over ALL origins (descriptive: overlapping)."""
    rows = []
    for (target, model, method), g in fc.groupby(["target", "model", "method"], sort=False):
        h = int(g["h"].iloc[0])
        for tail, L in QUANTS:
            hit = (g["actual"] > g[f"{tail}_{L}"]) if tail == "up" else (g["actual"] < g[f"{tail}_{L}"])
            sub = hit[g["j"] % h == 0]
            rows.append({"target": target, "model": model, "method": method, "tail": tail, "level": L, "N_separate": len(sub),
                         "breaches": int(sub.sum()), "expected": len(sub) * (1 - L),
                         "p_binom": float(stats.binomtest(int(sub.sum()), len(sub), 1 - L).pvalue),
                         "N_all": len(hit), "rate_all_pct": float(hit.mean() * 100)})
    return pd.DataFrame(rows)


def point_errors(fc: pd.DataFrame) -> pd.DataFrame:
    """RMSE and mean error (actual - path mean) in bp, all origins."""
    g = fc.assign(e=(fc["actual"] - fc["mean"]) * 1e4).groupby(["target", "model", "method"], sort=False)["e"]
    return pd.DataFrame({"rmse_bp": g.apply(lambda e: float(np.sqrt(np.mean(e ** 2)))), "mean_error_bp": g.mean()}).reset_index()
