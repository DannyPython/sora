"""GARCH(1,1) with standardised Student-t innovations for the model residuals (Proposal 4.3.3, 4.6; McNeil-Frey 2000).

Why
  The noise checks reject the Proposal's Gaussian, constant-variance noise (excess kurtosis ~9, ARCH-LM p ~ 0), and the
  VaR backtest and the density check fail on breach clustering / volatility clustering. The usual repair is to model
  the variance of the residuals:

      e_t = sigma_t * u_t,     sigma_t^2 = omega + alpha e_{t-1}^2 + beta sigma_{t-1}^2,     u_t ~ iid t_nu / sd(t_nu)

  (u_t has mean 0 and variance 1). The mean equation (the ECM) is untouched: this is a model of its residuals, fitted
  in a second step (the McNeil-Frey two-step approach).

What is here
  fit_garch_t        Gaussian-free maximum likelihood (Student-t), on residuals rescaled to unit variance for
                     conditioning; parameters are mapped from an unconstrained vector so that omega > 0, alpha, beta >= 0,
                     alpha + beta < 1 and nu > 2 always hold
  GarchT.filter      sigma_t for a residual series and the one-step-ahead sigma_{n+1}
  t_ppf / t_cdf      quantile and cdf of the STANDARDISED t (variance 1)
  simulate_garch_t   simulator with known parameters (tests)

The variance recursion is evaluated with scipy.signal.lfilter (sigma2_t = u_t + beta sigma2_{t-1} is a first-order
linear filter), so one likelihood evaluation costs microseconds and the fit can be repeated inside a rolling backtest.
sigma_1^2 is set to the sample variance of the residuals (the usual convention).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, signal, special, stats


# ------------------------------------------------------------------ standardised Student t
def t_ppf(prob, nu: float):
    """Quantile of the t distribution rescaled to variance 1."""
    return stats.t.ppf(prob, nu) * np.sqrt((nu - 2.0) / nu)


def t_cdf(x, nu: float):
    """cdf of the t distribution rescaled to variance 1."""
    return stats.t.cdf(np.asarray(x, float) * np.sqrt(nu / (nu - 2.0)), nu)


# ------------------------------------------------------------------ recursion and likelihood
def sigma2_path(e: np.ndarray, omega: float, alpha: float, beta: float, s0: float | None = None) -> np.ndarray:
    """(n + 1,) conditional variances: sigma2[t] for t = 0..n-1 (sigma2[0] = s0, default the sample variance) and,
    in the last position, the one-step-ahead forecast sigma2[n] = omega + alpha e_{n-1}^2 + beta sigma2[n-1]."""
    e = np.asarray(e, float)
    s0 = float(np.mean(e ** 2)) if s0 is None else s0
    u = omega + alpha * e ** 2                                       # u[t] feeds sigma2[t + 1]
    rest = signal.lfilter([1.0], [1.0, -beta], u, zi=[beta * s0])[0]
    return np.r_[s0, rest]


def _unpack(theta):
    w, a, b, v = theta
    pers = special.expit(a)                                          # alpha + beta in (0, 1)
    alpha = pers * special.expit(b)
    return float(np.exp(w)), float(alpha), float(pers - alpha), float(2.0 + np.exp(v))


def _pack(omega, alpha, beta, nu):
    pers = min(max(alpha + beta, 1e-4), 1 - 1e-4)
    share = min(max(alpha / pers, 1e-4), 1 - 1e-4)
    return np.array([np.log(omega), special.logit(pers), special.logit(share), np.log(max(nu - 2.0, 1e-3))])


def _loglik(e: np.ndarray, omega, alpha, beta, nu) -> float:
    s2 = sigma2_path(e, omega, alpha, beta)[:-1]
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        return -np.inf
    c = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2.0))
    return float(np.sum(c - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(e ** 2 / (s2 * (nu - 2.0)))))


# ------------------------------------------------------------------ the fit
@dataclass(frozen=True)
class GarchT:
    omega: float
    alpha: float
    beta: float
    nu: float
    loglik: float
    n: int
    converged: bool

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def uncond_sd(self) -> float:
        return float(np.sqrt(self.omega / (1.0 - self.persistence)))

    @property
    def half_life_days(self) -> float:
        """Days for a variance shock to halve."""
        return float(np.log(0.5) / np.log(self.persistence)) if 0 < self.persistence < 1 else np.inf

    def filter(self, e) -> tuple[np.ndarray, float]:
        """(sigma_t for every residual, sigma for the next, unseen, day)."""
        s2 = sigma2_path(np.asarray(e, float), self.omega, self.alpha, self.beta)
        return np.sqrt(s2[:-1]), float(np.sqrt(s2[-1]))

    def as_dict(self) -> dict:
        return {"omega": self.omega, "alpha": self.alpha, "beta": self.beta, "nu": self.nu,
                "persistence": self.persistence, "half_life_days": self.half_life_days, "loglik": self.loglik,
                "n": self.n, "converged": self.converged}


STARTS = ((0.05, 0.90, 6.0), (0.15, 0.80, 5.0), (0.30, 0.50, 4.0))


def fit_garch_t(e, start: GarchT | None = None) -> GarchT:
    """Maximum likelihood GARCH(1,1)-t of the residuals e (mean taken as 0). `start` (a previous fit, e.g. on the
    previous rolling window) is tried first; otherwise a few standard starting points, best likelihood kept."""
    e = np.asarray(e, float)
    sc = float(np.sqrt(np.mean(e ** 2)))
    if not np.isfinite(sc) or sc == 0:
        raise ValueError("residuals have zero or undefined variance")
    x = e / sc                                                       # unit variance: omega ~ 1 - alpha - beta
    nll = lambda th: -_loglik(x, *_unpack(th))
    starts = [_pack(start.omega / sc ** 2, start.alpha, start.beta, start.nu)] if start is not None else []
    starts += [_pack(1 - a - b, a, b, v) for a, b, v in STARTS]
    best = None
    for th0 in starts:
        with np.errstate(all="ignore"):
            res = optimize.minimize(nll, th0, method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 1000})
        if not np.isfinite(res.fun):
            continue
        if best is None or res.fun < best.fun - 1e-9:
            best = res
        if start is not None and best is res and res.success:
            break                                                    # warm start converged: no need for the others
    if best is None:
        raise RuntimeError("GARCH fit failed from every starting point")
    om, al, be, nu = _unpack(best.x)
    ll = _loglik(x, om, al, be, nu) - len(x) * np.log(sc)            # log-likelihood of e itself
    return GarchT(om * sc ** 2, al, be, nu, float(ll), len(x), bool(best.success))


def standardise(e, fit: GarchT | None = None) -> tuple[np.ndarray, GarchT]:
    """(e_t / sigma_t, fit): residuals filtered by a GARCH(1,1)-t (fitted here unless given)."""
    e = np.asarray(e, float)
    fit = fit_garch_t(e) if fit is None else fit
    return e / fit.filter(e)[0], fit


# ------------------------------------------------------------------ simulation (tests)
def simulate_garch_t(n: int, omega: float, alpha: float, beta: float, nu: float, seed: int = 0, burn: int = 500):
    """(e, sigma): a GARCH(1,1)-t path of length n after `burn` discarded steps."""
    rng = np.random.default_rng(seed)
    u = rng.standard_t(nu, n + burn) * np.sqrt((nu - 2.0) / nu)
    e, s2 = np.empty(n + burn), np.empty(n + burn)
    s2[0] = omega / (1 - alpha - beta)
    e[0] = np.sqrt(s2[0]) * u[0]
    for t in range(1, n + burn):
        s2[t] = omega + alpha * e[t - 1] ** 2 + beta * s2[t - 1]
        e[t] = np.sqrt(s2[t]) * u[t]
    return e[burn:], np.sqrt(s2[burn:])
