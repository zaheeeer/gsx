"""One-sided tests for the mean of i.i.d. variables in [0, 1].

Each function tests H0: E[y] <= m0 against E[y] > m0 at level alpha and
returns True when H0 is rejected. All five tests are valid for any i.i.d.
sample of [0, 1]-valued variables; they differ in power.

* hoeffding: Hoeffding (1963).
* hb: the Hoeffding-Bentkus p-value of Bates et al. (2021), applied to the
  loss 1 - y.
* eb: the empirical Bernstein bound of Maurer and Pontil (2009, Theorem 4).
* betting: a nonnegative capital process with predictable bets, in the style
  of Waudby-Smith and Ramdas (2024); rejection by Ville's inequality. Bets are
  sized for the fixed sample size n (the default test of GSX).
* betting_tu: the same test with time-uniform bets.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom

BOUNDS = ("hoeffding", "hb", "eb", "betting_tu", "betting")


def _check(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y must be a non-empty 1-D array")
    if y.min() < -1e-12 or y.max() > 1 + 1e-12:
        raise ValueError("y must lie in [0, 1]")
    return np.clip(y, 0.0, 1.0)


def hoeffding(y, m0: float, alpha: float) -> bool:
    y = _check(y)
    n = y.size
    return bool(y.mean() - m0 >= math.sqrt(math.log(1.0 / alpha) / (2.0 * n)))


def _h1(a: float, b: float) -> float:
    """Bernoulli KL divergence kl(a || b) with the convention 0 log 0 = 0."""
    out = 0.0
    if a > 0:
        out += a * math.log(a / b)
    if a < 1:
        out += (1 - a) * math.log((1 - a) / (1 - b))
    return out


def hb_pvalue(y, m0: float) -> float:
    """p-value for H0: E[y] <= m0 via the loss l = 1 - y and risk level r = 1 - m0."""
    y = _check(y)
    n = y.size
    r = 1.0 - m0
    if r <= 0:
        return 1.0
    if r >= 1:
        return 0.0 if y.mean() > 0 else 1.0
    lbar = 1.0 - y.mean()
    p_hoeff = math.exp(-n * _h1(min(lbar, r), r))
    p_bentkus = math.e * float(binom.cdf(math.ceil(n * lbar - 1e-12), n, r))
    return min(p_hoeff, p_bentkus, 1.0)


def hb(y, m0: float, alpha: float) -> bool:
    return bool(hb_pvalue(y, m0) <= alpha)


def eb(y, m0: float, alpha: float) -> bool:
    y = _check(y)
    n = y.size
    if n < 2:
        return False
    var = float(y.var(ddof=1))
    log_term = math.log(2.0 / alpha)
    lower = y.mean() - math.sqrt(2.0 * var * log_term / n) - 7.0 * log_term / (3.0 * (n - 1))
    return bool(lower > m0)


def _betting(y, m0: float, alpha: float, c: float, horizon: bool) -> bool:
    y = _check(y)
    if m0 <= 0:
        return bool(y.mean() > 0)
    n = y.size
    t = np.arange(1, n + 1, dtype=float)
    mu_hat = (0.5 + np.cumsum(y)) / (t + 1.0)
    sigma2 = (0.25 + np.cumsum((y - mu_hat) ** 2)) / (t + 1.0)
    sigma2_prev = np.concatenate(([0.25], sigma2[:-1]))  # uses y_1..y_{t-1} only
    scale = float(n) if horizon else t * np.log1p(t)
    lam = np.sqrt(2.0 * math.log(1.0 / alpha) / (sigma2_prev * scale))
    lam = np.minimum(lam, c / m0)
    log_capital = np.cumsum(np.log1p(lam * (y - m0)))
    return bool(log_capital.max() >= math.log(1.0 / alpha))


def betting(y, m0: float, alpha: float, c: float = 0.75) -> bool:
    """Reject H0: E[y] <= m0 if the capital process ever reaches 1/alpha.

    Capital K_t = prod_{i<=t} (1 + lam_i (y_i - m0)) with predictable
    lam_i in [0, c/m0]; with c < 1 every factor is positive, and under H0 the
    process is a nonnegative supermartingale, so Ville's inequality bounds the
    false-rejection probability by alpha. The bet follows the predictable
    plug-in rule of Waudby-Smith and Ramdas with the sample size n, fixed before
    sampling, in place of t log(1 + t). Any predictable bet keeps the test valid;
    the choice only affects power.
    """
    return _betting(y, m0, alpha, c, horizon=True)


def betting_tu(y, m0: float, alpha: float, c: float = 0.75) -> bool:
    """Same test with the time-uniform plug-in bet (scale t log(1 + t))."""
    return _betting(y, m0, alpha, c, horizon=False)


def _project_tu(vals, p, var: float, m0: float, alpha: float, t_from: int, t_max: int,
                log_cap0: float, ss0: float, c: float) -> float:
    """First t in (t_from, t_max] at which the expected log capital of betting_tu reaches
    log(1/alpha), when draws after t_from follow the distribution (vals, p) with
    variance var; inf if it does not."""
    if t_max <= t_from:
        return math.inf
    L = math.log(1.0 / alpha)
    tf = np.arange(t_from + 1, t_max + 1, dtype=float)
    sig_prev = (ss0 + (tf - 1.0 - t_from) * var) / tf
    lam = np.minimum(np.sqrt(2.0 * L / (np.maximum(sig_prev, 1e-12) * tf * np.log1p(tf))),
                     c / m0)
    path = log_cap0 + np.cumsum(np.log1p(np.outer(lam, np.asarray(vals) - m0)) @ p)
    hit = np.flatnonzero(path >= L)
    return float(tf[hit[0]]) if hit.size else math.inf


def betting_tu_projection(y, m0: float, alpha: float, t_max: int, c: float = 0.75,
                          optimism: float = 0.0, observed: bool = True) -> float:
    """Projected sample size at which betting_tu first rejects H0: E[y] <= m0.

    With observed=True, y are the test's own draws: they fix the current log capital,
    and later draws are projected from their empirical distribution. Returns y.size if
    the test already rejects. With observed=False, y is only a sample of the
    distribution, and the test is projected from its first draw. In both cases the
    expected log-capital increment at time t is the mean of log(1 + lam_t (y_i - m0))
    over the sample, with lam_t the bet the test would place (its running variance
    continued at the sample variance). With optimism z > 0 the projected draws are
    shifted up by z standard errors of the sample mean, so a configuration whose margin
    is uncertain is not given up on early. Returns inf if the shifted mean is at most m0
    or the threshold is not reached by t_max. Used only to decide whether to keep
    sampling; it never enters a test decision."""
    y = _check(y)
    n = y.size
    var = float(y.var())
    shift = optimism * math.sqrt(var / n)
    if observed:
        t = np.arange(1, n + 1, dtype=float)
        mu_hat = (0.5 + np.cumsum(y)) / (t + 1.0)
        ss = 0.25 + np.cumsum((y - mu_hat) ** 2)
        sigma2_prev = np.concatenate(([0.25], ss[:-1] / t[:-1]))
        lam = np.minimum(np.sqrt(2.0 * math.log(1.0 / alpha) / (sigma2_prev * t * np.log1p(t))),
                         c / m0)
        log_capital = np.cumsum(np.log1p(lam * (y - m0)))
        if log_capital.max() >= math.log(1.0 / alpha):
            return float(n)
        t_from, log_cap0, ss0 = n, float(log_capital[-1]), float(ss[-1])
    else:
        t_from, log_cap0, ss0 = 0, 0.0, 0.25
    if y.mean() + shift <= m0:
        return math.inf
    vals, counts = np.unique(y, return_counts=True)
    return _project_tu(vals + shift, counts / n, var, m0, alpha, t_from, t_max, log_cap0,
                       ss0, c)


TESTS = {"hoeffding": hoeffding, "hb": hb, "eb": eb, "betting_tu": betting_tu,
         "betting": betting}


def reject(bound: str, y, m0: float, alpha: float) -> bool:
    if bound not in TESTS:
        raise ValueError(f"bound must be one of {BOUNDS}")
    return TESTS[bound](y, m0, alpha)
