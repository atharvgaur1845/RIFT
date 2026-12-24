"""Uncertainty estimates for the LLM diagnostic."""
from __future__ import annotations

import numpy as np


def _p(b: np.ndarray) -> float:
    return float(min(1.0, 2 * (min((b <= 0).sum(), (b >= 0).sum()) + 1) / (len(b) + 1)))


def boot(stat, n: int, reps: int = 5000, seed: int = 0) -> dict:
    """Resample items: how much would the result move with other items testing the same operator changes?"""
    rng = np.random.default_rng(seed)
    b = np.array([stat(rng.integers(0, n, n)) for _ in range(reps)])
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return {"value": float(stat(np.arange(n))), "low": float(lo), "high": float(hi), "p": _p(b)}


def cluster_boot(x: np.ndarray, group: np.ndarray, reps: int = 5000, seed: int = 0) -> dict:
    """Resample whole groups. With few groups the interval tends to be too narrow."""
    _, g = np.unique(group, return_inverse=True)
    n, total = np.bincount(g), np.bincount(g, x)
    k = len(n)
    w = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), reps)
    b = (w @ total) / (w @ n)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"value": float(x.mean()), "low": float(lo), "high": float(hi), "p": _p(b), "groups": k}


def _t_cdf_abs(df: int) -> tuple[np.ndarray, np.ndarray]:
    """P(|T| <= t) on a grid. Substituting t = sqrt(df) tan(a) turns the density into cos(a) ** (df - 1)."""
    a = np.linspace(0, np.pi / 2, 200_001)
    y = np.cos(a) ** (df - 1)
    c = np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2)])
    return a, c / c[-1]


def t_crit(df: int, level: float = 0.95) -> float:
    a, c = _t_cdf_abs(df)
    return float(np.sqrt(df) * np.tan(np.interp(level, c, a)))


def t_p(t: float, df: int) -> float:
    a, c = _t_cdf_abs(df)
    return float(1 - np.interp(np.arctan(abs(t) / np.sqrt(df)), a, c))


def random_effects(x: np.ndarray, group: np.ndarray) -> dict:
    """Two-level model: x = mean + group effect + item noise. Groups count about equally when their effects differ a lot.

    Variances by the method of moments with a pooled item variance; Hartung-Knapp t interval, never narrower than the
    plain one.
    """
    _, g = np.unique(group, return_inverse=True)
    n = np.bincount(g)
    k, total = len(n), len(x)
    m = np.bincount(g, x) / n
    within = ((x - m[g]) ** 2).sum() / (total - k)
    between = (n * (m - x.mean()) ** 2).sum() / (k - 1)
    tau2 = max(0.0, (between - within) / ((total - (n**2).sum() / total) / (k - 1)))
    out = {"group_sd": float(np.sqrt(tau2)), "item_sd": float(np.sqrt(within)), "groups": k}
    if tau2 + within == 0:  # every item gives the same number
        v = float(x.mean())
        return {"value": v, "low": v, "high": v, "p": float(v == 0)} | out
    w = 1 / (tau2 + within / n)
    mu = float((w * m).sum() / w.sum())
    se = float(np.sqrt(max(1.0, (w * (m - mu) ** 2).sum() / (k - 1)) / w.sum()))
    h = t_crit(k - 1) * se
    return {"value": mu, "low": mu - h, "high": mu + h, "p": t_p(mu / se, k - 1)} | out


def holm(ps: list[float]) -> list[float]:
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - r)))
        out[i] = run
    return out
