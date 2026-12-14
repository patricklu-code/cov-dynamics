"""Realized covariance matrices from a panel of one-minute returns."""
from __future__ import annotations

import numpy as np


def realized_cov(ret: np.ndarray, window: int, step: int = 1, subsample: bool = True) -> np.ndarray:
    """Realized covariance on non-overlapping windows inside each day.

    ret     (days, minutes, assets) one-minute log returns
    window  window length in minutes; minutes left over at the end of the day are dropped
    step    return horizon in minutes (1 = one-minute returns)
    subsample  average the estimator over the `step` possible grid offsets, each rescaled to the
               full window (Zhang, Mykland and Ait-Sahalia subsampling)

    Returns (days, windows_per_day, assets, assets).
    """
    days, minutes, n = ret.shape
    k = minutes // window
    r = ret[:, : k * window].reshape(days, k, window, n)
    if step == 1:
        return np.einsum("dkti,dktj->dkij", r, r)
    out = np.zeros((days, k, n, n))
    offsets = range(step) if subsample else range(1)
    for o in offsets:
        m = (window - o) // step
        agg = r[:, :, o:o + m * step].reshape(days, k, m, step, n).sum(3)
        out += np.einsum("dkti,dktj->dkij", agg, agg) * (window / (m * step))
    return out / len(offsets)


def shrink_to_diagonal(c: np.ndarray, alpha: float) -> np.ndarray:
    """(1 - alpha) C + alpha diag(C)."""
    d = np.zeros_like(c)
    i = np.arange(c.shape[-1])
    d[..., i, i] = c[..., i, i]
    return (1 - alpha) * c + alpha * d


def to_corr(c: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.diagonal(c, axis1=-2, axis2=-1))
    return c / (s[..., :, None] * s[..., None, :])
