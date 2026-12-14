"""Walk-forward folds, forecast losses and tests.

A forecast set is an array F of shape (T, n, n) aligned with a CovSeries: F[t] is the forecast of
cov[t] made with data up to t - 1 only (NaN where no forecast is made).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from spdcov import airm
from spdcov.data import CovSeries


@dataclass
class Fold:
    train: np.ndarray  # indices available for fitting (all strictly before test)
    test: np.ndarray   # indices to forecast


def walk_forward(series: CovSeries, first_train_days: int = 200, test_days: int = 20, max_train_days: int | None = None) -> list[Fold]:
    """Expanding-window folds by day: fit on days [0, d), forecast days [d, d + test_days).

    With max_train_days the training window is rolling instead of expanding.
    """
    n_days = int(series.day.max()) + 1
    folds = []
    for d in range(first_train_days, n_days, test_days):
        lo = 0 if max_train_days is None else max(0, d - max_train_days)
        train = np.flatnonzero((series.day >= lo) & (series.day < d))
        test = np.flatnonzero((series.day >= d) & (series.day < d + test_days))
        folds.append(Fold(train, test))
    return folds


def test_index(folds: list[Fold]) -> np.ndarray:
    return np.concatenate([f.test for f in folds])


# ---- losses: each maps (forecast, realized) of shape (..., n, n) to (...) ----

def loss_frobenius(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Squared Frobenius distance. Robust to noise in the realized proxy (Patton 2011)."""
    return ((f - c) ** 2).sum((-1, -2))


def loss_qlike(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Stein loss tr(F^-1 C) - log det(F^-1 C) - n. Robust to noise in the realized proxy, and
    invariant under C -> G C G', F -> G F G'."""
    n = f.shape[-1]
    m = np.linalg.solve(f, c)
    return np.trace(m, axis1=-1, axis2=-2) - np.linalg.slogdet(m)[1] - n


def loss_airm(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Squared affine-invariant distance. Not robust to proxy noise: the log penalises a noisy
    realized matrix even when the forecast equals the true covariance."""
    return airm.dist(f, c) ** 2


def loss_logeuclid(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    return ((airm.logm(f) - airm.logm(c)) ** 2).sum((-1, -2))


LOSSES = {"frobenius": loss_frobenius, "qlike": loss_qlike, "airm": loss_airm, "logeuclid": loss_logeuclid}


def gmv_weights(f: np.ndarray) -> np.ndarray:
    """Global minimum variance weights w = F^-1 1 / (1' F^-1 1)."""
    x = np.linalg.solve(f, np.ones(f.shape[:-1] + (1,)))[..., 0]
    return x / x.sum(-1, keepdims=True)


def gmv_realized_variance(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Realized variance w' C w of the minimum variance portfolio built from the forecast."""
    w = gmv_weights(f)
    return np.einsum("...i,...ij,...j->...", w, c, w)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int | None = None) -> dict:
    """Test of equal expected loss. d = loss_a - loss_b; a negative statistic favours a.

    Newey-West variance with Bartlett weights (default lags floor(T^(1/3))) and the Harvey,
    Leybourne and Newbold small-sample correction; p-value from Student t with T - 1 dof.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    t = len(d)
    lags = int(np.floor(t ** (1 / 3))) if lags is None else lags
    u = d - d.mean()
    var = (u @ u) / t
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / t
    if var <= 0:
        return {"mean_diff": float(d.mean()), "stat": float("nan"), "p": float("nan"), "n": t, "lags": lags}
    stat = d.mean() / np.sqrt(var / t)
    h = lags + 1  # treat the truncation as the forecast horizon in the correction
    stat *= np.sqrt(max((t + 1 - 2 * h + h * (h - 1) / t) / t, 1e-12))
    return {"mean_diff": float(d.mean()), "stat": float(stat), "p": float(2 * stats.t.sf(abs(stat), t - 1)), "n": t, "lags": lags}


def block_bootstrap_mean_diff(loss_a: np.ndarray, loss_b: np.ndarray, block: int = 20, n_boot: int = 5000, seed: int = 0) -> dict:
    """Circular block bootstrap interval for mean(loss_a - loss_b)."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    t = len(d)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t / block))
    starts = rng.integers(0, t, (n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None]) % t
    means = d[idx.reshape(n_boot, -1)[:, :t]].mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean_diff": float(d.mean()), "ci95": [float(lo), float(hi)], "share_boot_below_0": float((means < 0).mean())}


def score(forecasts: dict[str, np.ndarray], series: CovSeries, idx: np.ndarray, baseline: str | None = None) -> dict:
    """Mean losses on the test indices for each forecast set, plus tests against a baseline."""
    c = series.cov[idx]
    per_obs = {}
    for name, f in forecasts.items():
        ft = f[idx]
        if not np.isfinite(ft).all():
            raise ValueError(f"{name}: missing forecasts on the test indices")
        if np.linalg.eigvalsh(ft)[:, 0].min() <= 0:
            raise ValueError(f"{name}: a forecast is not positive definite")
        per_obs[name] = {k: fn(ft, c) for k, fn in LOSSES.items()}
        per_obs[name]["gmv_var"] = gmv_realized_variance(ft, c)
    out = {name: {k: float(v.mean()) for k, v in d.items()} for name, d in per_obs.items()}
    if baseline is not None:
        for name in forecasts:
            if name == baseline:
                continue
            out[name]["vs_" + baseline] = {k: diebold_mariano(per_obs[name][k], per_obs[baseline][k]) for k in per_obs[name]}
    return {"n_test": int(len(idx)), "mean": out, "per_obs": per_obs}
