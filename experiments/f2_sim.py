"""f2 (b): simulations. Which property of the data makes the log-domain choices better under Stein loss?

    py -m experiments.f2_sim [config ...] [--jobs 8]      (configs: daily, half, w70, six35)

A simulated series has the layout of the configuration (assets, windows per day, one-minute returns per window,
shrinkage) and a known true covariance path built from the data in steps:

    L0   constant covariance (the Frechet mean of the data), Gaussian returns
    L1   L0 with Student t5 returns
    L2s  the common level follows the data's smooth level (time-of-day pattern and a five-day centred median),
         shape constant
    L2   the common level is the data's level window by window (keeps the spikes), shape constant
    L3s  every asset's variance follows its own smooth path (pattern and five-day median), correlation constant
    L3w  every asset's variance is the data's realized variance window by window, capped at the 99.5% quantile of
         its window slot (the few largest windows of each asset removed), correlation constant
    L3   the same without the cap (keeps the outlier windows)
    L4   L3 with the correlation matrix of a slowly varying path (leave-one-out log-domain mean over +-2 days)
    L5   L4 with Student t5 returns

On each series the four forecasts of experiments.f2_subsets (arithmetic or log-domain EWMA; arithmetic or Frechet
slot means for the time of day; Stein scale factor; validated decay) are run on the standard folds and scored by
Stein loss against the simulated realized matrix (as with data) and against the true covariance. Seeds 0, 1, 2.
Output: results/f2_mechanism/sim/sim.csv (per configuration, step, seed) and summary.csv.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f2_common import out_dir, pop_jobs
from experiments.f2_subsets import make
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.airm import expm, logm
from spdcov.data import standard_folds, standard_series
from spdcov.evaluate import loss_qlike, test_index
from spdcov.rcov import shrink_to_diagonal, to_corr
from spdcov.riem_round2 import Align, run_folds

STEPS = ("L0", "L1", "L2s", "L2", "L3s", "L3w", "L3", "L4", "L5")
SEEDS = (0, 1, 2)


def smooth_by_slot(x: np.ndarray, slot: np.ndarray, per_day: int) -> np.ndarray:
    """Slot mean plus a centred five-day rolling median of the deviations (x is (T,) or (T, n))."""
    x2 = x.reshape(len(x), -1)
    pat = np.stack([x2[slot == j].mean(0) for j in range(per_day)])[slot]
    dev = pd.DataFrame(x2 - pat).rolling(5 * per_day, center=True, min_periods=1).median().values
    return (pat + dev).reshape(x.shape)


def slow_corr(series) -> np.ndarray:
    al = Align("frtw", series.cov, series.slot, np.arange(len(series.cov)))
    L = logm(al.z)
    T, K = len(L), 2 * series.per_day
    c = np.concatenate([np.zeros((1,) + L.shape[1:]), np.cumsum(L, 0)])
    lo, hi = np.maximum(np.arange(T) - K, 0), np.minimum(np.arange(T) + K + 1, T)
    m = (c[hi] - c[lo] - L) / (hi - lo - 1)[:, None, None]
    return to_corr(al.inverse(expm(m), np.arange(T)))


def true_path(series, step: str) -> np.ndarray:
    cov, slot, k = series.cov, series.slot, series.per_day
    T, n = cov.shape[:2]
    mean = airm.frechet_mean(cov)
    if step in ("L0", "L1"):
        return np.broadcast_to(mean, cov.shape).copy()
    if step in ("L2s", "L2"):
        g = np.linalg.slogdet(cov)[1] / n
        if step == "L2s":
            g = smooth_by_slot(g, slot, k)
        return np.exp(g - g.mean())[:, None, None] * mean
    v = np.log(np.einsum("tii->ti", cov))
    if step == "L3s":
        v = smooth_by_slot(v, slot, k)
    if step == "L3w":
        for j in range(k):
            v[slot == j] = np.minimum(v[slot == j], np.quantile(v[slot == j], 0.995, axis=0))
    d = np.exp(0.5 * v)
    r = slow_corr(series) if step in ("L4", "L5") else np.broadcast_to(to_corr(mean), cov.shape)
    return d[:, :, None] * r * d[:, None, :]


def task(config: str, step: str, seed: int) -> dict:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = test_index(folds)
    sig = true_path(series, step)
    rng = np.random.default_rng(seed)
    r = dg.synthetic_returns(sig, int(series.window), rng, df=5.0 if step in ("L1", "L5") else None)
    c = np.einsum("tmi,tmj->tij", r, r)
    if series.shrink:
        c = shrink_to_diagonal(c, series.shrink)
    F, info = run_folds(make, c, series.slot, folds, n_jobs=1)
    row = {"config": config, "step": step, "seed": seed, "n": c.shape[1], "m": int(series.window), "per_day": series.per_day}
    for k, f in F.items():
        row[k] = float(loss_qlike(f[idx], c[idx]).mean())
        row["truth_" + k] = float(loss_qlike(f[idx], sig[idx]).mean())
        row["alpha_" + k] = float(np.median([d["h"]["alpha"] for d in info[k]]))
        row["kappa_" + k] = float(np.mean([d["kappa"] for d in info[k]]))
    for name, a, b in (("centre", "euc@frt", "euc@ar"), ("domain", "le@frt", "euc@frt"), ("total", "le@frt", "euc@ar")):
        row[name] = row[a] / row[b] - 1
        row["truth_" + name] = row["truth_" + a] / row["truth_" + b] - 1
    row["sec"] = round(time.time() - t0, 1)
    return row


def main(argv: list[str]) -> None:
    from joblib import Parallel, delayed
    argv, n_jobs = pop_jobs(argv)
    configs = argv or ["daily", "half", "w70", "six35"]
    out = out_dir("sim")
    jobs = [(c, s, seed) for c in configs for s in STEPS for seed in SEEDS]
    rows = Parallel(n_jobs=n_jobs)(delayed(task)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sim.csv", index=False)
    cols = ["euc@ar", "euc@frt", "le@ar", "le@frt", "centre", "domain", "total", "truth_euc@ar", "truth_le@frt", "truth_centre", "truth_domain",
            "truth_total", "alpha_euc@frt", "alpha_le@frt", "kappa_euc@frt", "kappa_le@frt"]
    agg = df.groupby(["config", "step"], sort=False)[cols].mean().reset_index()
    sd = df.groupby(["config", "step"], sort=False)[["centre", "domain", "total"]].std().reset_index().rename(columns={k: k + "_sd" for k in ("centre", "domain", "total")})
    agg = agg.merge(sd, on=["config", "step"])
    agg.to_csv(out / "summary.csv", index=False)
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
