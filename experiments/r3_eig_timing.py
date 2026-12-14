"""Run time of the frozen models (experiments/r3_eig_final.py), one fold, one process, one thread.

    py -m experiments.r3_eig_timing

Each model is timed alone (its own cache) and the two together (shared cache, as the final script runs them) on the
first standard fold of development series with 18 and 6 assets, on the 18-asset series with copper dropped (17), and
on a synthetic series of 45 assets (260 days of 6 windows; random walk of the log variances of a fixed random frame
plus Wishart noise) to check that nothing depends on the number of assets. Writes results/r3_eigframe/timing.json.
"""
from __future__ import annotations

import json
import time

import numpy as np

from experiments import r3_eig_common as rc
from experiments.r3_eig_final import MODELS
from spdcov import eigframe as ef


def synthetic(n: int = 45, days: int = 260, per_day: int = 6, m: int = 120, seed: int = 3):
    rng = np.random.default_rng(seed)
    T = days * per_day
    slot, day = np.tile(np.arange(per_day), days), np.repeat(np.arange(days), per_day)
    g = np.linalg.qr(rng.standard_normal((n, n)))[0] @ np.diag(np.exp(rng.uniform(-0.5, 0.5, n))) @ np.linalg.qr(rng.standard_normal((n, n)))[0]
    logv = np.cumsum(0.05 * rng.standard_normal((T, n)), 0) * 0.5 + 0.3 * np.sin(2 * np.pi * slot / per_day)[:, None]
    cov = np.empty((T, n, n))
    for t in range(T):
        x = (rng.standard_normal((m, n)) * np.exp(0.5 * logv[t])) @ g.T
        cov[t] = x.T @ x / m
    return cov, slot, day


def time_fold(cov, slot, day, train, test) -> dict:
    out = {}
    for name, spec in MODELS.items():
        t0 = time.time()
        f, info = ef.forecast_fold(cov, slot, day, train, test, spec, cache={})
        out[name] = round(time.time() - t0, 2)
        assert np.isfinite(f).all() and np.linalg.eigvalsh(f)[:, 0].min() > 0 and info["fallback"] == 0
    cache: dict = {}
    t0 = time.time()
    for spec in MODELS.values():
        ef.forecast_fold(cov, slot, day, train, test, spec, cache=cache)
    out["both, shared cache"] = round(time.time() - t0, 2)
    return out


def main() -> None:
    res = {}
    for name, drop in [("tick_w35", ()), ("tick_w15", ()), ("v2_w70", ()), ("tick_daily", ()), ("tick_w35", ("HG",)), ("tick_six15", ())]:
        d = rc.Data(name, drop=drop)
        fo = d.folds[0]
        key = f"{name}{' without HG' if drop else ''}: n={d.cov.shape[1]}, {d.per_day} windows per day, {len(fo.train)} training rows, {len(fo.test)} test rows"
        res[key] = time_fold(d.cov, d.slot, d.day, fo.train, fo.test)
        print(key, res[key], flush=True)
    cov, slot, day = synthetic()
    train, test = np.where(day < 200)[0], np.where((day >= 200) & (day < 220))[0]
    key = f"synthetic: n=45, 6 windows per day, {len(train)} training rows, {len(test)} test rows"
    res[key] = time_fold(cov, slot, day, train, test)
    print(key, res[key], flush=True)
    (rc.OUT / "timing.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
