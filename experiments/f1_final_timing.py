"""Timing of experiments.f1_final on a synthetic series of the size of the largest tick configuration
(494 days, up to 18 windows per day, 18 assets; a tenth of the days lose their last windows). No data is read
and nothing is written.

    py -m experiments.f1_final_timing [--jobs 8] [--days 494] [--per-day 18] [--n 18]
"""
from __future__ import annotations

import sys
import time

import numpy as np

from experiments import f1_final
from spdcov.data import CovSeries
from scipy.signal import lfilter

from spdcov import airm


def main(argv: list[str]) -> None:
    def take(flag, default):
        return int(argv[argv.index(flag) + 1]) if flag in argv else default
    jobs, days, per_day, n = take("--jobs", 8), take("--days", 494), take("--per-day", 18), take("--n", 18)
    t0 = time.time()
    rng = np.random.default_rng(0)
    T = days * per_day
    slot, day = np.tile(np.arange(per_day), days), np.repeat(np.arange(days), per_day)
    x = lfilter([1.0], [1.0, -0.99], 0.03 * airm.sym(rng.standard_normal((T, n, n))), axis=0)     # stationary path of logs
    x += 0.3 * np.sin(2 * np.pi * slot / per_day)[:, None, None] * np.eye(n)                      # time of day
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    r = (q * np.geomspace(0.3, 3.0, n)) @ q.T * 1e-2
    chol = np.linalg.cholesky(airm.sym(r @ airm.expm(x) @ r))
    m = 2 * n
    ret = rng.standard_normal((T, m, n)) @ np.swapaxes(chol, -1, -2)
    cov = airm.sym(np.swapaxes(ret, -1, -2) @ ret / m)
    rng = np.random.default_rng(1)
    short = rng.random(days) < 0.1
    keep = ~(short[day] & (slot >= per_day - 3))
    cov, slot, day = cov[keep], slot[keep], day[keep]
    dates = np.datetime64("2025-01-01") + np.arange(days)
    series = CovSeries(cov, day, slot, dates, [f"A{i}" for i in range(n)], 15, 10.0, 0.0, label="synthetic")
    print(f"synthetic series: {len(cov)} matrices, {n} assets, built in {time.time() - t0:.0f}s", flush=True)
    f1_final.run_series(series, "synthetic", jobs, None, save=False)


if __name__ == "__main__":
    main(sys.argv[1:])
