"""r3_rob_size: the frozen models on a synthetic series of another size (run time, memory, positive definiteness).

    py -m experiments.r3_rob_size [--n 45] [--days 260] [--per-day 8] [--folds 2]

No market data is loaded. A random-walk covariance on SPD(n) with a time-of-day pattern, measured with Wishart
noise (m = 3 n returns per window), seed 0; the models of r3_rob_models.final are fitted on the first `folds`
standard folds (200 training days, 20-day blocks) in this process, one after the other. Prints the seconds per
fold and model, the peak resident memory and the Stein loss against persistence.
"""
from __future__ import annotations

import argparse
import resource
import time

import numpy as np

from experiments import r3_rob_models as M
from spdcov import robust as rb
from spdcov.evaluate import loss_qlike
from spdcov.riem_models import Ctx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--days", type=int, default=260)
    ap.add_argument("--per-day", type=int, default=8)
    ap.add_argument("--folds", type=int, default=2)
    args = ap.parse_args()
    n, days, per_day = args.n, args.days, args.per_day
    rng = np.random.default_rng(0)
    T = days * per_day
    a = rng.standard_normal((n, n)) / np.sqrt(n)
    base = a @ a.T + 0.5 * np.eye(n)
    level = np.cumsum(0.03 * rng.standard_normal(T))
    tod = 1.0 + 0.8 * np.cos(2 * np.pi * np.arange(per_day) / per_day) ** 2
    slot = np.tile(np.arange(per_day), days)
    sigma = base[None] * (np.exp(level) * tod[slot])[:, None, None] * 1e-4
    cov = rb.simulate_measurements(sigma, 3 * n, rng)
    ctx = Ctx(cov, slot)
    day = np.repeat(np.arange(days), per_day)
    out = []
    for k in range(args.folds):
        train = np.flatnonzero(day < 200 + 20 * k)
        test = np.flatnonzero((day >= 200 + 20 * k) & (day < 220 + 20 * k))
        for name, m in M.final(per_day).items():
            t0 = time.time()
            f = m.predict(ctx, m.fit(ctx, train), test)
            sec = time.time() - t0
            ok = bool(np.isfinite(f).all() and np.linalg.eigvalsh(f)[:, 0].min() > 0)
            out.append((k, name, sec, ok, float(loss_qlike(f, cov[test]).mean()), float(loss_qlike(cov[test - 1], cov[test]).mean())))
        ctx.clear_fold()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"n = {n}, {per_day} windows per day, T = {T}; peak memory {peak:.2f} GB")
    for k, name, sec, ok, q, q0 in out:
        print(f"  fold {k} {name}: {sec:.0f}s, positive definite {ok}, Stein {q:.3f} (persistence {q0:.3f})")


if __name__ == "__main__":
    main()
