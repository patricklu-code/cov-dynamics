"""Time the two frozen models of experiments/r3_stein_final.py on one fold of a development series with the last
`--drop` assets removed (to time 17 assets on an 18-asset development name). Writes nothing.

    py -m experiments.r3_stein_time <config> [--drop 1] [--fold -1]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from experiments import r3_stein_common as c
from experiments import r3_stein_final as fin
from spdcov.data import standard_folds, standard_series
from spdcov.evaluate import loss_qlike
from spdcov.riem_models import Ctx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--drop", type=int, default=1)
    ap.add_argument("--fold", type=int, default=-1)
    args = ap.parse_args()
    c.guard(args.config)
    if not args.config.startswith(("v2_", "tick_")):
        raise SystemExit("development names only")
    series = standard_series(args.config)
    fold = standard_folds(series)[args.fold]
    n = series.cov.shape[1] - args.drop
    cov = np.ascontiguousarray(series.cov[:, :n, :n])
    print(f"{args.config}: n = {n}, T = {len(cov)}, {series.per_day} windows per day, fold {args.fold}: {len(fold.train)} training and "
          f"{len(fold.test)} test windows", flush=True)
    ctx = Ctx(cov, series.slot)
    for name, model in fin.make().items():
        t0 = time.time()
        p = model.fit(ctx, fold.train)
        f = model.predict(ctx, p, fold.test)
        ok = bool(np.isfinite(f).all() and np.linalg.eigvalsh(f)[:, 0].min() > 0)
        print(f"  {name}: {time.time() - t0:.1f}s, positive definite {ok}, Stein loss {loss_qlike(f, cov[fold.test]).mean():.4f}", flush=True)
        ctx.clear_fold()


if __name__ == "__main__":
    main()
