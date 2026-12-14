"""f1: affine equivariance of every forecaster on the real series.

    py -m experiments.f1_equivariance [config ...] [--jobs 8]

For a fixed invertible G the series is replaced by G S G', every variant is run again from scratch (features,
fitting, validation), and its forecasts are mapped back with G^-1. A model that respects the affine-invariant
geometry returns the same forecasts. Reported per variant and G (results/f1_riemannian/<config>/equivariance.csv):

    mean_dist, max_dist   affine-invariant distance between the two forecasts of the same test point
    rel                   mean_dist divided by the mean distance between the forecast and the realized matrix
    qlike, qlike_g        mean Stein loss of the two forecast sets (the loss itself is invariant)
    hyper_changed         number of folds in which the validation block chose different hyperparameters

The matrices G are defined in experiments.f1_common.transforms (seeds 0 and 1).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f1_common import CONFIGS, out_dir, transforms
from spdcov import airm
from spdcov.data import standard_folds, standard_series
from spdcov.evaluate import loss_qlike, test_index
from spdcov.riem_run import all_variants, run_models


def run_config(config: str, n_jobs: int = 8) -> None:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = test_index(folds)
    var = all_variants(series.per_day)
    names = [n for n in var if "_ar_p" not in n]          # the lag study repeats riem_ar / le_ar / euc_ar
    c = series.cov
    F, info = run_models(c, series.slot, folds, names=names, n_jobs=n_jobs)
    err = {n: airm.dist(F[n][idx], c[idx]).mean() for n in names}
    ql = {n: loss_qlike(F[n][idx], c[idx]).mean() for n in names}
    rows = []
    for gname, g in transforms(series).items():
        gi = np.linalg.inv(g)
        Fg, info_g = run_models(g @ c @ g.T, series.slot, folds, names=names, n_jobs=n_jobs)
        for n in names:
            back = airm.sym(gi @ Fg[n][idx] @ gi.T)
            d = airm.dist(F[n][idx], back)
            rows.append({
                "config": config, "G": gname, "cond_G": float(np.linalg.cond(g)), "model": n, "family": var[n]["family"],
                "mode": var[n]["mode"], "mean_dist": float(d.mean()), "max_dist": float(d.max()), "rel": float(d.mean() / err[n]),
                "qlike": float(ql[n]), "qlike_g": float(loss_qlike(back, c[idx]).mean()),
                "hyper_changed": int(sum(a["h"] != b["h"] for a, b in zip(info[n], info_g[n]))), "folds": len(folds),
            })
        print(f"{config} {gname}: {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(out_dir(config) / "equivariance.csv", index=False)


def main(argv: list[str]) -> None:
    n_jobs = 8
    if "--jobs" in argv:
        i = argv.index("--jobs")
        n_jobs = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    for config in argv or CONFIGS:
        run_config(config, n_jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
