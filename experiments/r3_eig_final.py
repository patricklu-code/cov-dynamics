"""r3_eig_final: the frozen models of idea 2 of round three (a frame and fast variances in that frame).

    py -m experiments.r3_eig_final --configs <names> [--jobs N] [--no-save] [--folds K]

For every configuration name (any name spdcov.data.standard_series knows; any number of assets) the script runs
the standard walk-forward folds (200 training days, 20-day test blocks) and writes, with spdcov.data.save_forecast,

    r3_eig_aj   the average of two forecasts of the form  F = W^-T D^1/2 C D^1/2 W^-1:
                (a) W = I (asset frame): D the variances of the assets, each forecast by a univariate HAR;
                (j) W = M^-1/2 V, the joint-diagonaliser frame (V the orthogonal matrix that makes the persistent
                    part of the deviations from the long-run mean M as diagonal as possible): D the variances of
                    those n portfolios, forecast in the same way.
                In both, C is the correlation matrix, in the frame, of an exponentially weighted mean of the past
                matrices with a half-life of three days, and a scalar Stein factor from the training rows is applied.
    r3_eig_jd   forecast (j) alone.

Common to both: the time of day is removed first by transporting the Frechet mean of every slot to the common
Frechet mean (a congruence per slot, estimated on the training rows) and put back at the end; the variance model is
x_t,i = d_t,i / (slot factor) = b0 + sum_j b_j (mean of x_i over the last 1 window, 1 day, 5 days, 22 days) + the same
with the cross-sectional mean, with non-negative coefficients pooled over the n coordinates and fitted by QLIKE on
the training rows of the fold. Nothing is chosen on a validation block; nothing depends on the number of assets or on
the period. No forecast of window t uses anything but the matrices before t and quantities fitted on the fold's
training rows. A test window without enough history (never the case on the standard folds) gets the previous matrix
and is counted in the record (`fallback`).

The models were chosen from four candidates run once on the validation names (experiments/r3_eig_validate.py);
see results/r3_eigframe/SUMMARY.md. One process per fold, `--jobs` at a time (default 6).
"""
from __future__ import annotations

import argparse
import time
from dataclasses import asdict

import numpy as np

from spdcov import eigframe as ef
from spdcov.data import save_forecast, standard_folds, standard_series
from spdcov.evaluate import test_index

_BASE = ef.Spec(align="frt", slow_days=None, slow_kind="logw", refit_days=None, slotfac="wins99", level=True, coef="pooled",
                form="lin", fit="qlike", rest="ewma", rest_hl=3.0, scale="static")
MODELS = {
    "r3_eig_aj": _BASE.with_(frame="asset+jd"),
    "r3_eig_jd": _BASE.with_(frame="jd"),
}
TEXT = {
    "r3_eig_aj": "average of two frame forecasts (asset frame; joint-diagonaliser frame): univariate HAR for the variances of the "
                 "frame's portfolios (pooled, QLIKE), correlations in the frame from a 3-day EWMA, static Stein factor; time of "
                 "day by transport of the slot Frechet means",
    "r3_eig_jd": "joint-diagonaliser frame alone: univariate HAR for the variances of its portfolios (pooled, QLIKE), correlations "
                 "in the frame from a 3-day EWMA, static Stein factor; time of day by transport of the slot Frechet means; "
                 "equivariant under congruence",
}


def _fold(config: str, k: int) -> tuple[int, dict]:
    series = standard_series(config)
    fold = standard_folds(series)[k]
    cache: dict = {}
    out = {}
    for name, spec in MODELS.items():
        t0 = time.time()
        f, info = ef.forecast_fold(series.cov, series.slot, series.day, fold.train, fold.test, spec, cache=cache)
        info["seconds"] = round(time.time() - t0, 2)
        out[name] = (f, info)
    return k, out


def run_config(config: str, jobs: int = 6, save: bool = True, n_folds: int | None = None) -> dict:
    from joblib import Parallel, delayed
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    if n_folds is not None:
        folds = folds[:n_folds]
    idx = test_index(folds)
    res = dict(Parallel(n_jobs=max(1, min(jobs, len(folds))))(delayed(_fold)(config, k) for k in range(len(folds))))
    out = {}
    for name, spec in MODELS.items():
        F = np.full(series.cov.shape, np.nan)
        for k, fold in enumerate(folds):
            F[fold.test] = res[k][name][0]
        f = F[idx]
        if not np.isfinite(f).all() or np.linalg.eigvalsh(f)[:, 0].min() <= 0:
            raise ValueError(f"{config} {name}: a forecast is missing or not positive definite")
        infos = [res[k][name][1] for k in range(len(folds))]
        stein = float(ef.stein(f, series.cov[idx]).mean())
        out[name] = stein
        if save:
            save_forecast(config, name, F, {
                "model": name, "description": TEXT[name], "source": "experiments/r3_eig_final.py (spdcov/eigframe.py)",
                "spec": asdict(spec), "selection": "none inside the folds; the specification was fixed on development data and chosen "
                "among four candidates on the validation names (results/r3_eigframe/SUMMARY.md)",
                "config": config, "series": series.name, "T": len(series), "n": int(series.cov.shape[1]), "per_day": series.per_day,
                "folds": len(folds), "n_test": int(len(idx)), "fallback": int(sum(i["fallback"] for i in infos)),
                "seconds_per_fold": [i["seconds"] for i in infos], "per_fold": infos})
    print(f"{config}: {series.cov.shape[1]} assets, {series.per_day} per day, {len(folds)} folds, {len(idx)} forecasts each, "
          f"all positive definite; {time.time() - t0:.0f}s; " + ", ".join(f"{m} stein {v:.4f}" for m, v in out.items())
          + ("" if save else "; nothing written"), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--folds", type=int, default=None, help="only the first K folds (a check; use with --no-save)")
    args = ap.parse_args()
    for c in args.configs:
        run_config(c, args.jobs, not args.no_save, args.folds)


if __name__ == "__main__":
    main()
