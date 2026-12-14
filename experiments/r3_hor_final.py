"""r3_hor_final: the frozen forecasts of amendment A11 (longer horizons) on any daily series.

    py -m experiments.r3_hor_final --configs <daily names> --horizons 1 5 20 [--jobs N] [--root <dir>]

`--configs`: any one-window-per-day name of spdcov.data.standard_series (`tick_daily`, `v2_daily`, `hold_daily`, ...),
or `<name>@six` for its six-asset principal submatrix (BTC 6E CL GC ZC ES). Nothing depends on the name, the dates
or the number of assets; no hyperparameter is chosen on a test origin. Deterministic (no random numbers).

Target at origin t and horizon h: Y_t^h = mean of the daily matrices of days t+1 .. t+h. A forecast uses the matrices
up to day t and parameters fitted on the fold's training origins (targets that end on or before the last training
day). A half-life (from 1, 2, 3, 5, 8, 13, 20, 32, 50, 80, 130 days) is chosen per fold and horizon by the Stein loss
either on the last 60 training origins after a fit on the earlier ones ("validation block") or on all training
origins ("training origins"). Definitions: spdcov/horizon.py.

Models written (the two final models chosen by results/r3_horizon/validation/RULE.md, then the benchmarks; the scorer
reads whatever is in the folder):

    r3_hor_a     final model a (development name `faj`). The mean of two frame forecasts. Each: the variances of n
                 portfolios by one pooled HAR at horizon h (the h-day mean variance on a constant, the last day, the
                 5-day and 22-day means of the own variance and of the cross-sectional mean variance, each variance
                 divided by its training mean, coefficients >= 0 by QLIKE), the correlations between the portfolios
                 from an exponentially weighted mean of the daily matrices (half-life on the validation block), times
                 a scalar Stein factor from the training origins. Frame 1: the assets. Frame 2: the joint diagonaliser
                 of the persistent second moment at the training Frechet mean (spdcov.eigframe.jd_frame;
                 congruence-equivariant).
    r3_hor_b     final model b (development name `rev_le_tr`). kappa expm((1 - w) Lbar + w L_t): L_t the exponentially
                 weighted mean of the daily matrix logarithms (half-life on the training origins), Lbar the mean
                 logarithm of the training days, w in [0, 1.5] and the scale kappa fitted per fold and horizon by
                 Stein loss on the training origins (w = 1: no reversion to the long-run mean).
    lrm          the arithmetic mean of the training days
    roll         the mean of the last h days (h = 1: persistence)
    ewma         exponentially weighted mean of the daily matrices, half-life on the validation block (the reference
                 of amendment A11)
    ewma_tr      the same, half-life on the training origins
    ewma_k       ewma times a Stein factor (half-life on the validation block)
    ewma_le      the exponentially weighted mean in the log-Euclidean chart, times a Stein factor (validation block)
    ewma_le_tr   the same, half-life on the training origins
    ewma_fr      the exponentially weighted Frechet mean (affine-invariant), times a Stein factor (validation block)
    har          direct matrix HAR for the h-day target (the form and code of base_har_arith: training mean, last
                 day, 5-day mean, 22-day mean, one scalar each, >= 0, by Stein loss)
    drd          HAR variances per asset (no cross-sectional terms) with an exponentially weighted mean of the daily
                 correlation matrices (DCC-type), no scale factor; half-life on the validation block
    drd_tr       the same, half-life on the training origins
    drd_log      the same with the HAR in logarithms of the variances (least squares) and a Stein factor

Output, per name and horizon: <root>/<name>/h<h>/<model>.npz with
    origin  (m,) int: rows t of the series (the test origins of the standard folds with t + h <= T - 1, in order)
    date    (m,) str: the date of each origin
    F       (m, n, n): F[i] is the forecast, made at the close of day origin[i], of mean(cov[origin[i]+1 .. origin[i]+h])
and <model>.json (half-lives, weights and coefficients per fold). Default root: results/r3_horizon/forecasts.
Note: the one-step files of the project are indexed by the target day; here h = 1 at origin t forecasts day t + 1.

Run time, measured on the development names (logs/r3_hor_final_check.log; one process per name and horizon, at most
8): 18 assets and 494 days, about 290 s per name and horizon, of which about 255 s is the benchmark `ewma_fr`
(exponentially weighted Frechet means); six assets, 34 s. Three names (two of 18 assets, one of six) and three
horizons with --jobs 8: 4 min 55 s on the shared instance. An existing forecast file of the same name is rewritten
(the run is deterministic); experiments/r3_hor_score.py refuses to overwrite its output.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from spdcov import horizon as hz
from spdcov.data import WIDE_PREFIXES, standard_folds

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "results" / "r3_horizon" / "forecasts"
FROZEN = "2026-11-29"
FINAL = {"r3_hor_a": "faj", "r3_hor_b": "rev_le_tr"}                   # file name -> name in spdcov.horizon
BENCH = hz.TRIVIAL + hz.BENCHMARKS
MAX_JOBS = 8


def write_one(config: str, h: int, models: dict[str, str], root: Path) -> dict:
    """All `models` (file name -> spdcov.horizon name) for one series and horizon. Returns names and seconds only."""
    t0 = time.time()
    s = hz.daily_series(config)
    folds = standard_folds(s)
    ctx = hz.Ctx(s.cov, (h,))
    idx = hz.test_origins(folds, len(s.cov), h)
    out = root / config / f"h{h}"
    out.mkdir(parents=True, exist_ok=True)
    done: dict = {}
    order = [m for m in hz.ALL if m in models.values() or any(m in hz.AVERAGES.get(v, ()) for v in models.values())]
    secs = {}
    for name in order:
        t1 = time.time()
        f, meta = hz.run_model(ctx, folds, name, h, done)
        hz.check_forecast(f, idx, name)
        done[name] = f
        secs[name] = round(time.time() - t1, 1)
        for file, src in models.items():
            if src == name:
                np.savez_compressed(out / f"{file}.npz", origin=idx, date=s.dates[s.day[idx]].astype(str), F=f[idx])
                (out / f"{file}.json").write_text(json.dumps({"file": file, "model": name, "config": config, "horizon": h, "frozen": FROZEN,
                                                              "n_assets": int(s.cov.shape[-1]), "n_days": int(len(s.cov)),
                                                              "seconds": secs[name], **meta}, indent=1, default=str))
    return {"config": config, "h": h, "models": len(models), "seconds": round(time.time() - t0, 1), "seconds_by_model": secs}


def write_forecasts(configs: list[str], horizons: list[int], models: dict[str, str], root: Path, jobs: int = 1, log=print) -> list[dict]:
    for c in configs:
        if hz.split_six(c)[0].startswith(WIDE_PREFIXES):
            raise SystemExit(f"{c}: the wide names are not part of amendment A11")
    tasks = [(c, h) for c in configs for h in horizons]
    jobs = max(1, min(jobs, MAX_JOBS, len(tasks)))
    if jobs == 1:
        res = [write_one(c, h, models, root) for c, h in tasks]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=jobs)(delayed(write_one)(c, h, models, root) for c, h in tasks)
    for r in res:
        log(f"{r['config']} h={r['h']}: {r['models']} models written in {r['seconds']} s", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--horizons", nargs="+", type=int, default=list(hz.HORIZONS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--root", type=Path, default=FORECASTS)
    args = ap.parse_args()
    models = {**FINAL, **{b: b for b in BENCH}}
    t0 = time.time()
    write_forecasts(args.configs, args.horizons, models, args.root, args.jobs)
    print(f"done in {time.time() - t0:.0f} s; forecasts under {args.root}", flush=True)


if __name__ == "__main__":
    main()
