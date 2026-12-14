"""f1: forecasting models that use the geometry of SPD(n), on the standard configurations and folds.

    py -m experiments.f1_run [config ...] [--jobs 8]

For every configuration: runs every variant of spdcov.riem_run.all_variants (the step autoregressions in the three
geometries, the level smoothers, the time-of-day normalisations, the scale-factor variants, the lag study), scores
them with spdcov.evaluate.score on the standard test indices and writes to results/f1_riemannian/<config>/:

    scores.csv     mean losses per variant
    dm.csv         Diebold-Mariano tests (vs the inline references, between geometries, option vs plain model)
    per_fold.csv   mean losses per variant and fold
    info.json      per variant and fold: chosen hyperparameters, coefficients, validation table, clipping counts
    perobs.npz     per-observation losses of every variant
    meta.json      sizes, runtime, the list of variants with descriptions

and the forecast files of the variants in spdcov.riem_run.SAVE to results/forecasts/<config>/.
Deterministic: no random numbers are used.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f1_common import CONFIGS, METRICS, dm_pairs, dm_rows, out_dir, write_json
from spdcov.data import save_forecast, standard_folds, standard_series
from spdcov.evaluate import score, test_index
from spdcov.riem_models import wishart_log_bias
from spdcov.riem_run import MODE_TEXT, SAVE, all_variants, run_models


def run_config(config: str, n_jobs: int = 8) -> None:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = test_index(folds)
    var = all_variants(series.per_day)
    F, info = run_models(series.cov, series.slot, folds, n_jobs=n_jobs)
    t_run = time.time() - t0
    sc = score(F, series, idx)
    per_obs = sc["per_obs"]
    names = list(F)
    out = out_dir(config)

    # level diagnostics on the test points: mean of tr(F^-1 S)/n (one for a forecast whose scale is Stein-optimal)
    # and mean of (log det F - log det S)/n (zero for a forecast that is unbiased in log space)
    n_assets = series.cov.shape[1]
    c_test = series.cov[idx]
    ld_c = np.linalg.slogdet(c_test)[1]
    level = {n: {"stein_scale": float(np.trace(np.linalg.solve(F[n][idx], c_test), axis1=-1, axis2=-2).mean() / n_assets),
                 "logdet_bias": float((np.linalg.slogdet(F[n][idx])[1] - ld_c).mean() / n_assets)} for n in names}
    rows = [{"model": n, "family": var[n]["family"], "base": var[n]["base"], "mode": var[n]["mode"], **sc["mean"][n], **level[n]} for n in names]
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(dm_rows(per_obs, dm_pairs(names, series.per_day))).to_csv(out / "dm.csv", index=False)

    fold_of = np.concatenate([np.full(len(f.test), i) for i, f in enumerate(folds)])
    rows = []
    for n in names:
        for i, f in enumerate(folds):
            sel = fold_of == i
            rows.append({"model": n, "fold": i, "first_day": str(series.dates[series.day[f.test[0]]]), "n": int(sel.sum()),
                         **{k: float(per_obs[n][k][sel].mean()) for k in METRICS}})
    pd.DataFrame(rows).to_csv(out / "per_fold.csv", index=False)

    write_json(out / "info.json", info)
    np.savez_compressed(out / "perobs.npz", names=np.array(names), idx=idx, fold=fold_of,
                        **{k: np.stack([per_obs[n][k] for n in names]) for k in METRICS})
    n = series.cov.shape[1]
    c = wishart_log_bias(series.window, n)
    write_json(out / "meta.json", {
        "config": config, "T": len(series), "n": n, "per_day": series.per_day, "window": series.window, "shrink": series.shrink,
        "days": len(series.dates), "first_date": str(series.dates[0]), "last_date": str(series.dates[-1]),
        "folds": len(folds), "n_test": int(len(idx)), "first_test_date": str(series.dates[series.day[idx[0]]]),
        "n_variants": len(names), "seconds_models": round(t_run, 1), "seconds_total": round(time.time() - t0, 1),
        "wishart_log_bias": c, "wishart_kappa": float(np.exp(-c)),
        "validation": "last 40 training days of each fold (at most a third of the usable training rows)",
        "variants": {k: {kk: v[kk] for kk in ("family", "base", "mode", "text")} for k, v in var.items()},
        "modes": MODE_TEXT,
    })
    for name in SAVE:
        if name not in F:
            continue
        save_forecast(config, name, F[name], {
            "description": var[name]["text"], "family": var[name]["family"], "time_of_day": MODE_TEXT[var[name]["mode"]],
            "source": "experiments/f1_run.py (spdcov/riem_models.py, spdcov/riem_run.py)",
            "selection": "hyperparameters on the last 40 training days of each fold, then refit on all training indices",
            "variants_tried_in_this_experiment": len(names),
            "per_fold": [{k: v for k, v in d.items() if k not in ("val_table", "sec")} for d in info[name]],
        })
    best = sorted(sc["mean"], key=lambda k: sc["mean"][k]["qlike"])[:5]
    print(f"{config}: T={len(series)} n_test={len(idx)} variants={len(names)} models {t_run:.0f}s total {time.time() - t0:.0f}s; "
          f"lowest QLIKE: " + ", ".join(f"{k} {sc['mean'][k]['qlike']:.4f}" for k in best), flush=True)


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
