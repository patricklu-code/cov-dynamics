"""r3_rob_final: the frozen models of the robust-filter line (idea 1 of round three).

    py -m experiments.r3_rob_final --configs <name ...> [--jobs N] [--folds N] [--no-save]

`--configs` takes any names accepted by spdcov.data.standard_series. For each name the models of
experiments.r3_rob_models.final (at most two, named r3_rob_<x>) are fitted on the standard folds (200 training
days, 20-day test blocks; every choice on the training indices of the fold, the settings on its last 40 days) and
their one-step forecasts are written with spdcov.data.save_forecast to results/forecasts/<name>/r3_rob_<x>.npz
and .json. Nothing in the models refers to a number of assets, to a number of windows per day, to an asset name
or to a date; the only inputs are the matrices, the window slot and the folds. The half-sample files are not
used. `--folds N` runs the first N folds only; `--no-save` executes without writing anything (a smoke test).
Deterministic (no random numbers).

One worker per fold and model; a worker holds the states of seven filters over the series so far (about
7 * T * n^2 * 8 bytes, twice with the clipped copy: 0.4 GB at T = 9000, n = 18; 2.4 GB at n = 45).
The models are described in r3_rob_models.TEXT and in results/r3_robust/SUMMARY.md.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from experiments import r3_rob_models as M
from spdcov import evaluate as ev
from spdcov.data import ROOT, save_forecast, standard_folds, standard_series
from spdcov.riem_round2 import run_folds, sanitize

OUT = ROOT / "results" / "r3_robust" / "final"


def run_config(config: str, n_jobs: int = 6, n_folds: int | None = None, save: bool = True) -> None:
    import json
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    if n_folds is not None:
        folds = folds[:n_folds]
    idx = ev.test_index(folds)
    cov = series.cov
    names = list(M.final(series.per_day))
    F, info = run_folds(M.final, cov, series.slot, folds, names=names, chunks=[[n] for n in names], n_jobs=n_jobs)
    replaced = sanitize(F, cov, idx)
    ok = all(np.isfinite(F[n][idx]).all() and np.linalg.eigvalsh(F[n][idx])[:, 0].min() > 0 for n in names)
    scores = {n: {"qlike": float(ev.loss_qlike(F[n][idx], cov[idx]).mean()), "frobenius": float(ev.loss_frobenius(F[n][idx], cov[idx]).mean())}
              for n in names}
    line = (f"{config}: n = {cov.shape[1]}, {series.per_day} windows per day, {len(folds)} fold(s), {len(idx)} forecasts, "
            f"positive definite: {ok}, {time.time() - t0:.0f}s  " + "  ".join(f"{n} qlike {s['qlike']:.4f}" for n, s in scores.items()))
    if not save:
        print(line + "  (nothing written)", flush=True)
        return
    for name in names:
        save_forecast(config, name, F[name], {
            "description": M.FINAL_TEXT[name], "source": "experiments/r3_rob_final.py (experiments/r3_rob_models.py, spdcov/robust.py, spdcov/riem_round2.py)",
            "selection": "every setting on the training indices of the fold (weights by least squares in the tangent space on all training rows "
                         "after 22 days; scale-factor half-life and the other choices by Stein loss on the last 40 training days)",
            "final_list": names, "replaced_by_last_matrix": replaced[name], "variants_tried": M.VARIANTS_TRIED,
            "validation": M.VALIDATION_NOTE, "per_fold": info[name],
        })
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{config}.json").write_text(json.dumps({"config": config, "series": series.name, "T": len(series), "n": cov.shape[1],
                                                    "per_day": series.per_day, "folds": len(folds), "n_test": len(idx), "scores": scores,
                                                    "replaced_by_last_matrix": replaced, "seconds": round(time.time() - t0, 1)}, indent=1, default=str))
    print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    for config in args.configs:
        run_config(config, args.jobs, args.folds, not args.no_save)


if __name__ == "__main__":
    main()
