"""f1_final: the fixed list of geometric forecasting models for the confirmation run.

    py -m experiments.f1_final --configs <name ...> [--jobs 8] [--folds N] [--no-save]

`--configs` takes any names accepted by spdcov.data.standard_series (bar-based or `tick_*`). Nothing in the models
assumes a number of windows per day or an integer return horizon: the only inputs are the matrices, the window slot
and the standard folds (200 training days, 20-day test blocks). `--folds N` runs the first N folds only;
`--no-save` executes without writing anything (a smoke test).

The list (every procedure is fixed here; nothing is chosen on test data):

    fin_riem_ar     the proposal's model in plain form. S^_t = Exp_{S_{t-1}}(sum_{k<p} a_k X[t,k]), X[t,k] the step
                    Log_{S_s}(S_{s+1}), s = t-2-k, parallel-transported along the geodesic from S_s to S_{t-1};
                    scalar a_k by least squares in the affine-invariant norm; p in {1,2,4,8,16,32,64} and the ridge
                    in {0, 0.01, 0.1, 1} chosen by affine-invariant distance on the validation block; no scale
                    factor, no time-of-day treatment.
    fin_le_ar       its log-Euclidean twin: steps logm(S_{s+1}) - logm(S_s), added to logm(S_{t-1}); same grids,
                    validation by log-Euclidean distance.
    fin_euc_ar      its Euclidean twin: steps S_{s+1} - S_s added to S_{t-1}; same grids, validation by Frobenius
                    distance; a forecast below the smallest training eigenvalue is lifted to it.
    fin_riem_ar_xs  the proposal's model with three additions, each fitted on the training indices of the fold.
                    (i) Time of day aligned by transport: with M_j the Frechet mean of the training matrices of
                    window slot j and M the Frechet mean of all training matrices, Z = M^-1/2 E_j S E_j' M^-1/2,
                    E_j = (M M_j^-1)^1/2 (the slot is carried to M along the geodesic from M_j, then whitened).
                    (ii) Dispersions equalised: Z -> Z^(s_j), s_j = sqrt(v / v_j), v_j the Frechet variance of
                    slot j around its mean and v the pooled one. The model is run on Z and the forecast mapped
                    back with the inverse maps of the slot of its target. A slot with fewer than 20 training
                    matrices uses the maps of the nearest slot that has 20 (never the case on full days).
                    (iii) Scale factor: the forecast is multiplied by an exponentially weighted mean of
                    rho_u = tr(F_u^-1 S_u)/n over all windows u before the target, started from the training
                    mean; half-life in {5, 10, 20, 40, 80} days (days * windows per day, in windows) by Stein
                    loss on the validation block. The autoregression itself is as in fin_riem_ar, with p and the
                    ridge chosen by the affine-invariant distance of the forecast multiplied by the training mean
                    of rho; the half-life is chosen afterwards with the autoregression fitted on all training rows.
    fin_riem_ard_xs the same alignment (i), (ii) and scale factor (iii); the coefficients follow a two-rate
                    geometric decay, a_k = c_1 th_1^(k+1) + c_2 th_2^(k+1) over 128 lags, (c_1, c_2) by least
                    squares in the affine-invariant norm, (th_1, th_2) from the nine pairs
                    spdcov.riem_models2.THETA_PAIRS by Stein loss on the validation block.
    fin_le_kf_xs    the same alignment (i), (ii); a local-level filter on the matrix logs of the aligned series,
                    x_t = s_t + e_t, s_t = s_{t-1} + w_t, with one gain per band of principal directions of the
                    training logs (1, 2-5, 6-20, the rest); the gain of a band follows from the lag-0 and lag-1
                    autocovariances of its steps (r = -g1, q = g0 + 2 g1, steady-state Kalman gain); forecast
                    expm(s_{t-1|t-1}) times the training mean of rho. Nothing is validated.

Validation block: the last 40 training days of each fold (40 * windows per day, in windows); after the choice the
model is refitted on all training indices. The three designs were chosen among the round-two variants by their
test losses on the four development configurations (results/f1_riemannian/SUMMARY.md, round two), so their
development scores are optimistic; that is what the confirmation run is for. Outputs: results/forecasts/<config>/fin_*.npz and .json (spdcov.data.save_forecast) and
results/f1_riemannian/final/<config>/{scores.csv, info.json, meta.json}. Deterministic.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from spdcov.data import ROOT, save_forecast, standard_folds, standard_series
from spdcov.evaluate import test_index
from spdcov.riem_models import DiffAR
from spdcov.riem_models2 import DecayAR, LocalLevel, Rescaled
from spdcov.riem_round2 import Aligned, make_labels_slot, mean_table, per_obs_losses, run_folds, sanitize, stein_scale

OUT = ROOT / "results" / "f1_riemannian" / "final"
LAGS = (1, 2, 4, 8, 16, 32, 64)
HALF_LIVES = (5, 10, 20, 40, 80)
MIN_SLOT = 20

TEXT = {
    "fin_riem_ar": "step autoregression with parallel transport along the geodesic (the proposal's model, plain form)",
    "fin_le_ar": "step autoregression in the log-Euclidean chart (plain form)",
    "fin_euc_ar": "step autoregression on the matrices themselves (plain form)",
    "fin_riem_ar_xs": "step autoregression with parallel transport; time of day aligned by transport to the common Frechet mean, dispersions equalised; online Stein scale factor",
    "fin_riem_ard_xs": "step autoregression with parallel transport and a two-rate geometric decay of the coefficients; same alignment; online Stein scale factor",
    "fin_le_kf_xs": "local-level filter on the matrix logs, one gain per band of principal directions, nothing validated; same alignment; Stein scale factor (training mean)",
}
PLAIN = ("fin_riem_ar", "fin_le_ar", "fin_euc_ar")


def make(per_day: int) -> dict:
    x = lambda m: Aligned(m, make_labels_slot(MIN_SLOT), "frtw", stretch=True, tag="slot_min")
    return {
        "fin_riem_ar": DiffAR("airm", lags=LAGS),
        "fin_le_ar": DiffAR("le", lags=LAGS),
        "fin_euc_ar": DiffAR("euc", lags=LAGS),
        "fin_riem_ar_xs": x(Rescaled(DiffAR("airm", lags=LAGS, bc=True), "online", HALF_LIVES)),
        "fin_riem_ard_xs": x(Rescaled(DecayAR("airm", 2, bc=True, val="qlike"), "online", HALF_LIVES)),
        "fin_le_kf_xs": x(LocalLevel("pc", bc=True)),
    }


def run_config(config: str, n_jobs: int = 8, n_folds: int | None = None, save: bool = True) -> None:
    run_series(standard_series(config), config, n_jobs, n_folds, save)


def run_series(series, config: str, n_jobs: int = 8, n_folds: int | None = None, save: bool = True) -> None:
    t0 = time.time()
    folds = standard_folds(series)
    if n_folds is not None:
        folds = folds[:n_folds]
    idx = test_index(folds)
    cov = series.cov
    names = list(make(series.per_day))
    # the three plain models have features that do not depend on the fold: one worker each over all folds; the
    # three designs are fitted on a series aligned per fold: one worker per fold and model. A worker that stores the
    # transported steps of 64 lags needs about 2.5 GB at 9000 matrices of 18 assets.
    designs = [n for n in names if n not in PLAIN]
    F, info = run_folds(make, cov, series.slot, folds, groups=[[n] for n in PLAIN], chunks=[[n] for n in designs], n_jobs=n_jobs)
    F = {n: F[n] for n in names}
    replaced = sanitize(F, cov, idx)
    if not save:
        ok = all(np.isfinite(F[n][idx]).all() and np.linalg.eigvalsh(F[n][idx])[:, 0].min() > 0 for n in names)
        print(f"{config}: executed {len(names)} models on {len(folds)} fold(s), {len(idx)} forecasts each, all positive definite: {ok}; "
              f"{time.time() - t0:.0f}s; nothing written", flush=True)
        return
    po = per_obs_losses(F, cov, idx)
    out = OUT / config
    out.mkdir(parents=True, exist_ok=True)
    rows = mean_table(po)
    for row in rows:
        row["stein_scale"] = float(stein_scale(F[row["model"]][idx], cov[idx]).mean())
        row["replaced_by_last_matrix"] = replaced[row["model"]]
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    from experiments.f1_common import write_json
    write_json(out / "info.json", info)
    meta = {"config": config, "series": series.name, "T": len(series), "n": cov.shape[1], "per_day": series.per_day, "window": series.window,
            "step": series.step, "folds": len(folds), "n_test": len(idx), "models": names, "seconds_total": round(time.time() - t0, 1)}
    write_json(out / "meta.json", meta)
    for name in names:
        save_forecast(config, name, F[name], {
            "description": TEXT[name], "source": "experiments/f1_final.py (spdcov/riem_models.py, riem_models2.py, riem_round2.py)",
            "selection": "hyperparameters on the last 40 training days of each fold, then refit on all training indices; see the module docstring",
            "final_list": names, "replaced_by_last_matrix": replaced[name],
            "per_fold": [{k: v for k, v in d.items() if k not in ("val_table", "scale_val_table", "sec")} for d in info[name]],
        })
    print(f"{config}: {time.time() - t0:.0f}s  " + ", ".join(f"{r['model']} qlike {r['qlike']:.4f}" for r in rows), flush=True)


def main(argv: list[str]) -> None:
    def take(flag, default=None):
        if flag in argv:
            i = argv.index(flag)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default
    argv = list(argv)
    save = "--no-save" not in argv
    argv = [a for a in argv if a != "--no-save"]
    n_jobs = int(take("--jobs", 8))
    n_folds = take("--folds")
    if "--configs" not in argv:
        raise SystemExit("usage: py -m experiments.f1_final --configs <name ...> [--jobs 8] [--folds N] [--no-save]")
    configs = argv[argv.index("--configs") + 1:]
    for config in configs:
        run_config(config, n_jobs, None if n_folds is None else int(n_folds), save)


if __name__ == "__main__":
    main(sys.argv[1:])
