"""r3_stein_final: the frozen models of round three, idea 4 (the step model fitted by the Stein loss it is scored on).

    py -m experiments.r3_stein_final --configs <name ...> [--jobs N] [--folds i j ...] [--no-save]

`--configs` takes any names accepted by spdcov.data.standard_series. Nothing below depends on the number of assets,
on the number of windows per day or on the period: the inputs are the matrices, the window slot and the standard
folds (200 training days, 20-day test blocks). `--folds` runs the listed folds only and `--no-save` writes nothing
(both for smoke tests and timing; forecasts are saved only for a complete run).

The two models (every procedure is fixed here; nothing is chosen on test data):

    r3_stein_plain    the proposal's step model with every parameter fitted by the Stein loss it is scored on.
                      S^_t = e^(b_j) S_{t-1}^1/2 expm( sum_{k<p} a_k X[t,k] + Q_t B_j Q_t' ) S_{t-1}^1/2, where X[t,k] is
                      the step Log_{S_s}(S_{s+1}), s = t-2-k, parallel-transported along the geodesic to S_{t-1} and
                      written in the frame whitened at S_{t-1} (as in fin_riem_ar); j is the window slot of the target;
                      b_j is a scalar per slot (the scale factor, fitted jointly); B_j is a symmetric matrix per slot:
                      a tangent vector at the Frechet mean M of the training matrices, in the frame whitened at M,
                      carried to S_{t-1} by parallel transport along the geodesic (Q_t is the rotation between the two
                      whitened frames). The model is equivariant under S -> A S A'. (a, b, B) minimise the mean Stein
                      loss of the forecast over the training rows plus mu/2 s2 |a - a_ls|^2 + 1/2 |B - (tr B / n) I|^2
                      (a_ls the least-squares coefficients with relative ridge 0.01, s2 the mean square of the
                      regressors), by L-BFGS-B started at a_ls, B = 0 and the closed-form b. The targets seen by the
                      fit are winsorised: the eigenvalues of logm(S_{t-1}^-1/2 S_t S_{t-1}^-1/2) are clipped at +-c,
                      c the 99% quantile over the fit rows of the largest absolute eigenvalue. p in {8, 32, 64} and
                      mu in {0.3, 3, 30} are chosen by Stein loss of the forecasts on the validation block (real
                      targets). A slot with fewer than 20 training matrices shares the parameters of the nearest slot.
    r3_stein_aligned  the aligned design with Stein-fitted intercepts. Time of day is aligned by transport and the slot
                      dispersions equalised exactly as in fin_riem_ar_xs ((i) and (ii) of experiments/f1_final.py:
                      Z = (M^-1/2 E_j S E_j' M^-1/2)^(s_j)); on Z the model is
                      Z^_t = Z_{t-1}^1/2 expm( sum_{k<p} a_k X[t,k] + Q_t B_j Q_t' ) Z_{t-1}^1/2 and the forecast is
                      e^(b_j) times Z^_t taken to the power 1/s_j and mapped back by the inverse congruence. The a_k
                      are least squares in the affine-invariant norm on Z (the development runs showed no gain from
                      fitting them by Stein loss in this design); (b, B) minimise the mean Stein loss of the forecast
                      that is finally issued (the power map is differentiated through) plus r/2 |B - (tr B / n) I|^2,
                      on targets winsorised at the 99% quantile as above (in the frame of the point the forecast
                      starts from). p in {8, 32, 64} and the relative ridge of a in {0.01, 0.1, 1} (with r = 1), then
                      r in {0.1, 1, 10}, by Stein loss on the validation block. There is no online scale factor: b_j
                      replaces it.

Common to both. Validation block: the last 40 training days of each fold; after the choice the model is refitted
on all training indices of the fold (the optimiser then starts from the solution of the chosen validation fit). Each forecast of a test window uses the matrices before that window only (the
fitted parameters use the training indices only; a forecast reads the matrices of the windows before its target).
A forecast that is not finite, not positive definite or farther than 20 in affine-invariant distance from the last
matrix is replaced by the last matrix (counted in the description file; it did not happen in development).

Deterministic: there is no random number anywhere (least squares in closed form; L-BFGS-B from the least-squares
start with fixed tolerances; Frechet means by a fixed iteration). The seed 0 recorded in the description is that of
the scoring bootstrap, which this script does not run. BLAS threads should be 1; the folds
are dealt to `--jobs` processes. Memory: one process holds the transported steps of 64 lags, 8 * T * 64 * n(n+1)/2
bytes (0.8 GB at T = 9000, n = 18; 4.8 GB at n = 45), about three times that at its peak; `--jobs` is reduced so
that the processes fit in 60% of the free memory.

Outputs: results/forecasts/<config>/r3_stein_*.npz and .json (spdcov.data.save_forecast) and
results/r3_stein/final/<config>.json (per fold: chosen hyperparameters, fitted calibration, seconds).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from spdcov import steinfit as sf
from spdcov.data import ROOT, save_forecast, standard_folds, standard_series
from spdcov.evaluate import test_index
from spdcov.riem_models import Ctx
from spdcov.riem_round2 import sanitize

OUT = ROOT / "results" / "r3_stein" / "final"
LAGS = (8, 32, 64)
RIDGES = (0.01, 0.1, 1.0)
ANCHORS = (0.3, 3.0, 30.0)
FRAME_RIDGES = (0.1, 1.0, 10.0)
CLIP = 0.99
MIN_SLOT = 20
SEED = 0

TEXT = {
    "r3_stein_plain": "step autoregression with parallel transport, per-slot scalar and transported-frame intercepts; all parameters "
                      "fitted by Stein loss (lag coefficients anchored at least squares) on targets winsorised at the 99% quantile",
    "r3_stein_aligned": "the same model on the series aligned by transport with equalised dispersions (as fin_riem_ar_xs, no online "
                        "scale factor): least-squares lag coefficients, per-slot scalar and transported-frame intercepts fitted by "
                        "Stein loss of the issued forecast on targets winsorised at the 99% quantile",
}


def make() -> dict:
    """name -> model (fresh objects; a model keeps no state between folds)."""
    S = sf.SteinAR
    return {
        "r3_stein_plain": S(anchors=ANCHORS, lags=LAGS, ridges=RIDGES[:1], frame="slot", intercept="slot", clip=CLIP, min_slot=MIN_SLOT),
        "r3_stein_aligned": sf.AlignedStein(S(fit="hybrid", lags=LAGS, ridges=RIDGES, frame="slot", intercept="slot", clip=CLIP,
                                              frame_ridges=FRAME_RIDGES, min_slot=MIN_SLOT), stretch=True, min_slot=MIN_SLOT),
    }


def _work(config: str, fold_ids: list[int]) -> list:
    series = standard_series(config)
    folds = standard_folds(series)
    ctx = Ctx(series.cov, series.slot)
    out = []
    for i in fold_ids:
        for name, model in make().items():
            t0 = time.time()
            params = model.fit(ctx, folds[i].train)
            f = model.predict(ctx, params, folds[i].test)
            d = model.describe(params)
            d["sec"] = round(time.time() - t0, 2)
            out.append((name, i, f, d))
        ctx.clear_fold()
    return out


def _jobs(n_jobs: int, t: int, n: int) -> int:
    need = 3.0 * 8 * t * max(LAGS) * n * (n + 1) / 2
    try:
        with open("/proc/meminfo") as fh:
            free = next(int(line.split()[1]) * 1024 for line in fh if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return n_jobs
    return max(1, min(n_jobs, int(0.6 * free / need)))


def run_config(config: str, n_jobs: int = 6, fold_ids=None, save: bool = True) -> dict:
    from joblib import Parallel, delayed
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    cov = series.cov
    every = list(range(len(folds))) if fold_ids is None else list(fold_ids)
    k = max(1, min(_jobs(n_jobs, len(cov), cov.shape[1]), len(every)))
    parts = [every[::-1][j::k] for j in range(k)]            # the largest folds first, spread over the processes
    res = Parallel(n_jobs=k)(delayed(_work)(config, p) for p in parts)
    names = list(make())
    F = {n: np.full(cov.shape, np.nan) for n in names}
    info = {n: [None] * len(folds) for n in names}
    for chunk in res:
        for name, i, f, d in chunk:
            F[name][folds[i].test] = f
            info[name][i] = d
    idx = np.concatenate([folds[i].test for i in sorted(every)])
    replaced = sanitize(F, cov, idx)
    sec = {n: [d["sec"] for d in info[n] if d is not None] for n in names}
    ok = all(np.isfinite(F[n][idx]).all() and np.linalg.eigvalsh(F[n][idx])[:, 0].min() > 0 for n in names)
    line = (f"{config}: n = {cov.shape[1]}, T = {len(cov)}, {len(every)} of {len(folds)} folds, {len(idx)} forecasts per model, "
            f"{k} processes, {time.time() - t0:.0f}s; all positive definite: {ok}; replaced: {replaced}; "
            + "; ".join(f"{n} {np.mean(sec[n]):.1f}s per fold (max {np.max(sec[n]):.1f}s)" for n in names))
    if save and fold_ids is None:
        assert np.array_equal(idx, test_index(folds))
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{config}.json").write_text(json.dumps({"config": config, "n": cov.shape[1], "T": len(cov), "per_day": series.per_day,
                                                        "folds": len(folds), "n_test": len(idx), "seconds_total": round(time.time() - t0, 1),
                                                        "replaced_by_last_matrix": replaced, "per_fold": info}, indent=1, default=float))
        for name in names:
            save_forecast(config, name, F[name], {
                "description": TEXT[name], "source": "experiments/r3_stein_final.py (spdcov/steinfit.py)",
                "selection": "hyperparameters on the last 40 training days of each fold, then refit on all training indices; see the module docstring",
                "final_list": names, "replaced_by_last_matrix": replaced[name], "seed": SEED,
                "per_fold": [{k_: v for k_, v in d.items() if k_ not in ("val_table", "scale_val_table", "a", "ls_a")} for d in info[name]],
            })
        line += "; saved"
    else:
        line += "; nothing written"
    print(line, flush=True)
    return {"F": F, "info": info, "idx": idx}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    for config in args.configs:
        run_config(config, args.jobs, args.folds, not args.no_save)


if __name__ == "__main__":
    main()
