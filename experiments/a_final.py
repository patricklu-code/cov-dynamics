"""The frozen forecasting recipes of the autoencoder line. Nothing here is tuned per series: every choice is
either a constant below or made inside each fold on its own training days.

    py -m experiments.a_final --configs w70 six35 tick_w70 tick_w15 [--jobs 8]
    py -m experiments.a_final --configs tick_daily --folds 0 --smoke      # runs, checks, prints no losses, saves nothing

Works on every name accepted by spdcov.data.standard_series. For each name it runs all standard walk-forward
folds and saves, with spdcov.data.save_forecast, the one-step forecasts

  ae_final_tpca   tangent-PCA codes (d = 8) in the chart by slot of the day (each matrix whitened by the Frechet
                  mean of its slot: slot deseasonalisation); ridge regression of the next code on the means of
                  the last 1 / one day / five days of codes; plus an EWMA of the past reconstruction residuals;
                  times one scalar level correction. Round 1's `ae_slot_tpca8_ar_resb`.
  ae_final_net    the same with the codes of the autoencoder (latent 8, 128-128 ELU, tangent loss, lambda 0,
                  seed 0). Round 1's `ae_slot_ae8_ar_resb`.
  ae_final_n2n    the denoiser forecast of round 2: the full-sample matrix of window t - 1, in the chart by slot,
                  passed through the linear noise2noise denoiser (ridge regression of one half-sample estimate
                  of a window on the other, fitted on the training windows), put back with the slot mean of
                  window t, times the scalar level correction. No time-series model at all: a denoised
                  deseasonalised persistence. The linear map is frozen rather than a network because on the
                  development series no network denoiser was better than it (round2/SUMMARY.md, item 1).

Choices made inside a fold, on the last 15% of its training rows (the validation block), by QLIKE: the ridge
penalty in {1e-3, 1e-2, 1e-1, 1}, the EWMA weight of the residual in {.03, .06, .1, .2, .3, .5, .7}, the level
factor k = mean tr(F^-1 C) / n; for ae_final_n2n the ridge penalty of the denoiser in {1e-4 .. 10} (squared
error against the other half) and k. The network stops early on the same block and is refitted on all training
rows. F[t] uses matrices before t and the fold's training rows only.
"""
from __future__ import annotations

import argparse
import datetime
import time

import numpy as np

LATENT = 8
SEED = 0
MODELS = {"ae_final_tpca": "tpca8_ar_resb", "ae_final_net": "ae8_ar_resb", "ae_final_n2n": None}
DESCRIPTION = {
    "ae_final_tpca": "chart by slot; ridge on HAR means (1, day, 5 days) of tangent-PCA codes (d=8) + EWMA of the residual + scalar level correction",
    "ae_final_net": "chart by slot; ridge on HAR means of autoencoder codes (latent 8, 128-128 ELU, tangent loss, lambda 0, seed 0) + EWMA of the residual + scalar level correction",
    "ae_final_n2n": "chart by slot; linear noise2noise denoiser (ridge of half B on half A) applied to the last full-sample matrix; slot mean of the target window; scalar level correction",
}


def run_fold(name: str, fold_id: int) -> dict:
    import torch
    torch.set_num_threads(1)
    from experiments import a1_common as c1
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series

    t0 = time.time()
    series = standard_series(name)
    fold = standard_folds(series)[fold_id]
    cov, slot = series.cov, series.slot
    tr, te = fold.train, fold.test
    out, meta = {}, {}

    # ---- codes + residual EWMA + level correction (round 1, unchanged)
    prep = ae.fold_targets(cov, slot, tr, (), by_slot=True)
    net, info = ae.fit_autoencoder(prep["x"], None, ae.AESpec(latent=LATENT), SEED)
    encoders = {"tpca8": ae.TangentPCA.fit(prep["x"], LATENT), "ae8": net}
    fc, m = ae.fold_forecasts(cov, slot, tr, te, prep["chart"], encoders, per_day=series.per_day)
    for model, key in MODELS.items():
        if key is not None:
            out[model], meta[model] = fc[key][te], m[key]
    meta["ae_final_net"] = dict(meta["ae_final_net"], best_step=info["best_step"])

    # ---- the denoiser forecast
    ha, hb, ok = c1.halves(name, series)
    rows = tr[ok[tr]]
    chart = ae.Chart.fit(np.concatenate([ha[rows], hb[rows]]), np.concatenate([slot[rows], slot[rows]]), True)
    x, y = ae.interleave_pairs(chart.to_x(ha[rows], slot[rows]), chart.to_x(hb[rows], slot[rows]))
    f, ridge = ae.select_ridge(x, y, None)
    n_val = max(int(round(0.15 * len(tr))), 1)
    val = tr[-n_val:]
    val = val[val >= 1]
    g = lambda idx: chart.from_x(f(chart.to_x(cov[idx - 1], slot[idx - 1])), slot[idx])
    k = ae._level_factor(g(val), cov[val])
    out["ae_final_n2n"], meta["ae_final_n2n"] = k * g(te), {"ridge": ridge, "level_factor": k, "share_usable_halves": float(ok[tr].mean())}
    print(f"done {name} fold {fold_id} in {time.time() - t0:.0f} s", flush=True)
    return {"fold": fold_id, "test": te, "F": out, "meta": meta}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True, help="names accepted by spdcov.data.standard_series")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="default: all standard folds (required for saving)")
    ap.add_argument("--smoke", action="store_true", help="run and check only: no losses printed, nothing saved")
    args = ap.parse_args()
    from joblib import Parallel, delayed
    from spdcov.data import save_forecast, standard_folds, standard_series
    from spdcov.evaluate import score, test_index

    for name in args.configs:
        series = standard_series(name)
        folds = standard_folds(series)
        ids = list(range(len(folds))) if args.folds is None else args.folds
        res = Parallel(n_jobs=min(args.jobs, 8, len(ids)))(delayed(run_fold)(name, f) for f in ids)
        res.sort(key=lambda r: r["fold"])
        forecasts = {}
        for model in MODELS:
            f = np.full(series.cov.shape, np.nan)
            for r in res:
                f[r["test"]] = r["F"][model]
            idx = np.concatenate([r["test"] for r in res])
            w = np.linalg.eigvalsh(f[idx])
            assert np.isfinite(f[idx]).all() and (w[:, 0] > 0).all(), f"{name} {model}: forecast not finite or not positive definite"
            forecasts[model] = f
        if args.smoke or args.folds is not None:
            print(f"{name}: {len(MODELS)} forecasts on {len(idx)} windows of folds {ids}: finite and positive definite; nothing saved")
            continue
        assert np.array_equal(idx, test_index(folds))
        sc = score(forecasts, series, idx)
        for model, f in forecasts.items():
            meta = {"model": model, "config": name, "description": DESCRIPTION[model], "script": "experiments/a_final.py", "latent": LATENT, "seed": SEED,
                    "folds": len(folds), "n_forecasts": int(len(idx)), "written": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    "losses": sc["mean"][model] if "mean" in sc and model in sc["mean"] else None,
                    "per_fold": {str(r["fold"]): r["meta"][model] for r in res}}
            path = save_forecast(name, model, f, meta)
            print(f"saved {path}")
        if "mean" in sc:
            for model in forecasts:
                print(name, model, {k: float(f"{v:.5g}") for k, v in sc["mean"][model].items()})


if __name__ == "__main__":
    main()
