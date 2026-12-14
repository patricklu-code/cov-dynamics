"""f0_final: the fixed list of classical forecasting models for the confirmation run.

    py -m experiments.f0_final --configs <name ...> [--jobs 8] [--folds N] [--no-save]

`--configs` takes any name accepted by spdcov.data.standard_series: `daily`, `half`, `w70`, `six35`, the same with
`v2_` or `hold_`, `tick_*`, `hold_tick_*`. Nothing here depends on the name: the inputs are the series, the
one-minute return panel `spdcov.data.panel_for(name)` restricted to the days and assets of the series, and the
standard folds (200 training days, 20-day test blocks, expanding). `--folds N` runs the first N folds only and,
like `--no-save`, writes nothing (a smoke test). A rerun overwrites its own outputs with the same numbers.

List frozen 2026-11-28 11:23 UTC, before any classical model was run on a `tick_*` or `hold_*` name
(results/f0_baselines/SUMMARY.md, round two). Eight models; every procedure is fixed here and nothing is chosen
on test data. "Training rows" are the fold's training indices; the validation block is the last 60 training days
(60 * windows per day, in windows), with parameters from the rows before it; after a choice the model is refitted
on all training rows. No model has a Stein scale factor (on development it did nothing for the models fitted by
Stein loss; see the summary).

    base_persistence  F[t] = S[t-1].
    base_ewma         E[t] = lam E[t-1] + (1 - lam) S[t-1] on the matrices as they are (no time-of-day treatment);
                      lam from the 17 values of spdcov.base_models.EWMA_GRID by Stein loss on the validation block.
    base_har_arith    HAR with ARITHMETIC time-of-day centres. Each matrix of slot k is mapped by A_k S A_k',
                      A_k = M^(1/2) M_k^(-1/2), M_k the arithmetic mean of the training matrices of the slot and M the
                      average of the M_k. On the mapped matrices Z: Z[t] = b0 Zbar + b1 Z[t-1] + b2 mean(last day)
                      + b3 mean(last 5 days) + b4 mean(last 22 days) (duplicate horizons removed; Zbar the training
                      mean), one scalar per regressor, b >= 0 minimising the mean Stein loss on the training rows
                      (Wishart quasi-likelihood, L-BFGS-B started from the non-negative least-squares solution, every
                      asset scaled by its training-mean volatility). The forecast is mapped back with the inverse
                      map of the slot of its target. No validation.
    base_har_geocorr  the same HAR with the ROBUST full-matrix centre: M_k = D_k R_k D_k, D_k the geometric means
                      of the training volatilities of each asset in slot k (the plan's geometric means of the slot
                      variances) and R_k the arithmetic mean of the correlation matrices of the slot's training
                      windows. No matrix logarithm or Frechet mean is involved.
    base_har_wins99   the same HAR with per-asset factors: S -> D_k^-1 S D_k^-1, d_k,i^2 the mean of the training
                      variances of asset i in slot k after capping them at their 99% quantile (winsorised mean).
    base_dcc          DCC(1,1)-GARCH(1,1) on the one-minute returns inside the session (the recursions run across
                      the overnight gap). Each day is divided by a daily volatility level (RiskMetrics EWMA, decay
                      0.94, of the asset's realized variance on previous days), then by a time-of-day profile: the
                      root of the ARITHMETIC mean over the training days of the mean squared return of each
                      5-minute block. GARCH(1,1) per asset and DCC with correlation targeting by two-step Gaussian
                      quasi-maximum likelihood (full likelihood) on the days of the training rows. The forecast of a
                      window is the sum over its minutes of the multi-step forecasts D_s R_s D_s made at its start
                      (R_s = Qbar + (a + b)^(s-1) (R_1 - Qbar)); the series' shrinkage towards the diagonal is applied
                      to the forecast. This is `dcc_mc_1m` of round one, the variant chosen on validation in 50 of
                      the 56 development folds. No validation.
    base_dcc_wins99   the same with the ROBUST profile: the mean over the training days after capping each block's
                      daily values at their 99% quantile. This is the DCC variant recommended for new data.
    base_bekk         scalar BEKK with targeting on the realized matrices (scalar CAW): H[t] = (1 - a - b) M
                      + a S[t-1] + b H[t-1] on the matrices divided by the winsorised per-asset slot factors of
                      base_har_wins99, M the training mean; b over the EWMA grid and a continuous, minimising the
                      mean Stein loss on the training rows; mapped back with the factors of the target's slot.

A slot with fewer than 20 training matrices uses the centre of the nearest slot that has 20 (never the case on full
days). With one window per day there is no time of day: the three HAR models are the same model.

Targets that are not built from the one-minute bars (`tick_*`): the two DCC models still use the one-minute bar
returns of `panel_for(name)` on the days of the series; window k of a day covers the minutes [k w, (k + 1) w) of the
session, w the window length (for 15-minute windows the last 10 session minutes belong to no window; they enter the
filters only). The models forecast the bar-based realized matrix (with the series' shrinkage) and the forecast is
mapped to the scale of the target by F -> A_k F A_k, A_k the symmetric positive definite matrix with
A_k Mb_k A_k = Mt_k, Mt_k and Mb_k the means of the target and of the bar-based matrix over the fold's training rows
of slot k. Every model's JSON says which inputs it used. The other six models use the target series only.

References for question 3 of results/CONFIRMATION_PLAN.md, chosen by mean Stein loss on the development test
indices (`daily`, `half`, `w70`, `six35`; 24 variants on `daily` and 108 on each of the others, experiments/f0_centres.py):

    class                                  (a) best with arithmetic centres    (b) best with the robust centre
    daily (one window per day)             base_har_arith                      base_har_geocorr (the same forecasts)
    18 assets intraday (more than 6)       base_har_arith                      base_har_geocorr
    6 assets intraday (6 or fewer)         base_dcc                            base_dcc_wins99

`references(n_assets, per_day)` returns the pair. The list was chosen on development test losses, so its development
scores are optimistic. Outputs: results/forecasts/<config>/base_*.npz and .json (spdcov.data.save_forecast) and
results/f0_baselines/final/<config>/{losses.csv, hyper.json}. Deterministic: no random numbers.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from spdcov import base_models as bm
from spdcov import evaluate as ev
from spdcov.data import panel_for, save_forecast, standard_folds, standard_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f0_baselines" / "final"
CACHE = ROOT / "results" / "f0_baselines" / "cache"
FROZEN = "2026-11-28 11:23 UTC"

MODELS = ("base_persistence", "base_ewma", "base_har_arith", "base_har_geocorr", "base_har_wins99", "base_dcc",
          "base_dcc_wins99", "base_bekk")
TEXT = {
    "base_persistence": "the previous window's matrix",
    "base_ewma": "exponentially weighted moving average of the matrices, decay validated; no time-of-day treatment",
    "base_har_arith": "HAR fitted by Stein loss; time of day removed with arithmetic slot mean matrices",
    "base_har_geocorr": "HAR fitted by Stein loss; time of day removed with robust slot centres (geometric volatilities x mean correlations)",
    "base_har_wins99": "HAR fitted by Stein loss; time of day removed with per-asset factors from means winsorised at 99%",
    "base_dcc": "DCC-GARCH on one-minute returns with a daily component; arithmetic time-of-day profile",
    "base_dcc_wins99": "DCC-GARCH on one-minute returns with a daily component; time-of-day profile from means winsorised at 99%",
    "base_bekk": "scalar BEKK with targeting on realized matrices (scalar CAW), Stein-fitted; per-asset factors winsorised at 99%",
}
REFERENCES = {"daily": ("base_har_arith", "base_har_geocorr"), "intraday18": ("base_har_arith", "base_har_geocorr"),
              "intraday6": ("base_dcc", "base_dcc_wins99")}
DCC_MODELS = ("base_dcc", "base_dcc_wins99")


def config_class(n_assets: int, per_day: int) -> str:
    """daily (one window per day), intraday6 (6 assets or fewer), intraday18 (more)."""
    if per_day == 1:
        return "daily"
    return "intraday6" if n_assets <= 6 else "intraday18"


def references(n_assets: int, per_day: int) -> tuple[str, str]:
    """(a, b) of question 3: the best classical model with arithmetic centres and with the robust centre."""
    return REFERENCES[config_class(n_assets, per_day)]


def make_core(name: str):
    return {"base_ewma": lambda: bm.EwmaCore(None), "base_har_arith": lambda: bm.HarCore("matrix", "qlike"),
            "base_har_geocorr": lambda: bm.HarCore("geocorr", "qlike"), "base_har_wins99": lambda: bm.HarCore("wins99", "qlike"),
            "base_dcc": lambda: bm.DccCore(1, True, "arith"), "base_dcc_wins99": lambda: bm.DccCore(1, True, "wins99"),
            "base_bekk": lambda: bm.BekkCore("wins99")}[name]()


def run_model(ctx: bm.Ctx, name: str) -> tuple[np.ndarray, dict]:
    """Forecasts of one model of the list on the test indices of ctx.folds, checked, and its record."""
    t0 = time.time()
    if name == "base_persistence":
        f, meta = bm.persistence(ctx)["persistence"]
    else:
        f, meta = bm.run_core(ctx, make_core(name), "none")
    f = bm.check_spd(f, ev.test_index(ctx.folds), name)
    uses_returns = name in DCC_MODELS
    meta = {"model": name, "summary": TEXT[name], **meta,
            "inputs": ("one-minute bar returns of the panel on the days of the series" + ("" if ctx.bar_based else
                       "; the target is not built from them and the forecast is mapped to its scale (see the description)"))
            if uses_returns else "the target series only",
            "seconds": round(time.time() - t0, 1)}
    return f, meta


def make_ctx(config: str, n_folds: int | None = None, cache_dir: Path | None = CACHE, series=None, panel=None) -> bm.Ctx:
    series = standard_series(config) if series is None else series
    panel = panel_for(config) if panel is None else panel
    folds = standard_folds(series)
    return bm.Ctx(series, panel, folds if n_folds is None else folds[:n_folds], cache_dir=cache_dir)


def _fit(config: str, n_folds, task: tuple):
    ctx = make_ctx(config, n_folds)
    k, mc, d, profile = task
    bm._dcc_fit_cached(ctx.panel.ret, ctx.series.roots, k, mc, d, ctx.dcc_method, ctx.cache_dir, profile)


def _one(config: str, n_folds, name: str):
    ctx = make_ctx(config, n_folds)
    f, meta = run_model(ctx, name)
    return name, f, meta


def run_config(config: str, n_jobs: int = 8, n_folds: int | None = None, save: bool = True, log=print) -> dict:
    from joblib import Parallel, delayed
    import pandas as pd
    t0 = time.time()
    ctx = make_ctx(config, n_folds)
    s = ctx.series
    idx = ev.test_index(ctx.folds)
    log(f"{config}: {len(s)} matrices of {s.cov.shape[-1]} assets, {s.per_day} per day, window {s.window} min, {len(ctx.folds)} folds, "
        f"{len(idx)} test windows; target built from the bar returns: {ctx.bar_based}")
    tasks = sorted({t for name in DCC_MODELS for t in make_core(name).tasks(ctx, "none")})
    Parallel(n_jobs=n_jobs)(delayed(_fit)(config, n_folds, t) for t in tasks)
    log(f"{config}: {len(tasks)} DCC fits ready ({time.time() - t0:.0f}s)")
    res = Parallel(n_jobs=min(n_jobs, len(MODELS)))(delayed(_one)(config, n_folds, name) for name in MODELS)
    a, b = references(s.cov.shape[-1], s.per_day)
    common = {"config": config, "series": s.name, "written_by": "experiments/f0_final.py", "list_frozen": FROZEN,
              "panel_days": int(ctx.panel.ret.shape[0]), "panel_first_date": str(ctx.panel.dates[0]), "panel_last_date": str(ctx.panel.dates[-1]),
              "n_folds": len(ctx.folds), "n_test": int(len(idx)), "val_days": ctx.val_days, "target_built_from_panel_returns": ctx.bar_based,
              "class": config_class(s.cov.shape[-1], s.per_day), "reference_a": a, "reference_b": b,
              "protocol": "fitted on each fold's training indices, hyperparameters on the last val_days days of them, frozen on the test block",
              "seed": "none needed: every model is deterministic"}
    c = s.cov[idx]
    rows = []
    for name, f, meta in res:
        ft = f[idx]
        rows.append({"model": name, "n_test": int(len(idx)), **{k: float(fn(ft, c).mean()) for k, fn in ev.LOSSES.items()},
                     "stein_ratio_mean": float(bm.stein_ratio(ft, c).mean()), "seconds": meta["seconds"]})
        if save:
            save_forecast(config, name, f, {**meta, **common})
    table = pd.DataFrame(rows).set_index("model")
    for k in ("qlike", "frobenius"):
        table[k + "_vs_ewma"] = table[k] / table.loc["base_ewma", k]
    if save:
        out = OUT / config
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "losses.csv")
        (out / "hyper.json").write_text(json.dumps({"common": common, "models": {name: meta for name, _, meta in res}}, indent=1, default=str))
    log(table[["qlike", "qlike_vs_ewma", "frobenius_vs_ewma", "stein_ratio_mean", "seconds"]].round(4).to_string())
    log(f"{config}: {len(MODELS)} models in {time.time() - t0:.0f}s" + ("" if save else " (nothing saved)"))
    return {"config": config, "table": table, "forecasts": {name: f for name, f, _ in res}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    failed = []
    for config in args.configs:
        try:
            run_config(config, args.jobs, args.folds, save=not args.no_save and args.folds is None,
                       log=lambda s: print(s, flush=True))
        except Exception as e:  # noqa: BLE001  one configuration failing must not stop the others
            import traceback
            traceback.print_exc()
            print(f"{config}: FAILED {type(e).__name__}: {e}", flush=True)
            failed.append(config)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
