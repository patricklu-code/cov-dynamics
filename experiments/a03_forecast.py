"""Forecasting the next realized covariance matrix through the latent space of the autoencoders.

Per fold (all standard folds): fit the chart, the PHATE targets and the networks on the training
indices, then make one-step forecasts on the test indices with spdcov.autoencoder.fold_forecasts:
a model for the next latent code (persistence, EWMA, ridge regression on the means of the last
1 / 5 / 22 codes), decoded; the same plus an EWMA of the reconstruction residuals (and that times a
level correction); the Riemannian correction (decoded step transported to the last observation);
the same recipes on tangent-PCA scores and on the full chart coordinates; and the baselines
persistence and Euclidean EWMA (raw and, with a chart by slot, deseasonalised).

The encoders were fixed before any test result was looked at:
    grae8  latent 8 = 2 coordinates tied to PHATE-2 (lambda 1) + 6 free     ae8  latent 8, lambda 0
    grae3  latent 3 tied to PHATE-3 (lambda 1)                              ae3  latent 3, lambda 0
    tpca8, tpca3  tangent PCA                                               full the chart coordinates

    py -m experiments.a03_forecast --configs daily w70 w70+slot --seeds 0 1 2 --jobs 8

"+slot" = chart by slot of the day (matrices deseasonalised by the slot's Frechet mean). Losses come
from spdcov.evaluate.score. Forecasts of seed 0 for the names in SAVE are written with
spdcov.data.save_forecast as ae_<name> (chart by slot: ae_slot_<name>).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "a_autoencoder"
SAVE = ("grae8_ewma_dec", "grae8_ewma_res", "grae8_pers_dec", "grae8_ar_dec", "grae8_ar_res", "grae8_ar_resb", "grae8_ewma_tr",
        "ae8_ewma_dec", "ae8_ewma_res", "ae8_ar_res", "ae8_ar_resb",
        "tpca8_ewma_dec", "tpca8_ewma_res", "tpca8_ar_res", "tpca8_ar_resb", "full_ewma_dec", "full_ewma_decb", "full_ar_decb")
LOSS_KEYS = ("frobenius", "qlike", "airm", "logeuclid", "gmv_var")


def specs():
    from spdcov.autoencoder import AESpec
    return {"grae8": AESpec(latent=8, n_reg=2, lam=1.0), "ae8": AESpec(latent=8),
            "grae3": AESpec(latent=3, lam=1.0), "ae3": AESpec(latent=3)}


def split(config: str) -> tuple[str, bool]:
    return (config[:-5], True) if config.endswith("+slot") else (config, False)


def run_task(config: str, fold_id: int, seeds: list[int]) -> dict:
    import torch
    torch.set_num_threads(1)
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series
    from spdcov.evaluate import score

    t0 = time.time()
    name, by_slot = split(config)
    series = standard_series(name)
    fold = standard_folds(series)[fold_id]
    cov, slot = series.cov, series.slot
    sp = specs()
    prep = ae.fold_targets(cov, slot, fold.train, sorted({s.k_reg for s in sp.values() if s.lam > 0}), by_slot)
    fixed = {"tpca8": ae.TangentPCA.fit(prep["x"], 8), "tpca3": ae.TangentPCA.fit(prep["x"], 3), "full": ae.Identity()}
    kw = dict(per_day=series.per_day, transport=("grae8", "tpca8"))
    losses, metas, keep = {}, {}, {}

    def add(fc: dict, meta: dict, seed: int, only=None):
        fc = {k: v for k, v in fc.items() if only is None or k.split("_")[0] in only}
        per_obs = score(fc, series, fold.test)["per_obs"]
        for k in fc:
            losses[(k, seed)] = {m: per_obs[k][m] for m in LOSS_KEYS}
            metas[f"{k}|{seed}"] = meta[k]
            if k in SAVE and seed in (-1, seeds[0]):
                keep[k] = fc[k][fold.test]

    fc, meta = ae.fold_forecasts(cov, slot, fold.train, fold.test, prep["chart"], fixed, **kw)
    add(fc, meta, -1)
    for seed in seeds:
        fit = ae.fit_fold(cov, slot, fold.train, sp, seed=seed, by_slot=by_slot, prepared=prep)
        fc, meta = ae.fold_forecasts(cov, slot, fold.train, fold.test, fit["chart"], fit["models"], **kw)
        add(fc, meta, seed, only=set(sp))
        for k, v in fit["info"].items():
            metas[f"{k}|{seed}|fit"] = v
    print(f"done {config} fold {fold_id} in {time.time() - t0:.0f} s", flush=True)
    return {"config": config, "fold": fold_id, "test": fold.test, "losses": losses, "meta": metas, "keep": keep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["daily", "w70", "w70+slot"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="default: all standard folds (needed for saved forecasts)")
    args = ap.parse_args()
    from joblib import Parallel, delayed
    from spdcov.data import forecast_path, save_forecast, standard_folds, standard_series
    from spdcov.evaluate import diebold_mariano, score, test_index

    OUT.mkdir(parents=True, exist_ok=True)
    series = {c: standard_series(split(c)[0]) for c in args.configs}
    n_folds = {c: len(standard_folds(s)) for c, s in series.items()}
    tasks = [(c, f) for c in args.configs for f in (args.folds if args.folds is not None else range(n_folds[c]))]
    tasks.sort(key=lambda t: -t[1])
    print(f"{len(tasks)} tasks", flush=True)
    res = Parallel(n_jobs=min(args.jobs, 8))(delayed(run_task)(c, f, args.seeds) for c, f in tasks)

    rows, tests, hyper = [], [], {}
    for c in args.configs:
        parts = sorted((r for r in res if r["config"] == c), key=lambda r: r["fold"])
        idx = np.concatenate([p["test"] for p in parts])
        complete = args.folds is None
        if complete:
            assert np.array_equal(idx, test_index(standard_folds(series[c])))
        cat = {k: {m: np.concatenate([p["losses"][k][m] for p in parts]) for m in LOSS_KEYS} for k in parts[0]["losses"]}
        for (model, seed), per in cat.items():
            rows.append(dict(config=c, model=model, seed=seed, n_test=len(idx), **{m: float(v.mean()) for m, v in per.items()}))
        # Diebold-Mariano tests on the per-observation losses of the first seed
        s0 = args.seeds[0]
        get = lambda model: cat[(model, -1)] if (model, -1) in cat else cat[(model, s0)]
        models = sorted({k[0] for k in cat})
        pairs = [(m, "ewma_euclid") for m in models if m != "ewma_euclid"]
        if "ewma_euclid_ds" in models:
            pairs += [(m, "ewma_euclid_ds") for m in models if m not in ("ewma_euclid", "ewma_euclid_ds")]
        pairs += [(m, "full_ar_decb") for m in models if m.endswith("_ar_resb")]
        pairs += [(f"grae{d}_{r}", f"tpca{d}_{r}") for d in (3, 8) for r in ("pers_dec", "ewma_dec", "ar_dec", "ewma_res")]
        pairs += [(f"ae{d}_{r}", f"tpca{d}_{r}") for d in (3, 8) for r in ("pers_dec", "ewma_dec", "ar_dec", "ewma_res")]
        pairs += [(f"grae{d}_{r}", f"ae{d}_{r}") for d in (3, 8) for r in ("pers_dec", "ewma_dec")]
        pairs += [(m, "full_ewma_dec") for m in ("grae8_ewma_res", "ae8_ewma_res", "tpca8_ewma_res")]
        for a, b in pairs:
            for m in ("frobenius", "qlike", "airm"):
                dm = diebold_mariano(get(a)[m], get(b)[m])
                tests.append(dict(config=c, model=a, against=b, loss=m, mean_diff=dm["mean_diff"], stat=dm["stat"], p=dm["p"], n=dm["n"]))
        hyper[c] = {str(p["fold"]): p["meta"] for p in parts}
        # saved forecasts (first seed), checked against the table through evaluate.score on the full test index
        if complete:
            tag, by_slot = split(c)
            for model in SAVE:
                f = np.full(series[c].cov.shape, np.nan)
                for p in parts:
                    f[p["test"]] = p["keep"][model]
                fname = ("ae_slot_" if by_slot else "ae_") + model
                desc = {"description": __doc__.split("\n\n")[1].replace("\n", " "), "model": model, "chart": "Frechet mean per slot of the day" if by_slot else "one Frechet mean",
                        "seed": s0, "encoders": {k: str(v) for k, v in specs().items()}, "variants_tried": len(models),
                        "selection": "hyperparameters chosen per fold on the last 15% of the training indices by QLIKE; none chosen on test",
                        "per_fold": {str(p["fold"]): {k: v for k, v in p["meta"].items() if k.split("|")[0] == model} for p in parts}}
                save_forecast(tag, fname, f, desc)
                chk = score({fname: np.load(forecast_path(tag, fname))["F"]}, series[c], idx)["mean"][fname]
                ref = get(model)
                assert all(np.isclose(chk[m], ref[m].mean(), rtol=1e-9) for m in LOSS_KEYS), (c, model)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "a03_scores_by_seed.csv", index=False)
    g = df.groupby(["config", "model"])
    summ = g[list(LOSS_KEYS)].mean().join(g[list(LOSS_KEYS)].std().add_suffix("_sd_seeds")).join(g.size().rename("n_seeds")).reset_index()
    summ.to_csv(OUT / "a03_scores.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "a03_dm_tests.csv", index=False)
    (OUT / "a03_meta.json").write_text(json.dumps({"seeds": args.seeds, "configs": args.configs, "saved": list(SAVE), "hyperparameters": hyper}, default=str))
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        for c in args.configs:
            q = summ[summ.config == c].set_index("model")[list(LOSS_KEYS)]
            print(f"\n{c} (relative to ewma_euclid)\n", (q / q.loc["ewma_euclid"]).round(4).sort_values("qlike").to_string())


if __name__ == "__main__":
    main()
