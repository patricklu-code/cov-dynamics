"""Round 2, item 3, supplement: the network started at tangent PCA with its constant.

    py -m experiments.a16_pca_start --configs tick_six15 tick_six35 tick_w35 tick_w15 --jobs 8
    py -m experiments.a16_pca_start --summarise

Why. Two candidates of the a13 search (and the "started at PCA" column of round 1) start the linear paths at
the tangent-PCA map x -> x C'C, a map through the origin of the chart. The chart is centred on all training
rows; the early-stopping run is fitted on the rows before the validation block. The start therefore carries
the level of the validation block, training first learns the level of the fit rows, the validation error
rises by the drift between the blocks and step 0 is selected: the candidate is returned as tangent PCA
whatever it could have learned (found in item 1; see spdcov.autoencoder.linear_start). Here the start is
tangent PCA of the fit rows with its mean, so that step 0 is the linear optimum of the rows the run sees.

Per (series, fold, d), training rows only: three candidates (128-128 at learning rate 1e-3 and 1e-4, 256-256
at 1e-4; linear paths trained with the rest), each trained once (seed 0) on the first 85% of the training rows
with early stopping on the last 15%; the one with the lowest validation error is refitted on all training
rows for seeds 0, 1, 2 ("start_c"). Same chart, rows, error measure and tangent-PCA reference as a13.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from experiments import a1_common as c1
from experiments.a13_datarich import CONFIGS, DIMS, LONG

OUT = c1.OUT
PARTS = OUT / "a16_parts"
CANDS = {"w128x2_lr1e-3": dict(hidden=(128, 128), lr=1e-3), "w128x2_lr1e-4": dict(hidden=(128, 128), lr=1e-4), "w256x2_lr1e-4": dict(hidden=(256, 256), lr=1e-4)}


def run_task(config: str, fold_id: int, seeds=(0, 1, 2)) -> None:
    import torch
    torch.set_num_threads(1)
    from spdcov import airm
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series

    clock = c1.Clock(f"{config} fold {fold_id}")
    name, by_slot = c1.split(config)
    series = standard_series(name)
    fold = standard_folds(series)[fold_id]
    cov, slot = series.cov, series.slot
    tr, te = fold.train, fold.test
    chart = ae.Chart.fit(cov[tr], slot[tr], by_slot)
    w_te = chart.whiten(cov[te], slot[te])
    x_tr, x_te = chart.to_x(cov[tr], slot[tr]), airm.vech(airm.logm(w_te))
    base = {"config": config, "fold": fold_id, "n_train": len(tr), "n_test": len(te)}
    rows, search = [], []
    err = lambda xh: {"airm2": float((airm.dist(w_te, airm.expm(airm.unvech(xh))) ** 2).mean()), "tangent2": float(((x_te - xh) ** 2).sum(1).mean())}

    def start(xr, yr, d):
        pca = ae.TangentPCA.fit(xr, d)
        return ae.linear_start(ae.LinearCode(pca.mu, pca.comp.T.copy(), pca.comp))

    for d in DIMS:
        pca = ae.TangentPCA.fit(x_tr, d)
        rows.append(dict(base, model="tpca", d=d, seed=-1, **err(pca.decode(pca.encode(x_te)))))
        init = lambda xr, yr, _d=d: start(xr, yr, _d)
        scores = {}
        for cname, kw in CANDS.items():
            spec = ae.AESpec(latent=d, refit=False, linear_skip=True, pca_init=True, **LONG, **kw)
            _, info = ae.fit_autoencoder(x_tr, None, spec, 0, init=init)
            scores[cname] = info["val_rec"]
            search.append(dict(base, d=d, cand=cname, val_rec=info["val_rec"], best_step=info["best_step"], steps_run=info["steps_run"]))
        best = min(scores, key=scores.get)
        spec = ae.AESpec(latent=d, linear_skip=True, pca_init=True, **LONG, **CANDS[best])
        for seed in seeds:
            net, info = ae.fit_autoencoder(x_tr, None, spec, seed, init=init)
            rows.append(dict(base, model="start_c", d=d, seed=seed, **err(net.decode(net.encode(x_te))), best_step=info["best_step"], val_rec=info["val_rec"], cand=best))
        clock(f"d={d} done, best {best}")
    c1.write_part(PARTS, (config, fold_id), {"rows": rows, "search": search, "seconds": clock.seconds})
    print(f"done {config} fold {fold_id} in {clock.seconds} s", flush=True)


def summarise() -> None:
    rows = pd.DataFrame(c1.load_parts(PARTS, "rows"))
    search = pd.DataFrame(c1.load_parts(PARTS, "search"))
    if rows.empty:
        print("no parts")
        return
    rows.to_csv(OUT / "a16_rows.csv", index=False)
    search.to_csv(OUT / "a16_search.csv", index=False)
    pf = rows.groupby(["config", "d", "fold", "model"]).airm2.mean().unstack("model")
    a13 = OUT / "a13_by_fold.csv"
    if a13.exists():   # the searched network of a13 on the same folds
        b = pd.read_csv(a13).set_index(["config", "d", "fold"])
        pf = pf.join(b[["best", "tpca_quad"]].rename(columns={"best": "a13_best"}), how="left")
    out = []
    for (cfg, d), g in pf.groupby(level=["config", "d"]):
        diff = g.start_c - g.tpca
        q = rows[(rows.config == cfg) & (rows.d == d) & (rows.model == "start_c")]
        rec = dict(config=cfg, d=d, n_folds=len(g), tpca=g.tpca.mean(), start_c=g.start_c.mean(), start_c_minus_tpca=diff.mean(), se_folds=diff.sem(),
                   folds_lower=int((diff < 0).sum()), rel=diff.mean() / g.tpca.mean(), sd_seeds=q.groupby("seed").airm2.mean().std(),
                   median_best_step=q.best_step.median(), share_step0=float((q.best_step == 0).mean()))
        if "a13_best" in g:
            d2 = (g.start_c - g.a13_best).dropna()
            rec.update(a13_best=g.a13_best.mean(), start_c_minus_a13_best=d2.mean(), start_c_minus_a13_best_se=d2.sem(), tpca_quad=g.tpca_quad.mean())
        out.append(rec)
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / "a16_summary.csv", index=False)
    choice = search.loc[search.groupby(["config", "fold", "d"]).val_rec.idxmin()].groupby(["config", "d", "cand"]).size().rename("folds").reset_index()
    choice.to_csv(OUT / "a16_choices.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(summ.to_string(index=False))
        print(choice.pivot_table(index=["config", "cand"], columns="d", values="folds", fill_value=0).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    if args.summarise:
        return summarise()
    from spdcov.data import standard_folds, standard_series
    tasks = []
    for cfg in args.configs:
        n = len(standard_folds(standard_series(c1.split(cfg)[0])))
        tasks += [(cfg, f) for f in (args.folds if args.folds is not None else range(n))]
    tasks.sort(key=lambda t: (-t[1], t[0]))
    print(f"{len(tasks)} tasks", flush=True)
    c1.run_tasks(run_task, tasks, min(args.jobs, c1.MAX_JOBS), PARTS, args.force)
    summarise()


if __name__ == "__main__":
    main()
