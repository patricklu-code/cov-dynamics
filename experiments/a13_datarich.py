"""Round 2, item 3: the data-rich regime. A small hyperparameter search for the autoencoder on the tick
series with many matrices, against tangent PCA, on every walk-forward fold.

    py -m experiments.a13_datarich --configs tick_six15 tick_six35 tick_w35 tick_w15 --jobs 6
    py -m experiments.a13_datarich --summarise

Per (series, fold), fitted on the training indices only:
  tangent PCA at d = 2, 3, 4, 8 and its test error;
  the direct test for a curved family: ridge regression of the tangent-PCA residual on the products of the
    d leading scores (all products, and only those with the first score), fitted on the training rows;
    "tpca_quad" is tangent PCA plus that predicted residual;
  the search: every candidate in grid() is trained once (seed 0) on the first 85% of the training rows
    with early stopping on the last 15% (the validation block); the candidate with the lowest validation
    reconstruction error is then refitted on all training rows for seeds 0, 1, 2 ("best"). The test block
    is not used for any choice. "round1" is the network of round 1 (128-128, weight decay 1e-4, at most
    3,000 steps), same seeds.
  what the network adds: its reconstruction minus the tangent-PCA reconstruction, split into the part
    inside the PCA plane and the part outside, and how much of the outside part is a quadratic function
    of the PCA scores; how well each reconstruction reproduces the average correlation of the matrix;
    decoded latent axes (d = 2) in tangent-PCA coordinates.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from experiments import a1_common as c1

OUT = c1.OUT
PARTS = OUT / "a13_parts"
CONFIGS = ("tick_six15", "tick_six35", "tick_w35", "tick_w15")
DIMS = (2, 3, 4, 8)
LONG = dict(max_steps=12000, patience=50)
AXIS_FOLDS = (4, 9, 14)


def grid(quick: bool = False) -> dict[str, dict]:
    g: dict[str, dict] = {}
    for hid, hn in (((128, 128), "w128x2"), ((256, 256), "w256x2"), ((256, 256, 256), "w256x3")):
        for (wd, dr), rn in (((1e-4, 0.0), "wd1e-4"), ((1e-2, 0.0), "wd1e-2"), ((1e-4, 0.1), "drop0.1")):
            g[f"{hn}_{rn}"] = dict(hidden=hid, weight_decay=wd, dropout=dr)
    g["w64x1_wd1e-4"] = dict(hidden=(64,))
    for hid, hn in (((128, 128), "w128x2"), ((256, 256), "w256x2")):
        g[f"{hn}_pcainit"] = dict(hidden=hid, linear_skip=True, pca_init=True)
    for lam in (0.1, 1.0):
        g[f"w128x2_lam{lam:g}"] = dict(hidden=(128, 128), lam=lam, n_reg=2)
    if quick:
        g = {k: g[k] for k in ("w128x2_wd1e-4", "w64x1_wd1e-4", "w128x2_lam0.1")}
    return g


def run_task(config: str, fold_id: int, seeds=(0, 1, 2), quick: bool = False) -> None:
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
    w_tr, w_te = chart.whiten(cov[tr], slot[tr]), chart.whiten(cov[te], slot[te])
    x_tr, x_te = airm.vech(airm.logm(w_tr)), airm.vech(airm.logm(w_te))
    ntr = len(tr)
    cands = grid(quick)
    long = dict(max_steps=300, patience=10) if quick else LONG
    target = None
    if any(v.get("lam", 0) > 0 for v in cands.values()):
        d_tr = c1.airm_distances(w_tr)
        target = ae.scale_to_distances(ae.phate_embedding(d_tr, (2,))[2], d_tr)[0]
        del d_tr
        clock("PHATE target")
    feats_te = ae.market_features(cov[te])
    base = {"config": config, "fold": fold_id, "n_train": ntr, "n_test": len(te)}
    rows, search, interp = [], [], []

    def err(xh):
        return {"airm2": float((airm.dist(w_te, airm.expm(airm.unvech(xh))) ** 2).mean()), "tangent2": float(((x_te - xh) ** 2).sum(1).mean())}

    def feat_r2(xh):
        f = ae.market_features(chart.from_x(xh, slot[te]))
        return {f"r2_{k}": float(1.0 - ((f[k] - feats_te[k]) ** 2).sum() / ((feats_te[k] - feats_te[k].mean()) ** 2).sum()) for k in f}, f

    rows.append(dict(base, model="mean", d=0, seed=-1, **err(0 * x_te)))
    for d in DIMS[:2] if quick else DIMS:
        pca = ae.TangentPCA.fit(x_tr, d)
        z_tr, z_te = pca.encode(x_tr), pca.encode(x_te)
        xh_pca = pca.decode(z_te)
        r_tr, r_te = x_tr - pca.decode(z_tr), x_te - xh_pca
        fr_pca, f_pca = feat_r2(xh_pca)
        rows.append(dict(base, model="tpca", d=d, seed=-1, **err(xh_pca), **fr_pca))
        # ---- the direct test: is the residual a function of products of the scores?
        cv = ae.curvature_r2(z_tr, r_tr, z_te, r_te)
        rows.append(dict(base, model="tpca_quad", d=d, seed=-1, **err(xh_pca + cv["predict"](z_te)), **feat_r2(xh_pca + cv["predict"](z_te))[0],
                         resid_r2_fit=cv["quadratic_fit"], resid_r2_new=cv["quadratic_new"]))
        first = lambda z: z[:, :1] * z                                     # products with the first score only
        beta = ae._ridge(np.column_stack([z_tr, first(z_tr)]) / z_tr[:, :1].std(), r_tr, 1e-3)
        pred1 = lambda z: np.column_stack([np.ones(len(z)), np.column_stack([z, first(z)]) / z_tr[:, :1].std()]) @ beta
        rows.append(dict(base, model="tpca_quad_first", d=d, seed=-1, **err(xh_pca + pred1(z_te)),
                         resid_r2_fit=float(1 - ((r_tr - pred1(z_tr)) ** 2).sum() / (r_tr ** 2).sum()),
                         resid_r2_new=float(1 - ((r_te - pred1(z_te)) ** 2).sum() / (r_te ** 2).sum())))
        # ---- the search (validation block only)
        scores = {}
        for cname, kw in cands.items():
            kw = dict(kw)
            if "n_reg" in kw:
                kw["n_reg"] = min(d, kw["n_reg"])
            spec = ae.AESpec(latent=d, refit=False, **long, **kw)
            t1 = c1.Clock("")
            _, info = ae.fit_autoencoder(x_tr, target if spec.lam > 0 else None, spec, 0)
            scores[cname] = info["val_rec"]
            search.append(dict(base, d=d, cand=cname, val_rec=info["val_rec"], best_step=info["best_step"], steps_run=info["steps_run"], seconds=t1.seconds))
        best = min(scores, key=scores.get)
        clock(f"d={d} search done, best {best}")
        # ---- final fits
        kwb = dict(cands[best])
        if "n_reg" in kwb:
            kwb["n_reg"] = min(d, kwb["n_reg"])
        finals = {"best": ae.AESpec(latent=d, **long, **kwb), "round1": ae.AESpec(latent=d)}
        for model, spec in finals.items():
            for seed in seeds:
                t1 = c1.Clock("")
                net, info = ae.fit_autoencoder(x_tr, target if spec.lam > 0 else None, spec, seed)
                xh = net.decode(net.encode(x_te))
                fr, f_net = feat_r2(xh)
                row = dict(base, model=model, d=d, seed=seed, **err(xh), **fr, best_step=info["best_step"], val_rec=info["val_rec"], seconds=t1.seconds,
                           cand=best if model == "best" else "round1")
                if model == "best":
                    # what the network adds to tangent PCA on the test points
                    delta = xh - xh_pca
                    inside = (delta @ pca.comp.T) @ pca.comp
                    outside = delta - inside
                    d_tr_out = net.decode(net.encode(x_tr)) - pca.decode(z_tr)
                    d_tr_out = d_tr_out - (d_tr_out @ pca.comp.T) @ pca.comp
                    q = ae.curvature_r2(z_tr, d_tr_out, z_te, outside)
                    row.update(delta2=float((delta ** 2).sum(1).mean()), delta_inside_share=float((inside ** 2).sum() / (delta ** 2).sum()),
                               delta_outside_quad_r2=q["quadratic_new"],
                               # the same error split for the network: inside the PCA plane it can only lose
                               err_outside=float((((x_te - xh) - ((x_te - xh) @ pca.comp.T) @ pca.comp) ** 2).sum(1).mean()),
                               err_inside=float(((((x_te - xh) @ pca.comp.T)) ** 2).sum(1).mean()))
                    if seed == seeds[0]:
                        lev = feats_te["level"]
                        edges = np.quantile(lev, np.linspace(0, 1, 11))
                        b = np.clip(np.searchsorted(edges, lev, "right") - 1, 0, 9)
                        interp.append(dict(base, d=d, kind="by_level_decile",
                                           level=[float(lev[b == k].mean()) for k in range(10)],
                                           **{f"{key}_{who}": [float(f[key][b == k].mean()) for k in range(10)]
                                              for key in ("avg_corr", "top_share") for who, f in (("actual", feats_te), ("tpca", f_pca), ("net", f_net))},
                                           err_tpca=[float(((r_te[b == k]) ** 2).sum(1).mean()) for k in range(10)],
                                           err_net=[float(((x_te[b == k] - xh[b == k]) ** 2).sum(1).mean()) for k in range(10)]))
                        if d == 2 and fold_id in AXIS_FOLDS:
                            # decode along the two principal axes of the latent cloud; describe the decoded points in tangent-PCA coordinates
                            zt = net.encode(x_tr)
                            mu = np.median(zt, 0)
                            _, _, vt = np.linalg.svd(zt - zt.mean(0), full_matrices=False)
                            p8 = ae.TangentPCA.fit(x_tr, 6)
                            for a in range(2):
                                s = (zt - mu) @ vt[a]
                                ts = np.linspace(np.quantile(s, 0.02), np.quantile(s, 0.98), 41)
                                xd = net.decode(mu + ts[:, None] * vt[a][None])
                                f = ae.market_features(chart.from_x(xd, np.zeros(len(xd), int)))
                                interp.append(dict(base, d=d, kind="latent_axis", axis=a, t=ts, scores=p8.encode(xd), **{k: v for k, v in f.items()}))
                            interp.append(dict(base, d=d, kind="train_cloud", scores=p8.encode(x_tr)[:: max(1, ntr // 1500)]))
                            rng = np.random.default_rng(1000 + fold_id)
                            pa = rng.integers(0, len(te), 60)
                            pb = (pa + rng.integers(1, len(te), 60)) % len(te)
                            zte = net.encode(x_te)
                            path = ae.path_stats(net.decode, zte[pa], zte[pb])
                            row.update(path_ratio=float(np.median(path["ratio"])), path_ratio_p90=float(np.quantile(path["ratio"], 0.9)))
                rows.append(row)
        clock(f"d={d} final fits done")
    if not quick:
        c1.write_part(PARTS, (config, fold_id), {"rows": rows, "search": search, "interp": interp, "seconds": clock.seconds, "grid": list(cands)})
    print(f"done {config} fold {fold_id} in {clock.seconds} s", flush=True)
    if quick:
        print(pd.DataFrame(rows)[["model", "d", "seed", "airm2", "tangent2"]].to_string())
        print(pd.DataFrame(search)[["d", "cand", "val_rec", "best_step", "seconds"]].to_string())


# ----------------------------------------------------------------------------- tables and figures

def summarise() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = pd.DataFrame(c1.load_parts(PARTS, "rows"))
    search = pd.DataFrame(c1.load_parts(PARTS, "search"))
    interp = c1.load_parts(PARTS, "interp")
    rows.to_csv(OUT / "a13_rows.csv", index=False)
    search.to_csv(OUT / "a13_search.csv", index=False)
    configs = [c for c in CONFIGS if c in set(rows.config)]

    # per fold: seed-averaged error of each model, then the paired difference with tangent PCA
    pf = rows[rows.d > 0].groupby(["config", "d", "fold", "model"]).airm2.mean().unstack("model")
    out = []
    for (cfg, d), g in pf.groupby(level=["config", "d"]):
        rec = {"config": cfg, "d": d, "n_folds": len(g), "tpca": g.tpca.mean()}
        for m in ("best", "round1", "tpca_quad", "tpca_quad_first"):
            diff = g[m] - g.tpca
            rec.update({m: g[m].mean(), f"{m}_minus_tpca": diff.mean(), f"{m}_se_folds": diff.sem(), f"{m}_folds_lower": int((diff < 0).sum()),
                        f"{m}_rel": diff.mean() / g.tpca.mean()})
        diff = g.best - g.round1
        rec.update(best_minus_round1=diff.mean(), best_minus_round1_se=diff.sem())
        q = rows[(rows.config == cfg) & (rows.d == d)]
        for m in ("best", "round1"):   # spread between seeds of the fold-averaged error
            rec[f"{m}_sd_seeds"] = q[q.model == m].groupby("seed").airm2.mean().std()
        b = q[q.model == "best"]
        rec.update(resid_r2_new=q[q.model == "tpca_quad"].resid_r2_new.mean(), resid_r2_fit=q[q.model == "tpca_quad"].resid_r2_fit.mean(),
                   resid_r2_new_first=q[q.model == "tpca_quad_first"].resid_r2_new.mean(),
                   delta_inside_share=b.delta_inside_share.mean(), delta_outside_quad_r2=b.delta_outside_quad_r2.mean(),
                   err_outside_net=b.err_outside.mean(), err_inside_net=b.err_inside.mean(),
                   r2_avg_corr_tpca=q[q.model == "tpca"].r2_avg_corr.mean(), r2_avg_corr_net=b.r2_avg_corr.mean(), r2_avg_corr_quad=q[q.model == "tpca_quad"].r2_avg_corr.mean(),
                   r2_top_share_tpca=q[q.model == "tpca"].r2_top_share.mean(), r2_top_share_net=b.r2_top_share.mean(),
                   best_step_median=b.best_step.median(), fit_seconds_median=b.seconds.median())
        out.append(rec)
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / "a13_summary.csv", index=False)
    choice = search.loc[search.groupby(["config", "fold", "d"]).val_rec.idxmin()]
    ch = choice.groupby(["config", "d", "cand"]).size().rename("folds").reset_index()
    ch.to_csv(OUT / "a13_choices.csv", index=False)
    # how flat is the search: validation error of every candidate relative to the best, averaged over folds
    rel = search.assign(rel=search.val_rec / search.groupby(["config", "fold", "d"]).val_rec.transform("min"))
    rel.groupby(["config", "d", "cand"]).rel.mean().unstack("cand").to_csv(OUT / "a13_search_relative.csv")
    by_fold = pf.reset_index()
    by_fold.to_csv(OUT / "a13_by_fold.csv", index=False)

    # figure 1: gain over tangent PCA by latent dimension
    fig, axes = plt.subplots(1, len(configs), figsize=(4.2 * len(configs), 3.8), squeeze=False)
    style = {"best": ("tab:blue", "autoencoder, searched"), "round1": ("tab:cyan", "autoencoder, round-1 settings"),
             "tpca_quad": ("tab:green", "tangent PCA + products of scores")}
    for j, cfg in enumerate(configs):
        ax = axes[0, j]
        q = summ[summ.config == cfg].sort_values("d")
        for k, (m, (col, lab)) in enumerate(style.items()):
            ax.errorbar(np.arange(len(q)) + 0.12 * (k - 1), 100 * q[f"{m}_rel"], yerr=100 * q[f"{m}_se_folds"] / q.tpca, marker="o", ms=4, lw=1.2, capsize=2, color=col, label=lab)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(np.arange(len(q)), q.d)
        ax.set_xlabel("latent dimension")
        ax.set_title(f"{cfg} ({int(q.n_folds.iloc[0])} folds)", fontsize=10)
        if j == 0:
            ax.set_ylabel("test error relative to tangent PCA (%)\nbars: standard error over folds")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "a13_gain_by_dim.png", dpi=150)
    plt.close(fig)

    # figure 2: error by decile of the level (where does the network gain?) at d = 2
    lv = [r for r in interp if r["kind"] == "by_level_decile" and r["d"] == 2]
    if lv:
        fig, axes = plt.subplots(2, len(configs), figsize=(4.2 * len(configs), 6.4), squeeze=False)
        for j, cfg in enumerate(configs):
            q = [r for r in lv if r["config"] == cfg]
            if not q:
                continue
            mean = lambda key: np.mean([r[key] for r in q], axis=0)
            ax = axes[0, j]
            ax.plot(range(1, 11), mean("err_tpca"), color="black", marker="o", ms=3, label="tangent PCA")
            ax.plot(range(1, 11), mean("err_net"), color="tab:blue", marker="o", ms=3, label="autoencoder, searched")
            ax.set_title(f"{cfg}, d = 2", fontsize=10)
            ax.set_xlabel("decile of the level (mean log variance) in the test block")
            ax = axes[1, j]
            for who, col, lab in (("actual", "gray", "realized matrices"), ("tpca", "black", "tangent PCA reconstruction"), ("net", "tab:blue", "autoencoder reconstruction")):
                ax.plot(range(1, 11), mean(f"avg_corr_{who}"), color=col, marker="o", ms=3, label=lab)
            ax.set_xlabel("decile of the level in the test block")
            if j == 0:
                axes[0, j].set_ylabel("test error (squared tangent distance)")
                axes[0, j].legend(fontsize=7)
                ax.set_ylabel("average correlation")
                ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "a13_by_level.png", dpi=150)
        plt.close(fig)

    # figure 3: the decoded latent axes of the 2-d network in tangent-PCA coordinates
    ax_rows = [r for r in interp if r["kind"] == "latent_axis"]
    if ax_rows:
        fold = max(r["fold"] for r in ax_rows)
        fig, axes = plt.subplots(2, len(configs), figsize=(4.2 * len(configs), 7.0), squeeze=False)
        for j, cfg in enumerate(configs):
            cloud = [r for r in interp if r["kind"] == "train_cloud" and r["config"] == cfg and r["fold"] == fold]
            lines = [r for r in ax_rows if r["config"] == cfg and r["fold"] == fold]
            if not cloud or not lines:
                continue
            sc = np.asarray(cloud[0]["scores"])
            for i, (a, b) in enumerate(((0, 1), (0, 2))):
                ax = axes[i, j]
                ax.scatter(sc[:, a], sc[:, b], s=2, color="lightgray", label="training matrices")
                for r in lines:
                    s = np.asarray(r["scores"])
                    ax.plot(s[:, a], s[:, b], lw=2, color=("tab:blue", "tab:orange")[r["axis"]], label=f"decoded latent axis {r['axis'] + 1}")
                ax.set_xlabel(f"tangent PC {a + 1}")
                ax.set_ylabel(f"tangent PC {b + 1}")
                if i == 0:
                    ax.set_title(f"{cfg}, d = 2, fold {fold}", fontsize=10)
                if i == 0 and j == 0:
                    ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "a13_latent_axes.png", dpi=150)
        plt.close(fig)

    show = ["config", "d", "n_folds", "tpca", "best", "best_minus_tpca", "best_se_folds", "best_folds_lower", "best_sd_seeds", "round1_minus_tpca", "round1_se_folds",
            "tpca_quad_minus_tpca", "tpca_quad_se_folds", "resid_r2_new", "delta_inside_share", "delta_outside_quad_r2"]
    with pd.option_context("display.width", 260, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(summ[show].to_string(index=False))
        print(ch.pivot_table(index=["config", "cand"], columns="d", values="folds", fill_value=0).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--quick", action="store_true", help="one tiny task, printed, nothing saved")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summarise:
        return summarise()
    if args.quick:
        return run_task(args.configs[0], (args.folds or [0])[0], quick=True)
    from spdcov.data import standard_folds, standard_series
    tasks = []
    for cfg in args.configs:
        n = len(standard_folds(standard_series(c1.split(cfg)[0])))
        tasks += [(cfg, f) for f in (args.folds if args.folds is not None else range(n))]
    tasks.sort(key=lambda t: (-t[1], t[0]))   # long tasks (late folds) first
    c1.run_tasks(run_task, tasks, args.jobs, PARTS, args.force)
    summarise()


if __name__ == "__main__":
    main()
