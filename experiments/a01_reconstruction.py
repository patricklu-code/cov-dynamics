"""PHATE-regularised autoencoders on SPD(n) with the affine-invariant metric: out-of-sample
reconstruction, latent geometry, out-of-sample extension of PHATE, decoder smoothness and regime
features, against tangent PCA and other baselines at the same latent dimension.

Per fold everything is fitted on the fold's training indices (Frechet mean, PHATE, scaling, the
networks with early stopping on the last 15% of the training indices) and evaluated on its test
indices. One task = (configuration, chart, fold); the seeds run inside the task.

    py -m experiments.a01_reconstruction --configs daily w70 w70+slot --folds 0 3 6 9 12 --seeds 0 1 2 --jobs 8
    py -m experiments.a01_reconstruction --summarise        # tables and figures from the saved parts

A configuration name with "+slot" uses matrices deseasonalised by the Frechet mean of their slot of
the day. Parts are saved under results/a_autoencoder/a01_parts and skipped when present (--force).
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
PARTS = OUT / "a01_parts"
DIMS = (2, 3, 8)
METRICS = ("airm", "euclid", "logeuclid")
K_NN = 10
OFFSET_MODELS = ("tpca", "ae", "grae_l1", "ae_pcainit", "grae_split2_l1")
MAIN = ("daily", "w70", "w70+slot")  # the configurations of the main figures; the others go to *_more.png, *_tick.png, *_tick_six.png


HEADLINE = ("ae", "grae_l1", "grae_l100", "ae_pcainit", "ae_airmloss", "grae_split2_l1")


def variants(which: str = "full"):
    """(name, latent dimension, AESpec, distance behind the PHATE target or None).
    which = "headline" keeps the six variants of the headline comparison (16 networks per seed)."""
    from spdcov.autoencoder import AESpec
    if which == "headline":
        return [v for v in variants() if v[0] in HEADLINE]
    out = []
    for d in DIMS:
        out.append(("ae", d, AESpec(latent=d), None))
        for lam in (0.1, 1.0, 10.0, 100.0):
            out.append((f"grae_l{lam:g}", d, AESpec(latent=d, lam=lam), "airm"))
        out.append(("grae_relax", d, AESpec(latent=d, lam=100.0, schedule="relax", max_steps=2000), "airm"))
        out.append(("ae_airmloss", d, AESpec(latent=d, recon="airm"), None))
        out.append(("grae_l1_airmloss", d, AESpec(latent=d, lam=1.0, recon="airm"), "airm"))
        for metric in ("euclid", "logeuclid"):
            for lam in (1.0, 100.0):
                out.append((f"grae_{metric}_l{lam:g}", d, AESpec(latent=d, lam=lam), metric))
        out.append(("ae_pcainit", d, AESpec(latent=d, linear_skip=True, pca_init=True), None))
        out.append(("ae_norefit", d, AESpec(latent=d, refit=False), None))  # trained on the first 85% only
    for lam in (1.0, 100.0):
        out.append((f"grae_split2_l{lam:g}", 8, AESpec(latent=8, n_reg=2, lam=lam), "airm"))
    return out


def _r2(pred: np.ndarray, target: np.ndarray) -> float:
    return float(1.0 - ((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum())


def _airm_distances(w: np.ndarray) -> np.ndarray:
    """All pairwise AIRM distances; above 4,000 matrices only the upper triangle is computed."""
    from spdcov import airm
    from spdcov import autoencoder as ae
    n = len(w)
    if n <= 4000:
        return ae.metric_distances(w, w, "airm")
    d = np.zeros((n, n))
    for i in range(0, n, 256):
        d[i:i + 256, i:] = airm.pairwise_dist(w[i:i + 256], w[i:])
    d = np.triu(d, 1)
    return d + d.T


def run_task(config: str, fold_id: int, seeds: list[int], quick: bool = False, vset: str = "full", rerun: bool = True) -> dict:
    import torch
    torch.set_num_threads(1)
    from spdcov import airm
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series

    t0 = time.time()
    name, by_slot = (config[:-5], True) if config.endswith("+slot") else (config, False)
    series = standard_series(name)
    fold = standard_folds(series)[fold_id]
    tr, te = fold.train, fold.test
    ntr = len(tr)
    cov, slot = series.cov, series.slot

    # ---- fitted on the training indices only
    chart = ae.Chart.fit(cov[tr], slot[tr], by_slot)
    w_tr = chart.whiten(cov[tr], slot[tr])
    x_tr = airm.vech(airm.logm(w_tr))
    todo = variants(vset)
    if quick:
        todo = [v for v in todo if v[0] in ("ae", "grae_l1", "ae_pcainit", "grae_split2_l1") and v[1] in (2, 8)]
    metrics = METRICS if vset == "full" else ("airm",)
    d_tr = {m: _airm_distances(w_tr) if m == "airm" else ae.metric_distances(w_tr, cov[tr], m, by_slot) for m in metrics}
    print(f"  {config} fold {fold_id}: {ntr} training matrices, distances after {time.time() - t0:.0f} s", flush=True)
    emb = {m: {d: ae.scale_to_distances(e, d_tr["airm"])[0] for d, e in ae.phate_embedding(d_tr[m], DIMS).items()} for m in metrics}
    print(f"  {config} fold {fold_id}: PHATE after {time.time() - t0:.0f} s", flush=True)
    consec = np.diagonal(d_tr["airm"], 1) ** 2
    arith = cov[tr].mean(0)
    n_val = max(int(round(0.15 * ntr)), 1)

    # ---- test side: used for evaluation only
    w_te = chart.whiten(cov[te], slot[te])
    x_te = airm.vech(airm.logm(w_te))
    d_te_tr = airm.pairwise_dist(w_te, w_tr)
    d_te_te = airm.pairwise_dist(w_te)
    d_te_te = 0.5 * (d_te_te + d_te_te.T)
    np.fill_diagonal(d_te_te, 0.0)
    target_te, stability = {}, {}
    if rerun:  # PHATE re-run with the test points included, aligned on the training points
        d_all = np.block([[d_tr["airm"], d_te_tr.T], [d_te_tr, d_te_te]])
        emb_all = ae.phate_embedding(d_all, DIMS)
        del d_all
        for d in DIMS:
            f = ae.procrustes_fit(emb_all[d][:ntr], emb["airm"][d])
            target_te[d] = f(emb_all[d][ntr:])
            stability[d] = _r2(f(emb_all[d][:ntr]), emb["airm"][d])
    emb_var = {d: float((emb["airm"][d] ** 2).sum(1).mean()) for d in DIMS}  # the embeddings are centred
    feats_tr, feats_te = ae.market_features(cov[tr]), ae.market_features(cov[te])
    per_day = series.per_day
    onehot = lambda s: (s[:, None] == np.arange(per_day)[None]).astype(float)
    rng = np.random.default_rng(1000 + fold_id)
    pa = rng.integers(0, len(te), 40)
    pb = (pa + rng.integers(1, len(te), 40)) % len(te)
    offset = series.day[te] - series.day[te].min()
    frob_base = float(((cov[te] - arith) ** 2).sum())
    base = {"config": config, "fold": fold_id, "n_train": ntr, "n_test": len(te)}
    del d_tr
    rows, by_offset = [], []

    def latent_scores(z_tr, z_te, d_reg=None):
        out = {f"dist_{k}": v for k, v in ae.dist_corr(d_te_te, z_te).items()}
        out.update(ae.neighbour_scores(d_te_tr, ae._pdist_rows(z_te, z_tr), K_NN))
        if d_reg is not None and d_reg in target_te:
            out["oose_r2"] = _r2(z_te[:, :d_reg], target_te[d_reg])
            mse = float(((z_te[:, :d_reg] - target_te[d_reg]) ** 2).sum(1).mean())
            out["oose_rmse"] = float(np.sqrt(mse))
            out["oose_r2_global"] = 1.0 - mse / emb_var[d_reg]  # against the spread of the whole training embedding
        out["persist_lag1"] = ae.lag_autocorr(z_te, 1)
        if per_day > 1:
            out["persist_lagday"] = ae.lag_autocorr(z_te, per_day)
            out["r2_slot"] = ae.linear_r2(z_tr, onehot(slot[tr]), z_te, onehot(slot[te]))
        for k in feats_tr:
            out[f"r2_{k}"] = ae.linear_r2(z_tr, feats_tr[k], z_te, feats_te[k])
        return out

    def evaluate(model: str, d: int, seed: int, z_tr, z_te, decode, d_reg=None, extra=None):
        xh = decode(z_te)
        a2 = airm.dist(w_te, airm.expm(airm.unvech(xh))) ** 2
        s_hat = chart.from_x(xh, slot[te])
        row = dict(base, model=model, d=d, seed=seed,
                   airm2=float(a2.mean()), airm2_median=float(np.median(a2)), tangent2=float(((x_te - xh) ** 2).sum(1).mean()),
                   airm2_rel=float(a2.mean() / (x_te ** 2).sum(1).mean()), frob_rel=float(((s_hat - cov[te]) ** 2).sum() / frob_base),
                   tangent2_train=float(((x_tr - decode(z_tr)) ** 2).sum(1).mean()))
        row.update(latent_scores(z_tr, z_te, d_reg))
        path = ae.path_stats(decode, z_te[pa], z_te[pb])
        row.update(path_ratio=float(np.median(path["ratio"])), path_ratio_p90=float(np.quantile(path["ratio"], 0.9)),
                   path_speed_cv=float(np.median(path["speed_cv"])))
        row.update(extra or {})
        rows.append(row)
        if model in OFFSET_MODELS:
            for o in np.unique(offset):
                by_offset.append(dict(config=config, fold=fold_id, model=model, d=d, seed=seed, offset=int(o), airm2=float(a2[offset == o].mean())))

    # ---- baselines without a seed
    rows.append(dict(base, model="mean", d=0, seed=-1, airm2=float((x_te ** 2).sum(1).mean()), airm2_median=float(np.median((x_te ** 2).sum(1))),
                     tangent2=float((x_te ** 2).sum(1).mean()), airm2_rel=1.0,
                     frob_rel=float(((chart.from_x(0 * x_te, slot[te]) - cov[te]) ** 2).sum() / frob_base),
                     consec_d2_train=float(consec.mean()), frechet_var_train=float((x_tr ** 2).sum(1).mean())))
    v_tr, v_te = airm.vech(cov[tr]), airm.vech(cov[te])
    for d in DIMS:
        pca = ae.TangentPCA.fit(x_tr, d)
        evaluate("tpca", d, -1, pca.encode(x_tr), pca.encode(x_te), pca.decode)
        stale = ae.TangentPCA.fit(x_tr[:ntr - n_val], d)  # fitted on the first 85% only, like ae_norefit
        evaluate("tpca_norefit", d, -1, stale.encode(x_tr), stale.encode(x_te), stale.decode)
        # Euclidean PCA of the raw matrices: reconstructions need not be positive definite
        ep = ae.EuclidPCA.fit(v_tr, d)
        z_tr, z_te = ep.encode(v_tr), ep.encode(v_te)
        s_hat = airm.unvech(ep.decode(z_te))
        spd = np.linalg.eigvalsh(s_hat)[:, 0] > 0
        row = dict(base, model="epca", d=d, seed=-1, share_not_spd=float(1 - spd.mean()),
                   airm2=float((airm.dist(cov[te][spd], s_hat[spd]) ** 2).mean()) if spd.any() else float("nan"),
                   frob_rel=float(((s_hat - cov[te]) ** 2).sum() / frob_base))
        row.update(latent_scores(z_tr, z_te))
        rows.append(row)
        # PHATE itself: kernel extension to new points, nearest-neighbour decoder (k chosen on the validation block)
        e = emb["airm"][d]
        cut = ntr - n_val
        val_err = {k: float(((x_tr[cut:] - ae.knn_decode(e[cut:], e[:cut], x_tr[:cut], k)) ** 2).sum(1).mean()) for k in (1, 3, 5, 10, 20, 40)}
        k_best = min(val_err, key=val_err.get)
        z_te = ae.kernel_extend(d_te_tr, e)
        extra = {"knn_k": k_best}
        if d in stability:
            extra["phate_stability_r2"] = stability[d]
        evaluate("phate_knn", d, -1, e, z_te, ae.KNNDecoder(e, x_tr, k_best).decode, d_reg=d, extra=extra)

    # ---- networks
    for seed in seeds:
        for model, d, spec, metric in todo:
            t1 = time.time()
            target = emb[metric][spec.k_reg] if metric else None
            net, info = ae.fit_autoencoder(x_tr, target, spec, seed)
            z_tr = net.encode(x_tr)
            extra = {"best_step": info["best_step"], "val_rec": info["val_rec"], "val_geo": info["val_geo"], "fit_seconds": round(time.time() - t1, 2)}
            if metric:
                extra["target_r2_train"] = _r2(z_tr[:, :spec.k_reg], target)
            evaluate(model, d, seed, z_tr, net.encode(x_te), net.decode, d_reg=spec.k_reg if metric == "airm" else None, extra=extra)
    out = {"rows": rows, "by_offset": by_offset, "seconds": round(time.time() - t0, 1), "seeds": seeds,
           "stability": {str(k): v for k, v in stability.items()}, "variant_set": vset, "phate_rerun": rerun}
    if not quick:
        PARTS.mkdir(parents=True, exist_ok=True)
        (PARTS / f"{config}_{fold_id}.json").write_text(json.dumps(out))
    print(f"done {config} fold {fold_id} in {out['seconds']} s", flush=True)
    return out


# ----------------------------------------------------------------------------- tables and figures

KEYS = ["consec_d2_train", "frechet_var_train", "airm2", "airm2_median", "airm2_rel", "frob_rel", "tangent2_train", "dist_pearson", "dist_spearman", "trust", "cont", "knn_overlap",
        "oose_r2", "oose_r2_global", "oose_rmse", "target_r2_train", "phate_stability_r2", "path_ratio", "path_ratio_p90", "path_speed_cv",
        "persist_lag1", "persist_lagday", "r2_level", "r2_avg_corr", "r2_top_share", "r2_slot", "share_not_spd", "best_step", "knn_k"]


def load_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, off = [], []
    for p in sorted(PARTS.glob("*.json")):
        part = json.loads(p.read_text())
        rows += part["rows"]
        off += part["by_offset"]
    return pd.DataFrame(rows), pd.DataFrame(off)


def summarise() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df, off = load_rows()
    df.to_csv(OUT / "a01_rows.csv", index=False)
    off.to_csv(OUT / "a01_by_offset.csv", index=False)
    keys = [k for k in KEYS if k in df.columns]
    # mean over folds for each seed, then mean and standard deviation over seeds
    per_seed = df.groupby(["config", "model", "d", "seed"])[keys].mean()
    g = per_seed.groupby(["config", "model", "d"])
    summ = g.mean().join(g.std().add_suffix("_sd_seeds")).join(g.size().rename("n_seeds"))
    # the out-of-sample extension differs a lot between folds: also the median over folds (then mean and sd over seeds)
    oose = [k for k in ("oose_r2", "oose_r2_global", "oose_rmse") if k in df.columns]
    gm = df.groupby(["config", "model", "d", "seed"])[oose].median().groupby(["config", "model", "d"])
    summ = summ.join(gm.mean().add_suffix("_median_folds")).join(gm.std().add_suffix("_median_folds_sd_seeds"))
    # paired difference with tangent PCA at the same dimension, fold by fold (seed-averaged)
    cols = ["airm2", "frob_rel", "dist_spearman", "trust", "knn_overlap"]
    pf = df.groupby(["config", "model", "d", "fold"])[cols].mean().reset_index()
    m = pf.merge(pf[pf.model == "tpca"].drop(columns="model"), on=["config", "d", "fold"], suffixes=("", "_tpca"))
    for c in cols:
        m[c + "_minus_tpca"] = m[c] - m[c + "_tpca"]
    m["better"] = m.airm2 < m.airm2_tpca
    gd = m.groupby(["config", "model", "d"])
    dcols = [c + "_minus_tpca" for c in cols]
    summ = summ.join(gd[dcols].mean()).join(gd[dcols].sem().add_suffix("_se_folds"))
    summ = summ.join(gd.better.sum().rename("folds_better_than_tpca_airm2")).join(gd.size().rename("n_folds"))
    summ.reset_index().to_csv(OUT / "a01_summary.csv", index=False)
    meta = {"folds_by_config": {c: sorted(int(f) for f in df[df.config == c].fold.unique()) for c in sorted(df.config.unique())},
            "seeds": sorted(int(s) for s in df.seed.unique() if s >= 0), "configs": sorted(df.config.unique()),
            "n_network_variants_per_seed": {"full": len(variants()), "headline": len(variants("headline"))},
            "networks_by_config": {c: int(df[(df.config == c) & (df.seed == 0) & (df.fold == df[df.config == c].fold.min())].shape[0]) for c in sorted(df.config.unique())},
            "k_neighbours": K_NN}
    (OUT / "a01_meta.json").write_text(json.dumps(meta, indent=1))

    groups = {"": [c for c in MAIN if c in meta["configs"]],
              "_more": [c for c in meta["configs"] if c not in MAIN and not c.startswith("tick_")],
              "_tick": [c for c in meta["configs"] if c.startswith("tick_") and "six" not in c],
              "_tick_six": [c for c in meta["configs"] if c.startswith("tick_") and "six" in c]}
    for suffix, configs in groups.items():
        if configs:
            sub = df[df.config.isin(configs)]
            fmeta = dict(meta, folds=sorted(int(f) for f in sub.fold.unique()),
                         folds_by_config={c: sorted(int(f) for f in sub[sub.config == c].fold.unique()) for c in configs})
            _figures(summ.reset_index(), off, configs, suffix, fmeta)

    show = ["airm2", "frob_rel", "dist_spearman", "trust", "cont", "knn_overlap", "oose_r2", "path_ratio"]
    with pd.option_context("display.width", 250, "display.max_rows", 900, "display.float_format", "{:.3f}".format):
        print(summ[[k for k in show if k in summ.columns]])


def noise_floor(config: str) -> float | None:
    """Measurement-noise variance per matrix in squared AIRM units (geometry experiments, split-half estimate), bar series only."""
    path = ROOT / "results" / "g_geometry" / "g03_curvature" / "numbers.json"
    name = config[:-5] if config.endswith("+slot") else config
    if not path.exists():
        return None
    return json.loads(path.read_text()).get(name, {}).get("dispersion", {}).get("noise_variance_per_matrix")


def _figures(s: pd.DataFrame, off: pd.DataFrame, configs: list[str], suffix: str, meta: dict) -> None:
    import matplotlib.pyplot as plt
    colors = {"tpca": "black", "ae": "tab:blue", "grae_l1": "tab:orange", "grae_l100": "tab:red", "ae_pcainit": "tab:green",
              "phate_knn": "tab:purple", "grae_split2_l1": "tab:brown", "epca": "tab:gray"}
    labels = {"tpca": "tangent PCA", "ae": "autoencoder (lambda 0)", "grae_l1": "GRAE lambda 1", "grae_l100": "GRAE lambda 100",
              "ae_pcainit": "autoencoder started at PCA", "phate_knn": "PHATE + kNN decoder", "grae_split2_l1": "GRAE split 2+6, lambda 1",
              "epca": "Euclidean PCA"}

    # figure 1: reconstruction error and distance preservation by latent dimension
    fig, axes = plt.subplots(2, len(configs), figsize=(4.6 * len(configs), 7.2), squeeze=False)
    for j, c in enumerate(configs):
        for i, (key, lab) in enumerate((("airm2", "test reconstruction error (squared AIRM distance)"), ("dist_spearman", "Spearman corr., latent vs AIRM distances (test)"))):
            ax = axes[i, j]
            for m in ("tpca", "ae", "grae_l1", "grae_l100", "ae_pcainit", "phate_knn", "grae_split2_l1"):
                q = s[(s.config == c) & (s.model == m)].sort_values("d")
                if q.empty:
                    continue
                sd = q[key + "_sd_seeds"].fillna(0).to_numpy()
                ax.errorbar(q.d, q[key], yerr=sd, marker="o", ms=4, lw=1.2, capsize=2, color=colors[m], label=labels[m])
            if key == "airm2":
                base = s[(s.config == c) & (s.model == "mean")].airm2
                if len(base):
                    ax.axhline(float(base.iloc[0]), color="gray", ls=":", lw=1)
                    ax.text(2, float(base.iloc[0]), " Frechet mean only", va="bottom", fontsize=7, color="gray")
                floor = noise_floor(c)
                if floor is not None:
                    ax.axhline(floor, color="gray", ls="--", lw=1)
                    ax.text(2, floor, " measurement noise of one matrix", va="bottom", fontsize=7, color="gray")
                    ax.set_ylim(bottom=0)
            ax.set_xticks(list(DIMS))
            ax.set_xlabel("latent dimension")
            ax.set_ylabel(lab, fontsize=8)
            ax.set_title(c, fontsize=10)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Out of sample, folds {meta['folds_by_config']}; bars = sd over seeds {meta['seeds']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"a01_recon_by_dim{suffix}.png", dpi=150)
    plt.close(fig)

    # figure 2: the lambda sweep
    lam_models = [("ae", 0.0), ("grae_l0.1", 0.1), ("grae_l1", 1.0), ("grae_l10", 10.0), ("grae_l100", 100.0)]
    panels = (("airm2", "test reconstruction error (AIRM$^2$)"), ("dist_spearman", "Spearman, latent vs AIRM distances"),
              ("trust", f"trustworthiness (k = {K_NN})"), ("oose_r2_global_median_folds", "R$^2$ of encoder vs re-run PHATE on test points\n(median over folds)"))
    fig, axes = plt.subplots(len(configs), len(panels), figsize=(4.2 * len(panels), 3.3 * len(configs)), squeeze=False)
    for i, c in enumerate(configs):
        for j, (key, lab) in enumerate(panels):
            ax = axes[i, j]
            for d, col in zip(DIMS, ("tab:blue", "tab:orange", "tab:green")):
                pts = [(k + 1, s[(s.config == c) & (s.model == m) & (s.d == d)]) for k, (m, _) in enumerate(lam_models)]
                pts = [(xx, q) for xx, q in pts if len(q) and key in q and np.isfinite(q[key].iloc[0])]
                if pts:
                    ax.errorbar([p[0] for p in pts], [float(p[1][key].iloc[0]) for p in pts], yerr=[float(p[1][key + "_sd_seeds"].fillna(0).iloc[0]) for p in pts],
                                marker="o", ms=4, capsize=2, color=col, label=f"d = {d}")
                q = s[(s.config == c) & (s.model == ("phate_knn" if key.startswith("oose") else "tpca")) & (s.d == d)]
                if len(q) and key in q and np.isfinite(q[key].iloc[0]):
                    ax.axhline(float(q[key].iloc[0]), color=col, ls="--", lw=0.8)
            ax.set_xticks(range(1, 6))
            ax.set_xticklabels(["0", "0.1", "1", "10", "100"])
            ax.set_xlabel("lambda")
            ax.set_ylabel(lab, fontsize=8)
            ax.set_title(c + (" (dashed: PHATE kernel extension)" if key.startswith("oose") else " (dashed: tangent PCA)"), fontsize=8)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"a01_lambda_sweep{suffix}.png", dpi=150)
    plt.close(fig)

    # figure 3: error against the number of days since the end of the training block
    if len(off) and off.config.isin(configs).any():
        o = off.groupby(["config", "model", "d", "offset"]).airm2.mean().reset_index()
        fig, axes = plt.subplots(1, len(configs), figsize=(4.6 * len(configs), 3.6), squeeze=False)
        for j, c in enumerate(configs):
            ax = axes[0, j]
            for m in ("tpca", "ae", "grae_l1", "ae_pcainit"):
                q = o[(o.config == c) & (o.model == m) & (o.d == 8)].sort_values("offset")
                ax.plot(q.offset + 1, q.airm2, marker="o", ms=3, lw=1, color=colors[m], label=labels[m])
            ax.set_xlabel("trading days after the end of the training block")
            ax.set_ylabel("test reconstruction error (AIRM$^2$), d = 8", fontsize=8)
            ax.set_title(c, fontsize=10)
            ax.grid(alpha=0.3)
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"a01_error_by_days_since_fit{suffix}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["daily", "w70", "w70+slot"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 3, 6, 9, 12])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="four variants at d = 2 and 8 only (smoke test)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--variants", choices=["full", "headline"], default="full", help="headline: six variants per latent dimension, PHATE on AIRM distances only")
    ap.add_argument("--no-rerun", action="store_true", help="skip the PHATE re-run with the test points (no out-of-sample extension scores)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.summarise:
        from joblib import Parallel, delayed
        tasks = [(c, f) for c in args.configs for f in args.folds if args.force or not (PARTS / f"{c}_{f}.json").exists()]
        tasks.sort(key=lambda t: -t[1])  # the largest training sets first
        print(f"{len(tasks)} tasks, {args.jobs} processes", flush=True)
        res = Parallel(n_jobs=min(args.jobs, 8))(delayed(run_task)(c, f, args.seeds, args.quick, args.variants, not args.no_rerun) for c, f in tasks)
        if args.quick:  # smoke test: print and leave the saved parts alone
            q = pd.DataFrame([r for part in res for r in part["rows"]])
            with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
                print(q.drop(columns=["n_train", "n_test"]).groupby(["config", "model", "d"]).mean(numeric_only=True).T)
            return
    summarise()


if __name__ == "__main__":
    main()
