"""Round 2, item 2: a regulariser target about market structure instead of the calendar.

    py -m experiments.a12_targets --configs w70 daily tick_w70 --folds 0 3 6 9 12 --jobs 3
    py -m experiments.a12_targets --summarise

In round 1 the PHATE target was built on AIRM distances between the raw matrices; one of its two axes was
the level and the other calendar time, and it did not extend to a new regime. Here the target is built on
distances between matrices from which the trivially predictable part was removed first:

  raw            the matrices themselves (round 1)
  slot           time of day removed: each slot's Frechet mean carried to the common mean by the congruence
                 E_j = (M M_j^-1)^(1/2) (the "frt" map of spdcov.riem_models.SlotTransform), fitted on the
                 training rows
  slot_ud        and the level removed: unit determinant
  slot_ud_trail  and the slow trend removed without lookahead: each matrix whitened by the Frechet mean of
                 the 20 days before its day, then unit determinant
  multi          a multi-window average: the log-Euclidean mean (in the chart) of the last k windows up to and
                 including this one (k = one day; five days for the daily series), slot removed first
  slot_ud_multi  the same with unit determinant
and two embeddings of each: PHATE (as in round 1) and the two leading diffusion-map coordinates
(spdcov.embed.diffusion_map, with its Nystrom extension). Every embedding is scaled by one number to the
units of its distances.

The network is the one of round 1 (input: chart coordinates of the raw matrix at the Frechet mean of the
training rows; tangent loss), with lambda * |z[:2] - target|^2, at latent dimension 2 (both coordinates
tied) and 8 (2 tied, 6 free), lambda in {0.1, 1, 10}, against lambda = 0 and tangent PCA.

Out-of-sample extension test (as in round 1): the embedding is recomputed with the test block included and
aligned on the training points (Procrustes); that position of the test points is the reference. Scored
against it: the encoder's first two coordinates, and the kernel / Nystrom extension of the embedding.
R^2 is 1 - mean squared error / mean squared radius of the training embedding.

The encoder above sees the raw matrix only, so it cannot know the trailing mean that the detrended target
was built with. A second set of tasks ("trail" input) gives the network, and tangent PCA, the matrix in the
same form as that target: slot-transported and whitened by the Frechet mean of the previous 20 days (level
kept). Both maps are congruences known at the time of the matrix, so the AIRM reconstruction error is that
of the original matrix and comparable with the raw-input numbers; what changes is that the code is now
relative to a moving base point (see a14 for that effect alone).

The first 20 training days have no trailing mean and are left out of every fit here (so the numbers differ
slightly from round 1, which used them).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from experiments import a1_common as c1

OUT = c1.OUT
PARTS = OUT / "a12_parts"
TARGETS = ("raw", "slot", "slot_ud", "slot_ud_trail", "multi", "slot_ud_multi")
EMBEDS = ("phate", "dmap")
LAMS = (0.1, 1.0, 10.0)
DIMS = (2, 8)
TRAIL_DAYS = 20


def slot_transport(cov: np.ndarray, slot: np.ndarray, train: np.ndarray) -> np.ndarray:
    """E_j S E_j' with E_j = (M M_j^-1)^(1/2): slot means (training rows) carried to the common mean."""
    from spdcov import airm
    k = int(slot.max()) + 1
    if k == 1:
        return cov.copy()
    m = airm.frechet_mean(cov[train])
    e = np.empty((k,) + m.shape)
    for j in range(k):
        mj = airm.frechet_mean(cov[train[slot[train] == j]])
        r, ir = airm.sqrtm(mj), airm.invsqrtm(mj)
        e[j] = r @ airm.sqrtm(airm.sym(ir @ m @ ir)) @ ir
    return airm.sym(e[slot] @ cov @ np.swapaxes(e[slot], -1, -2))


def target_matrices(cov: np.ndarray, slot: np.ndarray, day: np.ndarray, train: np.ndarray, per_day: int) -> dict[str, np.ndarray]:
    """The transformed series for every target, for all rows given (rows before TRAIL_DAYS are NaN for the trailing one).
    Every transform of row t uses row t, earlier rows, and quantities fitted on `train`."""
    from spdcov import airm
    from spdcov import autoencoder as ae
    from spdcov.embed import unit_det
    z = slot_transport(cov, slot, train)
    out = {"raw": cov, "slot": z, "slot_ud": unit_det(z)}
    means, ok = ae.trailing_means(z, day, TRAIL_DAYS, min_days=TRAIL_DAYS)
    t = np.full_like(z, np.nan)
    rows = ok[day]
    ir = airm.invsqrtm(means[day[rows]])
    t[rows] = unit_det(airm.sym(ir @ z[rows] @ ir))
    out["slot_ud_trail"] = t
    k = per_day if per_day > 1 else 5
    ir = airm.invsqrtm(airm.frechet_mean(z[train]))
    x = airm.logm(airm.sym(ir @ z @ ir))
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0)])
    lo = np.maximum(np.arange(len(x)) + 1 - k, 0)
    avg = (c[1:] - c[lo]) / (np.arange(len(x)) + 1 - lo)[:, None, None]
    out["multi"] = airm.expm(avg)
    out["slot_ud_multi"] = unit_det(out["multi"])
    return out


def embed(dist: np.ndarray, kind: str):
    """(coordinates (N, 2) centred and scaled to the units of dist, extension function d_new (M, N) -> (M, 2))."""
    from spdcov import autoencoder as ae
    from spdcov import embed as em
    if kind == "phate":
        e, _ = ae.scale_to_distances(ae.phate_embedding(dist, (2,))[2], dist)
        return e, lambda d_new: ae.kernel_extend(d_new, e)
    dm = em.diffusion_map(dist, n_components=2, knn=10, decay=2.0)
    e, c = ae.scale_to_distances(dm.coords, dist)
    mu = dm.coords.mean(0)
    return e, lambda d_new: (dm.extend(d_new) - mu) * c


def run_task(config: str, fold_id: int, mode: str = "raw", seeds=(0, 1)) -> None:
    import torch
    torch.set_num_threads(1)
    from spdcov import airm
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series

    clock = c1.Clock(f"{config} fold {fold_id} {mode}")
    series = standard_series(config)
    fold = standard_folds(series)[fold_id]
    cov, slot, day = series.cov, series.slot, series.day
    hi = int(fold.test.max()) + 1
    tr = fold.train[day[fold.train] >= TRAIL_DAYS]
    te = fold.test
    ntr = len(tr)
    tm = target_matrices(cov[:hi], slot[:hi], day[:hi], tr, series.per_day)
    if mode == "trail":   # the input in the form of the detrended target: slot-transported, whitened by the trailing mean
        means, _ = ae.trailing_means(tm["slot"], day[:hi], TRAIL_DAYS, min_days=TRAIL_DAYS)
        rows_in = np.r_[tr, te]
        ir = airm.invsqrtm(means[day[rows_in]])
        zin = airm.sym(ir @ tm["slot"][rows_in] @ ir)
        c_tr, c_te = zin[:ntr], zin[ntr:]
    else:
        c_tr, c_te = cov[tr], cov[te]
    chart = ae.Chart.fit(c_tr)
    w_tr, w_te = chart.whiten(c_tr), chart.whiten(c_te)
    x_tr, x_te = airm.vech(airm.logm(w_tr)), airm.vech(airm.logm(w_te))
    d_te_te = airm.pairwise_dist(w_te)
    feats_tr, feats_te = ae.market_features(cov[tr]), ae.market_features(cov[te])
    onehot = lambda s: (s[:, None] == np.arange(series.per_day)[None]).astype(float)
    tt = (day[tr] - day[tr].min()) / max(day[tr].max() - day[tr].min(), 1)
    cal = np.column_stack([tt, tt ** 2] + ([onehot(slot[tr])[:, 1:]] if series.per_day > 1 else []))
    lin = lambda a, y: c1.r2(np.column_stack([np.ones(len(a)), a]) @ np.linalg.lstsq(np.column_stack([np.ones(len(a)), a]), y, rcond=None)[0], y)
    base = {"config": config, "fold": fold_id, "n_train": ntr, "n_test": len(te), "input": mode}
    rows, trows = [], []

    def recon(model, d, seed, enc, dec, **extra):
        z_te = enc(x_te)
        xh = dec(z_te)
        row = dict(base, model=model, d=d, seed=seed, airm2=float((airm.dist(w_te, airm.expm(airm.unvech(xh))) ** 2).mean()),
                   dist_spearman=ae.dist_corr(d_te_te, z_te)["spearman"], **extra)
        z_tr = enc(x_tr)
        for k in feats_tr:
            row[f"r2_{k}"] = ae.linear_r2(z_tr, feats_tr[k], z_te, feats_te[k])
        rows.append(row)
        return z_tr, z_te

    for d in DIMS:
        pca = ae.TangentPCA.fit(x_tr, d)
        recon("tpca", d, -1, pca.encode, pca.decode, target="none", embed="none", lam=0.0)
        for seed in seeds:
            net, info = ae.fit_autoencoder(x_tr, None, ae.AESpec(latent=d), seed)
            recon("ae", d, seed, net.encode, net.decode, target="none", embed="none", lam=0.0, best_step=info["best_step"])
    clock("baselines")

    for tname in (TARGETS if mode == "raw" else ("slot_ud_trail",)):
        t_tr, t_te = tm[tname][tr], tm[tname][te]
        assert np.isfinite(t_tr).all() and np.isfinite(t_te).all()
        d_tr = c1.airm_distances(t_tr)
        d_te_tr = airm.pairwise_dist(t_te, t_tr)
        d_tt = airm.pairwise_dist(t_te)
        d_tt = 0.5 * (d_tt + d_tt.T)
        np.fill_diagonal(d_tt, 0.0)
        d_all = np.block([[d_tr, d_te_tr.T], [d_te_tr, d_tt]])
        for kind in EMBEDS:
            e, extend = embed(d_tr, kind)
            e_all, _ = embed(d_all, kind)
            f = ae.procrustes_fit(e_all[:ntr], e)
            ref_te = f(e_all[ntr:])                             # where the test points sit when they are part of the embedding
            var = float((e ** 2).sum(1).mean())
            ext = extend(d_te_tr)
            score = lambda z: {"oose_rmse": float(np.sqrt(((z - ref_te) ** 2).sum(1).mean())), "oose_r2": 1.0 - float(((z - ref_te) ** 2).sum(1).mean()) / var}
            trows.append(dict(base, target=tname, embed=kind, emb_radius2=var, stability_r2=c1.r2(f(e_all[:ntr]), e),
                              r2_calendar=lin(cal, e), r2_time=lin(cal[:, :2], e), r2_level=lin(feats_tr["level"][:, None], e),
                              r2_avg_corr=lin(feats_tr["avg_corr"][:, None], e), r2_top_share=lin(feats_tr["top_share"][:, None], e),
                              lag1=ae.lag_autocorr(e, 1), lag_day=ae.lag_autocorr(e, series.per_day),
                              ref_radius2=float(((ref_te - e.mean(0)) ** 2).sum(1).mean()),
                              **{"ext_" + k: v for k, v in score(ext).items()}))
            for d in DIMS:
                for lam in LAMS:
                    for seed in seeds:
                        net, info = ae.fit_autoencoder(x_tr, e, ae.AESpec(latent=d, lam=lam, n_reg=2), seed)
                        z_tr, z_te = recon("grae", d, seed, net.encode, net.decode, target=tname, embed=kind, lam=lam, best_step=info["best_step"])
                        rows[-1].update(target_r2_train=c1.r2(z_tr[:, :2], e), **score(z_te[:, :2]))
            clock(f"{tname} {kind}")
    c1.write_part(PARTS, (config, fold_id) + (() if mode == "raw" else (mode,)), {"rows": rows, "targets": trows, "seconds": clock.seconds})
    print(f"done {config} fold {fold_id} {mode} in {clock.seconds} s", flush=True)


# ----------------------------------------------------------------------------- tables and figures

def summarise() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(c1.load_parts(PARTS, "rows"))
    tg = pd.DataFrame(c1.load_parts(PARTS, "targets"))
    df["input"], tg["input"] = df.get("input", pd.Series("raw", index=df.index)).fillna("raw"), tg.get("input", pd.Series("raw", index=tg.index)).fillna("raw")
    df.to_csv(OUT / "a12_rows.csv", index=False)
    tg.to_csv(OUT / "a12_targets_by_fold.csv", index=False)
    configs = list(dict.fromkeys(df.config))
    keys = ["airm2", "dist_spearman", "r2_level", "r2_avg_corr", "r2_top_share", "oose_r2", "oose_rmse", "target_r2_train"]
    idx = ["config", "input", "model", "target", "embed", "lam", "d"]
    pf = df.groupby(idx + ["fold"])[keys].mean().reset_index()                         # seeds averaged
    tp = pf[pf.model == "tpca"][["config", "input", "d", "fold", "airm2"]].rename(columns={"airm2": "tpca"})
    a0 = pf[pf.model == "ae"][["config", "input", "d", "fold", "airm2"]].rename(columns={"airm2": "ae"})
    pf = pf.merge(tp, on=["config", "input", "d", "fold"]).merge(a0, on=["config", "input", "d", "fold"])
    pf["minus_tpca"], pf["minus_ae"] = pf.airm2 - pf.tpca, pf.airm2 - pf.ae
    g = pf.groupby(idx)
    summ = g[keys + ["minus_tpca", "minus_ae"]].mean().join(g[["minus_tpca", "minus_ae"]].sem().add_suffix("_se_folds"))
    summ = summ.join(g.oose_r2.median().rename("oose_r2_median_folds")).join(g.oose_r2.min().rename("oose_r2_worst_fold")).join(g.size().rename("n_folds")).reset_index()
    summ.to_csv(OUT / "a12_summary.csv", index=False)
    gt = tg.groupby(["config", "input", "target", "embed"])
    tsum = gt[["stability_r2", "r2_calendar", "r2_time", "r2_level", "r2_avg_corr", "r2_top_share", "lag1", "lag_day", "ext_oose_r2", "ext_oose_rmse"]].mean()
    tsum = tsum.join(gt.ext_oose_r2.median().rename("ext_oose_r2_median_folds")).join(gt.ext_oose_r2.min().rename("ext_oose_r2_worst_fold")).reset_index()
    tsum.to_csv(OUT / "a12_targets.csv", index=False)
    by_fold = pf[(pf.model == "grae") & (pf.lam == 1.0) & (pf.d == 2)].pivot_table(index=["config", "input", "target", "embed"], columns="fold", values="oose_r2")
    by_fold.to_csv(OUT / "a12_extension_by_fold.csv")

    order = [(t, e) for e in EMBEDS for t in TARGETS]
    labels = [f"{t}\n{e}" for t, e in order]
    for cfg in configs:
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
        q = summ[(summ.config == cfg) & (summ.model == "grae") & (summ.input == "raw")]
        ts = tsum[(tsum.config == cfg) & (tsum.input == "raw")].set_index(["target", "embed"])
        ax = axes[0]
        w = 0.27
        for k, (col, lab) in enumerate((("r2_calendar", "explained by calendar time and slot"), ("r2_level", "explained by the level"), ("r2_avg_corr", "explained by the average correlation"))):
            ax.bar(np.arange(len(order)) + (k - 1) * w, [ts.loc[o, col] if o in ts.index else np.nan for o in order], w, label=lab)
        ax.set_xticks(np.arange(len(order)), labels, fontsize=6)
        ax.set_ylabel("R squared of the target coordinates (training rows)")
        ax.set_title(f"{cfg}: what the target is about", fontsize=10)
        ax.legend(fontsize=7)
        ax = axes[1]
        for k, (lam, col) in enumerate(zip(LAMS, ("tab:green", "tab:orange", "tab:red"))):
            s = q[(q.lam == lam) & (q.d == 2)].set_index(["target", "embed"])
            ax.bar(np.arange(len(order)) + (k - 1.5) * 0.2, [s.loc[o, "oose_r2_median_folds"] if o in s.index else np.nan for o in order], 0.2, color=col, label=f"encoder, lambda {lam:g}")
        ax.bar(np.arange(len(order)) + 1.5 * 0.2, [ts.loc[o, "ext_oose_r2_median_folds"] if o in ts.index else np.nan for o in order], 0.2, color="gray", label="kernel / Nystrom extension")
        ax.set_ylim(-1, 1)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(np.arange(len(order)), labels, fontsize=6)
        ax.set_ylabel("out-of-sample extension R squared (median over folds)")
        ax.set_title("does the target extend to the test block? (d = 2)", fontsize=10)
        ax.legend(fontsize=7)
        ax = axes[2]
        for k, (lam, col) in enumerate(zip(LAMS, ("tab:green", "tab:orange", "tab:red"))):
            s = q[(q.lam == lam) & (q.d == 8)].set_index(["target", "embed"])
            ax.errorbar(np.arange(len(order)) + (k - 1) * 0.2, [s.loc[o, "minus_ae"] if o in s.index else np.nan for o in order],
                        yerr=[s.loc[o, "minus_ae_se_folds"] if o in s.index else np.nan for o in order], fmt="o", ms=4, capsize=2, color=col, label=f"lambda {lam:g}")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(np.arange(len(order)), labels, fontsize=6)
        ax.set_ylabel("test reconstruction error minus the\nautoencoder without regulariser (d = 8: 2 tied + 6 free)")
        ax.set_title("cost or gain of the regulariser", fontsize=10)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"a12_targets_{cfg}.png", dpi=150)
        plt.close(fig)

    with pd.option_context("display.width", 260, "display.max_rows", 700, "display.float_format", "{:.3f}".format):
        print(tsum.to_string(index=False))
        print(summ[(summ.model != "grae") | (summ.lam == 1.0)][["config", "input", "model", "target", "embed", "lam", "d", "airm2", "minus_tpca", "minus_ae", "minus_ae_se_folds",
                                                                 "oose_r2", "oose_r2_median_folds", "oose_r2_worst_fold", "r2_avg_corr", "n_folds"]].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["w70", "daily", "tick_w70"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 3, 6, 9, 12])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--modes", nargs="+", default=["raw", "trail"], choices=["raw", "trail"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summarise:
        return summarise()
    tasks = [(cfg, f) + (() if m == "raw" else (m,)) for cfg in args.configs for f in args.folds for m in args.modes]
    c1.run_tasks(run_task, tasks, args.jobs, PARTS, args.force)
    summarise()


if __name__ == "__main__":
    main()
