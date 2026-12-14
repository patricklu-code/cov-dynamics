"""Embedding and cluster tests after averaging several windows.

The geometry experiments (results/g_geometry) show that the nearest neighbour of a single realized matrix is
barely farther away than a second measurement of the same covariance would be, so a neighbour graph on single
matrices is close to noise-determined. Here the matrices (time of day removed; with and without the level) are
averaged over non-overlapping blocks of B trading days before anything else is done: the Frechet mean of the block
for the affine-invariant distance, the arithmetic mean for the Euclidean distance. B = 1 (for the intraday series
the mean of the day's windows; for `daily` the single matrix), 5 and 20.

Per configuration, B and transform:
  nn_over_noise      median squared distance to the nearest block / squared distance expected between two block
                     means of the same truth. The latter is half the mean squared distance between the mean of the
                     odd and the mean of the even windows of a block (each half mean has twice the variance of the
                     full mean; first order). Variation of the truth inside the block counts as noise here.
  time adjacency     share of the 5 nearest blocks that are among the 4 nearest in time (two on each side)
  r2_time            R^2 of the first diffusion coordinate on a cubic in time
  airm ~ euclid      rank correlation of the two distance matrices and share of common 5 nearest neighbours
  clusters           silhouette of k-medoids for k = 2..6 against the heavy-tailed tangent null of the same size and
                     covariance; label persistence against shuffled labels

    py -m experiments.m11_averaged        (add --configs=tick_daily,tick_w70 --tag=tick for the tick-based series)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments import m_common as mc
from experiments import m05_regimes as m05
from experiments.m03_embeddings import r2
from spdcov import airm
from spdcov import embed as em

BLOCKS = (1, 5, 20)
TRANSFORMS = ("deslot", "deslot_unitdet")
K = 5


def block_index(day: np.ndarray, block_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Block number of every window and the list of complete blocks."""
    blk = day // block_days
    n_days = int(day.max()) + 1
    return blk, np.arange(n_days // block_days)


def block_means(x: np.ndarray, blk: np.ndarray, ids: np.ndarray, geometry: str, sel: np.ndarray | None = None) -> np.ndarray:
    out = []
    for b in ids:
        idx = np.flatnonzero(blk == b)
        if sel is not None:
            idx = idx[sel(len(idx))]
        out.append(x[idx].mean(0) if geometry == "euclid" else x[idx[0]] if len(idx) == 1 else em.frechet_mean_safe(x[idx]))
    return np.stack(out)


def analyse(config: str, data: mc.Data, block_days: int, tr: str, seed: int) -> tuple[dict, dict]:
    x = data.matrices(tr)
    blk, ids = block_index(data.series.day, block_days)
    per_block = block_days * data.per_day
    xa = block_means(x, blk, ids, "airm")
    xe = block_means(x, blk, ids, "euclid")
    n = len(xa)
    da, de = airm.pairwise_dist(xa, n_jobs=mc.N_JOBS), em.euclid_dist(xe)
    da = (da + da.T) / 2
    np.fill_diagonal(da, 0.0)
    np.fill_diagonal(de, 0.0)
    row = {"config": config, "block_days": block_days, "transform": tr, "n_points": n, "windows_per_point": per_block}
    iu = np.triu_indices(n, 1)
    nn2 = np.sort(da, 1)[:, 1] ** 2
    row["median_nn_d2"], row["median_pair_d2"] = float(np.median(nn2)), float(np.median(da[iu] ** 2))
    if per_block >= 2:
        odd = block_means(x, blk, ids, "airm", lambda m: np.arange(0, m, 2))
        even = block_means(x, blk, ids, "airm", lambda m: np.arange(1, m, 2))
        noise2 = float((airm.dist(odd, even) ** 2).mean() / 2)
        row["noise_d2"], row["nn_over_noise"], row["pairs_over_noise"] = noise2, row["median_nn_d2"] / noise2, row["median_pair_d2"] / noise2
    k = min(K, n - 2)
    t = np.arange(n)
    for name, d in (("airm", da), ("euclid", de)):
        nb = em.knn_indices(d, k)
        row[f"time_adjacent_share_{name}"] = float((np.abs(nb - t[:, None]) <= 2).mean())
    row["time_adjacent_chance"] = 4 / (n - 1)
    row["spearman_airm_euclid"] = float(spearmanr(da[iu], de[iu])[0])
    row["knn_overlap_airm_euclid"] = float(em.knn_overlap(da, de, k).mean())
    tb = np.c_[t, t ** 2, t ** 3] / n
    coords = {}
    for name, d in (("airm", da), ("euclid", de)):
        dm = em.diffusion_map(d, 3, knn=min(10, max(4, n // 12)), decay=40.0)
        row[f"r2_time_dm1_{name}"] = float(r2(dm.coords[:, :1], tb)[0])
        coords[name] = dm.coords
    # clusters on the block means (affine-invariant)
    if n >= 60:
        sil, cost = m05._cluster_stats(da, seed, n_init=8)
        nulls, params = m05.null_distributions(xa, ("airm",), ("tm",), seed)
        ns = m05.null_summary(np.array(sil), np.array(cost), nulls["tm"]["airm"])
        kb = int(m05.KS[int(np.argmax(sil))])
        lab = em.kmedoids(da, kb, seed=seed)[0]
        pers = em.permutation_persistence(lab, kb, t, np.zeros(n, int), "all", 500, seed)
        i = m05.KS.index(kb)
        row.update({"k_best": kb, "silhouette": sil[i], "null_mean": float(ns["null_mean"][i]), "p_null": float(ns["p"][i]),
                    "silhouette_k2": sil[0], "p_null_k2": float(ns["p"][0]), "min_p_over_k": float(ns["p"].min()),
                    "stay": pers["stay"]["obs"], "stay_null": pers["stay"]["null_mean"], "p_stay": pers["stay"]["p"],
                    "smallest_cluster": int(np.bincount(lab).min()),
                    "eta2_time": float(1 - sum(((t[lab == c] - t[lab == c].mean()) ** 2).sum() for c in range(kb)) / ((t - t.mean()) ** 2).sum())})
    lev = np.array([data.desc["level"][blk == b].mean() for b in ids])
    return row, {"coords": coords, "da": da, "de": de, "level": lev, "t": t / max(n - 1, 1),
                 "date": np.array([data.date[blk == b][0] for b in ids])}


def figure(plt, config: str, data: mc.Data, keep: dict, path) -> None:
    blocks = [b for b in BLOCKS if (b, "deslot_unitdet") in keep and len(keep[(b, "deslot_unitdet")]["t"]) >= 60]
    fig, axes = plt.subplots(len(blocks), 4, figsize=(11.5, 2.9 * len(blocks)), squeeze=False)
    for r, b in enumerate(blocks):
        q = keep[(b, "deslot_unitdet")]
        n = len(q["t"])
        kn = dict(knn=min(10, max(4, n // 12)), decay=40.0)
        s = 14 if n < 150 else 7 if n < 600 else 3
        for c, (g, d) in enumerate((("airm", q["da"]), ("euclid", q["de"]))):
            y, _ = em.phate_embed(d, 2, seed=mc.SEED, **kn)
            for cc, (v, cmap, label) in enumerate(((q["t"], "viridis", "date"), (q["level"], "magma", "level of the raw matrices"))):
                ax = axes[r, 2 * c + cc]
                lo, hi = (0, 1) if label == "date" else np.percentile(v, [2, 98])
                if label == "date":
                    ax.plot(y[:, 0], y[:, 1], lw=0.3, color="0.6", zorder=1)
                sc = ax.scatter(y[:, 0], y[:, 1], c=v, cmap=cmap, vmin=lo, vmax=hi, s=s, linewidths=0, zorder=2)
                cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
                if label == "date":
                    pos = np.linspace(0, 1, 5)
                    cb.set_ticks(pos)
                    cb.set_ticklabels([str(q["date"][int(round(p * (n - 1)))])[:7] for p in pos])
                else:
                    cb.set_label(label)
                ax.set_xticks([]); ax.set_yticks([])
                what = "single matrices" if b * data.per_day == 1 else f"means of {b * data.per_day} windows ({b} day{'s' if b > 1 else ''})"
                ax.set_title(f"{mc.GEO_LABEL[g]}, {what}", fontsize=7.5)
    fig.suptitle(f"{config}: PHATE after averaging, time of day and level removed (line: time order)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    out = mc.out_dir("m11_averaged")
    plt = mc.setup_matplotlib()
    rows = []
    for config in mc.CONFIGS:
        data = mc.load(config)
        keep = {}
        for b in BLOCKS:
            for tr in TRANSFORMS:
                row, extra = analyse(config, data, b, tr, mc.SEED)
                rows.append(row)
                keep[(b, tr)] = extra
        figure(plt, config, data, keep, out / f"{config}_averaged_phate.png")
        print(config, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "averaged.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 60)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
