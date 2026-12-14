"""Does the affine-invariant embedding differ from the Euclidean one in a way that matters?

For each configuration, for the raw matrices and for those with time of day and level removed:
  embeddings.csv   per method (diffusion map kNN / Gaussian kernel, PHATE, classical MDS) and per pair of
                   geometries: Procrustes disparity, rank correlation of the embedding distances, share of
                   common 10 nearest neighbours in the embeddings; and for every embedding the trustworthiness
                   and continuity (k = 10) with respect to its own distance matrix and with respect to the
                   affine-invariant distance matrix (how much of the AIRM neighbourhoods a Euclidean picture keeps).
  moved_points_<config>.csv   the windows whose neighbours change most between the AIRM and the Euclidean
                   distance (share of common 10 nearest neighbours), with what characterises them.
  closeness.csv    what each geometry calls close: for the 1% closest pairs under one distance, where they
                   rank under the other, how different their levels are, and how large the largest single-asset
                   variance ratio between the two matrices is.
  close_pair_examples_daily.csv   concrete pairs of days: close for one geometry and far for the other.
  figures          <config>_overlap.png (AIRM PHATE coloured by the neighbour overlap with the Euclidean
                   distance; overlap against level), closeness.png

    py -m experiments.m07_geometry_compare
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments import m_common as mc
from experiments.m03_embeddings import compute_embeddings
from spdcov import embed as em

TRANSFORMS = ("raw", "deslot_unitdet")
METHODS = {"dm_knn": ("dm_knn_{g}", 3), "dm_gauss": ("dm_gauss_{g}", 3), "phate": ("phate2_knn_{g}", 2), "mds": ("mds_{g}", 3)}
K = 10


def embedding_rows(config: str, tr: str, data: mc.Data, emb: dict, dist: dict) -> list[dict]:
    rows = []
    rng = np.random.default_rng(mc.SEED)
    i, j = rng.integers(0, len(data.x), 200_000), rng.integers(0, len(data.x), 200_000)
    keep = i != j
    i, j = i[keep], j[keep]
    for method, (key, nc) in METHODS.items():
        y = {g: emb[key.format(g=g)][:, :nc] for g in mc.GEOMETRIES}
        dy = {g: em.coords_dist(v) for g, v in y.items()}
        row = {"config": config, "transform": tr, "method": method}
        for a, b in (("airm", "euclid"), ("airm", "logeuclid")):
            row[f"procrustes_{a}_{b}"] = em.procrustes(y[a], y[b])[0]
            row[f"spearman_embdist_{a}_{b}"] = float(spearmanr(dy[a][i, j], dy[b][i, j])[0])
            row[f"knn{K}_overlap_emb_{a}_{b}"] = float(em.knn_overlap(dy[a], dy[b], K).mean())
        for g in mc.GEOMETRIES:
            t, c = em.trust_cont(dist[g], dy[g], K)
            row[f"trust_{g}"], row[f"cont_{g}"] = t, c
            if g != "airm":
                t, c = em.trust_cont(dist["airm"], dy[g], K)
                row[f"trust_{g}_wrt_airm"], row[f"cont_{g}_wrt_airm"] = t, c
        t, c = em.trust_cont(dist["euclid"], dy["airm"], K)
        row["trust_airm_wrt_euclid"], row["cont_airm_wrt_euclid"] = t, c
        rows.append(row)
    return rows


def moved_points(data: mc.Data, dist: dict) -> pd.DataFrame:
    n = len(data.x)
    ov = em.knn_overlap(dist["airm"], dist["euclid"], K)
    lev = data.desc["level"]
    roots = data.series.roots
    rel = np.c_[[data.desc[f"logvar_{r}"] - data.desc["mean_log_var"] for r in roots]].T
    z = (rel - np.median(rel, 0)) / rel.std(0)
    top = np.abs(z).argmax(1)
    return pd.DataFrame({"index": np.arange(n), "date": data.date.astype(str), "slot": data.series.slot, "overlap": ov,
                         "level_pct": 100 * lev.argsort().argsort() / (n - 1), "log_trace": data.desc["log_trace"],
                         "most_unusual_asset": [roots[t] for t in top], "its_relative_variance_z": z[np.arange(n), top],
                         "eig1_share": data.desc["eig1_share"]})


def closeness(config: str, tr: str, data: mc.Data, dist: dict) -> list[dict]:
    n = len(data.x)
    iu = np.triu_indices(n, 1)
    lev = data.desc["level"]
    logvar = np.c_[[data.desc[f"logvar_{r}"] for r in data.series.roots]].T
    dlev = np.abs(lev[iu[0]] - lev[iu[1]])
    rng = np.random.default_rng(mc.SEED)
    rows = []
    v = {g: dist[g][iu] for g in mc.GEOMETRIES}
    pct = {g: v[g].argsort().argsort() / (len(v[g]) - 1) for g in mc.GEOMETRIES}
    sample = rng.choice(len(dlev), min(len(dlev), 200_000), replace=False)
    worst_all = np.abs(logvar[iu[0][sample]] - logvar[iu[1][sample]]).max(1)
    for g in mc.GEOMETRIES:
        close = np.flatnonzero(pct[g] <= 0.01)
        sub = close if len(close) <= 200_000 else rng.choice(close, 200_000, replace=False)
        worst = np.abs(logvar[iu[0][sub]] - logvar[iu[1][sub]]).max(1)
        both_low = (lev[iu[0][close]] < np.median(lev)) & (lev[iu[1][close]] < np.median(lev))
        row = {"config": config, "transform": tr, "closest_1pct_under": g, "n_pairs": len(close),
               "median_abs_level_diff": float(np.median(dlev[close])), "median_abs_level_diff_all_pairs": float(np.median(dlev)),
               "median_largest_asset_variance_ratio": float(np.exp(np.median(worst))),
               "p90_largest_asset_variance_ratio": float(np.exp(np.quantile(worst, 0.9))),
               "median_largest_asset_variance_ratio_all_pairs": float(np.exp(np.median(worst_all))),
               "share_both_below_median_level": float(both_low.mean()),
               "share_same_slot": float((data.series.slot[iu[0][close]] == data.series.slot[iu[1][close]]).mean()),
               "share_within_20_days": float((np.abs(data.series.day[iu[0][close]] - data.series.day[iu[1][close]]) <= 20).mean())}
        for h in mc.GEOMETRIES:
            if h != g:
                row[f"median_rank_pct_under_{h}"] = float(100 * np.median(pct[h][close]))
                row[f"share_beyond_median_under_{h}"] = float((pct[h][close] > 0.5).mean())
        rows.append(row)
    return rows


def pair_examples(data: mc.Data, dist: dict) -> pd.DataFrame:
    n = len(data.x)
    iu = np.triu_indices(n, 1)
    roots = data.series.roots
    logvar = np.c_[[data.desc[f"logvar_{r}"] for r in roots]].T
    pa = dist["airm"][iu].argsort().argsort() / (len(iu[0]) - 1)
    pe = dist["euclid"][iu].argsort().argsort() / (len(iu[0]) - 1)
    rows = []
    for label, score in (("close in Euclidean, far in AIRM", pa - pe), ("close in AIRM, far in Euclidean", pe - pa)):
        for q in np.argsort(-score)[:6]:
            a, b = iu[0][q], iu[1][q]
            ratio = logvar[b] - logvar[a]
            top = np.argsort(-np.abs(ratio))[:3]
            rows.append({"kind": label, "day_a": str(data.date[a]), "day_b": str(data.date[b]), "airm_rank_pct": round(100 * pa[q], 1),
                         "euclid_rank_pct": round(100 * pe[q], 1), "airm_dist": dist["airm"][a, b], "euclid_dist": dist["euclid"][a, b],
                         "level_a": data.desc["level"][a], "level_b": data.desc["level"][b],
                         "largest_variance_ratios_b_over_a": "; ".join(f"{roots[t]} x{np.exp(ratio[t]):.2f}" for t in top),
                         "avg_corr_a": data.desc["avg_corr"][a], "avg_corr_b": data.desc["avg_corr"][b]})
    return pd.DataFrame(rows)


def main() -> None:
    out = mc.out_dir("m07_geometry_compare")
    plt = mc.setup_matplotlib()
    rows, close_rows, summary = [], [], {}
    for config in mc.CONFIGS:
        data = mc.load(config)
        for tr in TRANSFORMS:
            dist = {g: mc.distance(data, tr, g) for g in mc.GEOMETRIES}
            emb = compute_embeddings(config, tr)
            rows += embedding_rows(config, tr, data, emb, dist)
            close_rows += closeness(config, tr, data, dist)
            if tr == "raw":
                mp = moved_points(data, dist)
                mp.sort_values("overlap").head(40).to_csv(out / f"moved_points_{config}.csv", index=False, float_format="%.4g")
                summary[config] = {
                    "mean_overlap": float(mp.overlap.mean()), "share_with_no_common_neighbour": float((mp.overlap == 0).mean()),
                    "spearman_overlap_level": float(spearmanr(mp.overlap, mp.level_pct)[0]),
                    "spearman_overlap_abs_asset_z": float(spearmanr(mp.overlap, mp.its_relative_variance_z.abs())[0]),
                    "overlap_by_level_quintile": mp.groupby(pd.qcut(mp.level_pct, 5, labels=False)).overlap.mean().round(3).tolist(),
                    "overlap_by_asset_z_quintile": mp.groupby(pd.qcut(mp.its_relative_variance_z.abs(), 5, labels=False)).overlap.mean().round(3).tolist()}
                fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
                y = emb["phate2_knn_airm"]
                s = 9 if len(y) < 600 else 4 if len(y) < 2500 else 2
                sc = axes[0].scatter(y[:, 0], y[:, 1], c=mp.overlap, cmap="viridis", s=s, linewidths=0, vmin=0, vmax=1)
                axes[0].set_title("AIRM PHATE: share of 10 nearest neighbours\nshared with the Euclidean distance")
                fig.colorbar(sc, ax=axes[0], fraction=0.046)
                ye = emb["phate2_knn_euclid"]
                sc = axes[1].scatter(ye[:, 0], ye[:, 1], c=mp.overlap, cmap="viridis", s=s, linewidths=0, vmin=0, vmax=1)
                axes[1].set_title("Euclidean PHATE, same colours")
                fig.colorbar(sc, ax=axes[1], fraction=0.046)
                for ax in axes[:2]:
                    ax.set_xticks([]); ax.set_yticks([])
                q = mp.groupby(pd.qcut(mp.level_pct, 10, labels=False)).overlap.agg(["mean", "sem"])
                axes[2].errorbar(np.arange(1, 11), q["mean"], yerr=2 * q["sem"], marker="o", ms=3, lw=1, color="black")
                axes[2].set_xlabel("decile of the level (1 = quietest)")
                axes[2].set_ylabel("share of common 10 nearest neighbours")
                axes[2].set_ylim(0, None)
                fig.suptitle(f"{config}: where the affine-invariant and the Euclidean neighbourhoods disagree", fontsize=9)
                fig.tight_layout()
                fig.savefig(out / f"{config}_overlap.png")
                plt.close(fig)
                if config == "daily":
                    ex = pair_examples(data, dist)
                    ex.to_csv(out / "close_pair_examples_daily.csv", index=False, float_format="%.4g")
                    pd.set_option("display.width", 300)
                    print(ex.to_string(index=False))
        print(config, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "embeddings.csv", index=False, float_format="%.4f")
    cl = pd.DataFrame(close_rows)
    cl.to_csv(out / "closeness.csv", index=False, float_format="%.4f")
    mc.save_json(out / "summary.json", summary)
    pd.set_option("display.width", 320)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(cl.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(summary)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    q = cl[cl["transform"] == "raw"]
    pos = np.arange(len(mc.CONFIGS))
    for g, off in zip(mc.GEOMETRIES, (-0.27, 0, 0.27)):
        qq = q[q.closest_1pct_under == g].set_index("config").loc[list(mc.CONFIGS)]
        axes[0].bar(pos + off, qq.median_abs_level_diff / qq.median_abs_level_diff_all_pairs, 0.27, color=mc.GEO_COLOR[g], label=mc.GEO_LABEL[g])
        axes[1].bar(pos + off, qq.median_largest_asset_variance_ratio, 0.27, color=mc.GEO_COLOR[g])
        axes[2].bar(pos + off, qq.share_both_below_median_level, 0.27, color=mc.GEO_COLOR[g])
    axes[0].set_ylabel("level difference of the closest pairs\n/ level difference of all pairs")
    axes[1].set_ylabel("median largest single-asset\nvariance ratio within a close pair")
    axes[2].set_ylabel("share of close pairs with both\nmatrices below the median level")
    axes[2].axhline(0.25, color="gray", lw=0.6, ls=":")
    for ax in axes:
        ax.set_xticks(pos)
        ax.set_xticklabels(mc.CONFIGS)
    axes[0].legend(frameon=False)
    fig.suptitle("What each geometry calls close: the 1% closest pairs of raw matrices", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "closeness.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
