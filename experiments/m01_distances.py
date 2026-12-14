"""What each geometry measures: the distance matrices of the standard configurations under the affine-invariant,
log-Euclidean and Euclidean metrics, before any embedding.

Per configuration:
  A. dispersion around the Frechet mean and its exact split into level and shape, the part between slots of
     the day, and the part that is sampling noise of the realized matrix (Gaussian Wishart value, and for
     `daily` / `half` an empirical value from the odd-minute / even-minute split of each window);
  B. agreement of the three distances (Pearson, Spearman, shared 10 and 30 nearest neighbours) for the raw
     matrices and after each transform (deslot, unitdet, deslot_unitdet, corr);
  C. what each distance responds to: rank correlation with the difference in level, with the size of the
     larger matrix, with the time between the two windows; share of the squared Euclidean and log-Euclidean
     distance carried by each asset; shape distance to the nearest neighbours chosen by each geometry;
  D. (daily) the nearest days of selected days under each geometry.

    py -m experiments.m01_distances
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments import m_common as mc
from spdcov import airm
from spdcov import embed as em
from spdcov.data import load_panel
from spdcov.rcov import shrink_to_diagonal

KS = (10, 30)
EXAMPLE_DAYS = ("2025-04-07", "2025-07-30", "2026-01-29")


def pair_sample(n: int, size: int, rng: np.random.Generator):
    i = rng.integers(0, n, size)
    j = rng.integers(0, n, size)
    keep = i != j
    return i[keep], j[keep]


def dispersion(data: mc.Data, panel) -> dict:
    x, n, slot = data.x, data.n, data.series.slot
    m = airm.frechet_mean(x)
    total = float((airm.dist(m, x) ** 2).mean())
    lev = data.desc["level"]
    level_part = float(n * lev.var())
    u = em.unit_det(x)
    shape = float((airm.dist(airm.frechet_mean(u), u) ** 2).mean())
    deslot = em.remove_slot(x, slot)[0]
    within_slot = float((airm.dist(np.eye(n), deslot) ** 2).mean())
    resid = float((airm.dist(np.eye(n), em.unit_det(deslot)) ** 2).mean())
    lev_ds = em.level(deslot)
    out = {"total": total, "level": level_part, "shape": shape, "level_share": level_part / total,
           "within_slot": within_slot, "between_slot_share": 1 - within_slot / total,
           "within_slot_level": float(n * lev_ds.var()), "after_deslot_unitdet": resid,
           "after_deslot_unitdet_share": resid / total,
           "wishart_noise": em.wishart_dispersion(n, data.series.window, size=4000),
           "matched_wishart_nu": em.match_wishart_nu(n, total)}
    out["wishart_noise_share"] = out["wishart_noise"] / total
    # empirical sampling noise: the realized matrices from the odd and from the even minutes of one window
    # estimate the same covariance, so their squared distance is pure noise. It is compared with the same
    # quantity for two Gaussian (Wishart) half windows.
    if data.name in ("daily", "half"):
        w = data.series.window
        r = panel.ret[:, : (panel.ret.shape[1] // w) * w].reshape(-1, w, panel.ret.shape[2])
        odd = 2 * np.einsum("kti,ktj->kij", r[:, 0::2], r[:, 0::2])
        even = 2 * np.einsum("kti,ktj->kij", r[:, 1::2], r[:, 1::2])
        sh = 0.0 if data.name == "daily" else 0.05
        if sh:
            odd, even = shrink_to_diagonal(odd, sh), shrink_to_diagonal(even, sh)
        d2 = airm.dist(odd, even) ** 2
        g = np.random.default_rng(1)
        eye = np.eye(n)
        wa, wb = em.wishart_cloud(eye, w // 2, 4000, g, centre=False), em.wishart_cloud(eye, w // 2, 4000, g, centre=False)
        if sh:
            wa, wb = shrink_to_diagonal(wa, sh), shrink_to_diagonal(wb, sh)
        d2_gauss = float((airm.dist(wa, wb) ** 2).mean())
        # the split measures the noise of half windows; carry the ratio to the Gaussian value over to full windows
        out["split_half_d2"] = float(d2.mean())
        out["split_half_d2_gaussian"] = d2_gauss
        out["noise_ratio_to_gaussian"] = float(d2.mean() / d2_gauss)
        out["empirical_noise"] = out["wishart_noise"] * out["noise_ratio_to_gaussian"]
        out["empirical_noise_share"] = out["empirical_noise"] / total
        out["split_shrink"] = sh
    return out


def agreement(data: mc.Data, rng) -> tuple[list[dict], dict]:
    rows, raw = [], {}
    for tr in em.TRANSFORMS:
        d = {g: mc.distance(data, tr, g) for g in mc.GEOMETRIES}
        if tr == "raw":
            raw = d
        for a, b in (("airm", "logeuclid"), ("airm", "euclid"), ("logeuclid", "euclid")):
            row = {"config": data.name, "transform": tr, "a": a, "b": b, **em.dist_corr(d[a], d[b])}
            for k in KS:
                row[f"knn{k}_overlap"] = float(em.knn_overlap(d[a], d[b], k).mean())
                row[f"knn{k}_chance"] = k / (len(data.x) - 1)
            rows.append(row)
    return rows, raw


def drivers(data: mc.Data, raw: dict, rng) -> dict:
    """Rank correlation of each raw distance with simple properties of the pair."""
    i, j = pair_sample(len(data.x), 300_000, rng)
    lev, ltr = data.desc["level"], data.desc["log_trace"]
    props = {"abs_diff_level": np.abs(lev[i] - lev[j]), "max_log_trace": np.maximum(ltr[i], ltr[j]),
             "abs_diff_log_trace": np.abs(ltr[i] - ltr[j]), "time_apart": np.abs(i - j).astype(float)}
    out = {}
    for g, d in raw.items():
        out[g] = {k: float(spearmanr(d[i, j], v)[0]) for k, v in props.items()}
        if data.per_day > 1:
            same = data.series.slot[i] == data.series.slot[j]
            out[g]["median_same_slot_over_other_slot"] = float(np.median(d[i, j][same]) / np.median(d[i, j][~same]))
        cons = d[np.arange(len(d) - 1), np.arange(1, len(d))]
        out[g]["median_consecutive_over_random"] = float(np.median(cons) / np.median(d[i, j]))
    return out


def asset_shares(data: mc.Data) -> pd.DataFrame:
    """Share of the squared distance carried by each asset. For a metric that is a Frobenius norm of a matrix
    of coordinates Z (Z = S for Euclidean, Z = logm S for log-Euclidean), the sum over all pairs of
    ||Z_i - Z_j||^2 is 2 N^2 times the sum of the variances of the entries, so asset a carries
    sum_b Var(Z_ab) / sum_ab Var(Z_ab). The affine-invariant distance has no such split by asset."""
    x = data.x
    rows = {}
    for name, z in (("euclid", x), ("logeuclid", airm.logm(x))):
        v = z.var(0)
        rows[name] = v.sum(1) / v.sum()
        rows[name + "_diag_only"] = np.diag(v) / v.sum()
    rows["median_variance_ratio_to_smallest"] = np.median(np.diagonal(x, axis1=1, axis2=2), axis=0)
    rows["median_variance_ratio_to_smallest"] = rows["median_variance_ratio_to_smallest"] / rows["median_variance_ratio_to_smallest"].min()
    return pd.DataFrame(rows, index=data.series.roots)


def neighbour_quality(data: mc.Data, raw: dict) -> dict:
    """For the 10 nearest neighbours chosen by each geometry: how far they are in shape (AIRM distance of the
    unit-determinant matrices) and in level, relative to a random pair; and the AIRM / Euclidean overlap by
    quintile of the level."""
    d_shape = mc.distance(data, "unitdet", "airm")
    lev = data.desc["level"]
    iu = np.triu_indices(len(lev), 1)
    med_shape = float(np.median(d_shape[iu]))
    med_lev = float(np.median(np.abs(lev[:, None] - lev[None])[iu]))
    out = {}
    rows = np.arange(len(lev))[:, None]
    for g, d in raw.items():
        nn = em.knn_indices(d, 10)
        out[g] = {"shape_dist_of_10nn_over_random": float(np.median(d_shape[rows, nn]) / med_shape),
                  "level_diff_of_10nn_over_random": float(np.median(np.abs(lev[:, None] - lev[nn])) / med_lev)}
    ov = em.knn_overlap(raw["airm"], raw["euclid"], 10)
    q = np.quantile(lev, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(lev, q)
    out["airm_euclid_overlap_by_level_quintile"] = [float(ov[bins == b].mean()) for b in range(5)]
    out["airm_euclid_overlap_per_point"] = ov
    return out


def neighbour_examples(data: mc.Data, raw: dict) -> pd.DataFrame:
    lev = data.desc["level"]
    days = list(EXAMPLE_DAYS)
    typical = int(raw["airm"].sum(1).argmin())                 # the medoid day
    idx = [int(np.flatnonzero(data.date == np.datetime64(d))[0]) for d in days if (data.date == np.datetime64(d)).any()]
    idx.append(typical)
    rows = []
    rank_lev = lev.argsort().argsort() / (len(lev) - 1)
    for i in idx:
        for g, d in raw.items():
            nn = em.knn_indices(d, 5)[i]
            rows.append({"day": str(data.date[i]), "is_medoid": i == typical, "level_pct": round(100 * rank_lev[i]), "geometry": g,
                         "nearest_days": " ".join(str(data.date[j]) for j in nn),
                         "their_level_pct": " ".join(str(round(100 * rank_lev[j])) for j in nn)})
    return pd.DataFrame(rows)


def main() -> None:
    out = mc.out_dir("m01_distances")
    plt = mc.setup_matplotlib()
    rng = np.random.default_rng(mc.SEED)
    panel = load_panel()
    summary, agree_rows = {}, []
    fig_sc, ax_sc = plt.subplots(2, len(mc.CONFIGS), figsize=(3.1 * len(mc.CONFIGS), 5.6))
    fig_as, ax_as = plt.subplots(1, 2, figsize=(9, 3.0))
    for c, name in enumerate(mc.CONFIGS):
        data = mc.load(name)
        rows, raw = agreement(data, rng)
        agree_rows += rows
        nq = neighbour_quality(data, raw)
        overlap = nq.pop("airm_euclid_overlap_per_point")
        shares = asset_shares(data)
        shares.to_csv(out / f"asset_shares_{name}.csv", float_format="%.4f")
        summary[name] = {"n_matrices": len(data.x), "n_assets": data.n, "per_day": data.per_day, "window": data.series.window,
                         "dispersion": dispersion(data, panel), "drivers": drivers(data, raw, rng), "neighbours": nq,
                         "euclid_share_top3_assets": shares.euclid.sort_values(ascending=False).head(3).round(3).to_dict(),
                         "logeuclid_share_max_asset": float(shares.logeuclid.max()), "logeuclid_share_min_asset": float(shares.logeuclid.min())}
        print(name, {k: round(v, 3) for k, v in summary[name]["dispersion"].items()}, flush=True)
        print("  drivers", {g: {k: round(v, 2) for k, v in d.items()} for g, d in summary[name]["drivers"].items()})
        print("  neighbours", nq)
        print("  euclid top assets", summary[name]["euclid_share_top3_assets"])
        if name == "daily":
            ex = neighbour_examples(data, raw)
            ex.to_csv(out / "neighbour_examples_daily.csv", index=False)
            print(ex.to_string(index=False))
            order = np.argsort(overlap)[:20]
            pd.DataFrame({"date": data.date[order].astype(str), "airm_euclid_10nn_overlap": overlap[order],
                          "level_pct": (100 * data.desc["level"].argsort().argsort() / (len(overlap) - 1))[order].round()}
                         ).to_csv(out / "least_shared_neighbours_daily.csv", index=False)
        i, j = pair_sample(len(data.x), 150_000, rng)
        for r, g in enumerate(("euclid", "logeuclid")):
            ax = ax_sc[r, c]
            ax.hexbin(raw["airm"][i, j], raw[g][i, j], gridsize=60, bins="log", cmap="Greys", yscale="log" if g == "euclid" else "linear", mincnt=1)
            ax.set_xlabel("affine-invariant distance")
            ax.set_ylabel(f"{mc.GEO_LABEL[g]} distance" + (" (log scale)" if g == "euclid" else ""))
            rr = [q for q in rows if q["transform"] == "raw" and q["a"] == "airm" and q["b"] == g][0]
            ax.set_title(f"{name}: Spearman {rr['spearman']:.2f}, shared 10-NN {rr['knn10_overlap']:.2f}")
        if name in ("daily", "six35"):
            ax = ax_as[0 if name == "daily" else 1]
            pos = np.arange(len(shares))
            ax.bar(pos - 0.2, shares.euclid, 0.4, color=mc.GEO_COLOR["euclid"], label="Euclidean")
            ax.bar(pos + 0.2, shares.logeuclid, 0.4, color=mc.GEO_COLOR["logeuclid"], label="log-Euclidean")
            ax.axhline(1 / len(shares), color="gray", lw=0.6, ls=":")
            ax.set_xticks(pos)
            ax.set_xticklabels(shares.index, rotation=60)
            ax.set_ylabel("share of squared distance")
            ax.set_title(f"{name}: which assets a distance is made of")
            ax.legend(frameon=False)
    fig_sc.tight_layout()
    fig_sc.savefig(out / "distance_scatter.png")
    fig_as.tight_layout()
    fig_as.savefig(out / "asset_shares.png")
    agree = pd.DataFrame(agree_rows)
    agree.to_csv(out / "agreement.csv", index=False, float_format="%.4f")
    print(agree.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    mc.save_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
