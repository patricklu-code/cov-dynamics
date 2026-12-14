"""Regimes: clusters of the covariance matrices in each geometry, and the tests of whether they are real
clusters and whether they are regimes (persistent in time).

For each standard configuration, for the raw matrices and for the matrices with time of day and level removed
(deslot_unitdet; for Euclidean distances also the Euclidean-native removal), and for each geometry:

  clustering   k-medoids on the distance matrix (the reference method), k-means with the geometry's mean
               (Frechet k-means under the AIRM), average and Ward linkage, spectral (k-means on diffusion
               coordinates), k = 2..6. Stated criterion for k: the largest mean silhouette of k-medoids.
  cluster test silhouette of k-medoids against data with no cluster structure: (tg) a Gaussian in the tangent
               space at the Frechet mean with the data's covariance of tangent vectors; (tm) the same with a
               lognormal scale mixture whose tail matches the spread of the data's distances to the mean;
               (wi) a Wishart cloud around the Frechet mean with matched dispersion; (eg, Euclidean only) a
               Gaussian in the space of symmetric matrices. The null clouds are re-clustered the same way.
               Gap statistic from the same null draws.
  persistence  share of steps staying in the cluster, mean run length, mutual information of consecutive
               labels, against time-shuffled nulls ('all', 'days', 'within_slot'); the same statistics for
               labels cut from the level alone with the same cluster sizes.
  bootstrap    block bootstrap (20 days) intervals of regime shares and transition probabilities.
  stability    adjusted Rand index against re-clustering on block-resampled days (and the same for a null
               cloud), across window lengths (day-level labels), across methods and across geometries.
  content      cluster means of market descriptors and the share of their variance between clusters.

A calibration on synthetic data (one cloud, one heavy-tailed cloud, two clouds) is run first: it shows how
often each null rejects when there is no cluster.

    py -m experiments.m05_regimes           (--quick: 20 null draws, for a smoke test; --configs=daily,half)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score as ari

from experiments import m_common as mc
from experiments.m03_embeddings import compute_embeddings
from spdcov import airm
from spdcov import embed as em

KS = (2, 3, 4, 5, 6)
TRANSFORMS = ("raw", "deslot_unitdet")
QUICK = "--quick" in sys.argv
CONFIGS = mc.CONFIGS                                  # --configs=daily,half restricts the run (m_common)
N_NULL = {"tg": 20, "tm": 20, "wi": 10, "eg": 20} if QUICK else {"tg": 60, "tm": 100, "wi": 20, "eg": 100}
if "--fewer-nulls" in sys.argv:                       # used for the repeat on the tick-based series
    N_NULL = {"tg": 40, "tm": 60, "wi": 10, "eg": 60}
N_PERM = 200 if QUICK else 500
N_BOOT = 300 if QUICK else 2000
N_STAB = 20 if QUICK else 50
BLOCK_DAYS = 20
METHODS = ("kmedoids", "kmeans", "average", "ward", "spectral")
NULL_LABEL = {"tg": "tangent Gaussian", "tm": "heavy-tailed tangent mixture", "wi": "Wishart cloud", "eg": "Euclidean Gaussian"}


# ----------------------------------------------------------------------------------------------- null draws

def _cluster_stats(d: np.ndarray, seed: int, n_init: int = 4) -> tuple[list, list]:
    sil, cost = [], []
    for k in KS:
        lab, _, c = em.kmedoids(d, k, n_init=n_init, seed=seed)
        sil.append(em.silhouette(d, lab))
        cost.append(c)
    return sil, cost


def _null_worker(seed: int, kind: str, x: np.ndarray, mean: np.ndarray, param: float, geoms: tuple) -> dict:
    rng = np.random.default_rng(seed)
    if kind == "tg":
        s = em.tangent_gaussian_null(x, rng, mean=mean)
    elif kind == "tm":
        s = em.tangent_gaussian_null(x, rng, mean=mean, tau=param)
    elif kind == "wi":
        s = em.wishart_cloud(mean, param, len(x), rng)
    elif kind == "eg":
        s = em.euclid_gaussian_null(x, rng)
    else:
        raise ValueError(kind)
    return {g: _cluster_stats(em.distance_matrix(s, g, n_jobs=1), seed) for g in geoms}


def null_distributions(x: np.ndarray, geoms: tuple, kinds: tuple, seed: int) -> tuple[dict, dict]:
    """{kind: {geometry: {'sil': (B, len(KS)), 'cost': (B, len(KS))}}} and the fitted null parameters."""
    spd = "eg" not in kinds or len(kinds) > 1
    mean = airm.frechet_mean(x) if spd else None
    params = {}
    if spd:
        disp = float((airm.dist(mean, x) ** 2).mean())
        params = {"dispersion": disp, "tm": em.fit_mixture_tau(x, mean), "wi": em.match_wishart_nu(x.shape[-1], disp)}
    out = {}
    for kind in kinds:
        gs = ("euclid",) if kind == "eg" else geoms
        res = Parallel(n_jobs=mc.N_JOBS)(delayed(_null_worker)(seed + 1000 * i + j, kind, x, mean, params.get(kind, 0.0), gs)
                                         for i, j in [(kinds.index(kind), b) for b in range(N_NULL[kind])])
        out[kind] = {g: {"sil": np.array([r[g][0] for r in res]), "cost": np.array([r[g][1] for r in res])} for g in gs}
    return out, params


def null_summary(obs_sil: np.ndarray, obs_cost: np.ndarray, null: dict) -> dict:
    s, c = null["sil"], null["cost"]
    gap = np.log(c).mean(0) - np.log(obs_cost)
    se = np.log(c).std(0) * np.sqrt(1 + 1 / len(c))
    ok = [i for i in range(len(KS) - 1) if gap[i] >= gap[i + 1] - se[i + 1]]
    return {"null_mean": s.mean(0), "null_sd": s.std(0), "null_q95": np.quantile(s, 0.95, axis=0), "null_max": s.max(0),
            "p": (1 + (s >= obs_sil[None]).sum(0)) / (len(s) + 1), "z": (obs_sil - s.mean(0)) / s.std(0),
            "gap": gap, "gap_se": se, "gap_k": int(KS[ok[0]]) if ok else int(KS[-1]),
            "gap_k1_better": bool(gap[0] < 0)}   # a negative gap at k = 2: the null cloud clusters better than the data


# ------------------------------------------------------------------------------------------- per-fit pieces

def level_bins(lev: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Labels cut from the level alone, with the same cluster sizes as `labels` (clusters ordered by level)."""
    shares = np.bincount(labels, minlength=k) / len(labels)
    cuts = np.quantile(lev, np.cumsum(shares)[:-1])
    return np.searchsorted(cuts, lev, side="right")


def persistence_block(labels: np.ndarray, k: int, data: mc.Data, seed: int) -> dict:
    hows = ("all",) if data.per_day == 1 else ("all", "days", "within_slot")
    return {how: em.permutation_persistence(labels, k, data.series.day, data.series.slot, how, N_PERM, seed) for how in hows}


def resample_stability(d: np.ndarray, labels: np.ndarray, k: int, day: np.ndarray, seed: int) -> dict:
    """Re-cluster on block-resampled days, extend to every point by nearest medoid, compare with `labels`."""
    rng = np.random.default_rng(seed)
    n_days = int(day.max()) + 1
    a_all, a_oob = [], []
    for b in range(N_STAB):
        days = np.unique(em.block_bootstrap_days(n_days, BLOCK_DAYS, 1, rng)[0])
        inb = np.isin(day, days)
        idx = np.flatnonzero(inb)
        _, med, _ = em.kmedoids(d[np.ix_(idx, idx)], k, n_init=4, seed=seed + b)
        full = d[:, idx[med]].argmin(1)
        a_all.append(ari(labels, full))
        a_oob.append(ari(labels[~inb], full[~inb]))
    return {"ari_mean": float(np.mean(a_all)), "ari_q05": float(np.quantile(a_all, 0.05)), "ari_q95": float(np.quantile(a_all, 0.95)),
            "ari_out_of_bag_mean": float(np.mean(a_oob))}


def content_table(labels: np.ndarray, k: int, data: mc.Data) -> pd.DataFrame:
    """Cluster means of the market descriptors (of the raw matrices), in units of their standard deviation
    from the overall mean, and eta^2 = share of the descriptor's variance that lies between clusters."""
    d = dict(data.desc)
    for key in [q for q in d if q.startswith("logvar_")]:
        d["rel_" + key] = d.pop(key) - d["mean_log_var"]
    d["calendar_time"] = data.t_frac
    d["slot"] = data.series.slot.astype(float)
    rows = {}
    for name, v in d.items():
        if v.std() == 0:
            continue
        means = np.array([v[labels == c].mean() for c in range(k)])
        sizes = np.bincount(labels, minlength=k)
        eta = float((sizes * (means - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum())
        rows[name] = {**{f"mean_{c}": means[c] for c in range(k)}, **{f"z_{c}": (means[c] - v.mean()) / v.std() for c in range(k)}, "eta2": eta}
    return pd.DataFrame(rows).T.sort_values("eta2", ascending=False)


def day_labels(labels: np.ndarray, per_day: int, k: int) -> np.ndarray:
    grid = labels.reshape(-1, per_day)
    counts = np.stack([(grid == c).sum(1) for c in range(k)], 1)
    return counts.argmax(1)


# ----------------------------------------------------------------------------------------------- calibration

def _calib_one(seed: int, case: str) -> dict:
    rng = np.random.default_rng(seed)
    n, size = 6, 300
    if case == "one cloud":                  # Wishart noise times a lognormal level: unimodal, anisotropic
        x = em.wishart_cloud(np.eye(n), 40, size, rng) * np.exp(0.5 * rng.standard_normal(size))[:, None, None]
    elif case == "one heavy-tailed cloud":   # the same with 5% of the points far out in level and shape
        x = em.wishart_cloud(np.eye(n), 40, size, rng) * np.exp(0.5 * rng.standard_normal(size))[:, None, None]
        out = rng.uniform(size=size) < 0.05
        x[out] = em.wishart_cloud(np.eye(n), 8, int(out.sum()), rng) * np.exp(1.5 + 0.5 * rng.standard_normal(int(out.sum())))[:, None, None]
    elif case == "slow drift":               # one cloud whose centre moves steadily along a geodesic: no clusters
        t = np.linspace(-1, 1, size)
        g = np.exp(0.6 * t[:, None] * np.linspace(-1, 1, n)[None])
        x = em.wishart_cloud(np.eye(n), 40, size, rng) * (g[:, :, None] * g[:, None, :])
    else:                                    # two clouds that differ in shape
        g = np.diag(np.exp(1.2 * np.linspace(-0.5, 0.5, n)))
        x = np.concatenate([em.wishart_cloud(np.eye(n), 40, size // 2, rng), em.wishart_cloud(g, 40, size // 2, rng)])
    mean = airm.frechet_mean(x)
    d = em.distance_matrix(x, "airm", 1)
    obs = np.array(_cluster_stats(d, seed)[0])
    tau = em.fit_mixture_tau(x, mean)
    nu = em.match_wishart_nu(n, float((airm.dist(mean, x) ** 2).mean()))
    res = {}
    for kind, param in (("tg", 0.0), ("tm", tau), ("wi", nu)):
        null = np.array([_null_worker(seed * 100 + b, kind, x, mean, param, ("airm",))["airm"][0] for b in range(39)])
        res[kind] = (1 + (null >= obs[None]).sum(0)) / 40
    return res


def calibrate(n_rep: int) -> pd.DataFrame:
    rows = []
    for case in ("one cloud", "one heavy-tailed cloud", "slow drift", "two clouds"):
        res = Parallel(n_jobs=mc.N_JOBS)(delayed(_calib_one)(1000 + i, case) for i in range(n_rep))
        for kind in ("tg", "tm", "wi"):
            p = np.array([r[kind] for r in res])
            rows.append({"case": case, "null": NULL_LABEL[kind], **{f"reject_5pct_k{k}": float((p[:, i] <= 0.05).mean()) for i, k in enumerate(KS)},
                         "reject_any_k": float((p.min(1) <= 0.05).mean()), "n_rep": n_rep})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------- figures

def silhouette_figure(plt, config: str, res: dict, path) -> None:
    trs = list(res)
    fig, axes = plt.subplots(len(trs), 3, figsize=(9.5, 2.6 * len(trs)), squeeze=False)
    for r, tr in enumerate(trs):
        for c, g in enumerate(mc.GEOMETRIES):
            ax = axes[r, c]
            if g not in res[tr]:
                ax.axis("off")
                continue
            q = res[tr][g]
            ax.plot(KS, q["silhouette"]["kmedoids"], "o-", color="black", lw=1.2, ms=4, label="data (k-medoids)", zorder=5)
            for kind, col in (("tg", "tab:blue"), ("tm", "tab:orange"), ("wi", "tab:green"), ("eg", "tab:purple")):
                if kind in q["null"]:
                    nn = q["null"][kind]
                    ax.fill_between(KS, nn["null_mean"], nn["null_q95"], color=col, alpha=0.25, lw=0)
                    ax.plot(KS, nn["null_mean"], color=col, lw=0.9, label=f"null: {NULL_LABEL[kind]} (mean to 95%)")
            ax.set_title(f"{mc.GEO_LABEL[g]}, {tr}")
            ax.set_xticks(KS)
            if r == len(trs) - 1:
                ax.set_xlabel("number of clusters k")
            if c == 0:
                ax.set_ylabel("mean silhouette")
    axes[0, 0].legend(frameon=False, fontsize=5.5)
    fig.suptitle(f"{config}: silhouette of the clusters against clouds with no cluster structure", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def timeline_figure(plt, config: str, data: mc.Data, labels: dict, path, k_note: str) -> None:
    """One ribbon per (transform, geometry): the label of every window in time order (rows = slots of the day)."""
    from matplotlib.colors import ListedColormap
    keys = list(labels)
    fig, axes = plt.subplots(len(keys), 1, figsize=(10, 0.62 * len(keys) + 0.9), sharex=True)
    cmap = ListedColormap(plt.get_cmap("tab10").colors[:6])
    dates = data.series.dates.astype("datetime64[D]")
    ticks = [i for i in range(len(dates)) if i == 0 or str(dates[i])[:7] != str(dates[i - 1])[:7]][::3]
    for ax, key in zip(np.atleast_1d(axes), keys):
        grid = labels[key].reshape(-1, data.per_day).T
        ax.imshow(grid, aspect="auto", cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
        ax.set_yticks([])
        ax.set_ylabel(key, rotation=0, ha="right", va="center", fontsize=6.5)
        for day in mc.EVENTS:
            i = np.flatnonzero(dates == np.datetime64(day))
            if len(i):
                ax.axvline(i[0], color="black", lw=0.4, alpha=0.6)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(dates[i])[:7] for i in ticks], fontsize=6.5)
    fig.suptitle(f"{config}: cluster of every window over time ({k_note}; clusters numbered by increasing level; lines = event days)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def embedding_figure(plt, config: str, data: mc.Data, labels: dict, path) -> None:
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(plt.get_cmap("tab10").colors[:6])
    fig, axes = plt.subplots(len(TRANSFORMS), 3, figsize=(9.5, 3.0 * len(TRANSFORMS)), squeeze=False)
    s = 9 if len(data.x) < 600 else 4 if len(data.x) < 2500 else 2
    for r, tr in enumerate(TRANSFORMS):
        emb = compute_embeddings(config, tr)
        for c, g in enumerate(mc.GEOMETRIES):
            ax = axes[r, c]
            y = emb[f"phate2_knn_{g}"]
            lab = labels[(tr, g)]
            ax.scatter(y[:, 0], y[:, 1], c=lab, cmap=cmap, vmin=-0.5, vmax=5.5, s=s, linewidths=0, alpha=0.85)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{mc.GEO_LABEL[g]}, {tr}, k = {lab.max() + 1}")
    fig.suptitle(f"{config}: k-medoids clusters shown in the PHATE plane of the same distance matrix", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def content_figure(plt, config: str, tables: dict, path) -> None:
    keys = list(tables)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.9 * len(keys), 5.2), squeeze=False, constrained_layout=True)
    for ax, key in zip(axes[0], keys):
        t = tables[key].head(18)
        z = t[[c for c in t.columns if c.startswith("z_")]].to_numpy(float)
        im = ax.imshow(z, cmap="coolwarm", vmin=-2, vmax=2, aspect="auto")
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels([f"{n}  ({e:.2f})" for n, e in zip(t.index, t.eta2)], fontsize=6)
        ax.set_xticks(range(z.shape[1]))
        ax.set_xticklabels([f"cluster {c}" for c in range(z.shape[1])], fontsize=6.5)
        ax.set_title(key, fontsize=8)
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.02, label="cluster mean (standard deviations from overall mean)")
    fig.suptitle(f"{config}: what distinguishes the clusters (descriptor, share of its variance between clusters)", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def redraw_content(plt, out) -> None:
    """Redraw the content figures from the saved tables (py -m experiments.m05_regimes --content-figures-only)."""
    tab = pd.read_csv(out / "summary_table.csv")
    for config in CONFIGS:
        tables = {}
        for _, r in tab[tab.config == config].iterrows():
            if r.geometry in ("airm", "euclid"):
                tables[f"{mc.GEO_LABEL[r.geometry]}, {r['transform']}, k = {r.k}"] = pd.read_csv(
                    out / f"content_{config}_{r['transform']}_{r.geometry}_k{r.k}.csv", index_col=0)
        content_figure(plt, config, tables, out / f"{config}_content.png")


# ------------------------------------------------------------------------------------------------------ main

def analyse(config: str, plt, out) -> dict:
    data = mc.load(config)
    lev_raw = data.desc["level"]
    res, chosen_labels, all_labels, tables = {}, {}, {}, {}
    for tr in TRANSFORMS + ("euclid_native",):
        geoms = ("euclid",) if tr == "euclid_native" else mc.GEOMETRIES
        x = data.matrices(tr)
        t0 = time.time()
        kinds = ("eg",) if tr == "euclid_native" else ("tg", "tm", "wi", "eg")
        nulls, params = null_distributions(x, geoms, kinds, mc.SEED)
        print(f"  {config} {tr}: null draws {time.time() - t0:.0f}s, params { {k: round(v, 3) for k, v in params.items()} }", flush=True)
        # the level used to order clusters and for the level-only benchmark: the raw level for raw matrices,
        # the within-slot level otherwise (so that the benchmark is not just the time of day)
        lev = lev_raw if tr == "raw" else em.level(em.remove_slot(data.x, data.series.slot)[0])
        res[tr] = {"null_params": params}
        for g in geoms:
            t1 = time.time()
            d = mc.distance(data, tr, g)
            dm = em.diffusion_map(d, max(KS), knn=10, decay=40.0)
            fit = {m: {} for m in METHODS}
            sil = {m: [] for m in METHODS}
            cost = []
            for k in KS:
                lab, med, c = em.kmedoids(d, k, n_init=8, seed=mc.SEED)
                order = np.argsort([lev_raw[lab == j].mean() for j in range(k)])
                fit["kmedoids"][k] = em.relabel_by(lab, lev_raw)
                fit.setdefault("medoids", {})[k] = med[order]
                cost.append(c)
                for m in METHODS[1:]:
                    if m == "kmeans" and tr == "euclid_native":
                        from sklearn.cluster import KMeans
                        raw_lab = KMeans(k, n_init=4, random_state=0).fit(airm.vech(x)).labels_
                    elif m == "kmeans":
                        raw_lab = em.geo_kmeans(x, k, g, n_init=2, max_iter=30, seed=mc.SEED, d=d, tol=1e-6)[0]
                    else:
                        raw_lab = em.cluster(d, k, m, coords=dm.coords, seed=mc.SEED)
                    fit[m][k] = em.relabel_by(raw_lab, lev_raw)
                for m in METHODS:
                    sil[m].append(em.silhouette(d, fit[m][k]))
            sil = {m: np.array(v) for m, v in sil.items()}
            t_cluster = time.time() - t1
            k_best = int(KS[int(np.argmax(sil["kmedoids"]))])
            q = {"silhouette": sil, "cost": np.array(cost), "k_best": k_best,
                 "sizes": {m: {k: np.bincount(fit[m][k], minlength=k) for k in KS} for m in METHODS},
                 "method_ari_vs_kmedoids": {m: {k: ari(fit["kmedoids"][k], fit[m][k]) for k in KS} for m in METHODS[1:]},
                 "null": {kind: null_summary(sil["kmedoids"], np.array(cost), nulls[kind][g]) for kind in nulls if g in nulls[kind]},
                 "dm_evals": dm.evals, "persistence": {}, "level_benchmark": {}, "medoid_dates": {}}
            for k in KS:
                lab = fit["kmedoids"][k]
                q["persistence"][k] = persistence_block(lab, k, data, mc.SEED)
                lb = level_bins(lev, lab, k)
                q["level_benchmark"][k] = {"ari_with_clusters": ari(lab, lb), **em.persistence_stats(lb, k)}
                q["medoid_dates"][k] = [str(data.date[i]) for i in fit["medoids"][k]]
                all_labels[(tr, g, k)] = lab
            lab = fit["kmedoids"][k_best]
            q["bootstrap"] = em.bootstrap_regime_stats(lab, k_best, data.per_day, BLOCK_DAYS, N_BOOT, mc.SEED)
            q["stability"] = {k: resample_stability(d, fit["kmedoids"][k], k, data.series.day, mc.SEED) for k in sorted({2, 3, k_best})}
            if tr != "euclid_native":
                # the same resampling on one cloud without clusters, as the reference for the stability figure
                s0 = em.tangent_gaussian_null(x, np.random.default_rng(mc.SEED), tau=params["tm"])
                d0 = em.distance_matrix(s0, g, n_jobs=mc.N_JOBS)
                q["stability_null"] = {k: resample_stability(d0, em.kmedoids(d0, k, seed=mc.SEED)[0], k, data.series.day, mc.SEED)
                                       for k in sorted({2, 3, k_best})}
            tab = content_table(lab, k_best, data)
            tab.to_csv(out / f"content_{config}_{tr}_{g}_k{k_best}.csv", float_format="%.4f")
            if k_best != 3:
                content_table(fit["kmedoids"][3], 3, data).to_csv(out / f"content_{config}_{tr}_{g}_k3.csv", float_format="%.4f")
            q["content_top"] = {n: {"eta2": float(tab.eta2[n]), "z": [float(tab[f"z_{c}"][n]) for c in range(k_best)]} for n in tab.index[:8]}
            q["content_level_eta2"] = float(tab.eta2["level"])
            q["content_time_eta2"] = float(tab.eta2["calendar_time"])
            res[tr][g] = q
            chosen_labels[(tr, g)] = lab
            if g in ("airm", "euclid"):
                tables[f"{mc.GEO_LABEL[g]}, {tr}, k = {k_best}"] = tab
            print(f"    {g}: k_best {k_best}, sil {np.round(sil['kmedoids'], 3)}, p(tg) {np.round(q['null']['tg']['p'], 3) if 'tg' in q['null'] else ''} "
                  f"p(tm) {np.round(q['null']['tm']['p'], 3) if 'tm' in q['null'] else ''}, stay {q['persistence'][k_best]['all']['stay']['obs']:.3f} "
                  f"(null {q['persistence'][k_best]['all']['stay']['null_mean']:.3f}), eta2 level {q['content_level_eta2']:.2f} time {q['content_time_eta2']:.2f}, "
                  f"sizes {q['sizes']['kmedoids'][k_best].tolist()} [{t_cluster:.0f}s clustering, {time.time() - t1:.0f}s total]", flush=True)
        # agreement between the geometries
        if tr != "euclid_native":
            res[tr]["geometry_agreement"] = {}
            for k in KS:
                la = {g: all_labels[(tr, g, k)] for g in mc.GEOMETRIES}
                res[tr]["geometry_agreement"][k] = {
                    "ari_airm_logeuclid": ari(la["airm"], la["logeuclid"]), "ari_airm_euclid": ari(la["airm"], la["euclid"]),
                    "ari_logeuclid_euclid": ari(la["logeuclid"], la["euclid"]),
                    "contingency_airm_rows_euclid_cols": pd.crosstab(la["airm"], la["euclid"]).to_numpy(),
                    "contingency_airm_rows_logeuclid_cols": pd.crosstab(la["airm"], la["logeuclid"]).to_numpy()}
    res["raw_vs_removed_ari"] = {g: {k: ari(all_labels[("raw", g, k)], all_labels[("deslot_unitdet", g, k)]) for k in KS} for g in mc.GEOMETRIES}
    res["euclid_native_vs_airm_removed_ari"] = {k: ari(all_labels[("euclid_native", "euclid", k)], all_labels[("deslot_unitdet", "airm", k)]) for k in KS}

    silhouette_figure(plt, config, {tr: res[tr] for tr in TRANSFORMS + ("euclid_native",)}, out / f"{config}_silhouette.png")
    ribbons = {f"{mc.GEO_LABEL[g]}\n{tr}, k={lab.max() + 1}": lab for (tr, g), lab in chosen_labels.items()}
    timeline_figure(plt, config, data, ribbons, out / f"{config}_timeline_kbest.png", "k chosen by silhouette")
    ribbons3 = {f"{mc.GEO_LABEL[g]}\n{tr}": all_labels[(tr, g, 3)] for (tr, g) in chosen_labels}
    timeline_figure(plt, config, data, ribbons3, out / f"{config}_timeline_k3.png", "k = 3")
    embedding_figure(plt, config, data, chosen_labels, out / f"{config}_clusters_in_phate.png")
    content_figure(plt, config, tables, out / f"{config}_content.png")
    np.savez_compressed(out / f"labels_{config}.npz", **{f"{tr}_{g}_k{k}": v for (tr, g, k), v in all_labels.items()})
    res["_day_labels"] = {f"{tr}|{g}|{k}": day_labels(v, data.per_day, k) for (tr, g, k), v in all_labels.items()}
    return res


def main() -> None:
    out = mc.out_dir("m05_regimes")
    plt = mc.setup_matplotlib()
    if "--content-figures-only" in sys.argv:
        redraw_content(plt, out)
        return
    t0 = time.time()
    if "--no-calibration" not in sys.argv:
        cal = calibrate(8 if QUICK else 60)
        cal.to_csv(out / "calibration.csv", index=False, float_format="%.3f")
        print(cal.to_string(index=False), f"\ncalibration {time.time() - t0:.0f}s", flush=True)
    results = {}
    for config in CONFIGS:
        t0 = time.time()
        results[config] = analyse(config, plt, out)
        print(f"{config}: {time.time() - t0:.0f}s", flush=True)
    # stability across window lengths: day-level labels (the most frequent label of the day's windows)
    cross = []
    dl = {c: results[c].pop("_day_labels") for c in results}
    for key in dl[CONFIGS[0]]:
        tr, g, k = key.split("|")
        for a in range(len(CONFIGS)):
            for b in range(a + 1, len(CONFIGS)):
                ca, cb = CONFIGS[a], CONFIGS[b]
                cross.append({"transform": tr, "geometry": g, "k": int(k), "a": ca, "b": cb, "ari_day_labels": ari(dl[ca][key], dl[cb][key])})
    cross = pd.DataFrame(cross)
    cross.to_csv(out / "window_length_stability.csv", index=False, float_format="%.4f")
    if len(cross):
        print(cross[cross.k.isin([2, 3])].pivot_table(index=["transform", "geometry", "k"], columns=["a", "b"], values="ari_day_labels").round(2).to_string())
    mc.save_json(out / "results.json", results)

    rows = []
    for config, r in results.items():
        for tr in TRANSFORMS + ("euclid_native",):
            for g in mc.GEOMETRIES:
                if g not in r[tr]:
                    continue
                q = r[tr][g]
                k = q["k_best"]
                i = KS.index(k)
                p = q["persistence"][k]
                row = {"config": config, "transform": tr, "geometry": g, "k": k, "smallest_cluster": int(q["sizes"]["kmedoids"][k].min()),
                       "silhouette": q["silhouette"]["kmedoids"][i]}
                for kind in ("tg", "tm", "wi", "eg"):
                    if kind in q["null"]:
                        row[f"null_{kind}_mean"] = q["null"][kind]["null_mean"][i]
                        row[f"p_{kind}"] = q["null"][kind]["p"][i]
                row.update({"gap_k_tm": q["null"].get("tm", q["null"].get("eg"))["gap_k"], "stay": p["all"]["stay"]["obs"],
                            "stay_null": p["all"]["stay"]["null_mean"], "p_all": p["all"]["stay"]["p"],
                            "p_days": p["days"]["stay"]["p"] if "days" in p else np.nan,
                            "p_within_slot": p["within_slot"]["stay"]["p"] if "within_slot" in p else np.nan,
                            "mean_run": p["all"]["mean_run"]["obs"], "stay_level_bins": q["level_benchmark"][k]["stay"],
                            "ari_level_bins": q["level_benchmark"][k]["ari_with_clusters"],
                            "ari_resample": q["stability"][k]["ari_mean"],
                            "ari_resample_null": q["stability_null"][k]["ari_mean"] if "stability_null" in q else np.nan,
                            "eta2_level": q["content_level_eta2"], "eta2_time": q["content_time_eta2"]})
                rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "summary_table.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 300)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
