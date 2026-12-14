"""Out-of-sample extension: an embedding fitted on the past and applied to new windows.

  diffusion map   Nystrom extension, psi(x) = (1/lambda) sum_y p(x, y) psi(y)   (DiffusionMap.extend)
  PHATE           kernel-weighted interpolation of the fitted coordinates       (embed.kernel_interpolate;
                  PHATE's own transform refuses precomputed distances, and does the same thing)
  classical MDS   Gower's formula                                               (ClassicalMDS.extend)

Check 1, consistency with re-embedding (standard folds: fit on the fold's training windows, extend to its 20
test days, compare with the embedding refitted on training + test windows after a similarity alignment on
the training windows). Errors are in units of the root-mean-square radius of the embedding:
  ext_err     extended test point against the re-embedded test point (median)
  train_move  how far the training points themselves move when the embedding is refitted (median)
  nn_err      the trivial extension, "put the new point on its nearest training neighbour" (median)
  knn_keep    share of the 10 nearest training neighbours of a test point (original distance) that are also its 10
              nearest training points in the extended embedding; knn_keep_in is the same figure for training points
Check 2, how long an embedding lasts: fit on the first 200 days only, extend to every later window, and
follow ext_err (against the embedding of the full sample) and the distance to the nearest training window as
a function of the time since the end of the training sample.

Uses the raw and the unit-determinant matrices (no fitted quantity in either, so no leakage; the slot removal
would need the training slot means, which spdcov.embed.slot_means(fit=) provides).

    py -m experiments.m08_out_of_sample
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments import m_common as mc
from experiments.m03_embeddings import KERNELS
from spdcov import embed as em
from spdcov.data import standard_folds

TRANSFORMS = ("raw", "unitdet")
GEOMS = ("airm", "euclid")
NC = 3
PHATE_FOLDS = (0, 6, 12)


def _rms_radius(y: np.ndarray) -> float:
    return float(np.sqrt(((y - y.mean(0)) ** 2).sum(1).mean()))


def _compare(y_train, y_ext, y_full_train, y_full_test, d_test_train) -> dict:
    """Align the refitted embedding to the training embedding on the training points, then measure."""
    f = em.procrustes_fit(y_train, y_full_train)
    ref_train, ref_test = f(y_full_train), f(y_full_test)
    scale = _rms_radius(y_train)
    nn = d_test_train.argmin(1)
    de = np.linalg.norm(y_ext[:, None] - y_train[None], axis=-1)
    k = 10
    keep = np.mean([len(np.intersect1d(np.argsort(de[i])[:k], np.argsort(d_test_train[i])[:k])) / k for i in range(len(y_ext))])
    return {"ext_err": float(np.median(np.linalg.norm(y_ext - ref_test, axis=1)) / scale),
            "ext_err_p90": float(np.quantile(np.linalg.norm(y_ext - ref_test, axis=1), 0.9) / scale),
            "train_move": float(np.median(np.linalg.norm(y_train - ref_train, axis=1)) / scale),
            "nn_err": float(np.median(np.linalg.norm(y_train[nn] - ref_test, axis=1)) / scale),
            "knn_keep": float(keep)}


def _knn_keep_in(d_train: np.ndarray, y_train: np.ndarray, k: int = 10, max_points: int = 400) -> float:
    idx = np.arange(len(d_train)) if len(d_train) <= max_points else np.random.default_rng(0).choice(len(d_train), max_points, replace=False)
    a = em.knn_indices(d_train, k)[idx]
    b = em.knn_indices(em.coords_dist(y_train), k)[idx]
    return float(np.mean([len(np.intersect1d(a[i], b[i])) / k for i in range(len(idx))]))


def _fold_job(config: str, tr: str, g: str, fi: int, train: np.ndarray, test: np.ndarray, d: np.ndarray, with_phate: bool) -> list[dict]:
    both = np.r_[train, test]
    d_tt = d[np.ix_(train, train)]
    d_new = d[np.ix_(test, train)]
    d_both = d[np.ix_(both, both)]
    nt = len(train)
    rows = []
    base = {"config": config, "transform": tr, "geometry": g, "fold": fi, "n_train": nt, "n_test": len(test)}
    for kn, kw in KERNELS.items():
        dm = em.diffusion_map(d_tt, NC, **kw)
        full = em.diffusion_map(d_both, NC, **kw)
        rows.append({**base, "method": f"dm_{kn}", **_compare(dm.coords, dm.extend(d_new), full.coords[:nt], full.coords[nt:], d_new),
                     "knn_keep_in": _knn_keep_in(d_tt, dm.coords)})
    mds = em.classical_mds(d_tt, NC)
    full = em.classical_mds(d_both, NC)
    rows.append({**base, "method": "mds", **_compare(mds.coords, mds.extend(d_new), full.coords[:nt], full.coords[nt:], d_new),
                 "knn_keep_in": _knn_keep_in(d_tt, mds.coords)})
    if with_phate:
        kw = KERNELS["knn"]
        y, _ = em.phate_embed(d_tt, 2, seed=mc.SEED, **kw)
        yf, _ = em.phate_embed(d_both, 2, seed=mc.SEED, **kw)
        ext = em.kernel_interpolate(d_new, d_tt, y, **kw)
        rows.append({**base, "method": "phate_knn", **_compare(y, ext, yf[:nt], yf[nt:], d_new), "knn_keep_in": _knn_keep_in(d_tt, y)})
    return rows


def horizon(config: str, tr: str, g: str, data: mc.Data, d: np.ndarray, train: np.ndarray) -> pd.DataFrame:
    """Fit on the first training block only, extend to all later windows, compare with the full-sample embedding."""
    later = np.arange(train.max() + 1, len(d))
    d_tt, d_new = d[np.ix_(train, train)], d[np.ix_(later, train)]
    nt = len(train)
    rows = []
    for method in ("dm_knn", "dm_gauss", "mds"):
        if method == "mds":
            fit, full = em.classical_mds(d_tt, NC), em.classical_mds(d, NC)
        else:
            kw = KERNELS[method.split("_")[1]]
            fit, full = em.diffusion_map(d_tt, NC, **kw), em.diffusion_map(d, NC, **kw)
        ext = fit.extend(d_new)
        f = em.procrustes_fit(fit.coords, full.coords[train])
        err = np.linalg.norm(ext - f(full.coords[later]), axis=1) / _rms_radius(fit.coords)
        # how much of the later windows' spread survives the extension (1 = same spread as in the full embedding)
        spread = _rms_radius(ext) / _rms_radius(f(full.coords[later]))
        days_ahead = data.series.day[later] - data.series.day[train.max()]
        near = d_new.min(1) / np.median(np.sort(d_tt, axis=1)[:, 1])     # nearest training window, in units of a typical 1-NN distance
        for lo, hi in ((1, 20), (21, 60), (61, 120), (121, 200), (201, 400)):
            m = (days_ahead >= lo) & (days_ahead <= hi)
            if m.any():
                rows.append({"config": config, "transform": tr, "geometry": g, "method": method, "days_ahead": f"{lo}-{hi}",
                             "ext_err": float(np.median(err[m])), "nearest_train_over_typical_1nn": float(np.median(near[m])),
                             "spread_ratio_all_later": float(spread), "n": int(m.sum())})
    return pd.DataFrame(rows)


def main() -> None:
    out = mc.out_dir("m08_out_of_sample")
    plt = mc.setup_matplotlib()
    rows, hz = [], []
    for config in mc.CONFIGS:
        data = mc.load(config)
        folds = standard_folds(data.series)
        for tr in TRANSFORMS:
            for g in GEOMS:
                d = mc.distance(data, tr, g)
                res = Parallel(n_jobs=mc.N_JOBS)(delayed(_fold_job)(config, tr, g, fi, f.train, f.test, d, fi in PHATE_FOLDS and config != "six35")
                                                 for fi, f in enumerate(folds))
                rows += [r for rr in res for r in rr]
                hz.append(horizon(config, tr, g, data, d, folds[0].train))
        print(config, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "folds.csv", index=False, float_format="%.4f")
    agg = df.groupby(["config", "transform", "geometry", "method"])[["ext_err", "ext_err_p90", "train_move", "nn_err", "knn_keep", "knn_keep_in"]].mean().reset_index()
    agg["n_folds"] = df.groupby(["config", "transform", "geometry", "method"]).size().to_numpy()
    agg.to_csv(out / "consistency.csv", index=False, float_format="%.4f")
    hz = pd.concat(hz)
    hz.to_csv(out / "horizon.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(agg.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(hz.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    q = agg[(agg["transform"] == "raw") & (agg.geometry == "airm")]
    methods = ["dm_knn", "dm_gauss", "mds", "phate_knn"]
    pos = np.arange(len(mc.CONFIGS))
    for i, m in enumerate(methods):
        qq = q[q.method == m].set_index("config").reindex(list(mc.CONFIGS))
        axes[0].bar(pos + 0.2 * (i - 1.5), qq.ext_err, 0.2, label=m.replace("_", " "))
        axes[0].plot(pos + 0.2 * (i - 1.5), qq.nn_err, "k_", ms=7)
        axes[0].plot(pos + 0.2 * (i - 1.5), qq.train_move, "kx", ms=4)
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels(mc.CONFIGS)
    axes[0].set_ylabel("median error of the extended test windows\n(units of the embedding's rms radius)")
    axes[0].set_title("AIRM, raw: extension against re-embedding\n(dash: nearest-neighbour extension, x: movement of training points)", fontsize=7.5)
    axes[0].legend(frameon=False, fontsize=6)
    order = ["1-20", "21-60", "61-120", "121-200", "201-400"]
    for g, ls in (("airm", "-"), ("euclid", "--")):
        for m, col in (("dm_knn", "tab:blue"), ("dm_gauss", "tab:orange"), ("mds", "tab:green")):
            qq = hz[(hz.config == "daily") & (hz["transform"] == "raw") & (hz.geometry == g) & (hz.method == m)].set_index("days_ahead").reindex(order)
            axes[1].plot(range(len(order)), qq.ext_err, ls, marker="o", ms=3, color=col, label=f"{m.replace('_', ' ')}, {mc.GEO_LABEL[g]}")
    axes[1].set_xticks(range(len(order)))
    axes[1].set_xticklabels(order)
    axes[1].set_xlabel("trading days after the end of the training sample")
    axes[1].set_ylabel("median extension error")
    axes[1].set_title("daily: an embedding fitted on the first 200 days, applied later", fontsize=7.5)
    axes[1].legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    fig.savefig(out / "out_of_sample.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
