"""Embeddings of the covariance trajectory: diffusion maps, PHATE and classical MDS from the affine-invariant,
log-Euclidean and Euclidean distance matrices of the four standard configurations (raw matrices; the removal
of time of day and level is m04).

Two kernels are run throughout, because they answer different questions and give different pictures:
  'knn'    alpha-decay kernel with decay 40 and bandwidth = distance to the 10th neighbour (PHATE's kernel with
           10 instead of 5 neighbours; close to a 10-nearest-neighbour graph): local structure;
  'gauss'  decay 2 (a locally scaled Gaussian, 10th neighbour): every point is weakly linked to many others,
           so the leading coordinates follow the largest-scale direction of the cloud.

Outputs (results/m_embedding/m03_embeddings/):
  coords/<config>_<transform>.npz   all coordinates (reused by m04 ... m09)
  drivers.csv        for the first three coordinates of each embedding: R^2 on level, slot, calendar time, ...
  spectra.csv/png    diffusion eigenvalues and MDS eigenvalue shares
  <config>_<method>.png             3 geometries x 5 colourings (date, slot, level, average correlation,
                                    share of the first eigenvector), event days circled in the first column
  <config>_3d_<colouring>.png       3-D views
  <config>_paths.png                the time path through selected periods

    py -m experiments.m03_embeddings            (add --figures-only to redraw from the saved coordinates)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments import m_common as mc
from spdcov import embed as em

KERNELS = {"knn": dict(knn=10, decay=40.0), "gauss": dict(knn=10, decay=2.0)}
N_DM = 10
PERIODS = {   # label -> (first day, last day); chosen from the days found by m02_events
    "tariff shock, 24 Mar - 30 Apr 2025": ("2025-03-24", "2025-04-30"),
    "copper tariff, 1 Jul - 8 Aug 2025": ("2025-07-01", "2025-08-08"),
    "metals, 20 Jan - 20 Feb 2026": ("2026-01-20", "2026-02-20"),
    "quiet, 18 Aug - 19 Sep 2025": ("2025-08-18", "2025-09-19"),
}


def coords_path(config: str, transform: str):
    return mc.out_dir("m03_embeddings") / "coords" / f"{config}_{transform}.npz"


def _phate(d, n_components, kernel, seed):
    t0 = time.time()
    y, op = em.phate_embed(d, n_components=n_components, seed=seed, **KERNELS[kernel])
    return y, int(op.optimal_t), time.time() - t0


def compute_embeddings(config: str, transform: str = "raw", force: bool = False, n_jobs: int = mc.N_JOBS) -> dict:
    """All embeddings of one configuration under one transform; cached as an npz of plain arrays with keys
    '<what>_<kernel>_<geometry>' (dm, dmevals, phate2, phate3, phate_t) and 'mds_<geometry>', 'mdsexpl_<geometry>'."""
    path = coords_path(config, transform)
    if path.exists() and not force:
        return dict(np.load(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    data = mc.load(config)
    dist = {g: mc.distance(data, transform, g) for g in mc.GEOMETRIES}
    out = {}
    for g, d in dist.items():
        for kn, kw in KERNELS.items():
            dm = em.diffusion_map(d, N_DM, **kw)
            out[f"dm_{kn}_{g}"], out[f"dmevals_{kn}_{g}"] = dm.coords, dm.evals
        mds = em.classical_mds(d, 3)
        out[f"mds_{g}"] = mds.coords
        out[f"mdsexpl_{g}"] = np.r_[mds.explained, mds.all_evals[mds.all_evals < 0].sum() / mds.all_evals[mds.all_evals > 0].sum()]
    jobs = [(g, kn, nc) for g in dist for kn in KERNELS for nc in (2, 3)]
    res = Parallel(n_jobs=n_jobs)(delayed(_phate)(dist[g], nc, kn, mc.SEED) for g, kn, nc in jobs)
    for (g, kn, nc), (y, t, el) in zip(jobs, res):
        out[f"phate{nc}_{kn}_{g}"] = y
        out[f"phatet{nc}_{kn}_{g}"] = np.array(t)
        print(f"  phate {config} {transform} {g} {kn} {nc}d: t={t}, {el:.0f}s", flush=True)
    np.savez_compressed(path, **out)
    return out


def r2(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """R^2 of the least-squares regression of each column of y on the columns of x (with intercept)."""
    x = np.c_[np.ones(len(x)), x]
    res = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return 1 - res.var(0) / y.var(0)


def driver_design(data: mc.Data) -> dict[str, np.ndarray]:
    t = data.t_frac
    time_basis = np.c_[t, t ** 2, t ** 3]
    slot = np.eye(data.per_day)[data.series.slot][:, 1:]
    lev = data.desc["level"][:, None]
    des = {"level": lev, "time": time_basis, "avg_corr": data.desc["avg_corr"][:, None], "eig1_share": data.desc["eig1_share"][:, None],
           "level+time": np.c_[lev, time_basis]}
    if data.per_day > 1:
        des["slot"] = slot
        des["level+slot+time"] = np.c_[lev, slot, time_basis]
    return des


def drivers_table(config: str, transform: str, emb: dict, data: mc.Data) -> list[dict]:
    des = driver_design(data)
    rows = []
    for key, y in emb.items():
        parts = key.split("_")
        if parts[0] not in ("dm", "phate2", "phate3", "mds"):
            continue
        y3 = y[:, :3]
        w = y3.var(0) / y3.var(0).sum()
        row = {"config": config, "transform": transform, "method": parts[0], "kernel": parts[1] if len(parts) == 3 else "", "geometry": parts[-1]}
        for name, x in des.items():
            rr = r2(y3, x)
            row[f"r2_{name}_c1"] = rr[0]
            row[f"r2_{name}_first3"] = float((w * rr).sum())    # share of the variance of the first 3 coordinates
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ figures

def grid_figure(plt, emb_key: str, emb: dict, data: mc.Data, title: str, path):
    cols = [c for c in mc.COLOURINGS if not (c == "slot" and data.per_day == 1)]
    fig, axes = plt.subplots(3, len(cols), figsize=(2.9 * len(cols), 7.4))
    s = 9 if len(data.x) < 600 else 4 if len(data.x) < 2500 else 2
    for r, g in enumerate(mc.GEOMETRIES):
        y = emb[emb_key.format(g=g)]
        for c, col in enumerate(cols):
            ax = axes[r, c]
            mc.scatter(ax, y, data, col, s=s)
            if c == 0:
                ax.set_ylabel(mc.GEO_LABEL[g], fontsize=9)
                mc.mark_events(ax, y, data)
            if r == 0:
                ax.set_title(mc.COLOURINGS[col][2])
    fig.suptitle(title, fontsize=10, y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_3d(plt, emb: dict, data: mc.Data, colouring: str, path):
    methods = [("dm_knn_{g}", "diffusion map, kNN kernel"), ("dm_gauss_{g}", "diffusion map, Gaussian kernel"),
               ("phate3_knn_{g}", "PHATE 3-D"), ("mds_{g}", "classical MDS")]
    fig = plt.figure(figsize=(3.3 * len(methods), 8.6))
    v = mc.colour_values(data, colouring)
    _, cmap, label = mc.COLOURINGS[colouring]
    lo, hi = (0, 1) if colouring == "date" else np.percentile(v, [2, 98])
    s = 7 if len(data.x) < 600 else 3 if len(data.x) < 2500 else 1.5
    for r, g in enumerate(mc.GEOMETRIES):
        for c, (key, name) in enumerate(methods):
            ax = fig.add_subplot(3, len(methods), r * len(methods) + c + 1, projection="3d")
            y = emb[key.format(g=g)][:, :3]
            sc = ax.scatter(y[:, 0], y[:, 1], y[:, 2], c=v, cmap=cmap, vmin=lo, vmax=hi, s=s, linewidths=0, alpha=0.8)
            ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
            ax.view_init(elev=22, azim=-58)
            ax.set_title(f"{mc.GEO_LABEL[g]}: {name}", fontsize=7.5)
    cb = fig.colorbar(sc, ax=fig.axes, fraction=0.015, pad=0.02)
    cb.set_label(label)
    if colouring == "date":
        mc.date_ticks(cb, data)
    fig.savefig(path)
    plt.close(fig)


def paths_figure(plt, emb: dict, data: mc.Data, path, key: str = "phate2_knn_{g}", title: str = ""):
    geos = ("airm", "euclid")
    fig, axes = plt.subplots(len(geos), len(PERIODS), figsize=(3.2 * len(PERIODS), 3.1 * len(geos)))
    for r, g in enumerate(geos):
        y = emb[key.format(g=g)]
        for c, (label, (a, b)) in enumerate(PERIODS.items()):
            ax = axes[r, c]
            ax.scatter(y[:, 0], y[:, 1], s=2, color="0.82", linewidths=0)
            idx = np.flatnonzero((data.date >= np.datetime64(a)) & (data.date <= np.datetime64(b)))
            if len(idx):
                ax.plot(y[idx, 0], y[idx, 1], lw=0.5, color="0.35", zorder=3)
                sc = ax.scatter(y[idx, 0], y[idx, 1], c=np.arange(len(idx)), cmap="plasma", s=10, linewidths=0, zorder=4)
                ax.annotate(str(data.date[idx[0]])[5:], y[idx[0]], fontsize=6, xytext=(3, 3), textcoords="offset points", zorder=5)
                ax.annotate(str(data.date[idx[-1]])[5:], y[idx[-1]], fontsize=6, xytext=(3, 3), textcoords="offset points", zorder=5)
                for day, eidx in mc.event_indices(data).items():
                    if np.datetime64(a) <= np.datetime64(day) <= np.datetime64(b):
                        ax.scatter(y[eidx, 0], y[eidx, 1], s=40, facecolors="none", edgecolors="black", linewidths=0.8, zorder=6)
                        ax.annotate(day[5:], y[eidx[0]], fontsize=6, xytext=(-14, -9), textcoords="offset points", zorder=6, color="black")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(label)
            if c == 0:
                ax.set_ylabel(mc.GEO_LABEL[g], fontsize=9)
    fig.suptitle(title or f"{data.name}: time path in the PHATE plane (start = dark, end = light; circles = event days)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures(plt, config: str, emb: dict, data: mc.Data, out, tag: str = "") -> None:
    pre = f"{config}{tag}"
    titles = {"dm_knn_{g}": ("dm_knn", "diffusion map, coordinates 1-2, kNN kernel (decay 40)"),
              "dm_gauss_{g}": ("dm_gauss", "diffusion map, coordinates 1-2, Gaussian kernel (decay 2)"),
              "phate2_knn_{g}": ("phate_knn", "PHATE, kNN kernel (decay 40)"),
              "phate2_gauss_{g}": ("phate_gauss", "PHATE, Gaussian kernel (decay 2)"),
              "mds_{g}": ("mds", "classical MDS, coordinates 1-2")}
    for key, (name, title) in titles.items():
        grid_figure(plt, key, emb, data, f"{pre}: {title}", out / f"{pre}_{name}.png")
    for col in ("date", "level"):
        figure_3d(plt, emb, data, col, out / f"{pre}_3d_{col}.png")
    paths_figure(plt, emb, data, out / f"{pre}_paths.png")


def main() -> None:
    out = mc.out_dir("m03_embeddings")
    plt = mc.setup_matplotlib()
    figures_only = "--figures-only" in sys.argv
    rows, spec = [], []
    for config in mc.CONFIGS:
        t0 = time.time()
        data = mc.load(config)
        emb = compute_embeddings(config, "raw", force=not figures_only)
        rows += drivers_table(config, "raw", emb, data)
        for g in mc.GEOMETRIES:
            for kn in KERNELS:
                spec.append({"config": config, "geometry": g, "what": f"dm_{kn}", **{f"e{i + 1}": v for i, v in enumerate(emb[f"dmevals_{kn}_{g}"][:8])},
                             "phate_t": int(emb[f"phatet2_{kn}_{g}"])})
            ex = emb[f"mdsexpl_{g}"]
            spec.append({"config": config, "geometry": g, "what": "mds_share", "e1": ex[0], "e2": ex[1], "e3": ex[2], "negative_mass": ex[3]})
        make_figures(plt, config, emb, data, out)
        print(f"{config}: done in {time.time() - t0:.0f}s", flush=True)
    drv = pd.DataFrame(rows)
    drv.to_csv(out / "drivers.csv", index=False, float_format="%.4f")
    sp = pd.DataFrame(spec)
    sp.to_csv(out / "spectra.csv", index=False, float_format="%.4f")
    show = [c for c in drv.columns if c.endswith("first3") or c in ("config", "method", "kernel", "geometry")]
    print(drv[show].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(sp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    fig, axes = plt.subplots(1, len(mc.CONFIGS), figsize=(3.0 * len(mc.CONFIGS), 2.6), sharey=True)
    for ax, config in zip(axes, mc.CONFIGS):
        for g in mc.GEOMETRIES:
            for kn, ls in (("knn", "-"), ("gauss", "--")):
                q = sp[(sp.config == config) & (sp.geometry == g) & (sp.what == f"dm_{kn}")].iloc[0]
                ax.plot(range(1, 9), [q[f"e{i}"] for i in range(1, 9)], ls, marker="o", ms=2.5, lw=0.9, color=mc.GEO_COLOR[g],
                        label=f"{mc.GEO_LABEL[g]}, {kn}")
        ax.set_title(config)
        ax.set_xlabel("diffusion coordinate")
    axes[0].set_ylabel("eigenvalue of the Markov matrix")
    axes[-1].legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    fig.savefig(out / "spectra.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
