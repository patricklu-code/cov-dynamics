"""Pictures of the two-dimensional latent spaces for one fold, and what the latent axes mean in
market terms.

For each configuration (fold 12 by default, the last full 20-day test block; seed 0): the PHATE
embedding of the training matrices on AIRM distances, the encoder of the GRAE (lambda 1), of the
plain autoencoder and tangent PCA, coloured by level (mean log variance), average correlation, slot
of the day and calendar time (a02_latent_<config>.png; test points have a black edge). Then the
decoder of the GRAE and of tangent PCA on a grid over the latent plane, described by the level, the
average correlation and group correlations of the decoded matrices (a02_grid_<config>.png).
a02_axes.json holds Spearman correlations of each latent coordinate with those features on the
test points.

    py -m experiments.a02_latent_maps --configs daily w70 w70+slot --fold 12 --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "a_autoencoder"


def group_corr(cov: np.ndarray, roots: list[str], a: list[str], b: list[str]) -> np.ndarray:
    """Average correlation between the assets of group a and those of group b (pairs i != j)."""
    s = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    corr = cov / (s[..., :, None] * s[..., None, :])
    pairs = [(roots.index(i), roots.index(j)) for i in a for j in b if i != j]
    return np.mean([corr[..., i, j] for i, j in pairs], axis=0)


def features(cov: np.ndarray, roots: list[str]) -> dict[str, np.ndarray]:
    from spdcov.autoencoder import market_features
    from spdcov.data import GROUPS
    f = market_features(cov)
    out = {"level (mean log variance)": f["level"], "average correlation": f["avg_corr"]}
    if all(r in roots for g in GROUPS.values() for r in g):
        eq, cr, fx, me = GROUPS["equity"], GROUPS["crypto"], GROUPS["fx"], GROUPS["metals"]
        out.update({"equity index correlation (ES, NQ, RTY)": group_corr(cov, roots, eq, eq),
                    "equity - crypto correlation": group_corr(cov, roots, eq, cr),
                    "FX - metals correlation": group_corr(cov, roots, fx, me),
                    "crypto minus equity log variance": np.log(np.diagonal(cov, axis1=-2, axis2=-1))[..., [roots.index(r) for r in cr]].mean(-1)
                    - np.log(np.diagonal(cov, axis1=-2, axis2=-1))[..., [roots.index(r) for r in eq]].mean(-1)})
    return out


def run(config: str, fold_id: int, seed: int) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from scipy.stats import spearmanr
    torch.set_num_threads(1)
    from spdcov import autoencoder as ae
    from spdcov.data import standard_folds, standard_series

    name, by_slot = (config[:-5], True) if config.endswith("+slot") else (config, False)
    series = standard_series(name)
    fold = standard_folds(series)[fold_id]
    tr, te = fold.train, fold.test
    cov, slot = series.cov, series.slot
    fit = ae.fit_fold(cov, slot, tr, {"grae": ae.AESpec(latent=2, lam=1.0), "ae": ae.AESpec(latent=2)}, seed=seed, by_slot=by_slot)
    chart, x_tr = fit["chart"], fit["x"]
    x_te = chart.to_x(cov[te], slot[te])
    pca = ae.TangentPCA.fit(x_tr, 2)
    models = {"GRAE (lambda 1)": fit["models"]["grae"], "autoencoder (lambda 0)": fit["models"]["ae"], "tangent PCA": pca}
    codes = {"PHATE on AIRM distances (training points only)": (fit["targets"][2], None)}
    codes.update({k: (m.encode(x_tr), m.encode(x_te)) for k, m in models.items()})
    f_tr, f_te = features(cov[tr], series.roots), features(cov[te], series.roots)
    colour = {"level (mean log variance)": (f_tr["level (mean log variance)"], f_te["level (mean log variance)"], "viridis"),
              "average correlation": (f_tr["average correlation"], f_te["average correlation"], "coolwarm"),
              "calendar time (day index)": (series.day[tr].astype(float), series.day[te].astype(float), "plasma")}
    if series.per_day > 1:
        colour["slot of the day"] = (slot[tr].astype(float), slot[te].astype(float), "tab10")

    fig, axes = plt.subplots(len(codes), len(colour), figsize=(3.6 * len(colour), 3.3 * len(codes)), squeeze=False)
    for i, (title, (z_tr, z_te)) in enumerate(codes.items()):
        for j, (lab, (c_tr, c_te, cmap)) in enumerate(colour.items()):
            ax = axes[i, j]
            lo, hi = np.quantile(c_tr, [0.02, 0.98])
            sc = ax.scatter(z_tr[:, 0], z_tr[:, 1], c=c_tr, s=5, cmap=cmap, vmin=lo, vmax=hi, alpha=0.7, lw=0)
            if z_te is not None:
                ax.scatter(z_te[:, 0], z_te[:, 1], c=c_te, s=22, cmap=cmap, vmin=lo, vmax=hi, edgecolors="black", lw=0.7)
            ax.set_title(f"{title}\ncolour: {lab}", fontsize=7)
            ax.tick_params(labelsize=6)
            fig.colorbar(sc, ax=ax, fraction=0.045)
    fig.suptitle(f"{config}, fold {fold_id} ({len(tr)} training matrices, {len(te)} test matrices with black edge), seed {seed}", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"a02_latent_{config.replace('+', '_')}.png", dpi=150)
    plt.close(fig)

    # decoder on a grid: what the latent axes mean
    mid = np.full(1, series.per_day // 2)
    grid_models = {k: models[k] for k in ("GRAE (lambda 1)", "tangent PCA")}
    n_feat = len(f_tr)
    fig, axes = plt.subplots(len(grid_models), n_feat, figsize=(3.3 * n_feat, 3.1 * len(grid_models)), squeeze=False)
    for i, (title, m) in enumerate(grid_models.items()):
        z_tr = codes[title][0]
        lo, hi = np.quantile(z_tr, 0.01, axis=0), np.quantile(z_tr, 0.99, axis=0)
        g0, g1 = np.meshgrid(np.linspace(lo[0], hi[0], 30), np.linspace(lo[1], hi[1], 30))
        zg = np.column_stack([g0.ravel(), g1.ravel()])
        dec = chart.from_x(m.decode(zg), np.repeat(mid, len(zg)))
        for j, (lab, val) in enumerate(features(dec, series.roots).items()):
            ax = axes[i, j]
            im = ax.pcolormesh(g0, g1, val.reshape(g0.shape), cmap="viridis" if j == 0 else "coolwarm", shading="auto")
            ax.scatter(z_tr[:, 0], z_tr[:, 1], s=1, color="black", alpha=0.25, lw=0)
            ax.set_title(f"{title} decoder\n{lab}", fontsize=7)
            ax.set_xlabel("latent 1", fontsize=7)
            ax.set_ylabel("latent 2", fontsize=7)
            ax.tick_params(labelsize=6)
            fig.colorbar(im, ax=ax, fraction=0.045)
    fig.suptitle(f"{config}, fold {fold_id}: decoded matrices over the latent plane (dots: training codes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"a02_grid_{config.replace('+', '_')}.png", dpi=150)
    plt.close(fig)

    axes_meaning = {}
    extra = {"slot of the day": slot[te].astype(float)} if series.per_day > 1 else {}
    for title, (_, z_te) in codes.items():
        if z_te is None:
            continue
        axes_meaning[title] = {lab: [float(spearmanr(z_te[:, k], val)[0]) for k in range(2)] for lab, val in {**f_te, **extra}.items()}
    return {"config": config, "fold": fold_id, "seed": seed, "n_train": len(tr), "n_test": len(te), "info": fit["info"],
            "spearman_of_latent_coordinates_with_features_on_test_points": axes_meaning}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["daily", "w70", "w70+slot"])
    ap.add_argument("--fold", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from joblib import Parallel, delayed
    OUT.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=min(len(args.configs), 8))(delayed(run)(c, args.fold, args.seed) for c in args.configs)
    old = json.loads((OUT / "a02_axes.json").read_text()) if (OUT / "a02_axes.json").exists() else {}
    old.update({r["config"]: r for r in res})
    (OUT / "a02_axes.json").write_text(json.dumps(old, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
