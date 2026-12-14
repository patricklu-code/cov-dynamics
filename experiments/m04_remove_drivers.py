"""The embedding before and after removing the two obvious drivers, time of day and overall level, in a way
that respects the geometry:

  deslot          S -> M_slot^(-1/2) S M_slot^(-1/2), M_slot the Frechet mean of the slot (an AIRM isometry
                  inside each slot; every slot is re-centred on the identity);
  unitdet         S -> S / det(S)^(1/n) (removes exactly the level term n (delta level)^2 of the squared AIRM distance);
  deslot_unitdet  both.

The same transformed matrices are given to the three geometries. For `daily` there is one slot, so deslot is a
single congruence: it changes nothing for the AIRM and is a whitening for the Euclidean distance.

What is reported:
  drivers.csv            R^2 of the first three coordinates of every embedding on level, slot, calendar time ...
  residual_structure.csv after deslot_unitdet: R^2 of the first three diffusion coordinates on blocks of
                         interpretable features (relative variance of the asset groups, correlations between
                         groups, calendar time, weekday), and the best single descriptors
  temporal.csv           is there time structure left: consecutive / random distance, share of the 10 nearest
                         neighbours within 5 trading days, by transform and geometry
  variogram.csv/png      mean squared AIRM distance between matrices h days apart (same slot), by transform
  drift.csv              change of each asset's relative log variance and of the group correlations between the
                         first and the last third of the sample
  <config>_<geometry>_<method>_before_after.png

    py -m experiments.m04_remove_drivers        (add --figures-only to redraw)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from experiments import m_common as mc
from experiments.m03_embeddings import compute_embeddings, drivers_table, r2
from spdcov import embed as em

TRANSFORMS = ("raw", "deslot", "unitdet", "deslot_unitdet")
TR_LABEL = {"raw": "raw", "deslot": "time of day removed", "unitdet": "level removed", "deslot_unitdet": "both removed"}
METHODS = {"phate_knn": "phate2_knn_{g}", "dm_gauss": "dm_gauss_{g}", "dm_knn": "dm_knn_{g}"}
LAGS = (1, 2, 3, 5, 10, 20, 40, 60, 120, 180, 250, 350)


def feature_blocks(data: mc.Data) -> dict[str, np.ndarray]:
    d = data.desc
    groups = [k for k in d if k.startswith("logvar_g_")]
    rel = np.c_[[d[k] - d["mean_log_var"] for k in groups]].T
    corr = np.c_[[d[k] for k in d if k.startswith("corr_") and k not in ("corr_within_groups", "corr_cross_groups")]].T
    t = data.t_frac
    blocks = {"relative group variances": rel[:, :-1], "group correlations": corr, "calendar time (cubic)": np.c_[t, t ** 2, t ** 3],
              "weekday": np.eye(5)[np.minimum(data.weekday, 4)][:, 1:], "level": d["level"][:, None]}
    if data.per_day > 1:
        blocks["slot"] = np.eye(data.per_day)[data.series.slot][:, 1:]
    blocks["all of the above"] = np.c_[tuple(blocks.values())]
    return blocks


def residual_structure(config: str, data: mc.Data, emb: dict) -> tuple[list[dict], list[dict]]:
    from scipy.stats import spearmanr
    blocks = feature_blocks(data)
    singles = {k: v for k, v in data.desc.items() if not k.startswith("logvar_") or k.startswith("logvar_g_")}
    singles.update({f"rel_{k}": data.desc[k] - data.desc["mean_log_var"] for k in data.desc if k.startswith("logvar_")})
    singles["time"] = data.t_frac
    rows, best = [], []
    for g in mc.GEOMETRIES:
        for kn in ("knn", "gauss"):
            y = emb[f"dm_{kn}_{g}"][:, :3]
            w = y.var(0) / y.var(0).sum()
            row = {"config": config, "geometry": g, "kernel": kn}
            for name, x in blocks.items():
                rr = r2(y, x)
                row[name] = float((w * rr).sum())
                row[name + " (c1)"] = float(rr[0])
            rows.append(row)
            for c in range(3):
                rho = {k: spearmanr(y[:, c], v)[0] for k, v in singles.items()}
                top = sorted(rho, key=lambda k: -abs(rho[k]))[:4]
                best.append({"config": config, "geometry": g, "kernel": kn, "coordinate": c + 1,
                             "top_descriptors": "; ".join(f"{k} {rho[k]:+.2f}" for k in top)})
    return rows, best


def temporal(config: str, data: mc.Data, rng) -> list[dict]:
    rows = []
    n = len(data.x)
    day = data.series.day
    i, j = rng.integers(0, n, 200_000), rng.integers(0, n, 200_000)
    keep = i != j
    i, j = i[keep], j[keep]
    near = np.abs(day[:, None] - day[None]) <= 5
    np.fill_diagonal(near, False)
    chance = near.sum(1).mean() / (n - 1)
    for tr in TRANSFORMS:
        for g in mc.GEOMETRIES:
            d = mc.distance(data, tr, g)
            nn = em.knn_indices(d, 10)
            share = near[np.arange(n)[:, None], nn].mean()
            cons = d[np.arange(n - 1), np.arange(1, n)]
            nextday = d[np.arange(n - data.per_day), np.arange(data.per_day, n)]
            rows.append({"config": config, "transform": tr, "geometry": g,
                         "consecutive_over_random": float(np.median(cons) / np.median(d[i, j])),
                         "next_day_same_slot_over_random": float(np.median(nextday) / np.median(d[i, j])),
                         "share_10nn_within_5_days": float(share), "chance": float(chance), "lift": float(share / chance)})
    return rows


def variogram(config: str, data: mc.Data) -> list[dict]:
    rows = []
    n, k = len(data.x), data.per_day
    for tr in ("raw", "unitdet", "deslot_unitdet"):
        d2 = mc.distance(data, tr, "airm") ** 2
        for h in LAGS:
            if h * k >= n - 20:
                continue
            v = d2[np.arange(n - h * k), np.arange(h * k, n)]
            rows.append({"config": config, "transform": tr, "lag_days": h, "mean_d2": float(v.mean()), "median_d2": float(np.median(v))})
        if k > 1:
            v = d2[np.arange(n - 1), np.arange(1, n)][data.series.slot[:-1] < k - 1]
            rows.append({"config": config, "transform": tr, "lag_days": 0, "mean_d2": float(v.mean()), "median_d2": float(np.median(v))})
    return rows


def drift(config: str, data: mc.Data) -> pd.DataFrame:
    """First third of the sample against the last third: relative log variances and group correlations."""
    d = data.desc
    t = data.t_frac
    a, b = t < 1 / 3, t > 2 / 3
    rows = []
    keys = [k for k in d if k.startswith("logvar_") and not k.startswith("logvar_g_")] + [k for k in d if k.startswith("corr_")] + \
           ["level", "avg_corr", "eig1_share", "eig1_share_corr"]
    for k in keys:
        v = d[k] - d["mean_log_var"] if k.startswith("logvar_") else d[k]
        sd = v.std()
        rows.append({"config": config, "descriptor": ("rel_" + k) if k.startswith("logvar_") else k, "first_third": v[a].mean(),
                     "last_third": v[b].mean(), "change": v[b].mean() - v[a].mean(), "change_in_sd": (v[b].mean() - v[a].mean()) / sd,
                     "r2_on_cubic_time": float(r2(v[:, None], np.c_[t, t ** 2, t ** 3])[0])})
    return pd.DataFrame(rows)


def before_after_figure(plt, config: str, data: mc.Data, embs: dict, geometry: str, method: str, path) -> None:
    cols = [c for c in mc.COLOURINGS if not (c == "slot" and data.per_day == 1)]
    trs = [t for t in TRANSFORMS if not (data.per_day == 1 and t == "deslot")]
    fig, axes = plt.subplots(len(trs), len(cols), figsize=(2.9 * len(cols), 2.45 * len(trs)))
    s = 9 if len(data.x) < 600 else 4 if len(data.x) < 2500 else 2
    for r, tr in enumerate(trs):
        y = embs[tr][METHODS[method].format(g=geometry)]
        for c, col in enumerate(cols):
            ax = axes[r, c]
            mc.scatter(ax, y, data, col, s=s)
            if c == 0:
                ax.set_ylabel(TR_LABEL[tr], fontsize=9)
                mc.mark_events(ax, y, data, text=(r == 0 or r == len(trs) - 1))
            if r == 0:
                ax.set_title(mc.COLOURINGS[col][2])
    fig.suptitle(f"{config}, {mc.GEO_LABEL[geometry]} distances, {method.replace('_', ' ')}: before and after removing time of day and level "
                 "(colours are always those of the raw matrices)", fontsize=9, y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    out = mc.out_dir("m04_remove_drivers")
    plt = mc.setup_matplotlib()
    figures_only = "--figures-only" in sys.argv
    rng = np.random.default_rng(mc.SEED)
    drv, res, best, tmp, vario, drifts = [], [], [], [], [], []
    for config in mc.CONFIGS:
        data = mc.load(config)
        embs = {}
        for tr in TRANSFORMS:
            embs[tr] = compute_embeddings(config, tr, force=(tr != "raw" and not figures_only))
            drv += drivers_table(config, tr, embs[tr], data)
        a, b = residual_structure(config, data, embs["deslot_unitdet"])
        res += a
        best += b
        tmp += temporal(config, data, rng)
        vario += variogram(config, data)
        drifts.append(drift(config, data))
        for g in mc.GEOMETRIES:
            for method in METHODS:
                before_after_figure(plt, config, data, embs, g, method, out / f"{config}_{g}_{method}_before_after.png")
        print(config, "done", flush=True)
    drv = pd.DataFrame(drv)
    drv.to_csv(out / "drivers.csv", index=False, float_format="%.4f")
    pd.DataFrame(res).to_csv(out / "residual_structure.csv", index=False, float_format="%.4f")
    pd.DataFrame(best).to_csv(out / "residual_best_descriptors.csv", index=False)
    pd.DataFrame(tmp).to_csv(out / "temporal.csv", index=False, float_format="%.4f")
    vg = pd.DataFrame(vario)
    vg.to_csv(out / "variogram.csv", index=False, float_format="%.4f")
    dr = pd.concat(drifts)
    dr.to_csv(out / "drift.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 250)
    show = drv[(drv.method.isin(["dm", "phate2"]))]
    cols = ["config", "transform", "method", "kernel", "geometry"] + [c for c in drv.columns if c.endswith("first3")]
    print(show[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(pd.DataFrame(res).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(pd.DataFrame(best).to_string(index=False))
    print(pd.DataFrame(tmp).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(vg.pivot_table(index=["config", "transform"], columns="lag_days", values="mean_d2").round(2).to_string())
    print(dr[dr.config == "daily"].sort_values("change_in_sd").to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    fig, axes = plt.subplots(1, len(mc.CONFIGS), figsize=(3.1 * len(mc.CONFIGS), 2.7))
    colors = {"raw": "black", "unitdet": "tab:orange", "deslot_unitdet": "tab:blue"}
    for ax, config in zip(axes, mc.CONFIGS):
        for tr in ("raw", "unitdet", "deslot_unitdet"):
            q = vg[(vg.config == config) & (vg["transform"] == tr) & (vg.lag_days > 0)]
            ax.plot(q.lag_days, q.mean_d2, marker="o", ms=2.5, lw=0.9, color=colors[tr], label=TR_LABEL[tr])
            q0 = vg[(vg.config == config) & (vg["transform"] == tr) & (vg.lag_days == 0)]
            if len(q0):
                ax.axhline(float(q0.mean_d2.iloc[0]), color=colors[tr], lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_title(config)
        ax.set_xlabel("lag (trading days, same slot)")
    axes[0].set_ylabel("mean squared AIRM distance")
    axes[0].legend(frameon=False)
    fig.suptitle("Variogram of the trajectory (dotted: consecutive windows inside a day)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "variogram.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
