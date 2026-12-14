"""Are the 'regimes' found once level and time of day are removed discrete epochs or a slow drift?

m04 and m05 show that what is left after the removal is organised by calendar time, and the calibration in m05
shows that the silhouette test cannot tell clusters from a steady drift. This experiment looks at the time axis
directly. The matrices (deslot_unitdet) are mapped to the tangent space at their Frechet mean, whitened
coordinates, and averaged per day: w_d in R^p, p = n(n+1)/2. Two families of models of the daily mean are
compared at equal numbers of parameters:

    smooth drift   polynomial in time of degree m             (m p parameters beyond the constant)
    epochs         piecewise constant with m breaks, break dates chosen by least squares (m p + m)

R^2 is the share of the day-to-day variance of w_d that the model explains. Because a step function can imitate
a drift and vice versa, the difference R^2(m breaks) - R^2(degree m) is compared with its distribution under
two surrogate worlds (fitted signal + residuals resampled in 20-day blocks): (A) the truth is the fitted cubic
drift; (B) the truth is the fitted step function with three breaks.

Then the epochs are removed (each epoch whitened by its own Frechet mean) and the cluster tests of m05 are
repeated: is there any cluster structure, or any persistence, left inside the epochs?

    py -m experiments.m10_drift_or_breaks
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments import m_common as mc
from experiments import m05_regimes as m05
from spdcov import airm
from spdcov import embed as em

CONFIGS = tuple(c for c in mc.CONFIGS if c != "half")      # daily, w70, six35 (or the series named by --configs)
MAX_M = 5
N_SURR = 200
BLOCK = 20
EPOCH_BREAKS = 3


def day_tangent(data: mc.Data, transform: str = "deslot_unitdet") -> np.ndarray:
    x = data.matrices(transform)
    w = airm.vech(airm.logm(em.whiten(x, airm.frechet_mean(x))))
    return w.reshape(data.n_days, data.per_day, -1).mean(1)


def poly_design(t: int, degree: int) -> np.ndarray:
    u = np.linspace(-1, 1, t)
    return np.polynomial.legendre.legvander(u, degree)


def poly_fit(w: np.ndarray, degree: int) -> tuple[np.ndarray, float]:
    x = poly_design(len(w), degree)
    fit = x @ np.linalg.lstsq(x, w, rcond=None)[0]
    return fit, float(((w - fit) ** 2).sum())


def step_fit(w: np.ndarray, breaks: list[int]) -> np.ndarray:
    edges = [0] + list(breaks) + [len(w)]
    fit = np.empty_like(w)
    for a, b in zip(edges[:-1], edges[1:]):
        fit[a:b] = w[a:b].mean(0)
    return fit


def r2_table(w: np.ndarray) -> dict:
    rss0 = float(((w - w.mean(0)) ** 2).sum())
    out = {"poly": [], "step": [], "breaks": []}
    for m in range(1, MAX_M + 1):
        out["poly"].append(1 - poly_fit(w, m)[1] / rss0)
        br, rss = em.best_segmentation(w, m)
        out["step"].append(1 - rss / rss0)
        out["breaks"].append(br)
    return out


def _surrogate(seed: int, signal: np.ndarray, resid: np.ndarray) -> list[float]:
    rng = np.random.default_rng(seed)
    t = len(resid)
    idx = em.block_bootstrap_days(t, BLOCK, 1, rng)[0]
    w = signal + resid[idx]
    rss0 = float(((w - w.mean(0)) ** 2).sum())
    return [(1 - em.best_segmentation(w, m)[1] / rss0) - (1 - poly_fit(w, m)[1] / rss0) for m in (1, 2, 3)]


def drift_or_breaks(w: np.ndarray, seed: int) -> dict:
    tab = r2_table(w)
    obs = np.array([tab["step"][m - 1] - tab["poly"][m - 1] for m in (1, 2, 3)])
    cubic = poly_fit(w, 3)[0]
    steps = step_fit(w, tab["breaks"][EPOCH_BREAKS - 1])
    res = {}
    for name, signal in (("drift_world", cubic), ("epoch_world", steps)):
        sur = np.array(Parallel(n_jobs=mc.N_JOBS)(delayed(_surrogate)(seed + b, signal, w - signal) for b in range(N_SURR)))
        res[name] = {"mean": sur.mean(0), "q05": np.quantile(sur, 0.05, axis=0), "q95": np.quantile(sur, 0.95, axis=0),
                     "p_obs_larger": (1 + (sur >= obs[None]).sum(0)) / (N_SURR + 1), "p_obs_smaller": (1 + (sur <= obs[None]).sum(0)) / (N_SURR + 1)}
    return {"r2_poly": tab["poly"], "r2_step": tab["step"], "breaks": tab["breaks"], "step_minus_poly_m123": obs, **res}


def main() -> None:
    out = mc.out_dir("m10_drift_or_breaks")
    plt = mc.setup_matplotlib()
    results = {}
    fig_c, ax_c = plt.subplots(len(CONFIGS), 1, figsize=(9, 2.3 * len(CONFIGS)), sharex=False)
    fig_r, ax_r = plt.subplots(1, len(CONFIGS), figsize=(3.2 * len(CONFIGS), 2.8))
    for ci, config in enumerate(CONFIGS):
        data = mc.load(config)
        dates = data.series.dates.astype("datetime64[D]")
        w = day_tangent(data)
        r = drift_or_breaks(w, mc.SEED)
        r["break_dates"] = [[str(dates[b]) for b in br] for br in r["breaks"]]
        # day-level signal against noise: share of the day-to-day tangent variance that is between days more than 20 apart
        print(config, "R2 poly", np.round(r["r2_poly"], 3), "R2 step", np.round(r["r2_step"], 3), "breaks", r["break_dates"][:4], flush=True)
        print("   step - poly (m = 1, 2, 3):", np.round(r["step_minus_poly_m123"], 4),
              "| drift world mean", np.round(r["drift_world"]["mean"], 4), "p(obs larger)", np.round(r["drift_world"]["p_obs_larger"], 3),
              "| epoch world mean", np.round(r["epoch_world"]["mean"], 4), "p(obs smaller)", np.round(r["epoch_world"]["p_obs_smaller"], 3), flush=True)

        # epochs: content and what is left inside them
        breaks = r["breaks"][EPOCH_BREAKS - 1]
        epoch_day = np.searchsorted(breaks, np.arange(data.n_days), side="right")
        epoch = epoch_day[data.series.day]
        tab = m05.content_table(epoch, EPOCH_BREAKS + 1, data)
        tab.to_csv(out / f"epoch_content_{config}.csv", float_format="%.4f")
        r["epochs"] = [{"first": str(dates[a]), "last": str(dates[b - 1]), "days": int(b - a)} for a, b in zip([0] + breaks, breaks + [data.n_days])]
        r["epoch_content_top"] = {n: {"eta2": float(tab.eta2[n]), "means": [float(tab[f"mean_{c}"][n]) for c in range(EPOCH_BREAKS + 1)]}
                                  for n in tab.index[:12] if n != "calendar_time"}
        x = data.matrices("deslot_unitdet")
        d = mc.distance(data, "deslot_unitdet", "airm")
        r["epoch_permanova"] = em.permanova(d, epoch, n_perm=199, seed=mc.SEED)
        r["epoch_silhouette"] = em.silhouette(d, epoch)
        inside = x.copy()
        for e in range(EPOCH_BREAKS + 1):
            inside[epoch == e] = em.whiten(x[epoch == e], em.frechet_mean_safe(x[epoch == e]))
        d_in = em.distance_matrix(inside, "airm", n_jobs=mc.N_JOBS)
        sil, cost = m05._cluster_stats(d_in, mc.SEED, n_init=8)
        nulls, params = m05.null_distributions(inside, ("airm",), ("tm",), mc.SEED)
        ns = m05.null_summary(np.array(sil), np.array(cost), nulls["tm"]["airm"])
        pers = {}
        for k in (2, 3):
            lab = em.kmedoids(d_in, k, seed=mc.SEED)[0]
            pp = m05.persistence_block(lab, k, data, mc.SEED)
            pers[k] = {how: {"stay": v["stay"]["obs"], "null": v["stay"]["null_mean"], "p": v["stay"]["p"]} for how, v in pp.items()}
            pers[k]["sizes"] = np.bincount(lab, minlength=k)
            pers[k]["eta2_time"] = float(m05.content_table(lab, k, data).eta2["calendar_time"])
        r["inside_epochs"] = {"silhouette": sil, "null_mean": ns["null_mean"], "null_q95": ns["null_q95"], "p": ns["p"], "tau": params["tm"],
                              "dispersion_before": float((airm.dist(airm.frechet_mean(x), x) ** 2).mean()),
                              "dispersion_inside": params["dispersion"], "persistence": pers}
        print("   epochs", r["epochs"], "PERMANOVA R2", round(r["epoch_permanova"]["r2"], 3), "p", r["epoch_permanova"]["p"])
        print("   inside epochs: silhouette", np.round(sil, 3), "null mean", np.round(ns["null_mean"], 3), "p", np.round(ns["p"], 3),
              "| persistence k=2", pers[2], flush=True)
        results[config] = r

        # figures: leading diffusion coordinates against time, with the fitted breaks
        dm = em.diffusion_map(d, 2, knn=10, decay=40.0)
        cd = dm.coords.reshape(data.n_days, data.per_day, 2).mean(1)
        ax = ax_c[ci]
        dd = dates.astype(object)
        ax.plot(dd, cd[:, 0], lw=0.8, color="tab:blue", label="diffusion coordinate 1")
        ax.plot(dd, cd[:, 1], lw=0.8, color="tab:orange", label="diffusion coordinate 2")
        for b in breaks:
            ax.axvline(dd[b], color="black", lw=0.8, ls="--")
        for day, (name, sure) in mc.EVENTS.items():
            ax.axvline(np.datetime64(day).astype(object), color="tab:red", lw=0.4, alpha=0.5)
        ax.set_ylabel(config)
        if ci == 0:
            ax.legend(frameon=False, ncol=2)
            ax.set_title("Leading diffusion coordinates (AIRM, level and time of day removed, daily means). Dashed: the three least-squares "
                         "break dates; red: event days", fontsize=8)
        ax = ax_r[ci]
        ms = np.arange(1, MAX_M + 1)
        ax.plot(ms, r["r2_poly"], "o-", color="tab:blue", label="polynomial drift of degree m")
        ax.plot(ms, r["r2_step"], "s-", color="tab:red", label="m breaks (epochs)")
        ax.set_xticks(ms)
        ax.set_xlabel("m")
        ax.set_title(config)
        if ci == 0:
            ax.set_ylabel("share of day-to-day tangent variance explained")
            ax.legend(frameon=False)
    fig_c.tight_layout()
    fig_c.savefig(out / "coordinates_over_time.png")
    fig_r.tight_layout()
    fig_r.savefig(out / "drift_vs_breaks_r2.png")
    plt.close("all")

    # distances between the Frechet means of the calendar months (daily, level removed)
    data = mc.load(CONFIGS[0])
    x = data.matrices("unitdet")
    months = data.date.astype("datetime64[M]")
    um = np.unique(months)
    means = np.stack([em.frechet_mean_safe(x[months == m]) for m in um])
    dmm = airm.pairwise_dist(means)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(dmm, cmap="viridis")
    ax.set_xticks(range(0, len(um), 3))
    ax.set_xticklabels([str(m) for m in um[::3]], rotation=60)
    ax.set_yticks(range(0, len(um), 3))
    ax.set_yticklabels([str(m) for m in um[::3]])
    fig.colorbar(im, ax=ax, label="AIRM distance between monthly Frechet means")
    ax.set_title(f"{CONFIGS[0]}, level removed: distances between months", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "month_means_distance.png")
    plt.close(fig)
    results["month_means"] = {"months": [str(m) for m in um], "dist": dmm}
    mc.save_json(out / "results.json", results)


if __name__ == "__main__":
    main()
