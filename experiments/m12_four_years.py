"""Four years (2022-11 to 2026-10): does the covariance trajectory return to earlier states?

The procedure and the predictions were written in results/m_embedding/SUMMARY.md (section 13) before this script
was run on `all_*`. The script was developed on `v2_daily` cut in two halves (`--dry`), which has no meaning
beyond exercising the code.

  1a  recurrence shares by lag (closest 10% of pairs), with block-bootstrap intervals
  1b  variogram of squared AIRM distance out to 950 days; plateau rule
  1c  epochs: three least-squares breaks in each period; joint segmentation with 1..10 breaks (no selection)
  1d  return test: is a later epoch closer to an earlier epoch than to its neighbours in time?
  1e  named states: 60-day rolling descriptors and the pre-set thresholds
  4   figure: the four-year trajectory in two dimensions, AIRM beside Euclidean

    py -m experiments.m12_four_years                 # all_daily, all_w70
    py -m experiments.m12_four_years --dry           # v2_daily cut in halves, written to m12_four_years_dry
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments import m_common as mc
from experiments.m03_embeddings import r2
from spdcov import airm
from spdcov import embed as em

DRY = "--dry" in sys.argv
CONFIGS = ("v2_daily",) if DRY else (mc.CONFIGS if mc.CONFIGS != mc.BAR_CONFIGS else ("all_daily", "all_w70"))
BINS = ((1, 5), (6, 20), (21, 60), (61, 120), (121, 250), (251, 500), (501, 983))
LAGS = (1, 2, 3, 5, 10, 20, 40, 60, 120, 180, 250, 350, 500, 650, 800, 950)
if DRY:
    BINS = ((1, 5), (6, 20), (21, 60), (61, 120), (121, 250), (251, 493))
    LAGS = (1, 2, 3, 5, 10, 20, 40, 60, 120, 180, 250, 350, 450)
N_BOOT = 500
N_PERM = 500
BLOCK = 20
BREAKS_PER_PERIOD = 3
ROLL = 60
THRESHOLDS = {"corr_energy_metals": ("below", -0.06, -0.21), "rel_logvar_SI": ("above", 1.13, 1.64)}   # (side, halfway, full level)
NAMED = ("corr_energy_metals", "corr_energy_equity", "rel_logvar_SI", "rel_logvar_GC", "rel_logvar_CL")
PLATEAU_TOL = 0.05


def n_early_days(data: mc.Data) -> int:
    """Number of days of the earlier period: the days before the first day of the v2 panel."""
    if DRY:
        return data.n_days // 2
    first = np.load(mc.ROOT / "data" / "panel" / "bars_1m_v2.npz")["dates"][0].astype("datetime64[D]")
    return int(np.searchsorted(data.series.dates.astype("datetime64[D]"), first))


def day_tangent(x: np.ndarray, per_day: int) -> np.ndarray:
    """Day means of the tangent vectors at the Frechet mean of x (as m10.day_tangent)."""
    w = airm.vech(airm.logm(em.whiten(x, em.frechet_mean_safe(x))))
    return w.reshape(-1, per_day, w.shape[-1]).mean(1)


def _rec_job(d, day, seed):
    return em.recurrence_bootstrap(d, day, BINS, q=0.10, n_boot=N_BOOT // mc.N_JOBS + 1, block=BLOCK, seed=seed)


def recurrence(data: mc.Data, transforms, n_early: int) -> tuple[list[dict], dict]:
    rows, mats = [], {}
    day = data.series.day
    k = data.per_day
    for tr in transforms:
        for g in ("airm", "euclid"):
            d = mc.distance(data, tr, g)
            obs = em.recurrence_shares(d, day, BINS)
            # the same interval as em.recurrence_bootstrap with N_BOOT draws, split over the worker processes
            parts = Parallel(n_jobs=mc.N_JOBS)(delayed(_rec_job)(d, day, mc.SEED + 17 * j) for j in range(mc.N_JOBS))
            for key in obs:
                bs = np.concatenate([np.asarray(p[key]["boot"]) for p in parts])[:N_BOOT]
                lo, hi = key.split("_")
                rows.append({"config": data.name, "transform": tr, "geometry": g, "period": "four years", "lag_lo": int(lo), "lag_hi": int(hi),
                             "share": obs[key], "q05": float(np.nanquantile(bs, 0.05)), "q95": float(np.nanquantile(bs, 0.95))})
            # inside each period, with its own 10% threshold
            for name, sl in (("earlier", slice(0, n_early * k)), ("later", slice(n_early * k, None))):
                sub = em.recurrence_shares(d[sl, sl], day[sl] - day[sl][0], BINS)
                for key, v in sub.items():
                    lo, hi = key.split("_")
                    rows.append({"config": data.name, "transform": tr, "geometry": g, "period": name, "lag_lo": int(lo), "lag_hi": int(hi), "share": v})
            if k == 1:
                iu = np.triu_indices(len(d), 1)
                mats[f"{tr}_{g}"] = d <= np.quantile(d[iu], 0.10)
    return rows, mats


def variogram(data: mc.Data, transforms) -> tuple[list[dict], dict]:
    rows, verdict = [], {}
    n, k = len(data.x), data.per_day
    lagmat = None
    for tr in transforms:
        d2 = mc.distance(data, tr, "airm") ** 2
        v = em.variogram(d2, k, LAGS)
        for h, s in v.items():
            idx = em.block_bootstrap_days(len(s), min(BLOCK, len(s)), N_BOOT, np.random.default_rng(mc.SEED + h))
            bm = s[idx].mean(1)
            rows.append({"config": data.name, "transform": tr, "lag_days": h, "mean_d2": float(s.mean()), "q05": float(np.quantile(bm, 0.05)),
                         "q95": float(np.quantile(bm, 0.95)), "n_start_days": len(s)})
        ref, far = (LAGS[-4], LAGS[-2:]) if not DRY else (250, (350, 450))
        ratios = {f"{h}_over_{ref}": em.ratio_interval(v[h], v[ref], N_BOOT, BLOCK, mc.SEED + h) for h in far}
        base = 250 if not DRY else 120
        ratios[f"{ref}_over_{base}"] = em.ratio_interval(v[ref], v[base], N_BOOT, BLOCK, mc.SEED)
        plateau = all(abs(ratios[f"{h}_over_{ref}"]["ratio"] - 1) <= PLATEAU_TOL for h in far)
        direction = "plateau" if plateau else "rising" if ratios[f"{far[-1]}_over_{ref}"]["ratio"] > 1 + PLATEAU_TOL else \
            "falling" if ratios[f"{far[-1]}_over_{ref}"]["ratio"] < 1 - PLATEAU_TOL else "mixed"
        # not in the written procedure (added because the longest lag has few start days): all pairs in bands of lags
        if lagmat is None:
            dd = data.series.day
            same = data.series.slot[:, None] == data.series.slot[None]
            lagmat = np.where(same, np.abs(dd[:, None] - dd[None]), -1)
        bands = ((1, 5), (6, 20), (21, 60), (61, 120), (121, 250), (251, 400), (401, 550), (551, 700), (701, 850), (851, 983))
        band_means = {f"{lo}_{hi}": float(d2[(lagmat >= lo) & (lagmat <= hi)].mean()) for lo, hi in bands if ((lagmat >= lo) & (lagmat <= hi)).any()}
        verdict[tr] = {"ratios": ratios, "plateau_rule": direction, "band_means_all_pairs": band_means}
    return rows, verdict


def segmentation(data: mc.Data, n_early: int) -> dict:
    """Breaks per period (2, 3, 4) and the joint segmentation of all days with 1..10 breaks."""
    k = data.per_day
    x = data.matrices("deslot_unitdet")
    dates = data.series.dates.astype("datetime64[D]")
    res = {"per_period": {}, "joint": {}}
    for name, sl, off in (("earlier", slice(0, n_early * k), 0), ("later", slice(n_early * k, None), n_early)):
        w = day_tangent(x[sl], k)
        rss0 = float(((w - w.mean(0)) ** 2).sum())
        res["per_period"][name] = {}
        for m in (2, 3, 4):
            br, rss = em.best_segmentation(w, m)
            res["per_period"][name][m] = {"breaks": [int(b) for b in br], "dates": [str(dates[off + b]) for b in br], "r2": 1 - rss / rss0}
    w = day_tangent(x, k)
    rss0 = float(((w - w.mean(0)) ** 2).sum())
    for m in range(1, 11):
        br, rss = em.best_segmentation(w, m)
        res["joint"][m] = {"dates": [str(dates[b]) for b in br], "r2": 1 - rss / rss0}
    return res


def return_test(data: mc.Data, seg: dict, n_early: int, m: int, n_boot: int, n_perm: int) -> dict:
    """Daily series: the level-removed daily matrices. Intraday series: the windows with level and time of day
    removed, with breaks and block lengths converted from days to windows."""
    k = data.per_day
    x = data.matrices("unitdet" if k == 1 else "deslot_unitdet")
    be = [b * k for b in seg["per_period"]["earlier"][m]["breaks"]]
    bl = [b * k for b in seg["per_period"]["later"][m]["breaks"]]
    r = em.epoch_return_test(x, be, bl, n_early * k, n_boot=n_boot, n_perm=n_perm, boot_block=10 * k, perm_block=20 * k,
                             seed=mc.SEED, n_jobs=mc.N_JOBS)
    dates = data.series.dates.astype("datetime64[D]")
    edges = [0] + seg["per_period"]["earlier"][m]["breaks"] + [n_early] + [n_early + b for b in seg["per_period"]["later"][m]["breaks"]] + [data.n_days]
    r["epochs"] = [{"name": (f"E{i + 1}" if i <= m else f"L{i - m}"), "first": str(dates[a]), "last": str(dates[b - 1]), "days": int(b - a)}
                   for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    for q in r["later"]:
        q["later_epoch_name"] = f"L{q['later_epoch'] + 1}"
        q["nearest_earlier_name"] = f"E{q['nearest_earlier_epoch'] + 1}"
    return r


def neighbour_shares(data: mc.Data, seg: dict, n_early: int) -> list[dict]:
    """For the points of each later epoch: share of their 10 nearest neighbours (shape, AIRM and Euclidean) that
    lie in the earlier period more than 250 days away. Chance = the share of such points among all others."""
    k = data.per_day
    day = data.series.day
    lab = em.epoch_labels(seg["per_period"]["later"][BREAKS_PER_PERIOD]["breaks"], data.n_days - n_early)
    rows = []
    for g in ("airm", "euclid"):
        d = mc.distance(data, "deslot_unitdet", g)
        nn = em.knn_indices(d, 10)
        for e in range(BREAKS_PER_PERIOD + 1):
            pts = np.flatnonzero(day >= n_early)[lab[day[day >= n_early] - n_early] == e]
            far_early = (day[nn[pts]] < n_early) & (np.abs(day[nn[pts]] - day[pts][:, None]) > 250)
            elig = (day[None, :] < n_early) & (np.abs(day[None, :] - day[pts][:, None]) > 250)
            rows.append({"config": data.name, "geometry": g, "later_epoch": f"L{e + 1}", "share_of_10nn_in_earlier_period_250_days_away": float(far_early.mean()),
                         "chance": float(elig.mean()), "share_of_points_with_any": float((far_early.sum(1) > 0).mean())})
    return rows


def named_states(data: mc.Data, n_early: int) -> tuple[pd.DataFrame, dict]:
    d = dict(data.desc)
    for key in [q for q in d if q.startswith("logvar_")]:
        d["rel_" + key] = d[key] - d["mean_log_var"]
    k = data.per_day
    daily = pd.DataFrame({n: d[n].reshape(-1, k).mean(1) for n in NAMED}, index=pd.DatetimeIndex(data.series.dates.astype("datetime64[D]")))
    roll = daily.rolling(ROLL).mean()
    res = {}
    early = roll.iloc[:n_early].dropna()
    late = roll.iloc[n_early:]
    for n in NAMED:
        res[n] = {"earlier_min": float(early[n].min()), "earlier_min_window_ends": str(early[n].idxmin().date()),
                  "earlier_max": float(early[n].max()), "earlier_max_window_ends": str(early[n].idxmax().date()),
                  "later_min": float(late[n].min()), "later_min_window_ends": str(late[n].idxmin().date()),
                  "later_max": float(late[n].max()), "later_max_window_ends": str(late[n].idxmax().date()),
                  "earlier_mean": float(daily[n].iloc[:n_early].mean()), "later_mean": float(daily[n].iloc[n_early:].mean())}
        if n in THRESHOLDS:
            side, half, full = THRESHOLDS[n]
            hit = (early[n] <= half) if side == "below" else (early[n] >= half)
            hit_full = (early[n] <= full) if side == "below" else (early[n] >= full)
            res[n].update({"threshold_halfway": half, "full_level": full, "precedent_at_halfway": bool(hit.any()),
                           "windows_at_halfway": int(hit.sum()), "first_window_end": str(early.index[hit][0].date()) if hit.any() else None,
                           "last_window_end": str(early.index[hit][-1].date()) if hit.any() else None,
                           "precedent_at_full_level": bool(hit_full.any()), "windows_at_full_level": int(hit_full.sum())})
    return roll, res


# ------------------------------------------------------------------------------------------------ figures

def trajectory_figure(plt, data: mc.Data, seg: dict, n_early: int, path) -> dict:
    """PHATE and classical MDS of the level-removed daily matrices, AIRM beside Euclidean, coloured by date."""
    k = data.per_day
    dates = data.series.dates.astype("datetime64[D]")
    marks = [(b, str(dates[b])) for b in seg["per_period"]["earlier"][BREAKS_PER_PERIOD]["breaks"]] + \
            [(n_early + b, str(dates[n_early + b])) for b in seg["per_period"]["later"][BREAKS_PER_PERIOD]["breaks"]]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))
    stats = {}
    t3 = np.c_[data.t_frac, data.t_frac ** 2, data.t_frac ** 3]
    for c, g in enumerate(("airm", "euclid")):
        d = mc.distance(data, "deslot_unitdet", g)
        emb = {"PHATE": em.phate_embed(d, 2, knn=10, decay=40.0, seed=mc.SEED)[0], "classical MDS": em.classical_mds(d, 2).coords}
        for r, (name, y) in enumerate(emb.items()):
            ax = axes[r, c]
            sc = mc.scatter(ax, y, data, "date", s=7 if k == 1 else 3, colorbar=False)
            yd = y.reshape(-1, k, 2).mean(1)
            sm = pd.DataFrame(yd).rolling(20, center=True, min_periods=10).mean().to_numpy()
            ax.plot(sm[:, 0], sm[:, 1], color="black", lw=0.6, alpha=0.6, zorder=4)
            for i, (b, lab) in enumerate(marks):
                ax.scatter(*sm[b], s=95, marker="D", facecolors="white", edgecolors="black", linewidths=0.9, zorder=6)
                ax.annotate(str(i + 1), sm[b], fontsize=6.5, ha="center", va="center", zorder=7, fontweight="bold")
            ax.scatter(*sm[n_early], s=120, marker="*", facecolors="tab:red", edgecolors="black", linewidths=0.6, zorder=6)
            w = y.var(0) / y.var(0).sum()
            stats[f"{name}_{g}"] = {"r2_cubic_time": float((w * r2(y, t3)).sum()),
                                    "share_of_variance_from_5_farthest_points": float(np.sort(((y - y.mean(0)) ** 2).sum(1))[-5:].sum() / ((y - y.mean(0)) ** 2).sum())}
            ax.set_title(f"{mc.GEO_LABEL[g].capitalize()} distances, {name}", fontsize=9)
            far = stats[f"{name}_{g}"]["share_of_variance_from_5_farthest_points"]
            ax.text(0.99, 0.01, f"R$^2$ on a cubic in time {stats[f'{name}_{g}']['r2_cubic_time']:.2f}; the 5 farthest days carry {far:.0%} of the variance",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("date")
    mc.date_ticks(cb, data, 9)
    cb.outline.set_visible(False)
    what = "daily covariance matrices" if k == 1 else "70-minute covariance matrices"
    fig.suptitle(f"Four years of {what} of 18 futures, level{'' if k == 1 else ' and time of day'} removed ({data.name}, {data.n_days} days).\n"
                 "Line: 20-day moving average of the coordinates. Star: junction of the two periods (2024-11). Diamonds: the three least-squares "
                 "breaks of each two-year period:\n" + ",  ".join(f"{i + 1}: {lab}" for i, (_, lab) in enumerate(marks)), fontsize=8.5, y=0.995)
    fig.savefig(path)
    plt.close(fig)
    return stats


def recurrence_figure(plt, data: mc.Data, mats: dict, n_early: int, path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    ticks = np.arange(0, data.n_days, 120)
    lab = [str(data.series.dates[t].astype("datetime64[M]")) for t in ticks]
    for ax, (key, rec) in zip(axes.ravel(), mats.items()):
        tr, g = key.rsplit("_", 1)
        ax.imshow(rec, cmap="Greys", origin="lower", interpolation="nearest")
        ax.axvline(n_early, color="tab:red", lw=0.6)
        ax.axhline(n_early, color="tab:red", lw=0.6)
        ax.set_xticks(ticks)
        ax.set_xticklabels(lab, rotation=45)
        ax.set_yticks(ticks)
        ax.set_yticklabels(lab)
        ax.set_title(f"{mc.GEO_LABEL[g].capitalize()}, {'raw' if tr == 'raw' else 'level removed'}: closest 10% of pairs", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def variogram_figure(plt, vg: pd.DataFrame, path) -> None:
    configs = list(vg.config.unique())
    fig, axes = plt.subplots(1, len(configs), figsize=(4.6 * len(configs), 3.3), squeeze=False)
    for ax, config in zip(axes[0], configs):
        for tr, col in (("raw", "tab:gray"), ("deslot_unitdet", "tab:blue")):
            q = vg[(vg.config == config) & (vg["transform"] == tr)]
            if len(q):
                ax.plot(q.lag_days, q.mean_d2, "o-", color=col, ms=3, lw=1, label="raw" if tr == "raw" else "level and time of day removed")
                ax.fill_between(q.lag_days, q.q05, q.q95, color=col, alpha=0.2, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("lag (trading days)")
        ax.set_ylabel("mean squared AIRM distance")
        ax.set_title(f"{config}: variogram (band: 90% block-bootstrap interval)", fontsize=9)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def matrix_figures(plt, data: mc.Data, ret: dict, n_early: int, path_epoch, path_month) -> dict:
    dm = np.asarray(ret["epoch_mean_distances"])
    names = [e["name"] + "\n" + e["first"][:7] for e in ret["epochs"]]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(dm, cmap="viridis")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=6.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6.5)
    for i in range(len(dm)):
        for j in range(len(dm)):
            ax.text(j, i, f"{dm[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if dm[i, j] < dm.max() * 0.6 else "black")
    ke = ret["n_early_epochs"]
    ax.axvline(ke - 0.5, color="tab:red", lw=0.8)
    ax.axhline(ke - 0.5, color="tab:red", lw=0.8)
    fig.colorbar(im, ax=ax, label="AIRM distance between epoch Frechet means")
    ax.set_title(f"{data.name}, level removed: distances between epochs", fontsize=9)
    fig.tight_layout()
    fig.savefig(path_epoch)
    plt.close(fig)
    out = {}
    if data.per_day == 1:
        x = data.matrices("unitdet")
        months = data.date.astype("datetime64[M]")
        um = np.unique(months)
        means = np.stack([em.frechet_mean_safe(x[months == m]) for m in um])
        dmm = airm.pairwise_dist(means)
        dmm = (dmm + dmm.T) / 2
        np.fill_diagonal(dmm, 0.0)
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        im = ax.imshow(dmm, cmap="viridis")
        ax.set_xticks(range(0, len(um), 4))
        ax.set_xticklabels([str(m) for m in um[::4]], rotation=60)
        ax.set_yticks(range(0, len(um), 4))
        ax.set_yticklabels([str(m) for m in um[::4]])
        fig.colorbar(im, ax=ax, label="AIRM distance between monthly Frechet means")
        ax.set_title(f"{data.name}, level removed: distances between months", fontsize=9)
        fig.tight_layout()
        fig.savefig(path_month)
        plt.close(fig)
        # for each later month: the nearest earlier month at least 12 months before, against its two neighbours
        first_late = int(np.searchsorted(um, data.date[n_early].astype("datetime64[M]")))
        rows = []
        for i in range(first_late, len(um)):
            cand = np.arange(0, min(first_late, i - 11))
            j = cand[np.argmin(dmm[i, cand])]
            nb = [q for q in (i - 1, i + 1) if 0 <= q < len(um)]
            rows.append({"month": str(um[i]), "nearest_earlier_month": str(um[j]), "d_nearest_earlier": float(dmm[i, j]),
                         "d_neighbour_months": float(dmm[i, nb].mean()), "d_median_to_earlier_months": float(np.median(dmm[i, cand]))})
        out = {"months": [str(m) for m in um], "dist": dmm, "later_months": rows}
    return out


def rolling_figure(plt, roll: pd.DataFrame, seg: dict, data: mc.Data, n_early: int, path) -> None:
    dates = data.series.dates.astype("datetime64[D]")
    marks = [dates[b] for b in seg["per_period"]["earlier"][BREAKS_PER_PERIOD]["breaks"]] + \
            [dates[n_early + b] for b in seg["per_period"]["later"][BREAKS_PER_PERIOD]["breaks"]]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.2), sharex=True)
    for n, col, lab in (("corr_energy_metals", "tab:blue", "energy-metals correlation"), ("corr_energy_equity", "tab:orange", "energy-equity correlation")):
        axes[0].plot(roll.index, roll[n], color=col, lw=1, label=lab)
    axes[0].axhline(THRESHOLDS["corr_energy_metals"][1], color="tab:blue", lw=0.6, ls=":")
    axes[0].axhline(0, color="black", lw=0.4)
    axes[0].set_ylabel(f"{ROLL}-day mean correlation")
    for n, col, lab in (("rel_logvar_SI", "tab:gray", "silver"), ("rel_logvar_GC", "goldenrod", "gold"), ("rel_logvar_CL", "black", "crude oil")):
        axes[1].plot(roll.index, roll[n], color=col, lw=1, label=lab)
    axes[1].axhline(THRESHOLDS["rel_logvar_SI"][1], color="tab:gray", lw=0.6, ls=":")
    axes[1].set_ylabel(f"{ROLL}-day mean log variance\nrelative to the 18-asset mean")
    for ax in axes:
        for m in marks:
            ax.axvline(m.astype(object), color="black", lw=0.6, ls="--")
        ax.axvline(dates[n_early].astype(object), color="tab:red", lw=0.8)
        ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 0.98), borderaxespad=0.0)
    fig.suptitle(f"{data.name}: {ROLL}-day rolling means. Dashed: least-squares breaks of each period; red: junction of the periods; "
                      "dotted: thresholds fixed in advance", fontsize=8, y=0.995)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    out = mc.out_dir("m12_four_years" + ("_dry" if DRY else ""))
    plt = mc.setup_matplotlib()
    if "--figure-only" in sys.argv:          # redraw the trajectory figures from the stored segmentation; no statistic is recomputed
        import json
        stored = json.loads((out / "results.json").read_text())
        for config in CONFIGS:
            data = mc.load(config)
            seg = stored[config]["segmentation"]
            seg["per_period"] = {p: {int(m): v for m, v in d.items()} for p, d in seg["per_period"].items()}
            fname = "four_year_trajectory.png" if config == CONFIGS[0] else f"four_year_trajectory_{config}.png"
            print(config, trajectory_figure(plt, data, seg, stored[config]["n_early"], out / fname), flush=True)
        return
    results, rec_rows, vg_rows, nn_rows, ret_rows = {}, [], [], [], []
    for config in CONFIGS:
        data = mc.load(config)
        k = data.per_day
        n_early = n_early_days(data)
        transforms = ("raw", "deslot_unitdet") if k == 1 else ("deslot_unitdet",)
        dates = data.series.dates.astype("datetime64[D]")
        print(config, "days", data.n_days, "earlier", n_early, str(dates[0]), "..", str(dates[n_early - 1]), "| later", str(dates[n_early]), "..", str(dates[-1]), flush=True)
        res = {"n_days": data.n_days, "n_early": n_early, "junction": str(dates[n_early])}

        seg = segmentation(data, n_early)
        res["segmentation"] = seg
        print("  breaks per period:", {p: v[BREAKS_PER_PERIOD]["dates"] for p, v in seg["per_period"].items()}, flush=True)
        print("  joint R2 by number of breaks:", [round(seg["joint"][m]["r2"], 3) for m in range(1, 11)], "| seven breaks:", seg["joint"][7]["dates"], flush=True)

        rows, mats = recurrence(data, transforms, n_early)
        rec_rows += rows
        if mats:
            recurrence_figure(plt, data, mats, n_early, out / f"recurrence_{config}.png")
        print(pd.DataFrame(rows).query("period == 'four years'").pivot_table(index=["transform", "geometry"], columns="lag_lo", values="share").round(4).to_string(), flush=True)

        rows, verdict = variogram(data, transforms)
        vg_rows += rows
        res["variogram"] = verdict
        print("  variogram:", {tr: (v["plateau_rule"], {a: [round(b[q], 3) for q in ("ratio", "q05", "q95")] for a, b in v["ratios"].items()}) for tr, v in verdict.items()}, flush=True)

        res["return_test"] = {}
        for m in (BREAKS_PER_PERIOD, 2, 4):
            main_run = m == BREAKS_PER_PERIOD
            r = return_test(data, seg, n_early, m, N_BOOT if main_run else 200, N_PERM if main_run else 200)
            res["return_test"][m] = r
            for q in r["later"]:
                ret_rows.append({"config": config, "breaks_per_period": m, **{a: b for a, b in q.items()},
                                 "later_epoch_first": r["epochs"][r["n_early_epochs"] + q["later_epoch"]]["first"],
                                 "nearest_earlier_first": r["epochs"][q["nearest_earlier_epoch"]]["first"],
                                 "nearest_earlier_last": r["epochs"][q["nearest_earlier_epoch"]]["last"]})
            print(f"  return test, {m} breaks per period:", [(q["later_epoch_name"], q["nearest_earlier_name"], round(q["rho"], 2), round(q["rho_q05"], 2),
                                                                round(q["rho_q95"], 2), round(q["p_perm"], 3), round(q["d_nearest_over_same_state"], 1), q["verdict"]) for q in r["later"]], flush=True)
        ret = res["return_test"][BREAKS_PER_PERIOD]
        res["month_means"] = matrix_figures(plt, data, ret, n_early, out / f"epoch_distances_{config}.png", out / f"month_distances_{config}.png")
        nn_rows += neighbour_shares(data, seg, n_early)

        roll, named = named_states(data, n_early)
        res["named_states"] = named
        roll.to_csv(out / f"rolling_{config}.csv", float_format="%.4f")
        rolling_figure(plt, roll, seg, data, n_early, out / f"named_states_{config}.png")
        print("  named states:", {n: {a: b for a, b in v.items() if a in ("earlier_min", "earlier_min_window_ends", "earlier_max", "earlier_max_window_ends",
                                                                         "precedent_at_halfway", "precedent_at_full_level")} for n, v in named.items() if n in THRESHOLDS}, flush=True)

        fname = "four_year_trajectory.png" if config == CONFIGS[0] else f"four_year_trajectory_{config}.png"
        res["trajectory"] = trajectory_figure(plt, data, seg, n_early, out / fname)
        print("  trajectory:", res["trajectory"], flush=True)
        results[config] = res
        mc.save_json(out / "results.json", results)

    pd.DataFrame(rec_rows).to_csv(out / "recurrence.csv", index=False, float_format="%.5f")
    vg = pd.DataFrame(vg_rows)
    vg.to_csv(out / "variogram.csv", index=False, float_format="%.5f")
    variogram_figure(plt, vg, out / "variogram.png")
    pd.DataFrame(nn_rows).to_csv(out / "neighbours_in_earlier_period.csv", index=False, float_format="%.4f")
    pd.DataFrame(ret_rows).to_csv(out / "return_test.csv", index=False, float_format="%.4f")
    mc.save_json(out / "results.json", results)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(nn_rows).round(3).to_string())


if __name__ == "__main__":
    main()
