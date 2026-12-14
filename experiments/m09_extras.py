"""Four smaller questions about the trajectory.

1. Speed. s_t = d_AIRM(S_t, S_{t-1}) between consecutive days, split exactly into the level step and the
   shape step (s^2 = shape^2 + n dlevel^2). How large is it against the sampling-noise floor (two Wishart draws
   of the same matrix, degrees of freedom matched in m01), which days are the fastest, is it persistent, and
   does today's shape step say anything about tomorrow's level or tomorrow's step beyond today's level
   (ordinary least squares with Newey-West standard errors; in-sample, a description, not a forecast)?
2. Recurrence plots. For which pairs of days is the distance below its 10% quantile, under the affine-invariant
   and the Euclidean distance; share of the recurrences by time lag.
3. Topology. Is there a loop (a one-dimensional hole) in the cloud, as a daily cycle would produce if the path
   through the session returned to where it started? Persistent homology (H1) of (a) the slot-by-block Frechet
   means (noise averaged out) and (b) a max-min subsample of the cloud, against tangent-Gaussian null clouds
   of the same size and covariance. Also the distance matrix between the slot means (does the last window of
   the session come back towards the first?).
4. Distance-based analysis of variance (PERMANOVA): share of the dispersion between weekdays (whole days
   permuted inside each full week), between slots of the day (permuted inside each day), and between calendar
   months and 10-day blocks (the R^2 is the point there; a free permutation only tests that time order matters).
5. Which assets carry the Euclidean distance for a typical pair of windows (m01 reports the share of the sum
   over all pairs, which a few extreme days dominate).

    py -m experiments.m09_extras          (needs the package ripser, installed in the project venv for this)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments import m_common as mc
from spdcov import airm
from spdcov import embed as em

N_NULL_PH = 40
N_PERM = 499


# ------------------------------------------------------------------------------------------------------ speed

def newey_west(x: np.ndarray, y: np.ndarray, lags: int = 10) -> tuple[np.ndarray, np.ndarray, float]:
    """OLS coefficients, Newey-West t statistics and R^2 (x includes the constant)."""
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    e = y - x @ b
    xe = x * e[:, None]
    s = xe.T @ xe
    for l in range(1, lags + 1):
        g = xe[l:].T @ xe[:-l]
        s += (1 - l / (lags + 1)) * (g + g.T)
    xx = np.linalg.inv(x.T @ x)
    cov = xx @ s @ xx
    return b, b / np.sqrt(np.diag(cov)), float(1 - e.var() / y.var())


def acf(v: np.ndarray, lag: int) -> float:
    v = v - v.mean()
    return float((v[lag:] * v[:-lag]).sum() / (v ** 2).sum())


def speed(out, plt) -> dict:
    data = mc.load("daily")
    x, n = data.x, data.n
    lev = data.desc["level"]
    step = airm.dist(x[1:], x[:-1])
    shape = airm.dist(em.unit_det(x[1:]), em.unit_det(x[:-1]))
    dlev = np.sqrt(n) * np.abs(np.diff(lev))
    assert np.allclose(step ** 2, shape ** 2 + dlev ** 2, rtol=1e-6)
    # noise floor: two independent Wishart draws around the same matrix, degrees of freedom = the number of
    # one-minute returns in a daily matrix (m01: the measured noise of a daily matrix is 1.33 times this in d^2)
    rng = np.random.default_rng(mc.SEED)
    nu = float(data.series.window)
    w = em.wishart_cloud(np.eye(n), nu, 2000, rng, centre=False)
    floor = airm.dist(w[:1000], w[1000:])
    floor_shape = airm.dist(em.unit_det(w[:1000]), em.unit_det(w[1000:]))
    dates = data.date[1:]
    order = np.argsort(-step)[:15]
    top = pd.DataFrame({"date": dates[order].astype(str), "step": step[order], "shape_step": shape[order], "level_step": dlev[order],
                        "event": [mc.EVENTS.get(str(d), ("", True))[0] for d in dates[order]],
                        "day_after_event": [mc.EVENTS.get(str(data.date[i]), ("", True))[0] for i in order]})
    top.to_csv(out / "speed_top_days.csv", index=False, float_format="%.3f")
    ev = [i - 1 for idx in mc.event_indices(data).values() for i in idx if i >= 1]
    rank = {str(dates[i]): int((step > step[i]).sum()) + 1 for i in ev}
    # regressions: tomorrow's level on today's level (+ today's shape step); tomorrow's step on today's step and level
    y1, x1 = lev[2:], np.c_[np.ones(len(lev) - 2), lev[1:-1]]
    b0, t0, r0 = newey_west(x1, y1)
    b1, t1, r1 = newey_west(np.c_[x1, shape[:-1]], y1)
    b1b, t1b, r1b = newey_west(np.c_[x1, shape[:-1], dlev[:-1]], y1)
    y2 = shape[1:]
    b2, t2, r2 = newey_west(np.c_[np.ones(len(y2)), shape[:-1]], y2)
    b3, t3, r3 = newey_west(np.c_[np.ones(len(y2)), shape[:-1], lev[1:-1]], y2)
    res = {"n_steps": len(step), "median_step": float(np.median(step)), "median_shape_step": float(np.median(shape)), "median_level_step": float(np.median(dlev)),
           "share_of_squared_step_from_level": float((dlev ** 2).sum() / (step ** 2).sum()),
           "noise_floor_median_step": float(np.median(floor)), "noise_floor_median_shape_step": float(np.median(floor_shape)), "noise_floor_nu": nu,
           "median_squared_shape_step_over_floor": float(np.median(shape ** 2) / np.median(floor_shape ** 2)),
           "acf_step": {l: acf(step, l) for l in (1, 5, 20)}, "acf_shape_step": {l: acf(shape, l) for l in (1, 5, 20)},
           "acf_level": {l: acf(lev, l) for l in (1, 5, 20)},
           "corr_shape_step_level": float(np.corrcoef(shape, lev[1:])[0, 1]), "corr_shape_step_level_step": float(np.corrcoef(shape, dlev)[0, 1]),
           "event_day_rank_of_step": rank,
           "next_level_on_level": {"coef": b0, "t": t0, "r2": r0},
           "next_level_on_level_and_shape_step": {"coef": b1, "t": t1, "r2": r1},
           "next_level_on_level_shape_step_level_step": {"coef": b1b, "t": t1b, "r2": r1b},
           "next_shape_step_on_shape_step": {"coef": b2, "t": t2, "r2": r2},
           "next_shape_step_on_shape_step_and_level": {"coef": b3, "t": t3, "r2": r3}}
    fig, ax = plt.subplots(figsize=(9, 3))
    dd = dates.astype(object)
    ax.plot(dd, step, lw=0.7, color="black", label="AIRM step from the previous day")
    ax.plot(dd, shape, lw=0.7, color="tab:blue", label="shape step (unit determinant)")
    ax.plot(dd, dlev, lw=0.7, color="tab:orange", label="level step")
    ax.axhline(np.median(floor), color="grey", ls="--", lw=0.8, label="Gaussian sampling-noise floor (median)")
    for day in mc.EVENTS:
        ax.axvline(np.datetime64(day).astype(object), color="tab:red", lw=0.4, alpha=0.6)
    ax.set_ylabel("affine-invariant distance")
    ax.set_title("daily: speed of the covariance trajectory (red lines: event days)", fontsize=9)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "speed.png")
    plt.close(fig)
    return res


# ------------------------------------------------------------------------------------------------- recurrence

def recurrence(out, plt) -> dict:
    data = mc.load("daily")
    res = {}
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    lag = np.abs(np.arange(data.n_days)[:, None] - np.arange(data.n_days)[None])
    iu = np.triu_indices(data.n_days, 1)
    for r, tr in enumerate(("raw", "deslot_unitdet")):
        for c, g in enumerate(("airm", "euclid")):
            d = mc.distance(data, tr, g)
            thr = np.quantile(d[iu], 0.10)
            rec = d <= thr
            res[f"{tr}_{g}"] = {f"share_of_pairs_recurrent_lag_{lo}_{hi}": float(rec[iu][(lag[iu] >= lo) & (lag[iu] <= hi)].mean())
                                for lo, hi in ((1, 5), (6, 20), (21, 60), (61, 120), (121, 250), (251, 462))}
            # share of days with no recurrence at all beyond lag 20 (days that are unlike any other period)
            far = rec & (lag > 20)
            res[f"{tr}_{g}"]["share_of_days_without_recurrence_beyond_20_days"] = float((far.sum(1) == 0).mean())
            ax = axes[r, c]
            ax.imshow(rec, cmap="Greys", origin="lower", interpolation="nearest")
            ticks = np.arange(0, data.n_days, 80)
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(data.series.dates[t].astype("datetime64[M]")) for t in ticks], rotation=45)
            ax.set_yticks(ticks)
            ax.set_yticklabels([str(data.series.dates[t].astype("datetime64[M]")) for t in ticks])
            ax.set_title(f"{mc.GEO_LABEL[g]}, {'raw' if tr == 'raw' else 'level removed'}: closest 10% of pairs", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "recurrence_daily.png")
    plt.close(fig)
    return res


# --------------------------------------------------------------------------------------------------- topology

def _h1(d: np.ndarray) -> tuple[float, float]:
    """Largest H1 lifetime and largest death / birth ratio of the Rips filtration of a distance matrix."""
    from ripser import ripser
    dgm = ripser(d, distance_matrix=True, maxdim=1)["dgms"][1]
    if len(dgm) == 0:
        return 0.0, 1.0
    return float((dgm[:, 1] - dgm[:, 0]).max()), float((dgm[:, 1] / dgm[:, 0]).max())


def _maxmin(d: np.ndarray, m: int, seed: int) -> np.ndarray:
    idx = [int(np.random.default_rng(seed).integers(len(d)))]
    dist = d[idx[0]].copy()
    for _ in range(m - 1):
        idx.append(int(dist.argmax()))
        dist = np.minimum(dist, d[idx[-1]])
    return np.array(idx)


_fmean = em.frechet_mean_safe


def _block_slot_means(x: np.ndarray, day: np.ndarray, slot: np.ndarray, block: int) -> np.ndarray:
    blk = day // block
    return np.stack([_fmean(x[(blk == b) & (slot == s)]) for b in np.unique(blk) for s in np.unique(slot)])


def _ph_null(seed: int, x: np.ndarray, mean: np.ndarray, day: np.ndarray, slot: np.ndarray, block: int, m: int) -> dict:
    rng = np.random.default_rng(seed)
    s = em.tangent_gaussian_null(x, rng, mean=mean)
    a = _h1(airm.pairwise_dist(_block_slot_means(s, day, slot, block)))
    d = airm.pairwise_dist(s[rng.choice(len(s), min(len(s), 600), replace=False)])
    b = _h1(d[np.ix_(*(2 * [_maxmin(d, m, seed)]))])
    return {"means": a, "cloud": b}


def topology(out, plt) -> dict:
    res = {}
    for config, tr in (("six35", "raw"), ("six35", "unitdet"), ("w70", "unitdet")):
        data = mc.load(config)
        x = data.matrices(tr)
        day, slot = data.series.day, data.series.slot
        block, m = 20, 150
        sm = em.slot_means(x, slot)
        dsm = airm.pairwise_dist(sm)
        means = _block_slot_means(x, day, slot, block)
        obs_means = _h1(airm.pairwise_dist(means))
        rng = np.random.default_rng(mc.SEED)
        sub = rng.choice(len(x), min(len(x), 600), replace=False)
        d = airm.pairwise_dist(x[sub], n_jobs=mc.N_JOBS)
        obs_cloud = _h1(d[np.ix_(*(2 * [_maxmin(d, m, mc.SEED)]))])
        null = Parallel(n_jobs=mc.N_JOBS)(delayed(_ph_null)(mc.SEED + 1 + b, x, airm.frechet_mean(x), day, slot, block, m) for b in range(N_NULL_PH))
        key = f"{config}_{tr}"
        res[key] = {"slot_mean_distances": dsm,
                    "first_to_last_slot_over_largest_slot_distance": float(dsm[0, -1] / dsm.max()),
                    "path_length_over_first_to_last": float(sum(dsm[i, i + 1] for i in range(len(dsm) - 1)) / dsm[0, -1])}
        for name, obs in (("means", obs_means), ("cloud", obs_cloud)):
            nl = np.array([q[name] for q in null])
            res[key][f"h1_{name}"] = {"max_lifetime": obs[0], "null_mean_lifetime": float(nl[:, 0].mean()), "null_q95_lifetime": float(np.quantile(nl[:, 0], 0.95)),
                                      "p_lifetime": float((1 + (nl[:, 0] >= obs[0]).sum()) / (len(nl) + 1)),
                                      "max_death_over_birth": obs[1], "null_q95_death_over_birth": float(np.quantile(nl[:, 1], 0.95)),
                                      "p_death_over_birth": float((1 + (nl[:, 1] >= obs[1]).sum()) / (len(nl) + 1))}
        print(key, {k: v for k, v in res[key].items() if k != "slot_mean_distances"}, flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, key in zip(axes, ("six35_raw", "six35_unitdet")):
        im = ax.imshow(res[key]["slot_mean_distances"], cmap="viridis")
        ax.set_xlabel("slot of the day")
        ax.set_ylabel("slot of the day")
        ax.set_title(f"six35, {'raw' if key.endswith('raw') else 'level removed'}: AIRM distance between slot means", fontsize=8)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "slot_mean_distances.png")
    plt.close(fig)
    return res


# -------------------------------------------------------------------------------------------------- permanova

def _permanova_job(config: str, tr: str, g: str) -> list[dict]:
    data = mc.load(config)
    d = mc.distance(data, tr, g)
    date_int = data.date.astype("int64")
    week = (date_int + 3) // 7
    rows = []
    full_weeks = np.isin(week, [w for w in np.unique(week) if len(np.unique(data.weekday[week == w])) == 5])
    dd = d[np.ix_(full_weeks, full_weeks)]
    r = em.permanova(dd, data.weekday[full_weeks], N_PERM, mc.SEED, blocks=week[full_weeks], units=data.series.day[full_weeks])
    rows.append({"config": config, "transform": tr, "geometry": g, "factor": "weekday (whole days permuted inside each full week)", **r, "n": int(full_weeks.sum())})
    if data.per_day > 1:
        r = em.permanova(d, data.series.slot, N_PERM, mc.SEED, blocks=data.series.day)
        rows.append({"config": config, "transform": tr, "geometry": g, "factor": "slot of the day (permuted inside each day)", **r, "n": len(d)})
    # contiguous blocks of days: the R^2 is the point (how much of the dispersion is between periods); the free
    # permutation p-value only says that the order of the days matters
    month = data.date.astype("datetime64[M]").astype("int64")
    r = em.permanova(d, month, 99, mc.SEED, units=data.series.day)
    rows.append({"config": config, "transform": tr, "geometry": g, "factor": "calendar month (days permuted freely)", **r, "n": len(d)})
    ten = (data.series.day // 10).astype(int)
    r = em.permanova(d, ten, 99, mc.SEED, units=data.series.day)
    rows.append({"config": config, "transform": tr, "geometry": g, "factor": "10-day block (days permuted freely)", **r, "n": len(d)})
    return rows


def permanova_all(out) -> pd.DataFrame:
    jobs = [(c, tr, g) for c in ("daily", "w70", "six35") for tr in ("raw", "unitdet", "deslot_unitdet") for g in ("airm", "euclid")]
    for c in ("daily", "w70", "six35"):            # fill the distance cache before the workers start
        data = mc.load(c)
        for tr in ("raw", "unitdet", "deslot_unitdet"):
            for g in ("airm", "euclid"):
                mc.distance(data, tr, g)
    res = Parallel(n_jobs=mc.N_JOBS)(delayed(_permanova_job)(*j) for j in jobs)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(out / "permanova.csv", index=False, float_format="%.4f")
    return df


# ------------------------------------------------------------------------------- Euclidean distance, typical pair

def typical_pair_shares(out) -> pd.DataFrame:
    rows = {}
    for config in mc.CONFIGS:
        data = mc.load(config)
        x = data.x
        rng = np.random.default_rng(mc.SEED)
        i, j = rng.integers(len(x), size=20000), rng.integers(len(x), size=20000)
        keep = i != j
        diff2 = (x[i[keep]] - x[j[keep]]) ** 2
        share = diff2.sum(2) / diff2.sum((1, 2))[:, None]        # per pair: share of the squared distance in the rows of each asset
        rows[f"{config}_mean_share"] = share.mean(0)
        rows[f"{config}_median_share"] = np.median(share, 0)
        rows[f"{config}_share_of_pairs_where_largest"] = np.bincount(share.argmax(1), minlength=x.shape[-1]) / len(share)
    cols = {}
    for config in mc.CONFIGS:
        r = list(mc.load(config).series.roots)
        for k in ("mean_share", "median_share", "share_of_pairs_where_largest"):
            cols[f"{config}_{k}"] = pd.Series(rows[f"{config}_{k}"], index=r)
    df = pd.DataFrame(cols)
    df.to_csv(out / "euclid_typical_pair_asset_shares.csv", float_format="%.4f")
    return df


def main() -> None:
    out = mc.out_dir("m09_extras")
    plt = mc.setup_matplotlib()
    pd.set_option("display.width", 250)
    res = {"speed": speed(out, plt)}
    print({k: v for k, v in res["speed"].items()}, flush=True)
    res["recurrence"] = recurrence(out, plt)
    print(res["recurrence"], flush=True)
    sh = typical_pair_shares(out)
    print(sh.round(3).to_string(), flush=True)
    df = permanova_all(out)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    res["topology"] = topology(out, plt)
    mc.save_json(out / "results.json", res)


if __name__ == "__main__":
    main()
