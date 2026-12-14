"""f3c: holonomy of the observed path of covariance matrices. Is it signal or measurement noise, and does it help?

    py -m experiments.f3c_holonomy [config ...] [--jobs 8]

Parallel transport around a closed loop of data points rotates the tangent space; in any flat chart the rotation is
the identity, so the size of the rotation (theta: square root of the sum of squared rotation angles) is a feature
that only the curved geometry has. Loops: the triangle of three consecutive windows, the daily cycle (first window
of a day, through the session, to the first window of the next day, closed by a geodesic; for the daily series a
loop of five days), and loops of eight consecutive steps.

Per configuration (results/f3_transport/c_holonomy/<config>/):
    summary.json   sizes; the small-triangle law theta = ||[U, V]|| / 8; split-half reliability; how much of theta
                   is explained by the step lengths; predictive regressions
    nulls.csv      theta for simulated series: the same number of returns per window drawn (Gaussian, Student t5)
                   around a constant covariance per slot (N0), around a leave-one-out smoothed path over +-2 windows
                   (N1) and over a wider span (N1w); seeds 0, 1, 2
    reorder.csv    loops whose steps are taken in a random order (20 orders per loop, seed 0) against the real order
    windows.csv    per window: date, slot, theta, commutator, step lengths, level
    days.csv       per day: mean triangle theta, the daily cycle theta, level, mean step length
    scores.csv, dm.csv   log-Euclidean EWMA (time of day removed, Stein scale factor, Stein validation) whose weight
                   switches on a lagged feature: holonomy, step length, normalised commutator, a random coin (placebo)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f3_common import CONFIGS, OUT, out_dir, pop_jobs, write_json
from spdcov import airm
from spdcov import diagnostics as dg
from spdcov.airm import expm, logm, sym
from spdcov.data import CONFIGS as DATA_CONFIGS
from spdcov.data import load_panel, standard_folds, standard_series
from spdcov.evaluate import test_index
from spdcov.rcov import shrink_to_diagonal
from spdcov.riem_holonomy import (CondEWMA, angle_norm, cycle_holonomy, loop_rotation, path_frames, reordered_path, rotation,
                                  triangle_features)
from spdcov.riem_models import Deseason
from spdcov.riem_round2 import Align, dm_table, mean_table, per_obs_losses, run_folds, stein_scale

FEATURES = ("none", "hol", "step", "ncomm", "coin")
SEEDS = (0, 1, 2)


def make(per_day: int) -> dict:
    return {f"le_cew_{f}": Deseason(CondEWMA(f, bc=True, val="qlike"), "frtw") for f in FEATURES}


def hac_ols(y: np.ndarray, X: np.ndarray, names: list[str]) -> dict:
    """OLS of y on standardised columns of X with a constant; Newey-West t statistics (lags floor(T^(1/3)))."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    Z = (X - X.mean(0)) / X.std(0)
    Z = np.column_stack([np.ones(len(y)), Z])
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    e = y - Z @ beta
    T = len(y)
    lags = int(np.floor(T ** (1 / 3)))
    u = Z * e[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    bread = np.linalg.inv(Z.T @ Z)
    se = np.sqrt(np.diag(bread @ S @ bread))
    return {"n": T, "r2": float(1 - e.var() / y.var()), "sd_y": float(y.std()),
            "coef": {nm: float(b) for nm, b in zip(names, beta[1:])}, "t": {nm: float(b / s) for nm, b, s in zip(names, beta[1:], se[1:])}}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def half_series(config: str, series):
    """The two half-sample series (alternate one-minute returns of every window, rescaled), same shrinkage."""
    cfg = DATA_CONFIGS[config]
    panel = load_panel()
    if cfg["roots"] is not None:
        panel = panel.select(cfg["roots"])
    r = dg.window_returns(panel.ret, cfg["window"])
    a, b = dg.split_half(r, "oddeven", shrink=cfg["shrink"])
    n = a.shape[-1]
    a, b = a.reshape(-1, n, n), b.reshape(-1, n, n)
    assert len(a) == len(series.cov)
    bad = np.zeros(len(a), bool)                          # a half window in which an asset did not trade is singular
    for x in (a, b):
        w = np.linalg.eigvalsh(x)
        sing = ~(w[:, 0] > 1e-10 * w[:, -1])
        x[sing] = series.cov[sing]                        # placeholder; every triangle that touches it is dropped
        bad |= sing
    tri = bad.copy()
    tri[1:] |= bad[:-1]
    tri[2:] |= bad[:-2]
    return a, b, tri


def smooth_path(series, K: int) -> np.ndarray:
    """Leave-one-out centred mean of the matrix logs over |s - t| <= K, s != t, with the time of day removed and
    put back (alignment of the slots fitted on the whole series: a description, not a forecast)."""
    al = Align("frtw", series.cov, series.slot, np.arange(len(series.cov)))
    L = logm(al.z)
    T = len(L)
    c = np.concatenate([np.zeros((1,) + L.shape[1:]), np.cumsum(L, 0)])
    lo, hi = np.maximum(np.arange(T) - K, 0), np.minimum(np.arange(T) + K + 1, T)
    m = (c[hi] - c[lo] - L) / (hi - lo - 1)[:, None, None]
    return al.inverse(expm(m), np.arange(T))


def const_path(series) -> np.ndarray:
    means = np.stack([airm.frechet_mean(series.cov[series.slot == j]) for j in range(series.per_day)])
    return means[series.slot]


def simulate(sig: np.ndarray, m: int, shrink: float, seed: int, df) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = dg.synthetic_returns(sig, m, rng, df=df)
    c = np.einsum("tmi,tmj->tij", r, r)
    return shrink_to_diagonal(c, shrink) if shrink else c


def loop_stats(cov: np.ndarray, slot: np.ndarray, per_day: int) -> dict:
    f = triangle_features(cov)
    L = per_day if per_day > 1 else 5
    starts = np.flatnonzero(slot == 0)
    cyc = cycle_holonomy(cov, starts, L)
    s8 = np.arange(0, len(cov) - 8, 8)
    c8 = cycle_holonomy(cov, s8, 8)
    return {"theta": float(np.nanmean(f["theta"])), "theta_median": float(np.nanmedian(f["theta"])), "comm": float(np.nanmean(f["comm"])),
            "ncomm": float(np.nanmean(f["ncomm"])), "d1": float(np.nanmean(f["d1"])), "cycle": float(np.nanmean(cyc)), "loop8": float(np.nanmean(c8))}


def reorder_null(cov: np.ndarray, starts: np.ndarray, L: int, n_perm: int = 20, seed: int = 0) -> dict:
    starts = starts[starts + L < len(cov)]
    p = np.stack([cov[starts + i] for i in range(L + 1)], axis=1)
    actual = angle_norm(loop_rotation(p))
    steps = path_frames(p)
    check = reordered_path(p[:, 0], steps, range(L))
    err = float(airm.dist(check[:, -1], p[:, -1]).max())
    rng = np.random.default_rng(seed)
    perm = np.empty((n_perm, len(starts)))
    end_d = np.empty((n_perm, len(starts)))
    for k in range(n_perm):
        order = rng.permutation(L)
        q = reordered_path(p[:, 0], steps, order)
        perm[k] = angle_norm(loop_rotation(q))
        end_d[k] = airm.dist(q[:, -1], p[:, -1])
    pm = perm.mean(0)
    return {"L": L, "loops": len(starts), "theta_actual": float(actual.mean()), "theta_reordered": float(pm.mean()),
            "ratio": float(actual.mean() / pm.mean()), "share_actual_below_reordered": float((actual < pm).mean()),
            "rank_mean": float((perm < actual[None]).mean()),      # 0.5 if the order does not matter
            "endpoint_shift": float(end_d.mean()), "chord": float(airm.dist(p[:, 0], p[:, -1]).mean()), "reconstruction_error": err}


def run_config(config: str, n_jobs: int = 8) -> None:
    t0 = time.time()
    series = standard_series(config)
    cov, slot, day = series.cov, series.slot, series.day
    T, n = cov.shape[:2]
    k = series.per_day
    out = out_dir("c_holonomy", config)
    f = triangle_features(cov)
    lev = np.linalg.slogdet(cov)[1] / n
    L = k if k > 1 else 5
    starts = np.flatnonzero(slot == 0)
    cyc = cycle_holonomy(cov, starts, L)
    summary = {"config": config, "T": T, "n": n, "per_day": k, "cycle_steps": L, "data": loop_stats(cov, slot, k)}

    # the small-triangle law
    ok = np.isfinite(f["theta"])
    summary["small_triangle"] = {"corr_theta_comm": float(np.corrcoef(f["theta"][ok], f["comm"][ok])[0, 1]),
                                 "ratio_mean": float(f["theta"][ok].mean() / f["comm"][ok].mean()),
                                 "ratio_median": float(np.median(f["theta"][ok] / f["comm"][ok]))}

    # split-half reliability: two series with the same true path and independent noise
    a, b, drop = half_series(config, series)
    fa, fb = triangle_features(a), triangle_features(b)
    keep = ~drop[2:]
    qa, qb = rotation(a, cov), rotation(b, cov)            # bring both generators to the frame of the full matrix
    ka = qa @ fa["K"] @ np.swapaxes(qa, -1, -2)
    kb = qb @ fb["K"] @ np.swapaxes(qb, -1, -2)
    num = (ka * kb).sum((-1, -2))[2:][keep]
    den = np.sqrt((ka ** 2).sum((-1, -2)) * (kb ** 2).sum((-1, -2)))[2:][keep]
    rel = {"triangles": int(keep.sum()), "dropped_singular_half": int((~keep).sum()),
           "generator_cosine": float(num.sum() / den.sum()), "generator_cosine_mean": float((num / den).mean())}
    for key in ("theta", "ncomm", "d1", "comm"):
        rel["corr_" + key] = float(np.corrcoef(fa[key][2:][keep], fb[key][2:][keep])[0, 1])
        rel["spearman_" + key] = spearman(fa[key][2:][keep], fb[key][2:][keep])
    la, lb = np.linalg.slogdet(a)[1] / n, np.linalg.slogdet(b)[1] / n
    rel["corr_abs_level_change"] = float(np.corrcoef(np.abs(np.diff(la))[1:][keep], np.abs(np.diff(lb))[1:][keep])[0, 1])
    # theta net of the step lengths: residual of log theta on log d0, log d1, log chord, in each half
    def resid(ff):
        X = np.column_stack([np.log(ff["d0"]), np.log(ff["d1"]), np.log(ff["chord"])])[2:][keep]
        y = np.log(ff["theta"][2:][keep])
        Z = np.column_stack([np.ones(len(y)), X])
        return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    rel["corr_theta_net_of_steps"] = float(np.corrcoef(resid(fa), resid(fb))[0, 1])
    rel["half_theta_mean"] = float(fa["theta"][2:][keep].mean())
    summary["split_half"] = rel

    # theta against the step lengths in the full series
    X = np.column_stack([np.log(f["d0"]), np.log(f["d1"]), np.log(f["chord"])])
    summary["theta_on_steps"] = hac_ols(np.log(f["theta"]), X, ["log_d0", "log_d1", "log_chord"])
    summary["spearman"] = {"theta_d1": spearman(f["theta"], f["d1"]), "theta_level": spearman(f["theta"], lev),
                           "theta_abs_level_change": spearman(f["theta"][1:], np.abs(np.diff(lev))),
                           "ncomm_d1": spearman(f["ncomm"], f["d1"]), "ncomm_level": spearman(f["ncomm"], lev)}

    # simulated noise nulls
    m = int(series.window)
    paths = {"N0_constant_per_slot": const_path(series), "N1_smooth_2": smooth_path(series, 2), "N1w_smooth_wide": smooth_path(series, max(8, 2 * k))}
    rows = [{"null": "data", "dist": "", "seed": "", **summary["data"], "corr_theta_with_data": 1.0}]
    for name, sig in paths.items():
        for dist, df in (("gauss", None), ("t5", 5.0)):
            for seed in SEEDS:
                c = simulate(sig, m, series.shrink, seed, df)
                st = loop_stats(c, slot, k)
                th = triangle_features(c)["theta"]
                rows.append({"null": name, "dist": dist, "seed": seed, **st, "corr_theta_with_data": float(np.corrcoef(th[2:], f["theta"][2:])[0, 1])})
    pd.DataFrame(rows).to_csv(out / "nulls.csv", index=False)
    print(f"{config}: nulls {time.time() - t0:.0f}s", flush=True)

    # reordering null
    rows = []
    if L >= 3:
        rows.append({"loop": "daily cycle" if k > 1 else "five days", **reorder_null(cov, starts, L)})
    rows.append({"loop": "eight steps", **reorder_null(cov, np.arange(0, T - 8, 8), 8)})
    for name, sig in (("eight steps, simulated N0", paths["N0_constant_per_slot"]), ("eight steps, simulated N1", paths["N1_smooth_2"])):
        c = simulate(sig, m, series.shrink, 0, None)
        rows.append({"loop": name, **reorder_null(c, np.arange(0, T - 8, 8), 8)})
    pd.DataFrame(rows).to_csv(out / "reorder.csv", index=False)
    print(f"{config}: reorder {time.time() - t0:.0f}s", flush=True)

    # per window and per day
    dates = series.dates[day]
    pd.DataFrame({"t": np.arange(T), "date": dates.astype(str), "slot": slot, "theta": f["theta"], "comm": f["comm"], "ncomm": f["ncomm"],
                  "d1": f["d1"], "d0": f["d0"], "chord": f["chord"], "level": lev}).to_csv(out / "windows.csv", index=False)
    nd = len(series.dates)
    def by_day(x):
        return np.array([np.nanmean(x[day == d]) if np.isfinite(x[day == d]).any() else np.nan for d in range(nd)])
    dd = pd.DataFrame({"date": series.dates.astype(str), "theta": by_day(f["theta"]), "ncomm": by_day(f["ncomm"]), "d1": by_day(f["d1"]),
                       "level": by_day(lev), "cycle": cyc})
    dd.to_csv(out / "days.csv", index=False)
    summary["days"] = {"top_theta": dd.nlargest(8, "theta")[["date", "theta", "d1", "level"]].to_dict("records"),
                       "top_cycle": dd.nlargest(8, "cycle")[["date", "cycle", "d1", "level"]].to_dict("records"),
                       "spearman_theta_level": spearman(dd["theta"].values, dd["level"].values),
                       "spearman_theta_d1": spearman(dd["theta"].values, dd["d1"].values),
                       "spearman_cycle_level": spearman(dd["cycle"].values, dd["level"].values),
                       "autocorr_theta_lag1": float(pd.Series(dd["theta"]).autocorr(1)), "autocorr_cycle_lag1": float(pd.Series(dd["cycle"]).autocorr(1)),
                       "autocorr_d1_lag1": float(pd.Series(dd["d1"]).autocorr(1)), "autocorr_level_lag1": float(pd.Series(dd["level"]).autocorr(1))}

    # the conditioned smoother
    folds = standard_folds(series)
    idx = test_index(folds)
    F, info = run_folds(make, cov, slot, folds, n_jobs=n_jobs, chunks=[[nm] for nm in make(k)])
    po = per_obs_losses(F, cov, idx)
    rows = mean_table(po)
    for row in rows:
        nm = row["model"]
        row["stein_scale"] = float(stein_scale(F[nm][idx], cov[idx]).mean())
        row["lo_hi_folds"] = " ".join(f"{d['h']['lo']}/{d['h']['hi']}" for d in info[nm])
        row["folds_switching"] = int(sum(d["h"]["lo"] != d["h"]["hi"] for d in info[nm]))
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    pairs = [(f"le_cew_{a}", "le_cew_none") for a in FEATURES[1:]] + [("le_cew_hol", "le_cew_step"), ("le_cew_hol", "le_cew_coin"),
                                                                   ("le_cew_ncomm", "le_cew_coin"), ("le_cew_step", "le_cew_coin")]
    pd.DataFrame(dm_table(po, pairs)).to_csv(out / "dm.csv", index=False)
    write_json(out / "info.json", info)

    # does the holonomy of the last triangle predict the next error or the next step?  (test observations)
    names = ["theta", "ncomm", "d1", "d0", "chord", "abs_dlevel", "level"]
    adl = np.concatenate([[np.nan], np.abs(np.diff(lev))])
    feats = np.column_stack([f["theta"], f["ncomm"], f["d1"], f["d0"], f["chord"], adl, lev])[idx - 1]   # known before the target
    pred = {}
    targets = {"stein_loss_le_ewma": po["le_cew_none"]["qlike"], "next_step_length": f["d1"][idx]}
    ab = OUT / "a_ablation" / config / "perobs.npz"
    if ab.exists():
        z = np.load(ab, allow_pickle=True)
        nm = list(z["names"])
        if np.array_equal(z["idx"], idx):
            targets["stein_loss_riem_ar_bc_dx"] = z["qlike"][nm.index("riem_ar_bc_dx")]
    for tname, y in targets.items():
        pred[tname] = {"all": hac_ols(y, feats, names), "without_theta": hac_ols(y, feats[:, 1:], names[1:]),
                       "theta_only": hac_ols(y, feats[:, :1], names[:1]), "step_only": hac_ols(y, feats[:, 2:3], names[2:3]),
                       "spearman_theta": spearman(y, feats[:, 0]), "spearman_d1": spearman(y, feats[:, 2]), "spearman_ncomm": spearman(y, feats[:, 1])}
    summary["predict"] = pred
    summary["seconds"] = round(time.time() - t0, 1)
    write_json(out / "summary.json", summary)
    sc = {r["model"]: r["qlike"] for r in rows}
    print(f"{config}: {time.time() - t0:.0f}s  theta {summary['data']['theta']:.3f}  qlike " + ", ".join(f"{a} {b:.4f}" for a, b in sc.items()), flush=True)


def main(argv: list[str]) -> None:
    argv, n_jobs = pop_jobs(argv)
    for config in argv or CONFIGS:
        run_config(config, n_jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
