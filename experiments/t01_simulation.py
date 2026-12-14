"""Every tick estimator on simulated data with a known integrated covariance.

The simulation is calibrated to the 18 futures: session covariance = the average five-minute subsampled realized
covariance of the trade grid, trade rates = the median number of trades per session (capped at 2 per second, then
all scaled by one factor per panel so that the number of refresh points per day matches the data),
tick sizes relative to the median price, additive noise from the measured noise variance of each asset (at least
0.1 tick). Brownian motion with a deterministic intraday variance pattern, Poisson trade times, additive noise,
rounding to the tick; quotes are the one-tick interval around the efficient price read every second.

For each estimator and window length: bias of the variances and of the correlations, relative root mean squared
error, share of singular matrices, distance to the truth in the affine-invariant metric, and the calibration of
the split-sample noise floor: the squared distance between the two half-sample estimates of a window divided by
the squared distance between two full estimates of the same true matrix (the same window slot on two different
days; the simulated truth is the same every day). Also the Epps curve of the naive estimator.

    python -m experiments.t01_simulation [--days 120] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import t_common as tc
from spdcov import airm, rk
from spdcov.data import SIX
from spdcov.rcov import shrink_to_diagonal, to_corr

WINDOWS = (280, 140, 70, 35, 15)
EPPS_S = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600)
MAX_RATE = 2.0


def calibration() -> dict:
    roots = tc.roots_all()
    grid = tc.trade_grid_cached()
    st = tc.noise_stats_cached()
    sigma = np.mean([rk.overlap_cov(np.asarray(grid[d:d + 1]), 300)[0] for d in range(0, grid.shape[0], 2)], axis=0)
    price = np.exp(np.median(np.asarray(grid[:, ::600]), axis=(0, 1)))
    tick = np.array([json.loads((tc.TICKS / "trades" / r / "meta.json").read_text())["tick"] for r in roots]) / price
    rate = np.minimum(np.median(st["trades"], 0) / rk.SESSION_S, MAX_RATE)
    omega = np.sqrt(np.median(st["omega2"], 0))
    noise = np.sqrt(np.maximum(omega ** 2 - tick ** 2 / 12, (0.1 * tick) ** 2))
    return {"roots": roots, "sigma": sigma, "tick": tick, "rate": rate, "noise_sd": noise, "omega_measured": omega}


def summarize(est: np.ndarray, truth: np.ndarray, halves=None) -> dict:
    """est (days, k, n, n), truth (k, n, n)."""
    n = est.shape[-1]
    iu = np.triu_indices(n, 1)
    mean = est.mean(0)
    var_ratio = np.diagonal(mean, axis1=-2, axis2=-1) / np.diagonal(truth, axis1=-2, axis2=-1)
    # correlations: ratio of means over days (the correlation implied by the average matrix of each window slot)
    dc = to_corr(mean)[:, iu[0], iu[1]] - to_corr(truth)[:, iu[0], iu[1]]
    # and the mean of the per-window correlations where the variances are positive
    v = np.diagonal(est, axis1=-2, axis2=-1)
    ok = (v > 0).all(-1)
    cw = np.full(est.shape[:2] + (len(iu[0]),), np.nan)
    cw[ok] = to_corr(est[ok])[:, iu[0], iu[1]]
    dcw = np.nanmean(cw, axis=0) - to_corr(truth)[:, iu[0], iu[1]]
    err = est - truth[None]
    rel_rmse = np.sqrt((err ** 2).sum((-1, -2)).mean() / (truth ** 2).sum((-1, -2)).mean())
    cond = rk.conditioning(est)
    out = {"var_bias_mean": float(var_ratio.mean() - 1), "var_bias_worst": float(var_ratio.flat[np.abs(var_ratio - 1).argmax()] - 1),
           "corr_bias_mean": float(dc.mean()), "corr_bias_mean_abs": float(np.abs(dc).mean()),
           "corr_bias_window_mean": float(dcw.mean()), "rel_rmse": float(rel_rmse),
           "share_singular": cond["share_singular"], "cond_median": cond["cond_median"]}
    for a in (0.0, 0.05):
        e = shrink_to_diagonal(est, a) if a else est
        good = np.isfinite(rk.corr_condition(e)) & (rk.corr_condition(e) < 1e8)
        key = f"airm_to_truth_s{a:g}"
        tr = np.broadcast_to(truth[None], est.shape)
        out[key] = float(np.sqrt((airm.dist(e[good], tr[good]) ** 2).mean())) if good.mean() > 0.99 else None
    # measurement noise: distance between estimates of the same true matrix on different days (same window slot),
    # and the split-sample distance inside a window; their ratio calibrates the split-sample floor
    days = est.shape[0]
    for a in (0.0, 0.05):
        e = shrink_to_diagonal(est, a) if a else est
        if not (rk.corr_condition(e) < 1e8).all():
            continue
        out[f"indep_d2_s{a:g}"] = float((airm.dist(e[: days // 2], e[days // 2: 2 * (days // 2)]) ** 2).mean())
        if halves is not None:
            ha, hb = ((shrink_to_diagonal(h, a) if a else h) for h in halves)
            if (rk.corr_condition(ha) < 1e8).all() and (rk.corr_condition(hb) < 1e8).all():
                out[f"split_d2_s{a:g}"] = float((airm.dist(ha, hb) ** 2).mean())
                out[f"split_over_indep_s{a:g}"] = out[f"split_d2_s{a:g}"] / out[f"indep_d2_s{a:g}"]
    return out


def run_panel(sim: rk.SimTicks, label: str) -> tuple[list[dict], dict]:
    rows = []
    tgrid = rk.trade_grid(sim.ticks)
    st = rk.noise_stats(sim.ticks, tgrid)
    info = {}
    for w in WINDOWS:
        truth = sim.true_cov(w)
        add = lambda name, est, halves=None, **kw: rows.append({"panel": label, "window": w, "estimator": name, **kw,
                                                                **summarize(est, truth, halves)})
        for s in tc.CAL_INTERVALS:
            add(f"cal_mid_{s}s", rk.calendar_cov(sim.mid, w, s), rk.calendar_halves(sim.mid, w, s))
        for s in (1, 5, 60):
            add(f"cal_trade_{s}s", rk.calendar_cov(tgrid, w, s), rk.calendar_halves(tgrid, w, s))
        add("bar_1m", rk.calendar_cov(tgrid, w, 60, subsample=False), rk.calendar_halves(tgrid, w, 60))  # one-minute bars
        e = rk.refresh_estimates(sim.ticks, w, which=("rc", "rk", "pa", "pac"), omega2=st["omega2"], iv=st["iv"], halves=True, n_jobs=tc.N_JOBS)
        nref, hbar = float(e["n_refresh"].mean()), float(np.nanmean(e["h"]))
        info[w] = {"refresh_points": nref, "h_rule": hbar}
        add("rt_rc", e["rc"], (e["rc_a"], e["rc_b"]), refresh=nref)
        add("rt_rk_rule", e["rk"], (e["rk_a"], e["rk_b"]), refresh=nref, h=hbar)
        add("rt_pa_theta1", e["pa"], (e["pa_a"], e["pa_b"]), refresh=nref)
        add("rt_pac_theta1", e["pac"], refresh=nref)
        for scale in (2.0, 4.0):
            e = rk.refresh_estimates(sim.ticks, w, which=("rk",), omega2=st["omega2"], iv=st["iv"], h_scale=scale, halves=True, n_jobs=tc.N_JOBS)
            add(f"rt_rk_rule_x{scale:g}", e["rk"], (e["rk_a"], e["rk_b"]), refresh=nref, h=float(np.nanmean(e["h"])))
        e = rk.refresh_estimates(sim.ticks, w, which=("rk",), omega2=st["omega2"], iv=st["iv"], jitter=2, n_jobs=tc.N_JOBS)
        add("rt_rk_rule_jitter2", e["rk"], refresh=nref, h=hbar)
        for h in (3.0, 6.0, 12.0):
            e = rk.refresh_estimates(sim.ticks, w, which=("rk",), h_fixed=h, halves=True, n_jobs=tc.N_JOBS)
            add(f"rt_rk_h{h:g}", e["rk"], (e["rk_a"], e["rk_b"]), refresh=nref, h=h)
        e = rk.refresh_estimates(sim.ticks, w, which=("pa",), theta=0.5, halves=True, n_jobs=tc.N_JOBS)
        add("rt_pa_theta0.5", e["pa"], (e["pa_a"], e["pa_b"]), refresh=nref)
        print(f"  {label} window {w}: {nref:.0f} refresh points, rule H {hbar:.2f}", flush=True)
    return rows, {"refresh": info, "omega2_estimated_over_true": None}


def epps(sim: rk.SimTicks, label: str) -> dict:
    """Mean correlation over pairs against the sampling interval, daily matrices."""
    n = len(sim.sigma)
    iu = np.triu_indices(n, 1)
    true = float(to_corr(sim.sigma)[iu].mean())
    tgrid = rk.trade_grid(sim.ticks)
    st = rk.noise_stats(sim.ticks, tgrid)
    mc = lambda c: float(np.nanmean(to_corr(c)[..., iu[0], iu[1]]))  # mean over days and pairs of the daily correlation
    out = {"panel": label, "true": true, "interval_s": list(EPPS_S),
           "trades": [mc(rk.overlap_cov(tgrid, s)) for s in EPPS_S], "mid": [mc(rk.overlap_cov(sim.mid, s)) for s in EPPS_S]}
    e = rk.refresh_estimates(sim.ticks, 280, which=("rc", "rk", "pa"), omega2=st["omega2"], iv=st["iv"], n_jobs=tc.N_JOBS)
    out.update({"rt_rc": mc(e["rc"][:, 0]), "rt_rk_rule": mc(e["rk"][:, 0]), "rt_pa_theta1": mc(e["pa"][:, 0]),
                "refresh_seconds": float(rk.SESSION_S / e["n_refresh"].mean())})
    e = rk.refresh_estimates(sim.ticks, 280, which=("rk",), h_fixed=6.0, n_jobs=tc.N_JOBS)
    out["rt_rk_h6"] = mc(e["rk"][:, 0])
    hy = rk.hy_cov(sim.ticks, thin=1.0, n_jobs=tc.N_JOBS)[:, 0]
    iv = rk.subsampled_rv(tgrid, 300)
    out["hy_over_iv300"] = float(np.nanmean((hy / np.sqrt(iv[:, :, None] * iv[:, None, :]))[:, iu[0], iu[1]]))
    out["true_cov_ratio_hy"] = float(np.mean(hy.mean(0)[iu] / sim.sigma[iu]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    cal = calibration()
    roots = cal["roots"]
    print("calibration (root: trades per second, tick in bp, noise sd in ticks, session vol %):")
    for i, r in enumerate(roots):
        print(f"  {r:4s} {cal['rate'][i]:.3f}  {1e4 * cal['tick'][i]:.2f}  {cal['noise_sd'][i] / cal['tick'][i]:.2f}  "
              f"{100 * np.sqrt(cal['sigma'][i, i]):.2f}")
    rows, epps_out, infos = [], [], {}
    stats_file = tc.OUT / "refresh_stats.json"
    target = json.loads(stats_file.read_text())["refresh"] if stats_file.exists() else None
    rate_scale = {}
    for label, sub in (("n18", roots), ("six", SIX)):
        idx = [roots.index(r) for r in sub]
        scale = 1.0
        if target is not None:
            # real trades arrive in bursts, so the data have fewer refresh points than Poisson trades with the
            # same daily count: scale all rates so that the simulated number of refresh points matches the data
            pilot = rk.simulate_ticks(cal["sigma"][np.ix_(idx, idx)], 4, cal["rate"][idx], cal["noise_sd"][idx], cal["tick"][idx], seed=args.seed + 1000)
            got = rk.refresh_estimates(pilot.ticks, 280, which=("rc",))["n_refresh"].mean()
            scale = float(target[label]["per_day"]["mean"] / got)
        rate_scale[label] = scale
        print(f"{label}: trade rates scaled by {scale:.3f}", flush=True)
        sim = rk.simulate_ticks(cal["sigma"][np.ix_(idx, idx)], args.days, scale * cal["rate"][idx], cal["noise_sd"][idx], cal["tick"][idx],
                                seed=args.seed)
        print(f"{label}: simulated {args.days} days, {sum(len(t) for t in sim.ticks.t):,} trades, {time.time() - t0:.0f} s", flush=True)
        r, info = run_panel(sim, label)
        rows += r
        infos[label] = info
        epps_out.append(epps(sim, label))
        print(f"{label}: done, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    tc.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(tc.OUT / "sim_estimators.csv", index=False)
    tc.save_json("sim_epps.json", {"epps": epps_out, "info": infos, "days": args.days, "seed": args.seed, "rate_scale": rate_scale,
                                   "calibration": {k: (v if k == "roots" else np.asarray(v).tolist()) for k, v in cal.items()}})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, e in zip(axes, epps_out):
        ax.plot(e["interval_s"], e["trades"], "o-", label="last trade, previous tick")
        ax.plot(e["interval_s"], e["mid"], "s-", label="mid-quote, previous tick")
        ax.axhline(e["true"], color="k", lw=1, label="true")
        for key, mark in (("rt_rc", "v"), ("rt_rk_rule", "^"), ("rt_rk_h6", "D"), ("rt_pa_theta1", "P")):
            ax.plot([e["refresh_seconds"]], [e[key]], mark, ms=8, label=f"refresh time: {key[3:]}")
        ax.axhline(e["hy_over_iv300"], color="grey", ls=":", label="Hayashi-Yoshida")
        ax.set_xscale("log")
        ax.set_xlabel("sampling interval (seconds)")
        ax.set_ylabel("mean correlation over all pairs")
        ax.set_title(f"Simulation, {e['panel']}: Epps effect")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(tc.OUT / "sim_epps.png", dpi=150)

    show = ["panel", "window", "estimator", "var_bias_mean", "corr_bias_mean", "rel_rmse", "share_singular", "cond_median",
            "airm_to_truth_s0.05", "indep_d2_s0.05", "split_over_indep_s0.05", "split_over_indep_s0"]
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(df[show].to_string(index=False))
    print(f"saved {tc.OUT / 'sim_estimators.csv'}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
