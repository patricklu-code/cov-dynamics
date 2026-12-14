"""Diagnostics of the tick data: signature plots, Epps curves, refresh-time statistics.

    python -m experiments.t02_diagnostics

Signature plot: for each asset the average realized variance of the session against the sampling interval (all
overlapping returns of the one-second previous-tick grid), for last trades and for mid-quotes, relative to its
value at five minutes (ratio of means over days, leaving out the five days with the largest variance of each
asset; the plain ratio of means and the median of the daily ratios are also stored). A flat curve means no microstructure noise at that interval; a rise toward short
intervals is noise (bid-ask bounce, rounding), a fall is staleness.

Epps curve: the daily realized correlation matrix at each sampling interval, averaged over days, then over the
pairs inside each group and between groups. The refresh-time estimators (plain, kernel, pre-averaging) and
Hayashi-Yoshida are added as single points.
"""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments import t_common as tc
from spdcov import rk
from spdcov.data import GROUPS, SIX
from spdcov.rcov import to_corr

INTERVALS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800)
TRIM = 5


def _day_curves(kind: str, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per day and interval: realized variances (days, I, n) and correlation matrices (days, I, n, n)."""
    grid = tc.trade_grid_cached() if kind == "trades" else tc.quote_grid_cached()
    n = grid.shape[2]
    rv = np.full((len(days), len(INTERVALS), n), np.nan)
    corr = np.full((len(days), len(INTERVALS), n, n), np.nan)
    for q, d in enumerate(days):
        g = np.asarray(grid[d])
        if not np.isfinite(g).all():
            continue
        for k, s in enumerate(INTERVALS):
            diff = g[s:] - g[:-s]
            c = diff.T @ diff * ((len(g) - 1) / (len(diff) * s))
            rv[q, k] = np.diagonal(c)
            v = np.diagonal(c)
            corr[q, k] = c / np.sqrt(np.outer(v, v)) if (v > 0).all() else np.nan
    return rv, corr


def curves(kind: str) -> tuple[np.ndarray, np.ndarray]:
    n_days = tc.trade_grid_cached().shape[0]
    chunks = np.array_split(np.arange(n_days), 4 * tc.N_JOBS)
    parts = Parallel(n_jobs=tc.N_JOBS)(delayed(_day_curves)(kind, c) for c in chunks)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def block_means(c: np.ndarray, grp: np.ndarray) -> dict[str, float]:
    """Mean of the off-diagonal entries of c (n, n) inside each group and between each pair of groups."""
    out = {}
    names = tc.GROUP_NAMES
    for a in range(len(names)):
        for b in range(a, len(names)):
            block = c[np.ix_(grp == a, grp == b)]
            vals = block[np.triu_indices(len(block), 1)] if a == b else block.ravel()
            if len(vals):
                out[names[a] if a == b else f"{names[a]}-{names[b]}"] = float(np.mean(vals))
    return out


def main() -> None:
    t0 = time.time()
    roots = tc.roots_all()
    grp = tc.group_of(roots)
    kinds = ["trades"] + (["quotes"] if tc.quotes_available() else [])
    sig_rows, epps_rows = [], []
    mean_corr = {}
    days_used = {}
    for kind in kinds:
        rv, corr = curves(kind)
        ok = np.isfinite(rv).all((1, 2))
        days_used[kind] = int(ok.sum())
        mrv = rv[ok].mean(0)                                   # (I, n)
        ref = mrv[INTERVALS.index(300)]
        # Three days carry half of the total variance of HG, so the plain ratio of means describes those days only,
        # and the median of the daily ratios falls below one at long intervals because a daily ratio with few
        # returns is skewed. Main curve: ratio of means without the TRIM days of largest five-minute variance of
        # each asset; the other two are stored as well.
        r300 = rv[ok][:, INTERVALS.index(300)]
        keep = np.argsort(np.argsort(-r300, axis=0), axis=0) >= TRIM          # (days, n)
        trimmed = (rv[ok] * keep[:, None, :]).sum(0) / keep.sum(0)
        med = np.median(rv[ok] / r300[:, None, :], axis=0)
        for k, s in enumerate(INTERVALS):
            for i, r in enumerate(roots):
                sig_rows.append({"kind": kind, "interval_s": s, "root": r, "rv": mrv[k, i], "rv_over_5min_ratio_of_means": mrv[k, i] / ref[i],
                                 "rv_over_5min_median_of_ratios": med[k, i],
                                 "rv_over_5min": trimmed[k, i] / trimmed[INTERVALS.index(300), i]})
        mc = np.nanmean(corr[ok], axis=0)                      # (I, n, n) mean over days of the daily correlation
        mean_corr[kind] = mc
        for k, s in enumerate(INTERVALS):
            for name, val in block_means(mc[k], grp).items():
                epps_rows.append({"source": kind, "interval_s": s, "block": name, "corr": val})
        print(f"{kind}: {days_used[kind]} days, {time.time() - t0:.0f} s", flush=True)

    # refresh-time estimators and Hayashi-Yoshida on daily matrices
    ticks = rk.load_ticks()
    st = tc.noise_stats_cached()
    e = rk.refresh_estimates(ticks, 280, which=("rc", "rk", "pa"), omega2=st["omega2"], iv=st["iv"], n_jobs=tc.N_JOBS)
    e6 = rk.refresh_estimates(ticks, 280, which=("rk",), h_fixed=6.0, n_jobs=tc.N_JOBS)
    hy = rk.hy_cov(ticks, thin=1.0, n_jobs=tc.N_JOBS)[:, 0]
    iv = st["iv"]
    points = {"rt_rc": np.nanmean(to_corr(e["rc"][:, 0]), 0), "rt_rk_rule": np.nanmean(to_corr(e["rk"][:, 0]), 0),
              "rt_rk_h6": np.nanmean(to_corr(e6["rk"][:, 0]), 0), "rt_pa_theta1": np.nanmean(to_corr(e["pa"][:, 0]), 0),
              "hy_over_iv300": np.nanmean(hy / np.sqrt(iv[:, :, None] * iv[:, None, :]), 0)}
    refresh_s = float(rk.SESSION_S / e["n_refresh"].mean())
    for name, c in points.items():
        for block, val in block_means(c, grp).items():
            epps_rows.append({"source": name, "interval_s": refresh_s if name != "hy_over_iv300" else np.nan, "block": block, "corr": val})
    print(f"refresh-time and Hayashi-Yoshida points: {time.time() - t0:.0f} s", flush=True)

    # refresh statistics, 18 assets and the six-asset panel
    refresh = {}
    for label, sub in (("n18", roots), ("six", SIX)):
        ee = e if label == "n18" else rk.refresh_estimates(ticks.select(sub), 280, which=("rc",), n_jobs=tc.N_JOBS)
        npts = ee["n_refresh"][:, 0]
        share = ee["slowest"].sum(0) / ee["slowest"].sum()
        refresh[label] = {"per_day": {"mean": float(npts.mean()), "median": float(np.median(npts)), "min": int(npts.min()),
                                      "p05": float(np.quantile(npts, 0.05)), "p95": float(np.quantile(npts, 0.95)), "max": int(npts.max())},
                          "seconds_per_refresh": float(rk.SESSION_S / npts.mean()),
                          "share_completed_by": dict(zip(sub, np.round(share, 4))),
                          "min_day": str(ticks.dates[npts.argmin()])}
        if label == "n18":
            refresh[label]["kernel_h_rule_daily"] = {"mean": float(np.nanmean(e["h"])), "p05": float(np.nanquantile(e["h"], 0.05)),
                                                     "p95": float(np.nanquantile(e["h"], 0.95))}
    refresh["trades_per_session_median"] = dict(zip(roots, np.median(st["trades"], 0)))
    refresh["noise_sd_bp_median"] = dict(zip(roots, 1e4 * np.sqrt(np.median(st["omega2"], 0))))
    refresh["noise_to_signal_xi2_median"] = dict(zip(roots, np.median(st["omega2"] / st["iv"], 0)))

    sig = pd.DataFrame(sig_rows)
    epps = pd.DataFrame(epps_rows)
    tc.OUT.mkdir(parents=True, exist_ok=True)
    sig.to_csv(tc.OUT / "signature.csv", index=False)
    epps.to_csv(tc.OUT / "epps.csv", index=False)
    tc.save_json("refresh_stats.json", {"refresh": refresh, "days_used": days_used})
    np.savez_compressed(tc.OUT / "epps_mean_corr.npz", intervals=np.array(INTERVALS), roots=np.array(roots),
                        **{f"calendar_{k}": v for k, v in mean_corr.items()}, **points)

    # ---- figures
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    colors = plt.cm.tab10.colors
    for ax, (gname, members) in zip(axes.ravel(), GROUPS.items()):
        for j, r in enumerate(members):
            for kind, ls in zip(kinds, ("-", "--")):
                d = sig[(sig.kind == kind) & (sig.root == r)]
                ax.plot(d.interval_s, d.rv_over_5min, ls, color=colors[j], marker="o" if kind == "trades" else "s", ms=3,
                        label=f"{r} {'trades' if kind == 'trades' else 'mid-quotes'}")
        ax.axhline(1.0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_title(gname)
        ax.legend(fontsize=7, ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("sampling interval (seconds)")
    for ax in axes[:, 0]:
        ax.set_ylabel("realized variance / value at 5 minutes")
    fig.suptitle(f"Signature plots, session 08:35-13:15, {days_used['trades']} days (trades solid, mid-quotes dashed)")
    fig.tight_layout()
    fig.savefig(tc.OUT / "signature.png", dpi=150)

    fig, axes = plt.subplots(1, len(kinds) + 1, figsize=(6 * (len(kinds) + 1), 4.5))
    within = tc.GROUP_NAMES
    for ax, kind in zip(axes, kinds):
        for j, gname in enumerate(within):
            d = epps[(epps.source == kind) & (epps.block == gname)]
            ax.plot(d.interval_s, d["corr"], "o-", color=colors[j], ms=3, label=gname)
            for src, mark in (("rt_rc", "v"), ("rt_rk_rule", "^"), ("rt_rk_h6", "D"), ("rt_pa_theta1", "P")):
                p = epps[(epps.source == src) & (epps.block == gname)]
                ax.plot([refresh_s], p["corr"], mark, color=colors[j], ms=6, mfc="none")
            h = epps[(epps.source == "hy_over_iv300") & (epps.block == gname)]
            ax.axhline(float(h["corr"].iloc[0]), color=colors[j], ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("sampling interval (seconds)")
        ax.set_ylabel("mean within-group correlation")
        ax.set_title(f"Epps curves, {'last trades' if kind == 'trades' else 'mid-quotes'}\n"
                     "(open markers at the refresh interval: v plain, ^ kernel rule, D kernel H=6, + pre-averaging; dotted: Hayashi-Yoshida)",
                     fontsize=8)
        ax.legend(fontsize=7)
    ax = axes[-1]
    cross = [b for b in epps.block.unique() if "-" in b]
    lvl = epps[(epps.source == kinds[-1]) & (epps.interval_s == 300)].set_index("block")["corr"]
    top = sorted(cross, key=lambda b: -abs(lvl[b]))[:8]
    for j, b in enumerate(top):
        for kind, ls in zip(kinds, ("-", "--")):
            d = epps[(epps.source == kind) & (epps.block == b)]
            ax.plot(d.interval_s, d["corr"], ls, color=colors[j % 10], marker="o", ms=3, label=f"{b} ({'trades' if kind == 'trades' else 'mid'})")
    ax.set_xscale("log")
    ax.set_xlabel("sampling interval (seconds)")
    ax.set_ylabel("mean correlation between groups")
    ax.set_title("Between groups: the eight largest blocks", fontsize=9)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(tc.OUT / "epps.png", dpi=150)

    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(f"signature: mean RV / mean RV(5 min), without the {TRIM} largest days of each asset")
        print(sig.pivot_table(index=["kind", "root"], columns="interval_s", values="rv_over_5min", sort=False).to_string())
        print("Epps: mean within-group correlation")
        w = epps[epps.block.isin(within)]
        print(w[w.source.isin(kinds)].pivot_table(index=["source", "block"], columns="interval_s", values="corr", sort=False).to_string())
        print(w[~w.source.isin(kinds)].pivot_table(index="block", columns="source", values="corr", sort=False).to_string())
    print("refresh:", refresh["n18"]["per_day"], refresh["n18"]["share_completed_by"])
    print("refresh six:", refresh["six"]["per_day"], refresh["six"]["share_completed_by"])
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
