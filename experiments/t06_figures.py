"""Figures for the estimator comparison, from the tables written by t01, t03 and t05.

    python -m experiments.t06_figures

    tick_stats.csv         per asset: rows, filters, trades per day, quote coverage, noise size
    estimators_sim.png     simulation: affine-invariant distance to the true matrix against the window length
    estimators_noise.png   real data: share of the squared distance between consecutive windows that is
                           measurement noise (simulation-calibrated split-sample estimate) against the window
    estimators_cross.png   real data: median distance between estimators for the same window and between
                           consecutive windows of one estimator
    estimators_next.png    real data: next-window likelihood loss minus that of the recommended estimator,
                           with two standard errors over days
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator

from experiments import t_common as tc
from spdcov.data import GROUPS

SHOW = {"bar_1m": ("one-minute bars", "0.35", "s"), "cal_mid_10s": ("mid-quotes 10 s", "#9ecae1", "o"),
        "cal_mid_15s": ("mid-quotes 15 s", "#4292c6", "o"), "cal_mid_30s": ("mid-quotes 30 s", "#08519c", "o"),
        "cal_mid_60s": ("mid-quotes 60 s", "#08306b", "o"), "rt_rc": ("refresh-time realized covariance", "#fdae6b", "^"),
        "rt_rk": ("realized kernel", "#e6550d", "^"), "rt_rk_x2": ("realized kernel, twice the bandwidth", "#a63603", "^")}
SIM = {"rt_rk": "rt_rk_rule", "rt_rk_x2": "rt_rk_rule_x2"}
PANELS = {"n18": "18 assets", "six": "six assets"}


def lines(ax, df, col, sim=False):
    for name, (label, color, marker) in SHOW.items():
        d = df[df.estimator == (SIM.get(name, name) if sim else name)].sort_values("window")
        d = d[np.isfinite(d[col])]
        ax.plot(d.window, d[col], marker=marker, color=color, label=label, lw=1.4, ms=4)
    window_axis(ax, tc.WINDOWS)


def window_axis(ax, windows) -> None:
    ax.set_xscale("log")
    ax.set_xticks(list(windows))
    ax.set_xticklabels([str(w) for w in windows])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("window length, minutes")
    ax.grid(alpha=0.3)


def tick_stats() -> None:
    """Per asset: what the tick tables contain (results/t_ticks/tick_stats.csv)."""
    tr = pd.read_csv(tc.TICKS / "stats_trades.csv")
    qu = pd.read_csv(tc.TICKS / "stats_quotes.csv")
    st = tc.noise_stats_cached()
    roots = tc.roots_all()
    names = list(GROUPS)
    fresh = np.load(tc.TICKS / "grid_quotes_fresh.npy")
    rows = []
    for i, root in enumerate(roots):
        a, b = tr[tr.root == root], qu[qu.root == root]
        rows.append({"root": root, "group": names[tc.group_of([root])[0]], "days_trades": int(a.have.sum()), "days_quotes": int(b.have.sum()),
                     "trade_rows": int(a.rows.sum()), "share_no_aggressor_dropped": float(a.no_aggressor.sum() / a.rows.sum()),
                     "trades_per_day_median": float(np.median(st["trades"][:, i])), "jumps_over_20_ticks": int(a.jump20.sum()),
                     "quote_rows": int(b.rows.sum()), "share_quotes_crossed": float(b.crossed.sum() / b.rows.sum()),
                     "share_quotes_wide": float(b.wide.sum() / b.rows.sum()), "share_quotes_stale_or_missing": float((b.stale.sum() + b.no_quote.sum()) / b.rows.sum()),
                     "share_seconds_with_fresh_quote_median": float(np.median(fresh[:, i])),
                     "noise_sd_bp_median": float(1e4 * np.sqrt(np.median(st["omega2"][:, i]))),
                     "noise_to_signal_median": float(np.median(st["omega2"][:, i] / st["iv"][:, i]))})
    df = pd.DataFrame(rows)
    df.to_csv(tc.OUT / "tick_stats.csv", index=False)
    with pd.option_context("display.width", 280, "display.float_format", "{:.4g}".format):
        print(df.to_string(index=False))


def main() -> None:
    tick_stats()
    sim = pd.read_csv(tc.OUT / "sim_estimators.csv")
    est = pd.read_csv(tc.OUT / "estimators.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (panel, title) in zip(axes, PANELS.items()):
        lines(ax, sim[sim.panel == panel], "airm_to_truth_s0.05", sim=True)
        ax.set_yscale("log")
        ax.set_title(f"Simulation, {title}: distance to the true matrix", fontsize=10)
        ax.set_ylabel("mean affine-invariant distance (shrinkage 0.05)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(tc.OUT / "estimators_sim.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (panel, title) in zip(axes, PANELS.items()):
        lines(ax, est[est.panel == panel], "noise_share_sim_s0.05")
        ax.set_title(f"Real data, {title}: noise share between windows", fontsize=10)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of squared distance that is measurement noise")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(tc.OUT / "estimators_noise.png", dpi=150)
    plt.close(fig)

    cross = json.loads((tc.OUT / "cross_estimator.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    pairs = [("cal_mid_30s", "rt_rk", "mid-quotes 30 s against realized kernel", "#e6550d"),
             ("cal_mid_30s", "bar_1m", "mid-quotes 30 s against one-minute bars", "0.35"),
             ("cal_mid_30s", "cal_mid_10s", "mid-quotes 30 s against 10 s", "#9ecae1"),
             ("cal_mid_30s", "cal_mid_60s", "mid-quotes 30 s against 60 s", "#08306b")]
    for ax, (panel, title) in zip(axes, PANELS.items()):
        cs = sorted([c for c in cross if c["panel"] == panel], key=lambda c: c["window"])
        w = [c["window"] for c in cs]
        for a, b, label, color in pairs:
            y = [np.array(c["median_between"], float)[c["estimators"].index(a), c["estimators"].index(b)] for c in cs]
            ax.plot(w, y, marker="o", color=color, lw=1.4, ms=4, label=label)
        for a, label, style in (("cal_mid_30s", "consecutive windows, mid-quotes 30 s", "k--"), ("bar_1m", "consecutive windows, one-minute bars", "k:")):
            ax.plot(w, [c["median_consecutive"][c["estimators"].index(a)] for c in cs], style, lw=1.4, label=label)
        window_axis(ax, w)
        ax.set_title(f"Real data, {title}: between estimators, between windows", fontsize=10)
    axes[0].set_ylabel("median affine-invariant distance (shrinkage 0.05)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(tc.OUT / "estimators_cross.png", dpi=150)
    plt.close(fig)

    path = tc.OUT / "next_window_paired.csv"
    if path.exists():
        pr = pd.read_csv(path)
        pr = pr[pr.proxy == "proxy_mid_300s"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, (panel, title) in zip(axes, PANELS.items()):
            for name, (label, color, marker) in SHOW.items():
                d = pr[(pr.panel == panel) & (pr.estimator == name)].sort_values("window")
                ax.errorbar(d.window, d.loss_minus_reference, yerr=2 * d.se, marker=marker, color=color, label=label, lw=1.2, ms=4, capsize=2)
            window_axis(ax, tc.WINDOWS)
            ax.set_yscale("symlog", linthresh=1.0 if panel == "n18" else 0.1)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(f"Real data, {title}: next-window loss minus the recommended one", fontsize=10)
        axes[0].set_ylabel("likelihood loss minus reference (bars: two standard errors)")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(tc.OUT / "estimators_next.png", dpi=150)
        plt.close(fig)
    print("figures written to", tc.OUT)


if __name__ == "__main__":
    main()
