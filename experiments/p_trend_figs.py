"""Figures of the trend study (A14): results/p_trend/fig/*.pdf and *.png (6.5 in wide, 8 pt, no titles).

    python -m experiments.p_trend_figs

(a) cum_net_rule_B: cumulative net return of rule B for five risk models, the three periods side by side (ticks).
(b) forest_rule_B: pooled, rule B: portfolio QLIKE (session) relative to base_har_arith and the difference in net
    Sharpe ratio, with the 95% bootstrap intervals, for all risk models (ticks).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spdcov import trend as tr

BASE = Path(__file__).resolve().parents[1] / "results" / "p_trend"
FINAL, FIG = BASE / "final", BASE / "fig"
ORDER = ["pre17", "hold", "dev"]
LABEL = {"pre17": "2020-22 (17 assets)", "hold": "2022-24", "dev": "2024-26"}
NAMES = {"daily_ewma": "Daily returns, EWMA", "base_persistence": "Previous matrix", "base_ewma": "Realised, EWMA", "base_har_arith": "Classical HAR",
         "base_dcc_wins99": "DCC-GARCH", "fin_riem_ar_xs": "Geometric design", "r3_eig_aj": "Frame variances", "r3_rob_slot": "Filter bank", "r3_avg": "Average",
         "oracle": "Oracle (day)"}
FIVE = {"daily_ewma": "#7f7f7f", "base_ewma": "#1f77b4", "base_har_arith": "#000000", "r3_rob_slot": "#d62728", "oracle": "#2ca02c"}


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.5), sharey=True)
    for ax, p in zip(axes, ORDER):
        parts, _, meta = tr.load_parts(FINAL / f"{p}_tick")
        d = pd.DatetimeIndex(meta["dates"])
        for m, c in FIVE.items():
            x = parts[("B", m)]
            ax.plot(d, 100 * np.cumsum(x["gross"] - x["cost"]), color=c, lw=0.9, label=NAMES[m], ls="--" if m == "oracle" else "-")
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xlabel(LABEL[p])
        ax.tick_params(axis="x", rotation=30)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
    axes[0].set_ylabel("cumulative net return (%)")
    h, lab = axes[0].get_legend_handles_labels()           # one row above the panels: the readable names are longer and covered the curves inside a panel
    fig.legend(h, lab, frameon=False, loc="upper center", ncol=5, handlelength=1.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "cum_net_rule_B")

    pair = pd.read_csv(FINAL / "pooled_paired_tick.csv")
    g = pair[(pair.rule == "B") & (pair.ref == "base_har_arith")].set_index(["model", "stat"])
    models = [m for m in tr.MODELS if m != "base_har_arith"]
    y = np.arange(len(models))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), sharey=True)
    for ax, stat, k, lab in ((axes[0], "qlike_sess_rel", 100.0, "portfolio QLIKE relative to Classical HAR (%), session"),
                             (axes[1], "sharpe_net", 1.0, "net Sharpe ratio minus Classical HAR")):
        v = np.array([[g.loc[(m, stat), c] * k for c in ("diff", "lo", "hi")] for m in models])
        ax.errorbar(v[:, 0], y, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color="k", ms=3, lw=0.9, capsize=2)
        ax.axvline(0, color="0.6", lw=0.5)
        ax.set_xlabel(lab)
        ax.set_yticks(y)
        ax.set_yticklabels([NAMES[m] for m in models])
    fig.tight_layout()
    save(fig, "forest_rule_B")
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
