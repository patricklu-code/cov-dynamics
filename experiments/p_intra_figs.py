"""Figures of the intraday resizing study (A15): results/p_trend/fig/*.pdf and *.png (6.5 in wide, 8 pt, no titles).

    python -m experiments.p_intra_figs

(i) forest_intraday_w70: pooled difference in net Sharpe ratio against no resizing for every arm, 70-minute windows,
    with the 95% bootstrap intervals; the day oracle of A14 (rule B, against base_har_arith = the unresized book) as a
    reference mark.
(ii) profit_by_vol_surprise: mean daily net profit of the unresized book by fifth of realised over forecast portfolio
    volatility, pooled, with the session and overnight legs.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "results" / "p_trend"
INTRA, FIG = BASE / "intraday", BASE / "fig"
NAMES = {"base_persistence": "Previous matrix", "base_ewma": "Realised, EWMA", "base_har_arith": "Classical HAR", "fin_riem_ar_xs": "Geometric design",
         "r3_rob_slot": "Filter bank", "r3_avg": "Average", "oracle_window": "Oracle (window)"}


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    pair = pd.read_csv(INTRA / "final" / "pooled_paired_w70.csv")
    g = pair[(pair.ref == "none") & (pair.stat == "sharpe_net")].set_index("arm")
    a14 = pd.read_csv(BASE / "final" / "pooled_paired_tick.csv")
    o = a14[(a14.rule == "B") & (a14.model == "oracle") & (a14.ref == "base_har_arith") & (a14.stat == "sharpe_net")].iloc[0]
    arms = list(NAMES)
    y = np.arange(len(arms) + 1)[::-1]
    v = np.array([[g.loc[a, c] for c in ("diff", "lo", "hi")] for a in arms])
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.errorbar(v[:, 0], y[:-1], xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color="k", ms=3, lw=0.9, capsize=2)
    ax.errorbar([o["diff"]], y[-1:], xerr=[[o["diff"] - o["lo"]], [o["hi"] - o["diff"]]], fmt="D", color="0.45", mfc="white", ms=4, lw=0.9, capsize=2)
    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES[a] for a in arms] + ["Oracle (day), reference"])
    ax.set_xlabel("net Sharpe ratio minus no resizing (pooled, 70-minute windows)")
    fig.tight_layout()
    save(fig, "forest_intraday_w70")

    d = pd.read_csv(INTRA / "diag" / "a_profit_by_fifth_of_day_ratio.csv")
    d = d[d.scope == "pooled"].sort_values("fifth")
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    wd = 0.26
    ax.bar(x - wd, d["net_bp"], wd, color="0.15", label="Net profit of the day")
    ax.bar(x, d["session_bp"], wd, color="#1f77b4", label="Session leg (08:35 to 13:15)")
    ax.bar(x + wd, d["overnight_bp"], wd, color="#ff7f0e", label="Overnight leg (13:15 to 08:35)")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(f)}\n(mean ratio {r:.2f})" for f, r in zip(d["fifth"], d["ratio_mean"])])
    ax.set_xlabel("fifth of the day's realised over forecast portfolio volatility (session)")
    ax.set_ylabel("mean profit (basis points a day)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2)
    fig.tight_layout()
    save(fig, "profit_by_vol_surprise")
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
