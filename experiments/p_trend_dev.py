"""Stage 3 of the trend study (A14): the 2024-26 names only (tick_daily primary, v2_daily secondary).

    python -m experiments.p_trend_dev

Runs spdcov.trend.run_period on the development period and writes results/p_trend/dev/<series>/ and
results/p_trend/dev/SUMMARY.md (measures per sizing rule and risk model, signal families, sanity checks).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import trend as tr

OUT = Path(__file__).resolve().parents[1] / "results" / "p_trend" / "dev"


def main() -> None:
    t0 = time.time()
    L = ["# Stage 3: development period 2024-26", "",
         f"Written {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC by `experiments/p_trend_dev.py`. Design: A14 and `results/p_trend/DESIGN_NOTES.md`. "
         "Only the 2024-26 names were loaded. Conventions: differences are model minus reference; a positive Sharpe difference favours the model; "
         "a negative QLIKE, variance or turnover difference means a lower value for the model. Intervals: paired circular block bootstrap, 20 kept test days "
         "per block, 5000 resamples, seed 0, 95% percentile. Sharpe and turnover use all weekdays of the test span (261 a year); the standardised "
         "return uses kept test days. Realised/target is root mean square return over root mean forecast variance. Files: `results/p_trend/dev/<series>/`.", ""]
    for series in ("tick", "bars"):
        run = tr.run_period("dev", series)
        tab = tr.write_period(OUT / series, "dev", series, run)
        i = tab["info"]
        L += [f"## {series} (`{i['name']}`, {'primary' if series == 'tick' else 'secondary'})", "",
              f"{i['test_days']} kept test days, {i['weekdays_in_span']} weekdays, {i['first_test']} to {i['last_test']}, {i['n_assets']} assets. "
              f"Rule A leverage constant L = {i['L_rule_A']:.5f} (`{series}/info.json`). Tables from `{series}/measures.csv` and `{series}/paired.csv`.", ""]
        L += tr.rule_tables_md(tab["meas"], tab["pair"])
        L += ["### Signal families alone, rule A with base_har_arith (`" + series + "/families.csv`)", "", tr.md(tab["fam"], index=False), ""]
        L += ["### Sanity checks", "",
              f"Combined signal on the test days: mean absolute value {i['combined_signal']['mean_abs']:.3f}, mean {i['combined_signal']['mean']:+.3f}, share at the cap of 2: "
              f"{i['combined_signal']['share_at_cap']:.4f}, share exactly zero: {i['combined_signal']['share_zero']:.4f} (`{series}/info.json`).", "",
              "Share of days on which each member signal is at its cap, mean over roots, full history: "
              + ", ".join(f"{k} {v:.3f}" for k, v in i["member_share_at_cap_full_history"].items()) + ".", "",
              "Close-to-close over session scaling factor, mean on test days: " + ", ".join(f"{k} {v:.2f}" for k, v in i["scale_factor_mean_on_test_days"].items()) + ".", "",
              "Weights (`" + series + "/weights_summary.csv`): gross leverage = sum of absolute weights; condition number of the close-to-close forecast matrix (used by rule C).", "",
              tr.md(tab["ws"], index=False), "",
              "Gross leverage of rule B by quarter, mean (`" + series + "/gross_leverage_rule_B_by_quarter.csv`):", "", tr.md(tab["lev_q"].round(2)), ""]
        print(f"{series}: done at {time.time() - t0:.0f}s", flush=True)
    (OUT / "SUMMARY.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
