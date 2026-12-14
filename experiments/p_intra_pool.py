"""Pooled evaluation of the intraday resizing study (A15): the three periods in time order, per window length.

    python -m experiments.p_intra_pool

Reads results/p_trend/intraday/final/<period>_w<minutes>/returns.npz (written by the frozen p_intra_final.py) and calls
functions of the frozen spdcov/trend_intraday.py only. Writes, per window length, pooled_measures_w<L>.csv,
pooled_paired_w<L>.csv, period_measures_w<L>.csv, period_paired_w<L>.csv, summary_table_w<L>.md, and POOLED.md with
the numbers behind the five predictions (predictions_w<L>.json).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import trend as tr
from spdcov import trend_intraday as ti

FINAL = Path(__file__).resolve().parents[1] / "results" / "p_trend" / "intraday" / "final"
FORECAST_ARMS = ti.FILE_ARMS
FIVE = [a for a in FORECAST_ARMS if a != "base_persistence"]


def main() -> None:
    t0 = time.time()
    L = ["# A15, pooled over 2020-22, 2022-24, 2024-26 (ticks)", "",
         "Arm minus reference with the 95% interval of the paired block bootstrap (20 kept test days inside each period, 5000 resamples, seed 0).",
         "Definitions: `results/p_trend/DESIGN_NOTES.md`, section A15. `oracle_window` uses the realised matrix of the window it sizes.", ""]
    for win in (70, 35):
        loaded = {p: ti.load_parts(FINAL / f"{p}_w{win}") for p in ti.ORDER}
        arms = [a for a in ti.ARMS if all(a in loaded[p][0] for p in ti.ORDER)]
        by_arm = {a: [loaded[p][0][a] for p in ti.ORDER] for a in arms}
        buckets = [loaded[p][1] for p in ti.ORDER]
        meas, pair = ti.measures_table(by_arm), ti.paired_table(by_arm, buckets)
        meas.to_csv(FINAL / f"pooled_measures_w{win}.csv", index=False)
        pair.to_csv(FINAL / f"pooled_paired_w{win}.csv", index=False)
        pm = pd.concat([pd.read_csv(FINAL / f"{p}_w{win}" / "measures.csv").assign(period=p) for p in ti.ORDER], ignore_index=True)
        pp = pd.concat([pd.read_csv(FINAL / f"{p}_w{win}" / "paired.csv").assign(period=p) for p in ti.ORDER], ignore_index=True)
        pm.to_csv(FINAL / f"period_measures_w{win}.csv", index=False)
        pp.to_csv(FINAL / f"period_paired_w{win}.csv", index=False)
        T = ti.table_head(scope=True) + ti.table_md(meas, pair, "pooled")
        for p in ti.ORDER:
            T += ti.table_md(pm[pm.period == p], pp[pp.period == p].drop(columns="period"), ti.PERIOD_LABEL[p])
        (FINAL / f"summary_table_w{win}.md").write_text("\n".join(T) + "\n")
        n_days = [len(x["r_sess"]) for x in by_arm["none"]]
        L += [f"## {win}-minute windows ({sum(n_days)} kept test days: {', '.join(str(n) for n in n_days)}; {int(meas.n_weekdays.iloc[0])} weekdays)", ""] + T + [""]

        # the numbers behind the predictions
        M = meas.set_index("arm")
        P = pair.set_index(["arm", "ref", "stat"])
        g = lambda a, stat, ref="none": {k: float(P.loc[(a, ref, stat), k]) for k in ("diff", "lo", "hi")}
        base_drag = float(M.loc["none", "sharpe_gross"] - M.loc["none", "sharpe_net"])
        pred = {
            "1_net_vs_none": {a: g(a, "sharpe_net") for a in FORECAST_ARMS}, "1_gross_vs_none": {a: g(a, "sharpe_gross") for a in FORECAST_ARMS},
            "2_oracle_window_net_vs_none": g("oracle_window", "sharpe_net"), "2_oracle_window_gross_vs_none": g("oracle_window", "sharpe_gross"),
            "3_net_sharpe": {a: float(M.loc[a, "sharpe_net"]) for a in FORECAST_ARMS},
            "3_largest_gap_among_five": float(max(M.loc[a, "sharpe_net"] for a in FIVE) - min(M.loc[a, "sharpe_net"] for a in FIVE)),
            "3_net_vs_base_har_arith_arm": {a: g(a, "sharpe_net", "base_har_arith") for a in FORECAST_ARMS if a != "base_har_arith"},
            "3_cost_in_sharpe_of_none": base_drag,
            "3_extra_cost_in_sharpe": {a: g(a, "cost_in_sharpe") for a in FORECAST_ARMS + ["oracle_window"]},
            "4_var_z": {a: float(M.loc[a, "var_z"]) for a in arms}, "4_var_z_rel_vs_none": {a: g(a, "var_z_rel") for a in FORECAST_ARMS + ["oracle_window"]},
            "4_rv_over_fc": {a: float(M.loc[a, "rv_over_fc"]) for a in arms}, "4_rv_over_daily_fc": {a: float(M.loc[a, "rv_over_daily_fc"]) for a in arms},
            "4_var_z_daily_fc": {a: float(M.loc[a, "var_z_daily_fc"]) for a in arms},
        }
        (FINAL / f"predictions_w{win}.json").write_text(json.dumps(pred, indent=1))
        f = lambda x: tr.fmt_ci(x["diff"], x["lo"], x["hi"])
        L += [f"Numbers behind the predictions ({win}-minute windows, pooled; file `predictions_w{win}.json`):", "",
              "- Net Sharpe minus `none`: " + "; ".join(f"`{a}` {f(v)}" for a, v in pred["1_net_vs_none"].items()) + ".",
              "- Gross Sharpe minus `none`: " + "; ".join(f"`{a}` {f(v)}" for a, v in pred["1_gross_vs_none"].items()) + ".",
              f"- `oracle_window` minus `none`: net {f(pred['2_oracle_window_net_vs_none'])}, gross {f(pred['2_oracle_window_gross_vs_none'])}.",
              f"- Largest gap in net Sharpe among {', '.join('`' + a + '`' for a in FIVE)}: {pred['3_largest_gap_among_five']:.3f}. Against the `base_har_arith` arm: "
              + "; ".join(f"`{a}` {f(v)}" for a, v in pred["3_net_vs_base_har_arith_arm"].items()) + ".",
              f"- Cost in Sharpe (gross minus net): `none` {base_drag:.3f}; extra over `none`: " + "; ".join(f"`{a}` {f(v)}" for a, v in pred["3_extra_cost_in_sharpe"].items()) + ".",
              "- Variance of the standardised session return relative to `none`: " + "; ".join(f"`{a}` {tr.fmt_ci(v['diff'], v['lo'], v['hi'], True, 1)}" for a, v in pred["4_var_z_rel_vs_none"].items()) + ".",
              "- Realised over forecast session volatility (the arm's own forecast): " + "; ".join(f"`{a}` {v:.3f}" for a, v in pred["4_rv_over_fc"].items()) + ".",
              "- The same against the daily forecast w'F_d w for every arm: " + "; ".join(f"`{a}` {v:.3f}" for a, v in pred["4_rv_over_daily_fc"].items())
              + "; variance of z on that basis: " + "; ".join(f"`{a}` {v:.3f}" for a, v in pred["4_var_z_daily_fc"].items()) + ".", ""]
        extra = meas[["arm", "ret_net_ann", "vol_net_ann", "worst_day", "max_drawdown", "share_m_default"]]
        L += ["Further columns:", "", tr.md(extra, index=False), ""]
        print(f"w{win} pooled {time.time() - t0:.0f}s", flush=True)
    checks = []
    for p in ti.ORDER:
        for win in (70, 35):
            c = json.loads((FINAL / f"{p}_w{win}" / "checks.json").read_text())["checks"]
            checks.append({"period": ti.PERIOD_LABEL[p], "windows": win, "window returns vs A14 session": c["window_returns_vs_A14_session_max_abs_diff"],
                           **{f"none vs A14 {k}": v for k, v in c["none_vs_A14"].items()}, "weights vs A14": c["weights_vs_A14_max_abs_diff"],
                           "persistence file vs previous row": c["persistence_file_equals_previous_window_max_abs_diff"], "m set to 1": sum(c["m_default_count"].values())})
    checks = pd.DataFrame(checks)
    checks.to_csv(FINAL / "checks.csv", index=False)
    L += ["## Checks (largest absolute differences)", "", tr.md(checks, index=False, fmt="{:.2e}"), ""]
    (FINAL / "POOLED.md").write_text("\n".join(L))
    print(f"written {FINAL / 'POOLED.md'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
