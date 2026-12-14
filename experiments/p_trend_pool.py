"""Pooled evaluation of the trend study (A14) over the three periods.

    python -m experiments.p_trend_pool

Reads results/p_trend/final/<period>_<series>/returns.npz (written by the frozen experiments/p_trend_final.py),
pools the periods in time order (pre17, hold, dev) and writes results/p_trend/final/POOLED.md with the paired
block bootstrap of A14 (circular blocks of 20 kept test days resampled inside each period, 5000 resamples, seed 0)
against base_har_arith and base_ewma per sizing rule, plus csv tables and the tables used by SUMMARY.md.
Nothing is recomputed from prices or forecasts; only functions of spdcov/trend.py are used.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import trend as tr

FINAL = Path(__file__).resolve().parents[1] / "results" / "p_trend" / "final"
ORDER = ["pre17", "hold", "dev"]
FOUR = ["base_har_arith", "fin_riem_ar_xs", "r3_rob_slot", "r3_avg"]
LABEL = {"pre17": "2020-22", "hold": "2022-24", "dev": "2024-26", "pooled": "pooled"}


def ci(P, key, pct=False, nd=2):
    if key not in P.index:
        return "-"
    x = P.loc[key]
    return tr.fmt_ci(x["diff"], x["lo"], x["hi"], pct, nd)


def main() -> None:
    t0 = time.time()
    L = ["# Pooled evaluation over the three periods (A14)", "",
         f"Written {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC by `experiments/p_trend_pool.py` from `results/p_trend/final/<period>_<series>/returns.npz`.", "",
         "Conventions. Differences are model minus reference. A positive Sharpe difference favours the model. A negative difference in QLIKE, in the variance "
         "of the standardised return or in turnover means a lower value for the model. Relative differences are ratio minus one, in percent. Intervals are 95% "
         "percentile intervals of the paired circular block bootstrap: blocks of 20 consecutive kept test days resampled inside each period, 5000 resamples, "
         "seed 0, the same resample for model and reference. Sharpe and turnover use all weekdays of the test spans (261 a year); the standardised return "
         "(portfolio return over forecast volatility) uses the kept test days. Realised/target is the root mean square return over the root mean forecast variance. "
         "QLIKE is the mean of z^2 - log z^2 - 1. Periods are pooled in time order: 2020-22 (`pre17`, 17 assets), 2022-24 (`hold`), 2024-26 (`dev`).", ""]
    for series in ("tick", "bars"):
        per, buckets, infos = {}, [], {}
        for p in ORDER:
            per[p], b, _ = tr.load_parts(FINAL / f"{p}_{series}")
            buckets.append(b)
            infos[p] = json.loads((FINAL / f"{p}_{series}" / "info.json").read_text())
        by_key = {k: [per[p][k] for p in ORDER] for k in per["dev"]}
        lengths = [len(x["r_sess"]) for x in by_key[("B", "base_har_arith")]]
        meas = tr.measures_table(by_key)
        pair = tr.paired_table(by_key, buckets)
        idx = tr.block_indices(lengths, 20, 5000, 0)
        extra = []
        for rule in tr.RULES:
            pairs = [(m, "daily_ewma") for m in tr.MODELS if m != "daily_ewma"] + [(a, b) for i, a in enumerate(FOUR) for b in FOUR[:i]]
            pairs += [("oracle", m) for m in tr.MODELS if m not in ("oracle", "daily_ewma")]
            for m, ref in pairs:
                for stat, v in tr.paired(by_key[(rule, m)], by_key[(rule, ref)], buckets, idx).items():
                    extra.append({"rule": rule, "model": m, "ref": ref, "stat": stat, **v})
        extra = pd.DataFrame(extra)
        meas.to_csv(FINAL / f"pooled_measures_{series}.csv", index=False)
        pair.to_csv(FINAL / f"pooled_paired_{series}.csv", index=False)
        extra.to_csv(FINAL / f"pooled_paired_extra_{series}.csv", index=False)
        pm = pd.concat([pd.read_csv(FINAL / f"{p}_{series}" / "measures.csv").assign(period=p) for p in ORDER])
        pp = pd.concat([pd.read_csv(FINAL / f"{p}_{series}" / "paired.csv").assign(period=p) for p in ORDER])
        fam = pd.concat([pd.read_csv(FINAL / f"{p}_{series}" / "families.csv").assign(period=p) for p in ORDER])
        pm.to_csv(FINAL / f"period_measures_{series}.csv", index=False)
        pp.to_csv(FINAL / f"period_paired_{series}.csv", index=False)
        fam.to_csv(FINAL / f"period_families_{series}.csv", index=False)

        n_days = ", ".join(f"{LABEL[p]} {n}" for p, n in zip(ORDER, lengths))
        L += [f"## {series} ({'primary' if series == 'tick' else 'secondary'}): names " + ", ".join(f"`{infos[p]['name']}`" for p in ORDER), "",
              f"Kept test days: {n_days}; total {sum(lengths)}. Weekdays in the test spans: {sum(infos[p]['weekdays_in_span'] for p in ORDER)}. "
              "Rule A leverage constant per period: " + ", ".join(f"{LABEL[p]} {infos[p]['L_rule_A']:.5f}" for p in ORDER) + ". "
              f"Files: `pooled_measures_{series}.csv`, `pooled_paired_{series}.csv`, `pooled_paired_extra_{series}.csv`, `period_measures_{series}.csv`, "
              f"`period_paired_{series}.csv`.", ""]
        P = pair.set_index(["rule", "model", "ref", "stat"])
        for rule in tr.RULES:
            g = meas[meas.rule == rule].set_index("model")
            L += [f"### Rule {rule}, pooled: Sharpe", "",
                  "| model | net Sharpe 2020-22 | 2022-24 | 2024-26 | pooled net | pooled gross | net - base_har_arith | net - base_ewma | ann. vol net | worst day | max drawdown | cost /yr |",
                  "|" + "---|" * 12]
            for m in tr.MODELS:
                sp = [pm[(pm.rule == rule) & (pm.model == m) & (pm.period == p)].sharpe_net.iloc[0] for p in ORDER]
                x = g.loc[m]
                L.append(f"| {m} | {sp[0]:.2f} | {sp[1]:.2f} | {sp[2]:.2f} | {x.sharpe_net:.2f} | {x.sharpe_gross:.2f} | {ci(P, (rule, m, 'base_har_arith', 'sharpe_net'))} | "
                         f"{ci(P, (rule, m, 'base_ewma', 'sharpe_net'))} | {x.vol_net_ann:.4f} | {x.worst_day:.4f} | {x.max_drawdown:.4f} | {x.cost_per_year:.4f} |")
            L += ["", f"### Rule {rule}, pooled: standardised portfolio return, session accounting", "",
                  "| model | realised/target | var z | var z - base_har_arith | var z - base_ewma | QLIKE | QLIKE vs base_har_arith | QLIKE vs base_ewma | QLIKE rv (supplementary) |",
                  "|" + "---|" * 9]
            for m in tr.MODELS:
                x = g.loc[m]
                L.append(f"| {m} | {x.rv_over_target_sess:.3f} | {x.var_z_sess:.3f} | {ci(P, (rule, m, 'base_har_arith', 'var_z_sess'), nd=3)} | {ci(P, (rule, m, 'base_ewma', 'var_z_sess'), nd=3)} | "
                         f"{x.qlike_sess:.3f} | {ci(P, (rule, m, 'base_har_arith', 'qlike_sess_rel'), True, 1)} | {ci(P, (rule, m, 'base_ewma', 'qlike_sess_rel'), True, 1)} | {x.qlike_rv_sess:.4f} |")
            L += ["", f"### Rule {rule}, pooled: close-to-close accounting and turnover", "",
                  "| model | realised/target | var z | var z - base_har_arith | QLIKE | QLIKE vs base_har_arith | QLIKE vs base_ewma | turnover /yr | turnover vs base_har_arith | turnover vs base_ewma | vol of 20d vol |",
                  "|" + "---|" * 11]
            for m in tr.MODELS:
                x = g.loc[m]
                L.append(f"| {m} | {x.rv_over_target_c2c:.3f} | {x.var_z_c2c:.3f} | {ci(P, (rule, m, 'base_har_arith', 'var_z_c2c'), nd=3)} | {x.qlike_c2c:.3f} | "
                         f"{ci(P, (rule, m, 'base_har_arith', 'qlike_c2c_rel'), True, 1)} | {ci(P, (rule, m, 'base_ewma', 'qlike_c2c_rel'), True, 1)} | {x.turnover:.1f} | "
                         f"{ci(P, (rule, m, 'base_har_arith', 'turnover_rel'), True, 1)} | {ci(P, (rule, m, 'base_ewma', 'turnover_rel'), True, 1)} | {x.vol_of_vol20:.4f} |")
            L.append("")

        # the tables of SUMMARY.md, section 2: one per rule, risk model by period and pooled
        S = []
        PP = pp.set_index(["period", "rule", "model", "ref", "stat"])
        for rule in tr.RULES:
            S += [f"### Rule {rule} ({series})", "",
                  "| scope | model | net Sharpe | net Sharpe - base_har_arith | realised/target session | realised/target c2c | QLIKE session vs base_har_arith | turnover /yr |",
                  "|" + "---|" * 8]
            for scope in ["pooled"] + ORDER:
                for m in tr.MODELS:
                    if scope == "pooled":
                        x = meas[(meas.rule == rule) & (meas.model == m)].iloc[0]
                        d, q = ci(P, (rule, m, "base_har_arith", "sharpe_net")), ci(P, (rule, m, "base_har_arith", "qlike_sess_rel"), True, 1)
                    else:
                        x = pm[(pm.rule == rule) & (pm.model == m) & (pm.period == scope)].iloc[0]
                        d, q = ci(PP, (scope, rule, m, "base_har_arith", "sharpe_net")), ci(PP, (scope, rule, m, "base_har_arith", "qlike_sess_rel"), True, 1)
                    S.append(f"| {LABEL[scope]} | {m} | {x.sharpe_net:.2f} | {d} | {x.rv_over_target_sess:.3f} | {x.rv_over_target_c2c:.3f} | {q} | {x.turnover:.1f} |")
            S.append("")
        (FINAL / f"summary_tables_{series}.md").write_text("\n".join(S))

        # strategy by period and family
        L += [f"### Signal families alone, rule A with base_har_arith, by period ({series}; `period_families_{series}.csv`)", "",
              tr.md(fam[["period", "family", "sharpe_gross", "sharpe_net", "vol_net_ann", "turnover", "cost_per_year"]], index=False, fmt="{:.3f}"), ""]
        print(f"{series}: done at {time.time() - t0:.0f}s", flush=True)
    (FINAL / "POOLED.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
