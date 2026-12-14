"""w08: assemble results/w_wide/SUMMARY.md from the files of results/w_wide/ (run on the machine that holds them).

    python3 -m experiments.w08_summary

Section 1 of the existing SUMMARY.md (the universe rule, written before any candidate bar was downloaded) is kept
word for word; every table below it is read from the csv and json files written by w01, w02, w04, w05 and w07, so
that no number is typed by hand. The prose (verdicts, limits) is in results/w_wide/summary_text/*.md, written by
hand after the tables were read.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "w_wide"
TEXT = OUT / "summary_text"
CAND = ("fin_riem_ar_xs", "fin_riem_ard_xs", "ae_final_tpca")
R3 = ("r3_rob_slot", "r3_rob_lead", "r3_eig_aj", "r3_eig_jd", "r3_avg")
PERIOD = {"dev": "2024-26 (development)", "hold": "2022-24 (validation)"}
BASE_OF = {15: "tick_w15", 35: "tick_w35", 70: "tick_w70", 280: "tick_daily"}


def pct(x: float) -> str:
    return f"{100 * x:+.1f}"


def cell(r) -> str:
    return f"{pct(r.rel)}% [{pct(r.ci95_lo)}, {pct(r.ci95_hi)}] p={r.dm_p:.2f} {int(r.folds_A_better)}/{int(r.n_folds)}"


def nlabel(n: int, rule: bool) -> str:
    return f"{n}" if rule else f"{n}*"


def text(name: str) -> list[str]:
    p = TEXT / f"{name}.md"
    return [p.read_text().rstrip(), ""] if p.exists() else [f"(text {name} not written yet)", ""]


def score_table(comps: pd.DataFrame, period: str, loss: str, models, kind: str, with_base: bool = True) -> list[str]:
    d = comps[(comps.period == period) & (comps.loss == loss) & (comps.scope == "all") & (comps.comparison == kind)]
    models = [m for m in models if m in set(d.A)]
    if not models:
        return ["(not run)", ""]
    L = ["| window | n | " + ("best classical | " if with_base else "") + " | ".join(models) + " |", "|---|---|" + ("---|" if with_base else "") + "---|" * len(models)]
    for (w, n), g in d.groupby(["window", "n_assets"], sort=True):
        x = g.set_index("A")
        L.append(f"| {w} | {nlabel(n, bool(g.rule_size.iloc[0]))} | " + (f"{g.B.iloc[0].replace('base_', '')} | " if with_base else "")
                 + " | ".join(cell(x.loc[m]) if m in x.index else "not run" for m in models) + " |")
    return L + [""]


def short_table(comps: pd.DataFrame, models, kind: str = "candidate vs best classical") -> list[str]:
    """Stein loss, per cent against the best classical model, one row per window and n, both periods side by side."""
    d = comps[(comps.loss == "Stein") & (comps.scope == "all") & (comps.comparison == kind)]
    models = [m for m in models if m in set(d.A)]
    L = ["| window | n | " + " | ".join(f"{m} dev" for m in models) + " | " + " | ".join(f"{m} hold" for m in models) + " |",
         "|---|---|" + "---|" * (2 * len(models))]
    for (w, n), g in d.groupby(["window", "n_assets"], sort=True):
        cells = []
        for period in ("dev", "hold"):
            x = g[g.period == period].set_index("A")
            cells += [f"{pct(x.loc[m].rel)} [{pct(x.loc[m].ci95_lo)}, {pct(x.loc[m].ci95_hi)}]" if m in x.index else "not run" for m in models]
        L.append(f"| {w} | {nlabel(n, bool(g.rule_size.iloc[0]))} | " + " | ".join(cells) + " |")
    return L + [""]


def main() -> None:
    old = (OUT / "SUMMARY.md").read_text()
    m = re.search(r"^## 1\. Universe rule.*?(?=^## |\Z)", old, flags=re.S | re.M)
    rule_text = m.group(0).rstrip()
    comps = pd.read_csv(OUT / "scores" / "comparisons.csv")
    models = pd.read_csv(OUT / "scores" / "models.csv")
    uni = json.loads((OUT / "universe.json").read_text())
    rule = pd.read_csv(OUT / "universe_rule.csv")
    shrink = json.loads((OUT / "shrink.json").read_text())
    series = pd.concat([pd.read_csv(OUT / f"series_{p}.csv") for p in ("dev", "hold")] + [pd.read_csv(OUT / "series_sensitivity.csv")], ignore_index=True)
    panel = {p: json.loads((OUT / f"panel_{p}.json").read_text()) for p in ("dev", "hold")}
    checks = {p: json.loads((OUT / f"checks_{p}.json").read_text()) for p in ("dev", "hold")}
    noise = pd.concat([pd.read_csv(OUT / f"noise_{p}.csv") for p in ("dev", "hold")], ignore_index=True)
    timings = pd.read_csv(OUT / "timings.csv")
    sv, sc, sl = (pd.read_csv(OUT / f) for f in ("sr3_variance.csv", "sr3_condition.csv", "sr3_loss_split.csv"))
    n_series = comps.config.nunique()
    r3_have = [x for x in R3 if x in set(comps.A)]

    L = ["# Idea 3: the frozen model lists on a wider universe", "",
         f"Assembled by experiments/w08_summary.py on {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC from the files of results/w_wide/ "
         f"({n_series} scored series). Section 1 was written first, before the data; the result is put ahead of it.", ""]
    L += ["## Result", ""] + text("result")
    L += ["Stein loss against the best classical model of each series, per cent (negative: better), 95% block-bootstrap interval in brackets. "
          "n with a star is not a size of the universe rule: it is the 40-contract universe without SR3, added after the n = 40 scores were seen (section 5).", ""]
    L += short_table(comps, CAND)
    L += ["![Stein loss against the best classical model by number of contracts](wide_stein_vs_n.png)", ""]
    if r3_have:
        head = [x for x in ("r3_rob_slot", "r3_eig_aj", "r3_avg") if x in r3_have]
        L += ["Round-three finalists, same layout (r3_rob_lead and r3_eig_jd are in section 8; `not run` marks a series that was cut for time):", ""] + short_table(comps, head)
        L += ["![Round-three finalists](wide_stein_vs_n_r3.png)", ""]

    L += [rule_text, ""]

    # ---- 2 universe
    L += ["## 2. What the rule gave", ""] + text("universe")
    L += ["| root | group | share of session minutes with a trade | days with a trade in the first and last ten minutes | failing days of 494 | R1 | R2 | result | position |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rule.itertuples():
        L.append(f"| {r.root} | {r.group} | {r.activity:.3f} | {r.edge_share:.3f} | {int(r.failing_days)} | {'yes' if r.R1 else 'no'} | {'yes' if r.R2 else 'no'} | {r.status} | {int(r.position) if r.position else ''} |")
    L += ["", "Order (the first 18 are the original roots): " + " ".join(uni["order"]) + ".", "",
          "Nested universes: " + "; ".join(f"n = {k}: the first {k}" for k in uni["sizes"]) + f". Reference days kept by size: {uni['reference_days_kept_by_size']}.", ""]

    # ---- 3 data
    L += ["## 3. Data", ""] + text("data")

    # ---- 4 panels and series
    L += ["## 4. Panels, series and checks", ""] + text("series")
    L += ["| period | weekdays with data | days kept, 18 roots | 27 | 36 | 40 (used for every n) | days lost to added roots only |", "|---|---|---|---|---|---|---|"]
    for p in ("dev", "hold"):
        j = panel[p]
        k = j["days_kept_by_size"]
        L.append(f"| {PERIOD[p]} | {j['weekdays_with_data']} | {k['18']} | {k['27']} | {k['36']} | {k['40']} | {j.get('days_only_added_roots_fail', '')} |")
    L += ["", "Shrinkage toward the diagonal (weight), fixed on 2024-26 and used unchanged on 2022-24:", "",
          "| n | tick_daily (280 min) | tick_w70 | tick_w35 | tick_w15 | daily (bars) |", "|---|---|---|---|---|---|"]
    for n in (18, 27, 36, 39, 40):
        L.append(f"| {nlabel(n, n != 39)} | " + " | ".join(f"{shrink[f'n{n}_{b}']:g}" for b in ("tick_daily", "tick_w70", "tick_w35", "tick_w15", "daily")) + " |")
    L += ["", "Series (condition numbers are those of the correlation matrices after regularisation: median / 99% / maximum; "
          "`needed` is the weight the rule would give on that period's own data; `floored` counts matrices with a zero variance set to the floor):", "",
          "| series | days | windows per day | matrices | shrink | needed | above 1000 before / after | floored | condition number | positive definite |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in series.sort_values(["period", "window", "n"], key=lambda c: c.map({"dev": 0, "hold": 1}) if c.name == "period" else c).itertuples():
        L.append(f"| {r.name} | {r.days} | {r.per_day} | {r.matrices} | {r.shrink:g} | {r.needed_shrink:g} | {int(r.above_1000_before)} / {int(r.above_1000_after)} | "
                 f"{int(r.zero_variance_matrices)} | {r.cond_median:.0f} / {r.cond_p99:.0f} / {r.cond_max:.0f} | {'yes' if r.positive_definite else 'NO'} |")
    L += ["", "The n = 18 block against the existing series on the common days:", "",
          "| series | existing series | common days | matrices compared | largest relative difference | matrices differing by more than 1e-9 |", "|---|---|---|---|---|---|"]
    for p in ("dev", "hold"):
        for c in checks[p]["against_existing"]:
            L.append(f"| {c['series']} | {c['existing']} | {c['common_days']} | {c['matrices_compared']} | {c['max_relative_difference']:.1e} | {c['matrices_differing_above_1e-9']} |")
    L += ["", "Split-half noise share (share of the squared affine-invariant distance between consecutive matrices that is estimation noise; "
          "additive estimate, at the series' own shrinkage; `usable`: share of windows whose two half-sample matrices are both positive definite):", "",
          "| period | window | n | shrink | noise share | usable |", "|---|---|---|---|---|---|"]
    own = noise[(noise.source == "mid-quotes") & np.isclose(noise.series_shrink, noise.shrink_used)]
    for r in own.sort_values(["period", "window", "n"]).itertuples():
        L.append(f"| {PERIOD[r.period]} | {r.window} | {r.n} | {r.shrink_used:g} | {r.noise_share_additive:.2f} | {r.split_used:.2f} |")
    L.append("")

    # ---- 5 SR3
    L += ["## 5. SR3 and the n = 39 sensitivity (added after the n = 40 scores were seen; not part of the universe rule)", ""] + text("sr3")
    L += ["Realised variance of SR3 against the other 39 contracts (share of windows):", "",
          "| period | window | SR3: exactly zero (floored) | SR3: below 1% of its median | SR3: below 10% of its median | SR3: floor / median | any other contract: largest share floored | other contracts: largest share below 10% of the median |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sv.itertuples():
        L.append(f"| {PERIOD[r.period]} | {r.window} | {100 * r.last_zero_share:.1f}% | {100 * r.last_below_1pct_of_median:.1f}% | {100 * r.last_below_10pct_of_median:.1f}% | "
                 f"{r.last_floor_over_median:.4f} | {100 * r.others_max_zero_share:.2f}% ({r.others_max_zero_share_root}) | {100 * r.others_max_below_10pct_of_median:.1f}% ({r.others_max_below_10pct_of_median_root}) |")
    L += ["", "Condition numbers of the series with and without SR3 (covariance: largest over smallest eigenvalue; median / 99% / maximum):", "",
          "| period | window | n | covariance condition number | correlation condition number | largest / smallest variance, median | maximum |", "|---|---|---|---|---|---|---|"]
    for r in sc.itertuples():
        L.append(f"| {PERIOD[r.period]} | {r.window} | {nlabel(r.n, r.n != 39)} | {r.cov_cond_median:.2g} / {r.cov_cond_p99:.2g} / {r.cov_cond_max:.2g} | "
                 f"{r.corr_cond_median:.0f} / {r.corr_cond_p99:.0f} / {r.corr_cond_max:.0f} | {r.variance_spread_median:.2g} | {r.variance_spread_max:.2g} |")
    L += ["", "Mean Stein loss of the stored n = 40 forecasts by what SR3 did (test windows; `share` is the share of test windows in the group):", "",
          "| period | window | model | SR3 floored in the window | floored in the window before only | neither |", "|---|---|---|---|---|---|"]
    for (p, w, mname), g in sl.groupby(["period", "window", "model"], sort=False):
        x = g.set_index("group")
        L.append(f"| {PERIOD[p]} | {w} | {mname} | " + " | ".join(f"{x.loc[k].mean_stein:.1f} (share {100 * x.loc[k].share_of_test_windows:.0f}%)"
                                                                  for k in ("floored in the window", "floored in the window before only", "neither")) + " |")
    L += ["", "The n = 40 forecasts scored without SR3 (same forecasts, the SR3 row and column removed from forecast and target; no model refitted), "
          "Stein loss against the best classical model:", ""]
    for p in ("dev", "hold"):
        d = comps[(comps.period == p) & (comps.loss == "Stein") & (comps.scope != "all") & (comps.comparison == "candidate vs best classical")]
        ms = [x for x in CAND + R3 if x in set(d.A)]
        L += [f"{PERIOD[p]}:", "", "| window | best classical | " + " | ".join(ms) + " |", "|---|---|" + "---|" * len(ms)]
        for w, g in d.groupby("window", sort=True):
            x = g.set_index("A")
            L.append(f"| {w} | {g.B.iloc[0].replace('base_', '')} | " + " | ".join(cell(x.loc[k]) if k in x.index else "not run" for k in ms) + " |")
        L.append("")

    # ---- 6 runs
    L += ["## 6. Runs and run times", ""] + text("runs")
    t = timings[timings.folds == "all"].copy()
    t["n"] = t.config.str.extract(r"_n(\d+)_")[0].astype(int)
    t["base"] = t.config.str.extract(r"_n\d+_(.*)$")[0]
    t["period"] = np.where(t.config.str.startswith("hold_"), "hold", "dev")
    L += ["Wall-clock seconds of each family on the 2024-26 series (workers in brackets); the 2022-24 series took 15% (classical, ae_final_tpca) and 26% (geometric) less in total, with partly different worker counts:", "",
          "| series | classical (5 + DCC + BEKK) | geometric (6 models of f1_final) | ae_final_tpca |", "|---|---|---|---|"]
    for base in ("tick_w15", "tick_w35", "tick_w70", "tick_daily"):
        for n in (40, 39, 36, 27, 18):
            g = t[(t.period == "dev") & (t.base == base) & (t.n == n)].set_index("family")
            L.append(f"| wide_n{n}_{base} | " + " | ".join(f"{int(g.loc[f].seconds)} ({int(g.loc[f].jobs)})" if f in g.index else "" for f in ("base", "fin", "ae")) + " |")
    L += ["", f"Sum over all {t.config.nunique()} series: classical {t[t.family == 'base'].seconds.sum() / 3600:.1f} h, geometric {t[t.family == 'fin'].seconds.sum() / 3600:.1f} h, "
          f"ae_final_tpca {t[t.family == 'ae'].seconds.sum() / 3600:.1f} h of wall clock at the stated workers.", ""]

    # ---- 7 scores
    L += ["## 7. Scores of the frozen lists", ""] + text("scores")
    for p in ("dev", "hold"):
        for loss in ("Stein", "Frobenius"):
            L += [f"### {PERIOD[p]}: {loss} loss, the three candidates against the best classical model", ""] + score_table(comps, p, loss, CAND, "candidate vs best classical")
        L += [f"### {PERIOD[p]}: Stein loss, the three candidates against base_har_arith (the reference fixed in the plan)", ""] + score_table(comps, p, "Stein", CAND, "candidate vs reference", False)
        d = comps[(comps.period == p) & (comps.loss == "Stein") & (comps.scope == "all")]
        L += [f"### {PERIOD[p]}: transport against the log chart (fin_riem_ar against fin_le_ar) and Euclidean against transport (fin_euc_ar against fin_riem_ar), Stein loss", "",
              "| window | n | fin_riem_ar vs fin_le_ar | fin_euc_ar vs fin_riem_ar |", "|---|---|---|---|"]
        for (w, n), g in d.groupby(["window", "n_assets"], sort=True):
            x, y = g[g.comparison == "transport vs log chart"], g[g.comparison == "Euclidean vs transport"]
            L.append(f"| {w} | {nlabel(n, bool(g.rule_size.iloc[0]))} | {cell(x.iloc[0]) if len(x) else 'not run'} | {cell(y.iloc[0]) if len(y) else 'not run'} |")
        L.append("")
        mp = models[models.period == p]
        piv = mp.pivot_table(index="model", columns=["window", "n_assets"], values="qlike_vs_ewma")
        order = [x for x in ["base_persistence", "base_ewma", "base_har_arith", "base_har_geocorr", "base_har_wins99", "base_dcc_wins99", "base_bekk", "fin_riem_ar", "fin_le_ar",
                             "fin_euc_ar", "fin_riem_ar_xs", "fin_riem_ard_xs", "fin_le_kf_xs", "ae_final_tpca"] + list(R3) if x in piv.index]
        piv = piv.loc[order]
        lo = piv.min(axis=0)
        L += [f"### {PERIOD[p]}: mean Stein loss as a ratio to base_ewma (lowest of the column in bold)", "",
              "| model | " + " | ".join(f"w{w} n{nlabel(n, n != 39)}" for w, n in piv.columns) + " |", "|---|" + "---|" * len(piv.columns)]
        for mname, row in piv.iterrows():
            L.append(f"| {mname} | " + " | ".join(("" if not np.isfinite(v) else f"**{v:.3f}**" if v == lo[c] else f"{v:.3f}") for c, v in row.items()) + " |")
        L.append("")

    # ---- 8 round three
    L += ["## 8. Round-three finalists on the wide names", ""] + text("r3")
    if (OUT / "r3_runs.csv").exists():
        rr = pd.read_csv(OUT / "r3_runs.csv")
        L += ["Runs (wall-clock seconds and workers of each invocation, from the queue logs; `yes` without a time: the forecast files exist but the "
              "invocation's end was not logged because the queue was re-ordered while it ran; `cut`: not run for time):", "",
              "| series | r3_rob_final (r3_rob_slot, r3_rob_lead) | r3_eig_final (r3_eig_aj, r3_eig_jd) | r3_avg_final (r3_avg) |", "|---|---|---|---|"]
        for name, g in rr.groupby("name", sort=False):
            x = g.set_index("kind")
            L.append(f"| {name} | " + " | ".join((str(x.loc[k, "status"]).split(" (")[0] if k == "avg" and str(x.loc[k, "status"])[0].isdigit() else str(x.loc[k, "status"])) if k in x.index else "" for k in ("rob", "eig", "avg")) + " |")
        L.append("")
    if r3_have:
        for p in ("dev", "hold"):
            for loss in ("Stein", "Frobenius"):
                L += [f"### {PERIOD[p]}: {loss} loss, against the best classical model", ""] + score_table(comps, p, loss, r3_have, "candidate vs best classical")
                L += [f"### {PERIOD[p]}: {loss} loss, against fin_riem_ar_xs", ""] + score_table(comps, p, loss, r3_have, "candidate vs fin_riem_ar_xs", False)

    L += ["## 9. Running a further frozen script on these names", ""] + text("command")
    L += ["## 10. What was cut, what was not checked, and departures from the request", ""] + text("limits")
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'SUMMARY.md'}: {len(L)} lines, {n_series} series, round-three models: {r3_have}")


if __name__ == "__main__":
    main()
