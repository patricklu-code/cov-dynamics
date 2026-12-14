"""s_test: results/s_final/TEST.md and HEADLINE.csv, Part 1 of amendment A22 (the frozen scorer on the four sector-fund
series s1_tick_w70 .. s4_tick_w70), and the verdicts of its predictions 1, 2 and 3.

    py -m experiments.s_test [--folders results/s_final/s1_tick ... results/s_final/s4_tick]
                             [--corr results/s_final/corr] [--notes results/s_final/TEST_NOTES.md] [--out results/s_final/TEST.md]

Figures: experiments.r4_pool (per-fold csv files of the frozen scorer; fold-level relative loss; the test blocks of a
period resampled jointly, the periods independently, 5,000 draws), tables with the functions of experiments.r4_test
and the comparison list of experiments.r6_test (none of them edited; the years of s1..s4 are added to the table of
r4_test at run time). Prediction 3 is read from the outputs of experiments.s_corr (run it first).

Verdict rules, written in results/s_final/PROGRESS.md before any run:
  1  r3_rob_slot against har_matrix, Stein, four periods pooled: point in [-8, -1] and the interval below zero
  2  fin_riem_ar_xs against har_matrix, Stein, pooled: point in [-6, +3]
  3  average correlation, squared error of the Fisher transform, r3_rob_slot against har_matrix, pooled: point below zero

HEADLINE.csv has the columns of results/r6_final/HEADLINE.csv: its twelve comparisons, r3_rob_slot against
bank_nofactor, and the Stein comparisons again on the Frobenius loss (statistic `frobenius`). The rows of prediction 3
are in results/s_final/corr/HEADLINE_CORR.csv (same columns).
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from experiments import r4_pool as P
from experiments import r4_test as T
from experiments.r4_final import BANK, BANK0, MATRIX, cell, md, pc
from experiments.r5_test import worst_windows
from experiments.r6_test import HEAD as HEAD6
from experiments.r6_test import SHORT
from spdcov.data import ROOT

GEO, WINS, FIN = P.GEO, P.WINS, P.FIN
PERIODS = ("s1", "s2", "s3", "s4")
WANT = [f"{p}_tick_w70" for p in PERIODS]
T.PERIOD_TEXT.update({"s1": "2018-11 to 2020-10", "s2": "2020-11 to 2022-10", "s3": "2022-11 to 2024-10", "s4": "2024-11 to 2026-10"})
HEAD = HEAD6[:7] + ((f"{BANK} vs {BANK0}", "stein", BANK, BANK0, None),) + HEAD6[7:]
FROB = tuple((f"{lab} (Frobenius)", "frobenius", a, b, None) for lab, st, a, b, ref in HEAD if st == "stein" and ref is None)
CORR_ROWS = ((BANK, MATRIX), (BANK, WINS), (BANK, GEO), (BANK, FIN), (FIN, MATRIX), ("r3_avg", MATRIX), (BANK0, MATRIX), (BANK, BANK0),
             (WINS, MATRIX), (GEO, MATRIX), ("ewma", MATRIX), ("persistence", MATRIX))


def corr_table(df: pd.DataFrame, stat: str) -> str:
    rows = []
    for a, b in CORR_ROWS:
        row = {"figure": f"{a} vs {b}"}
        for sc in ("pooled",) + PERIODS:
            x = df[(df.statistic == stat) & (df.a == a) & (df.b == b) & (df.scope == sc)]
            row[sc] = cell(x["mean"].iloc[0], x["lo"].iloc[0], x["hi"].iloc[0]) if len(x) else ""
        rows.append(row)
    return md(pd.DataFrame(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folders", nargs="+", default=[f"results/s_final/{p}_tick" for p in PERIODS])
    ap.add_argument("--corr", default="results/s_final/corr")
    ap.add_argument("--notes", default="results/s_final/TEST_NOTES.md")
    ap.add_argument("--out", default="results/s_final/TEST.md")
    args = ap.parse_args()
    out = ROOT / args.out
    runs = P.read([ROOT / f for f in args.folders])["all"]
    have = [r.series for r in runs]
    assert all(n in WANT for n in have), have
    prim = T.Fig(runs, "all", PERIODS)
    g, pct = prim.get, T.pct
    corr = pd.read_csv(ROOT / args.corr / "pooled.csv")
    v3 = json.loads((ROOT / args.corr / "verdict.json").read_text())

    x1, x2 = g("pooled", "stein", BANK, MATRIX), g("pooled", "stein", FIN, MATRIX)
    ok1 = x1 is not None and -8 <= pct(x1) <= -1 and x1["hi"] < 0
    ok2 = x2 is not None and -6 <= pct(x2) <= 3
    ok3 = v3["verdict"] == "met"
    f3 = f"{v3['figure_pct']:+.2f} [{v3['lo_pct']:+.2f}, {v3['hi_pct']:+.2f}]"
    table = [{"prediction (A22)": "1. Stein loss, four periods pooled: `r3_rob_slot` below HAR `matrix` by 1% to 8%, interval below zero",
              "figure, %": pc(x1), "verdict": T.verdict(ok1, have, WANT)},
             {"prediction (A22)": "2. `fin_riem_ar_xs` against HAR `matrix` between -6% and +3%", "figure, %": pc(x2), "verdict": T.verdict(ok2, have, WANT)},
             {"prediction (A22)": "3. Average correlation: `r3_rob_slot` has the lower error than HAR `matrix`; interval may include zero",
              "figure, %": f3, "verdict": T.verdict(ok3, have, WANT)}]
    in1 = "in" if x1 is not None and -8 <= pct(x1) <= -1 else "outside"
    body = ["### Prediction 1. Stein loss, four periods pooled: r3_rob_slot below har_matrix by 1% to 8%, interval below zero", "",
            md(pd.DataFrame([prim.row(f"{BANK} vs {MATRIX} (predicted -1 to -8, interval below zero)", "stein", BANK, MATRIX)])), "",
            f"Verdict: {table[0]['verdict']}. The pooled point is {in1} the predicted range; the interval "
            f"{'is below zero' if T.neg(x1) else 'includes zero' if x1['lo'] <= 0 else 'is above zero'}. "
            f"Below har_matrix (point) in {sum(g(p, 'stein', BANK, MATRIX)['mean'] < 0 for p in PERIODS if prim.sc[p])} of "
            f"{sum(bool(prim.sc[p]) for p in PERIODS)} periods taken alone (not part of the prediction).", "",
            "### Prediction 2. fin_riem_ar_xs against har_matrix between -6% and +3% (Stein, pooled)", "",
            md(pd.DataFrame([prim.row(f"{FIN} vs {MATRIX} (predicted -6 to +3)", "stein", FIN, MATRIX)])), "",
            f"Verdict: {table[1]['verdict']}. The interval {'includes zero' if x2['lo'] <= 0 <= x2['hi'] else 'does not include zero'} (not part of the prediction).", "",
            "### Prediction 3. Average correlation: r3_rob_slot has the lower error than har_matrix; interval may include zero", "",
            "Squared error of the Fisher transform of the average correlation, forecast against realised, relative difference of the means "
            "(`experiments/s_corr.py`, details in `corr/CORR.md`):", "", corr_table(corr, "avgcorr|fisher_se"), "",
            f"Verdict: {table[2]['verdict']}. The interval {'includes zero' if v3['interval_includes_zero'] else 'does not include zero'}. "
            f"Windows left out (rho out of range): {sum(v3['windows_left_out'].values())}.", "",
            "Description, not a prediction: index variance w'Mw, squared error of its log, relative difference of the means:", "",
            corr_table(corr, "index|log_se"), ""]
    ran, metas = T.what_ran(args.folders)
    stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    miss = [n for n in WANT if n not in have]
    lines = ["# A22 Part 1: the frozen models on the eleven US sector funds, s1 = 2018-20, s2 = 2020-22, s3 = 2022-24, s4 = 2024-26", "",
             f"Written {stamp} by experiments/s_test.py from the runs of the frozen scorer made through experiments/s_final.py (a copy of "
             "experiments/r5_final.py with the registration of the four series; hashes of the frozen files in results/r4_ladder/FROZEN.md, unchanged). "
             "Stein loss unless stated; percent; negative = the first model is lower (better); brackets are 95% intervals (fold-level relative loss, "
             "test blocks resampled, the four periods independently, 5000 draws).", "",
             f"Series: {len(have)} of {len(WANT)} ({', '.join(have)})" + (f"; **missing: {', '.join(miss)}**" if miss else "") + ". 11 x 11 realised matrices of "
             "XLK XLF XLV XLY XLP XLE XLI XLB XLU XLRE XLC, four 70-minute windows a day (09:35 to 14:15 New York), the estimator of `tick_w70`. "
             "No period is a development period: each was run once, nothing was selected or changed after a figure was seen.", "",
             "## Verdicts", "", md(pd.DataFrame(table)), "",
             "## Headline figures, pooled over the four periods and per period", "", "Stein loss (primary):", "",
             md(pd.DataFrame([prim.row(SHORT.get(lab, lab), st, a, b, ref) for lab, st, a, b, ref in HEAD])), "",
             "Frobenius loss (secondary):", "",
             md(pd.DataFrame([prim.row(lab, st, a, b, ref) for lab, st, a, b, ref in FROB])), "",
             "Average correlation of the sectors (prediction 3; squared error of the Fisher transform):", "", corr_table(corr, "avgcorr|fisher_se"), "",
             "## The predictions, one by one", ""] + body
    lines += ["## What ran", "", ran, "", "## Odd data, replaced forecasts, failed folds", ""]
    if (ROOT / args.notes).exists():
        lines += [(ROOT / args.notes).read_text().rstrip(), ""]
    lines += ["The two windows with the largest `har_matrix` loss of every run:", "", worst_windows(metas), "",
              "Counts per run (a single window carrying a large share of a model's total loss would show here):", "", T.odd(metas), ""]
    lines += T.by_source(prim)
    lines += prim.t.everything("The four series")
    out.write_text("\n".join(lines) + "\n")
    pd.DataFrame(prim.headline("primary, all roots", HEAD + FROB)).to_csv(out.with_name("HEADLINE.csv"), index=False)
    pd.DataFrame(table).to_csv(out.with_name("VERDICTS.csv"), index=False)
    print(f"written {out}", flush=True)
    print(md(pd.DataFrame(table)), flush=True)


if __name__ == "__main__":
    main()
