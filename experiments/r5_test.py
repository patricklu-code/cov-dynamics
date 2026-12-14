"""r5_test: results/r5_final/TEST.md, the five predictions of amendment A18 against the runs of the frozen scorer on
the bar-only periods g1, g2, g3, and the combined table over the five fresh periods.

    py -m experiments.r5_test --primary results/r5_final/g1_bars results/r5_final/g2_bars results/r5_final/g3_bars
                              --daily results/r5_final/g1_bars_daily results/r5_final/g2_bars_daily results/r5_final/g3_bars_daily
                              --a17 results/r4_final/f1_bars results/r4_final/f1_ticks results/r4_final/f2_bars results/r4_final/f2_ticks
                              [--not-built g3] [--notes results/r5_final/TEST_NOTES.md] [--out results/r5_final/TEST.md]

Figures: experiments.r4_pool (per-fold csv files; fold-level relative loss, test blocks resampled jointly inside a
period); tables and HEADLINE.csv with the functions of experiments.r4_test. The verdict rules were written in
results/r5_final/PROGRESS.md before any figure of these periods was seen:

  1  r3_rob_slot against har_matrix, har_wins99, har_geocorr: the three pooled intervals below zero; the point against
     har_matrix below zero in at least two of the three periods taken alone; the pooled point against fin_riem_ar_xs
     below zero (that interval may include zero)
  2  fin_riem_ar_xs against har_matrix: pooled point between -1 and -6
  3  steps in percent of the har_matrix loss: r3_rob_slot - B:asset in [-1.2, -0.2] with the interval below zero;
     H:full - H:asset in [-1.2, -0.2]
  4  hedged variance (each asset against all others): r3_rob_slot against har_geocorr in [-1.5, -0.3]
  5  daily series: r3_rob_slot against har_matrix within 3, interval includes zero

The combined table over f1, f2, g1, g2, g3 (all primary series) is a summary that was not pre-registered.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from experiments import r4_pool as P
from experiments import r4_test as T
from experiments.r4_final import BANK, MATRIX, md, pc
from spdcov.data import ROOT

GEO, WINS, FIN, RES = P.GEO, P.WINS, P.FIN, T.RES
PERIODS = ("g1", "g2", "g3")
ALL = ("f1", "f2") + PERIODS


def predictions(prim: T.Fig, daily: T.Fig, have_p: list, want_p: list, have_d: list, want_d: list) -> tuple[list, list]:
    out, table = [], []
    g, pct, neg = prim.get, T.pct, T.neg

    def add(k: int, title: str, rows: list, ok: bool, have: list, want: list, note: str = "") -> None:
        v = T.verdict(ok, have, want)
        table.append({"prediction": f"{k}. {title}", "verdict": v})
        out.extend([f"### Prediction {k}. {title}", "", md(pd.DataFrame(rows)), "", f"Verdict: {v}." + (f" {note}" if note else ""), ""])

    # 1
    x = {r: g("pooled", "stein", BANK, r) for r in (MATRIX, WINS, GEO)}
    per = {p: g(p, "stein", BANK, MATRIX) for p in PERIODS if prim.sc[p]}
    fin = g("pooled", "stein", BANK, FIN)
    ints, n_below, fin_below = all(neg(v) for v in x.values()), sum(v["mean"] < 0 for v in per.values()), fin is not None and fin["mean"] < 0
    add(1, "r3_rob_slot below the three classical HAR (intervals below zero), below har_matrix in at least two periods, below fin_riem_ar_xs (Stein, %)",
        [prim.row(f"{BANK} vs {r}", "stein", BANK, r, series=True) for r in (MATRIX, WINS, GEO, FIN)], ints and n_below >= 2 and fin_below, have_p, want_p,
        f"Three pooled intervals below zero: {'yes' if ints else 'no'}. Below har_matrix (point) in {n_below} of {len(per)} periods run. "
        f"Below fin_riem_ar_xs (point): {'yes' if fin_below else 'no'}; that interval {'is below zero' if neg(fin) else 'includes zero'}.")
    # 2
    f = g("pooled", "stein", FIN, MATRIX)
    add(2, "fin_riem_ar_xs below har_matrix, between -1 and -6 (Stein, %)",
        [prim.row(f"{FIN} vs {MATRIX}", "stein", FIN, MATRIX, None, True)], f is not None and -6 <= pct(f) <= -1, have_p, want_p)
    # 3
    b, h = g("pooled", "stein", BANK, "B:asset", MATRIX), g("pooled", "stein", "H:full", "H:asset", MATRIX)
    ok_b, ok_h = neg(b) and -1.2 <= pct(b) <= -0.2, h is not None and -1.2 <= pct(h) <= -0.2
    add(3, "The matrix part of the slot factor (steps, % of the har_matrix loss)",
        [prim.row("r3_rob_slot - B:asset (predicted -0.2 to -1.2, interval below zero)", "stein", BANK, "B:asset", MATRIX, True),
         prim.row("H:full - H:asset (predicted -0.2 to -1.2)", "stein", "H:full", "H:asset", MATRIX, True)], ok_b and ok_h, have_p, want_p,
        f"Bank: {'met' if ok_b else 'not met'}; classical base: {'met' if ok_h else 'not met'}.")
    # 4
    r = g("pooled", RES, BANK, GEO)
    add(4, "Hedges chosen by the model, each asset against all others: r3_rob_slot leaves 0.3% to 1.5% less variance than har_geocorr",
        [prim.row("r3_rob_slot vs har_geocorr (predicted -0.3 to -1.5)", RES, BANK, GEO, None, True),
         prim.row("static hedge vs har_geocorr (no prediction)", RES, "ref:static", GEO, None, True),
         prim.row("r3_rob_slot vs har_matrix (no prediction)", RES, BANK, MATRIX, None, True)], r is not None and -1.5 <= pct(r) <= -0.3, have_p, want_p,
        "" if r is None else f"The interval {'is below zero' if neg(r) else 'includes zero'} (not part of the prediction).")
    # 5
    if daily.runs:
        d = daily.get("pooled", "stein", BANK, MATRIX)
        add(5, "Daily series: r3_rob_slot within 3% of har_matrix, interval includes zero (Stein, %)",
            [daily.row("r3_rob_slot vs har_matrix", "stein", BANK, MATRIX, None, True), daily.row("r3_avg vs har_matrix (no prediction)", "stein", "r3_avg", MATRIX, None, True),
             daily.row("fin_riem_ar_xs vs har_matrix (no prediction)", "stein", FIN, MATRIX, None, True)],
            d is not None and abs(pct(d)) <= 3 and d["lo"] <= 0 <= d["hi"], have_d, want_d)
    return out, table


def worst_windows(metas: list) -> str:
    """The window with the largest har_matrix loss of every all-roots run, and the asset whose realised variance is
    furthest above its median over the test windows in that window."""
    rows = []
    for p, m in metas:
        if m["dropped"]:
            continue
        z = np.load(p / "windows.npz", allow_pickle=False)
        names, roots, sd = [str(x) for x in z["names"]], [str(x) for x in z["roots"]], z["sdiag"]
        ratio = sd / np.median(sd, 0)
        x = z["stein"][names.index(MATRIX)]
        for i in np.argsort(-x)[:2]:
            j = int(np.argmax(ratio[i]))
            rows.append({"run": m["run"], "date": str(z["date"][i]), "window of the day": int(z["slot"][i]) + 1,
                         "har_matrix loss": f"{x[i]:.1f} ({100 * x[i] / x.sum():.1f}% of total)",
                         "r3_rob_slot loss": f"{z['stein'][names.index(BANK)][i]:.1f}", "asset furthest above its median variance": f"{roots[j]} (x{ratio[i, j]:.0f})",
                         "second": f"{roots[int(np.argsort(-ratio[i])[1])]} (x{np.sort(ratio[i])[-2]:.0f})"})
    return md(pd.DataFrame(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", nargs="+", required=True)
    ap.add_argument("--daily", nargs="+", default=[])
    ap.add_argument("--a17", nargs="+", default=[])
    ap.add_argument("--not-built", nargs="*", default=[])
    ap.add_argument("--notes", default="results/r5_final/TEST_NOTES.md")
    ap.add_argument("--warning", default="results/r5_final/TEST_WARNING.md", help="text placed before the verdicts, if the file exists")
    ap.add_argument("--out", default="results/r5_final/TEST.md")
    args = ap.parse_args()
    built = [p for p in PERIODS if p not in args.not_built]
    want_p, want_d = [f"{p}_{b}" for p in built for b in ("half", "w70")], [f"{p}_daily" for p in built]
    pr, da = P.read([ROOT / f for f in args.primary]), P.read([ROOT / f for f in args.daily])
    assert all(r.series in want_p for r in pr["all"]) and all(r.series in want_d for r in da["all"]), "a series that is not of A18"
    have_p, have_d = [r.series for r in pr["all"]], [r.series for r in da["all"]]
    prim, daily, side = T.Fig(pr["all"], "all", PERIODS), T.Fig(da["all"], "all", PERIODS), T.Fig(pr["xHG"], "xHG", PERIODS)
    body, table = predictions(prim, daily, have_p, want_p, have_d, want_d)
    miss = [n for n in want_p + want_d if n not in have_p + have_d]
    ran, metas = T.what_ran(args.primary + args.daily)
    lines = ["# The three bar-only periods of amendment A18 (g1 = 2014-16, g2 = 2012-14, g3 = 2010-12)", "",
             f"Written {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} by experiments/r5_test.py from the runs of the frozen scorer made through "
             "experiments/r5_final.py (hashes of the frozen files in results/r4_ladder/FROZEN.md; check of the wrapper in results/r5_final/CHECK.md). "
             "Stein loss unless stated; percent; negative = the first model is lower (better); brackets are 95% intervals (fold-level relative loss, "
             "test blocks resampled jointly inside a period, 5000 draws).", "",
             f"Primary set: {len(have_p)} of {len(want_p)} series ({', '.join(have_p)}). Daily: {len(have_d)} of {len(want_d)} ({', '.join(have_d)})."
             + (f" **Missing: {', '.join(miss)}.**" if miss else "") + (f" **Periods not built (skipped): {', '.join(args.not_built)}.**" if args.not_built else ""), "",
             *([(ROOT / args.warning).read_text().rstrip(), ""] if (ROOT / args.warning).exists() else []),
             "## Verdicts", "", md(pd.DataFrame(table)), "", "## The predictions, one by one", ""]
    lines += body
    lines += ["## What ran", "", ran, "", "## Odd data, replaced forecasts, failed folds", ""]
    if (ROOT / args.notes).exists():
        lines += [(ROOT / args.notes).read_text().rstrip(), ""]
    lines += ["The two windows with the largest `har_matrix` loss of every run:", "", worst_windows(metas), "",
              "Counts per run (a single window carrying a large share of a model's total loss would show here):", "", T.odd(metas), ""]
    head = prim.headline("primary, all roots") + (side.headline("primary, without copper (side run)") if side.runs else []) \
        + (daily.headline("daily (secondary), all roots") if daily.runs else [])
    if args.a17:
        both = P.read([ROOT / f for f in args.a17 + args.primary])
        comb = T.Fig(both["all"], "all", ALL)
        n = len(comb.runs)
        lines += [f"## Summary over the five fresh periods ({n} primary series; NOT pre-registered as a pooled figure)", "",
                  "All primary series of A17 (f1 = 2018-20, f2 = 2016-18; bars and ticks) and of A18 (g1, g2, g3; bars). Each period's blocks are resampled "
                  "jointly for its series, the periods independently. The mean is over series, so a period counts by its number of series.", ""]
        t = T.by_source(comb)
        lines += ["### " + t[0][3:]] + t[1:]
        head += comb.headline(f"five periods f1 f2 g1 g2 g3, primary, all roots ({n} series; summary, not pre-registered)")
        cs = P.read([ROOT / f for f in args.a17 + args.primary])["xHG"]
        if cs:
            head += T.Fig(cs, "xHG", ALL).headline(f"five periods, primary, without copper ({len(cs)} series; summary, not pre-registered)")
    lines += T.by_source(prim)
    lines += prim.t.everything("Primary set, all roots")
    if side.runs:
        lines += side.t.everything("Primary set, side run without copper")
    if daily.runs:
        lines += daily.t.everything("Daily series (secondary), all roots")
    (ROOT / args.out).write_text("\n".join(lines) + "\n")
    pd.DataFrame(head).to_csv((ROOT / args.out).with_name("HEADLINE.csv"), index=False)
    print(f"written {ROOT / args.out}", flush=True)
    print(md(pd.DataFrame(table)), flush=True)


if __name__ == "__main__":
    main()
