"""r6_test: results/r6_final/TEST.md, the five predictions of amendment A18 as amended by A19 against the runs of the
frozen scorer on the repaired bar periods h1, h2, h3; G_VS_H.md (the same figures on the faulty bars g1, g2, g3 next
to them); HEADLINE.csv; and the summary over the five fresh periods with h in place of g.

    py -m experiments.r6_test --primary results/r6_final/h1_bars results/r6_final/h2_bars results/r6_final/h3_bars
                              --daily results/r6_final/h1_bars_daily results/r6_final/h2_bars_daily results/r6_final/h3_bars_daily
                              --g-primary results/r5_final/g1_bars results/r5_final/g2_bars results/r5_final/g3_bars
                              --g-daily results/r5_final/g1_bars_daily results/r5_final/g2_bars_daily results/r5_final/g3_bars_daily
                              --a17 results/r4_final/f1_bars results/r4_final/f1_ticks results/r4_final/f2_bars results/r4_final/f2_ticks
                              [--notes results/r6_final/TEST_NOTES.md] [--warning results/r6_final/TEST_STATUS.md] [--out results/r6_final/TEST.md]

Figures: experiments.r4_pool (per-fold csv files; fold-level relative loss, test blocks resampled jointly inside a
period); tables and HEADLINE.csv with the functions of experiments.r4_test (not edited: the years of h1, h2, h3 are
added to its table at run time). The verdict rules are those of results/r5_final/PROGRESS.md with the one change of
A19, written in results/r6_final/PROGRESS.md before any h figure was seen:

  1  r3_rob_slot against har_matrix, har_wins99, har_geocorr: the three pooled intervals below zero; the point against
     har_matrix below zero in at least two of the three periods taken alone; the pooled point against fin_riem_ar_xs
     below zero (that interval may include zero)
  2  fin_riem_ar_xs against har_matrix: pooled point between -6 and +3            (A18 said -1 to -6)
  3  steps in percent of the har_matrix loss: r3_rob_slot - B:asset in [-1.2, -0.2] with the interval below zero;
     H:full - H:asset in [-1.2, -0.2]
  4  hedged variance (each asset against all others): r3_rob_slot against har_geocorr in [-1.5, -0.3]
  5  daily series: r3_rob_slot within 3 of har_matrix, interval includes zero

HEADLINE.csv has the columns of results/r5_final/HEADLINE.csv and two more comparisons than its ten (bank_nofactor
against har_matrix; hedged variance, r3_rob_slot against har_matrix). The table over f1, f2, h1, h2, h3 is a
summary that was not fixed in advance.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from experiments import r4_pool as P
from experiments import r4_test as T
from experiments.r4_final import BANK, BANK0, MATRIX, md, pc
from experiments.r5_test import worst_windows
from spdcov.data import ROOT

GEO, WINS, FIN, RES = P.GEO, P.WINS, P.FIN, T.RES
PERIODS = ("h1", "h2", "h3")
G_PERIODS = ("g1", "g2", "g3")
ALL = ("f1", "f2") + PERIODS
T.PERIOD_TEXT.update({h: T.PERIOD_TEXT[g] for h, g in zip(PERIODS, G_PERIODS)})          # the years column of HEADLINE.csv
HEAD = T.HEAD[:6] + ((f"{BANK0} vs har_matrix", "stein", BANK0, MATRIX, None),) + T.HEAD[6:9] + (
    ("hedged variance, each asset against all others: r3_rob_slot vs har_matrix", RES, BANK, MATRIX, None),) + T.HEAD[9:]
SHORT = {"step H:full - H:asset, percent of the har_matrix loss": "H:full - H:asset (% of har_matrix loss)",
         "step r3_rob_slot - B:asset, percent of the har_matrix loss": "r3_rob_slot - B:asset (% of har_matrix loss)",
         "hedged variance, each asset against all others: r3_rob_slot vs har_geocorr": "hedged variance: r3_rob_slot vs har_geocorr",
         "hedged variance, each asset against all others: r3_rob_slot vs har_matrix": "hedged variance: r3_rob_slot vs har_matrix",
         "hedged variance, each asset against all others: static hedge vs har_geocorr": "hedged variance: static hedge vs har_geocorr"}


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
    # 2 (A19: -6 to +3)
    f = g("pooled", "stein", FIN, MATRIX)
    add(2, "fin_riem_ar_xs against har_matrix between -6 and +3 (Stein, %; A19; A18 said -1 to -6)",
        [prim.row(f"{FIN} vs {MATRIX}", "stein", FIN, MATRIX, None, True)], f is not None and -6 <= pct(f) <= 3, have_p, want_p,
        "" if f is None else f"Under the range of A18 (-1 to -6) it would be {'met' if -6 <= pct(f) <= -1 else 'not met'}.")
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


def side_by_side(g: T.Fig, h: T.Fig, comps: tuple = HEAD) -> str:
    """Every headline comparison: g (faulty bars) | h (repaired) | change of the point, pooled and per period."""
    rows = []
    for lab, st, a, b, ref in comps:
        row = {"comparison": SHORT.get(lab, lab)}
        for sg, sh in [("pooled", "pooled")] + list(zip(G_PERIODS, PERIODS)):
            xg, xh = g.get(sg, st, a, b, ref), h.get(sh, st, a, b, ref)
            if xg is None or xh is None:
                continue
            tag = "pooled" if sg == "pooled" else f"{sg} / {sh}"
            row[f"{tag}: g"], row[f"{tag}: h"] = pc(xg), pc(xh)
            row[f"{tag}: h - g"] = f"{100 * (xh['mean'] - xg['mean']):+.2f}"
        if len(row) > 1:
            rows.append(row)
    return md(pd.DataFrame(rows))


def levels(g_runs: list, h_runs: list) -> str:
    """Mean Stein loss per test window of the main models, g and h, per series (levels, not ratios)."""
    rows = []
    for rg, rh in zip(g_runs, h_runs):
        assert rg.series[1:] == rh.series[1:] and rg.fold_dates == rh.fold_dates, (rg.series, rh.series)
        row = {"series (g / h)": f"{rg.series} / {rh.series}", "test windows": rh.n_test}
        for m in (MATRIX, GEO, FIN, BANK0, BANK, "r3_avg"):
            if rg.has("stein", m) and rh.has("stein", m):
                a, b = rg.series_mean("stein", m), rh.series_mean("stein", m)
                row[m] = f"{a:.3f} / {b:.3f} ({100 * (b / a - 1):+.0f}%)"
        rows.append(row)
    return md(pd.DataFrame(rows))


def same_as_r5(g_head: list) -> str:
    """The g figures recomputed here against results/r5_final/HEADLINE.csv (same folds, same resampling)."""
    f = ROOT / "results" / "r5_final" / "HEADLINE.csv"
    if not f.exists():
        return "results/r5_final/HEADLINE.csv not found: the g figures were not compared with it."
    old = pd.read_csv(f).fillna("")
    new = pd.DataFrame(g_head).fillna("")
    key = ["set", "comparison", "scope"]
    m = old.merge(new, on=key, suffixes=("_old", "_new"))
    d = max(float(np.abs(m[c + "_old"] - m[c + "_new"]).max()) for c in ("point_pct", "lo_pct", "hi_pct"))
    return (f"The g figures of this file are recomputed from the per-fold files of results/r5_final; {len(m)} of them are also in "
            f"results/r5_final/HEADLINE.csv and agree with it (largest absolute difference of point and interval ends {d:.1e} percent).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", nargs="+", required=True)
    ap.add_argument("--daily", nargs="+", default=[])
    ap.add_argument("--g-primary", nargs="+", default=[])
    ap.add_argument("--g-daily", nargs="+", default=[])
    ap.add_argument("--a17", nargs="+", default=[])
    ap.add_argument("--notes", default="results/r6_final/TEST_NOTES.md")
    ap.add_argument("--warning", default="results/r6_final/TEST_STATUS.md", help="text placed before the verdicts, if the file exists")
    ap.add_argument("--out", default="results/r6_final/TEST.md")
    args = ap.parse_args()
    out = ROOT / args.out
    want_p, want_d = [f"{p}_{b}" for p in PERIODS for b in ("half", "w70")], [f"{p}_daily" for p in PERIODS]
    pr, da = P.read([ROOT / f for f in args.primary]), P.read([ROOT / f for f in args.daily])
    assert all(r.series in want_p for r in pr["all"]) and all(r.series in want_d for r in da["all"]), "a series that is not of A19"
    have_p, have_d = [r.series for r in pr["all"]], [r.series for r in da["all"]]
    prim, daily, side = T.Fig(pr["all"], "all", PERIODS), T.Fig(da["all"], "all", PERIODS), T.Fig(pr["xHG"], "xHG", PERIODS)
    body, table = predictions(prim, daily, have_p, want_p, have_d, want_d)
    miss = [n for n in want_p + want_d if n not in have_p + have_d]
    ran, metas = T.what_ran(args.primary + args.daily)
    stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    lines = ["# The periods of amendment A18 on repaired bars (amendment A19): h1 = 2014-16, h2 = 2012-14, h3 = 2010-12", "",
             f"Written {stamp} by experiments/r6_test.py from the runs of the frozen scorer made through "
             "experiments/r6_final.py (hashes of the frozen files in results/r4_ladder/FROZEN.md; check of the wrapper in results/r6_final/CHECK.md). "
             "Stein loss unless stated; percent; negative = the first model is lower (better); brackets are 95% intervals (fold-level relative loss, "
             "test blocks resampled jointly inside a period, 5000 draws).", "",
             f"Primary set: {len(have_p)} of {len(want_p)} series ({', '.join(have_p)}). Daily: {len(have_d)} of {len(want_d)} ({', '.join(have_d)})."
             + (f" **Missing: {', '.join(miss)}.**" if miss else ""), "",
             *([(ROOT / args.warning).read_text().rstrip(), ""] if (ROOT / args.warning).exists() else []),
             "## Verdicts (A18 as amended by A19)", "", md(pd.DataFrame(table)), "",
             "## Headline figures, pooled and per period", "",
             md(pd.DataFrame([prim.row(SHORT.get(lab, lab), st, a, b, ref) for lab, st, a, b, ref in HEAD])), ""]
    if daily.runs:
        lines += ["Daily series (secondary):", "",
                  md(pd.DataFrame([daily.row(SHORT.get(lab, lab), st, a, b, ref) for lab, st, a, b, ref in HEAD])), ""]
    lines += ["## The predictions, one by one", ""] + body
    lines += ["## What ran", "", ran, "", "## Odd data, replaced forecasts, failed folds", ""]
    if (ROOT / args.notes).exists():
        lines += [(ROOT / args.notes).read_text().rstrip(), ""]
    lines += ["The two windows with the largest `har_matrix` loss of every run:", "", worst_windows(metas), "",
              "Counts per run (a single window carrying a large share of a model's total loss would show here):", "", T.odd(metas), ""]
    head = prim.headline("primary, all roots", HEAD) + (side.headline("primary, without copper (side run)", HEAD) if side.runs else []) \
        + (daily.headline("daily (secondary), all roots", HEAD) if daily.runs else [])
    if args.a17:
        both = P.read([ROOT / f for f in args.a17 + args.primary])
        comb = T.Fig(both["all"], "all", ALL)
        n = len(comb.runs)
        lines += [f"## Summary over the five fresh periods with h in place of g ({n} primary series; NOT fixed in advance as a pooled figure)", "",
                  "All primary series of A17 (f1 = 2018-20, f2 = 2016-18; bars and ticks) and of the rerun of A19 (h1, h2, h3; repaired bars). Each period's "
                  "blocks are resampled jointly for its series, the periods independently. The mean is over series, so a period counts by its number of series.", ""]
        t = T.by_source(comb)
        lines += ["### " + t[0][3:]] + t[1:]
        head += comb.headline(f"five periods f1 f2 h1 h2 h3, primary, all roots ({n} series; summary, not pre-registered)", HEAD)
        if both["xHG"]:
            head += T.Fig(both["xHG"], "xHG", ALL).headline(f"five periods, primary, without copper ({len(both['xHG'])} series; summary, not pre-registered)", HEAD)
    lines += T.by_source(prim)
    lines += prim.t.everything("Primary set, all roots")
    if side.runs:
        lines += side.t.everything("Primary set, side run without copper")
    if daily.runs:
        lines += daily.t.everything("Daily series (secondary), all roots")
    out.write_text("\n".join(lines) + "\n")
    pd.DataFrame(head).to_csv(out.with_name("HEADLINE.csv"), index=False)
    print(f"written {out}", flush=True)
    print(md(pd.DataFrame(table)), flush=True)

    if args.g_primary:
        gp, gd = P.read([ROOT / f for f in args.g_primary]), P.read([ROOT / f for f in args.g_daily])
        g_prim, g_daily, g_side = T.Fig(gp["all"], "all", G_PERIODS), T.Fig(gd["all"], "all", G_PERIODS), T.Fig(gp["xHG"], "xHG", G_PERIODS)
        g_head = g_prim.headline("primary, all roots", HEAD) + g_side.headline("primary, without copper (side run)", HEAD) \
            + g_daily.headline("daily (secondary), all roots", HEAD)
        gl = [f"# g (the A18 run on faulty bars, results/r5_final) against h (the rerun on repaired bars of A19, results/r6_final)", "",
              f"Written {stamp} by experiments/r6_test.py. Same dates, roots, days, folds and frozen scorer; the only difference is the bars of the five "
              "currency futures (leg prints of calendar-spread trades excluded, results/r5_data/FAULT.md). The g figures stand as the pre-registered run of "
              "A18; h is a rerun after a repair chosen with knowledge of the g figures (A19). Stein loss unless stated; percent; `h - g` is the change of "
              "the point in percentage points. " + same_as_r5(g_head), "",
              "## Primary series (six), all roots", "", side_by_side(g_prim, prim), ""]
        if side.runs and g_side.runs:
            gl += ["## Primary series, side run without copper", "", side_by_side(g_side, side), ""]
        if daily.runs and g_daily.runs:
            gl += ["## Daily series (secondary)", "", side_by_side(g_daily, daily), ""]
        gl += ["## Loss levels: mean Stein loss per test window, g / h (change)", "",
               "The comparisons above are ratios; this table shows what the repair did to the losses themselves.", "",
               levels(gp["all"] + gd["all"], pr["all"] + da["all"]), ""]
        rows = []
        for lab, st, a, b, ref in HEAD[:7]:
            row = {"comparison": lab}
            for rg, rh in zip(gp["all"], pr["all"]):
                xg, xh = g_prim.get(rg.name, st, a, b, ref), prim.get(rh.name, st, a, b, ref)
                row[f"{rg.series}"], row[f"{rh.series}"] = pc(xg), pc(xh)
            rows.append(row)
        gl += ["## Per series", "", md(pd.DataFrame(rows)), ""]
        extra = out.with_name("G_VS_H_NOTES.md")
        if extra.exists():
            gl += [extra.read_text().rstrip(), ""]
        out.with_name("G_VS_H.md").write_text("\n".join(gl) + "\n")
        print(f"written {out.with_name('G_VS_H.md')}", flush=True)


if __name__ == "__main__":
    main()
