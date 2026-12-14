"""r4_test: results/r4_final/TEST.md, the nine predictions of amendment A17 against the runs of the frozen scorer.

    py -m experiments.r4_test --primary results/r4_final/f1_bars results/r4_final/f2_bars [more folders]
                              --daily results/r4_final/f1_bars_daily results/r4_final/f2_bars_daily [more folders]
                              [--notes results/r4_final/TEST_NOTES.md] [--out results/r4_final/TEST.md]

The figures are those of experiments.r4_pool (per-fold csv files; fold-level relative loss, test blocks resampled
jointly inside a period). The verdict rules below were written before any figure of the fresh periods was looked
at (results/r4_final/PROGRESS.md):

  primary set   f1 and f2: tick_half, tick_w70, tick_w35, half, w70 (ten series); the daily set: tick_daily, daily
  a verdict     met / not met when its set is complete, else "not yet judgeable" with the reading of the part there
  1  r3_rob_slot against har_matrix, har_wins99, har_geocorr, fin_riem_ar_xs (Stein, pooled): the test passes when
     the four intervals are below zero; the prediction also wants each point in [-7, -2] and a negative point
     against har_matrix in each period
  2  steps in percent of the har_matrix loss: H:full - H:asset in [-3, -1], r3_rob_slot - B:asset in [-1.5, -0.3],
     both intervals below zero
  3  H:full against H:asset, mean q: outright within 1 of zero; bottom third of the eigen ranks <= -2; each asset
     hedged with all others <= -1.5
  4  B:full_chol against r3_rob_slot: within 0.3 and not below zero
  5  hedged variance (each asset against all others): r3_rob_slot against har_geocorr in [-2, -0.3], interval below
     zero; ref:static against har_geocorr >= +3
  6  fin_riem_ar_xs against har_matrix: within 3, interval includes zero
  7  f1: relative loss of a block = mean Stein of r3_rob_slot in the block / that of har_matrix - 1, mean over the
     series; met when the mean over the blocks with a day in 2020-02-24..2020-04-30 is below the median of the others
  8  daily series: r3_rob_slot against har_matrix within 3, interval includes zero
  9  r3_rob_slot against har_matrix, pooled: the side run without copper within one point of the all-roots figure

The section on odd data reads the scorer's windows.npz and meta.json (counts only).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import r4_pool as P
from experiments.r4_final import BANK, MATRIX, STEPS, cell, md, pc
from spdcov.data import ROOT

GEO, WINS, FIN = P.GEO, P.WINS, P.FIN
PERIODS = ("f1", "f2")
PERIOD_TEXT = {"f1": "2018-11 to 2020-10", "f2": "2016-11 to 2018-10", "g1": "2014-11 to 2016-10", "g2": "2012-11 to 2014-10",
               "g3": "2010-11 to 2012-10"}
PRIMARY = [f"{p}_{b}" for p in PERIODS for b in ("tick_half", "tick_w70", "tick_w35", "half", "w70")]
DAILY = [f"{p}_{b}" for p in PERIODS for b in ("tick_daily", "daily")]
RES = "hedge|residual"
# the figures a report table needs (label, statistic, A, B, reference of a step or None)
HEAD = (("r3_rob_slot vs har_matrix", "stein", BANK, MATRIX, None), ("r3_rob_slot vs har_wins99", "stein", BANK, WINS, None),
        ("r3_rob_slot vs har_geocorr", "stein", BANK, GEO, None), ("r3_rob_slot vs fin_riem_ar_xs", "stein", BANK, FIN, None),
        ("fin_riem_ar_xs vs har_matrix", "stein", FIN, MATRIX, None), ("r3_avg vs har_matrix", "stein", "r3_avg", MATRIX, None),
        ("step H:full - H:asset, percent of the har_matrix loss", "stein", "H:full", "H:asset", MATRIX),
        ("step r3_rob_slot - B:asset, percent of the har_matrix loss", "stein", BANK, "B:asset", MATRIX),
        ("hedged variance, each asset against all others: r3_rob_slot vs har_geocorr", RES, BANK, GEO, None),
        ("hedged variance, each asset against all others: static hedge vs har_geocorr", RES, "ref:static", GEO, None))


def source(series: str) -> str:
    return "ticks" if "_tick_" in series else "bars"


def verdict(ok: bool, have: list, want: list) -> str:
    word = "met" if ok else "not met"
    if len(have) == len(want):
        return f"**{word}**"
    return f"**not yet judgeable** ({len(have)} of {len(want)} series); on the series there (partial): {word}"


def pct(x: dict | None) -> float:
    return np.nan if x is None else 100 * x["mean"]


class Fig:
    """pooled / per period / per series figures of one list of runs."""

    def __init__(self, runs: list, side: str = "all", periods: tuple = PERIODS):
        self.t = P.Tables(runs, side) if runs else None
        self.runs, self.periods = runs, periods
        self.sc = {"pooled": runs, **{p: [r for r in runs if r.period == p] for p in periods}}
        src = {k: [r for r in runs if source(r.series) == k] for k in ("bars", "ticks")}
        if all(src.values()):
            self.sc.update(src)
        self.cols = [k for k, v in self.sc.items() if v]
        self.kind = {"pooled": "pooled", **{p: "period" for p in periods}, "bars": "source", "ticks": "source"}

    def get(self, scope: str, st: str, a: str, b: str, ref: str | None = None) -> dict | None:
        rs = self.sc.get(scope) if scope in self.sc else [r for r in self.runs if r.name == scope]
        return self.t.p(scope, rs, st, a, b, ref) if rs else None

    def row(self, label: str, st: str, a: str, b: str, ref: str | None = None, series: bool = False, d: int = 2) -> dict:
        row = {"figure": label, **{s: pc(self.get(s, st, a, b, ref), d) for s in self.cols}}
        if series:
            row.update({r.name: pc(self.get(r.name, st, a, b, ref), d) for r in self.runs})
        return row

    def headline(self, label: str, comps: tuple = HEAD) -> list:
        """Rows of HEADLINE.csv: every comparison pooled, per period, per source (bars, ticks) and per series; percent."""
        rows = []
        for lab, st, a, b, ref in comps:
            for sc, kind in [(c, self.kind[c]) for c in self.cols] + [(r.name, "series") for r in self.runs]:
                x = self.get(sc, st, a, b, ref)
                if x is not None:
                    rows.append({"set": label, "comparison": lab, "statistic": st, "a": a, "b": b, "relative_to": ref or b, "scope_kind": kind,
                                 "scope": sc, "years": PERIOD_TEXT.get(sc, PERIOD_TEXT.get(sc.split("_")[0], "") if kind == "series" else ""),
                                 "n_series": x["n_series"], "n_blocks": x["folds"], "point_pct": round(100 * x["mean"], 4),
                                 "lo_pct": round(100 * x["lo"], 4), "hi_pct": round(100 * x["hi"], 4)})
        return rows


def neg(x: dict | None) -> bool:
    return x is not None and x["hi"] < 0


def predictions(prim: Fig, daily: Fig, side: Fig, have_p: list, have_d: list) -> tuple[list, list]:
    out, table = [], []

    def add(k: int, title: str, rows: list, ok: bool, have: list, want: list, note: str = "") -> None:
        v = verdict(ok, have, want)
        table.append({"prediction": f"{k}. {title}", "verdict": v})
        out.extend([f"### Prediction {k}. {title}", "", md(pd.DataFrame(rows)), "", f"Verdict: {v}." + (f" {note}" if note else ""), ""])

    g = prim.get
    # 1
    refs = (MATRIX, WINS, GEO, FIN)
    x = {r: g("pooled", "stein", BANK, r) for r in refs}
    per = {p: g(p, "stein", BANK, MATRIX) for p in PERIODS}
    ints = all(neg(v) for v in x.values())
    pts = all(-7 <= pct(v) <= -2 for v in x.values())
    both = all(v is not None and v["mean"] < 0 for v in per.values())
    add(1, "The test: r3_rob_slot below the three classical HAR and fin_riem_ar_xs (Stein, %)",
        [prim.row(f"{BANK} vs {r}", "stein", BANK, r, series=True) for r in refs], ints and pts and both, have_p, PRIMARY,
        f"The test itself (four pooled intervals below zero): {'passes' if ints else 'does not pass'}"
        f"{'' if len(have_p) == len(PRIMARY) else ' on the series there'}. Each point in "
        f"[-7, -2]: {'yes' if pts else 'no'}. Below har_matrix in both periods taken alone: {'yes' if both else 'no'}.")
    # 2
    h, b = g("pooled", "stein", "H:full", "H:asset", MATRIX), g("pooled", "stein", BANK, "B:asset", MATRIX)
    ok_h, ok_b = neg(h) and -3 <= pct(h) <= -1, neg(b) and -1.5 <= pct(b) <= -0.3
    add(2, "The matrix part of the slot factor (steps, % of the har_matrix loss)",
        [prim.row("H:full - H:asset, % of har_matrix loss (predicted -1 to -3)", "stein", "H:full", "H:asset", MATRIX, True),
         prim.row("r3_rob_slot - B:asset, % of har_matrix loss (predicted -0.3 to -1.5)", "stein", BANK, "B:asset", MATRIX, True),
         prim.row("r3_rob_slot vs B:asset, relative to B:asset", "stein", BANK, "B:asset", None, True)], ok_h and ok_b, have_p, PRIMARY,
        f"Classical base: {'met' if ok_h else 'not met'}; bank: {'met' if ok_b else 'not met'}.")
    # 3
    q = {k: g("pooled", f"q|{k}", "H:full", "H:asset") for k in ("outright", "eig bottom third", "hedged with all others")}
    ok3 = (abs(pct(q["outright"])) <= 1, pct(q["eig bottom third"]) <= -2, pct(q["hedged with all others"]) <= -1.5)
    add(3, "Where the matrix part sits on the classical base (H:full against H:asset, mean q, %)",
        [prim.row("outright contracts (predicted within 1 of zero)", "q|outright", "H:full", "H:asset", d=1),
         prim.row("bottom third of the eigen ranks (predicted at least 2 lower)", "q|eig bottom third", "H:full", "H:asset", d=1),
         prim.row("each asset hedged with all others (predicted at least 1.5 lower)", "q|hedged with all others", "H:full", "H:asset", d=1),
         prim.row("top three eigen ranks (no prediction)", "q|eig top 3", "H:full", "H:asset", d=1),
         prim.row("listed pairs (no prediction)", "q|pairs", "H:full", "H:asset", d=1)], all(ok3), have_p, PRIMARY,
        "Outright: {}; bottom third: {}; hedged: {}.".format(*("met" if o else "not met" for o in ok3)))
    # 4
    c = g("pooled", "stein", "B:full_chol", BANK)
    add(4, "Cholesky form against the symmetric root on the bank (B:full_chol against r3_rob_slot, Stein, %)",
        [prim.row("B:full_chol vs r3_rob_slot (predicted within 0.3, not better)", "stein", "B:full_chol", BANK, None, True)],
        c is not None and abs(pct(c)) <= 0.3 and c["mean"] >= 0, have_p, PRIMARY)
    # 5
    r, s = g("pooled", RES, BANK, GEO), g("pooled", RES, "ref:static", GEO)
    ok_r, ok_s = neg(r) and -2 <= pct(r) <= -0.3, pct(s) >= 3
    add(5, "Hedges chosen by the model, each asset against all others (variance left, relative difference, %)",
        [prim.row("r3_rob_slot vs har_geocorr (predicted -0.3 to -2)", RES, BANK, GEO, None, True),
         prim.row("static hedge vs har_geocorr (predicted at least +3)", RES, "ref:static", GEO, None, True),
         prim.row("r3_rob_slot vs har_matrix (no prediction)", RES, BANK, MATRIX, None, True)], ok_r and ok_s, have_p, PRIMARY,
        f"r3_rob_slot: {'met' if ok_r else 'not met'}; static: {'met' if ok_s else 'not met'}.")
    # 6
    f = g("pooled", "stein", FIN, MATRIX)
    add(6, "fin_riem_ar_xs against har_matrix (Stein, %)",
        [prim.row("fin_riem_ar_xs vs har_matrix (predicted within 3, interval includes zero)", "stein", FIN, MATRIX, None, True)],
        f is not None and abs(pct(f)) <= 3 and f["lo"] <= 0 <= f["hi"], have_p, PRIMARY)
    # 7
    text, df = prim.t.blocks(BANK, MATRIX)
    df = df[df["period"] == "f1"]
    want7, have7 = [n for n in PRIMARY if n.startswith("f1_")], [n for n in have_p if n.startswith("f1_")]
    rows, ok7 = [], False
    if len(df):
        byb = df.groupby(["fold", "covid"])["block_ratio_minus_1"].mean().reset_index()
        cov, oth = byb[byb["covid"]]["block_ratio_minus_1"], byb[~byb["covid"]]["block_ratio_minus_1"]
        ok7 = bool(len(cov) and cov.mean() < oth.median())
        rows.append({"series": "mean of series", "blocks with a day in 2020-02-24..04-30": len(cov), "their mean %": cell(cov.mean(), d=1),
                     "each %": ", ".join(cell(v, d=1) for v in cov), "median of the other blocks %": cell(oth.median(), d=1),
                     "lower": "yes" if ok7 else "no"})
        for name, d1 in df.groupby("series", sort=False):
            c1, o1 = d1[d1["covid"]]["block_ratio_minus_1"], d1[~d1["covid"]]["block_ratio_minus_1"]
            rows.append({"series": name, "blocks with a day in 2020-02-24..04-30": len(c1), "their mean %": cell(c1.mean(), d=1),
                         "each %": ", ".join(cell(v, d=1) for v in c1), "median of the other blocks %": cell(o1.median(), d=1),
                         "lower": "yes" if c1.mean() < o1.median() else "no"})
    add(7, "Low confidence: 2018-20, the blocks of February to April 2020 (r3_rob_slot against har_matrix per block)", rows, ok7, have7, want7,
        "The blocks with their dates are in the table 'per test block' of the primary set below.")
    # 8
    if daily.runs:
        d = daily.get("pooled", "stein", BANK, MATRIX)
        add(8, "Daily series: r3_rob_slot against har_matrix (Stein, %)",
            [daily.row("r3_rob_slot vs har_matrix (predicted within 3, interval includes zero)", "stein", BANK, MATRIX, None, True),
             daily.row("r3_rob_slot vs har_geocorr (no prediction)", "stein", BANK, GEO, None, True),
             daily.row("r3_avg vs har_matrix (no prediction)", "stein", "r3_avg", MATRIX, None, True)],
            d is not None and abs(pct(d)) <= 3 and d["lo"] <= 0 <= d["hi"], have_d, DAILY)
    # 9
    if side.runs:
        a, x9 = g("pooled", "stein", BANK, MATRIX), side.get("pooled", "stein", BANK, MATRIX)
        diff = pct(x9) - pct(a)
        rows = [prim.row("all roots: r3_rob_slot vs har_matrix", "stein", BANK, MATRIX), side.row("without copper: r3_rob_slot vs har_matrix", "stein", BANK, MATRIX)]
        rows.append({"figure": "difference (points)",
                     **{c: f"{pct(side.get(c, 'stein', BANK, MATRIX)) - pct(g(c, 'stein', BANK, MATRIX)):+.2f}" for c in prim.cols}})
        add(9, "Without copper the figure of prediction 1 against har_matrix moves by less than one point", rows, abs(diff) < 1, have_p, PRIMARY)
    return out, table


def what_ran(folders: list) -> tuple[str, list]:
    rows, metas = [], []
    for f in folders:
        for p in sorted(q.parent for q in (ROOT / f).glob("*/meta.json")):
            m = json.loads((p / "meta.json").read_text())
            metas.append((p, m))
            rows.append({"folder": Path(f).name, "run": m["run"], "roots": m["n"], "days": m["days"], "windows per day": m["per_day"], "test blocks": m["folds"],
                         "test days": m["n_test"] // m["per_day"], "test windows": m["n_test"], "models": len(m["models"]),
                         "r3_avg read": "yes" if "r3_avg" in m["models"] else "no", "cpu seconds": m["cpu_seconds"],
                         "forecasts replaced by sanitize": sum(sum(d.values()) for d in m["replaced_by_last_matrix"]),
                         "B:full vs frozen predict": f"{m['bfull_vs_frozen_predict_max_rel']:.1e}"})
    return md(pd.DataFrame(rows)), metas


def odd(metas: list) -> str:
    """Counts that would show a window like the copper one: the share of a model's total Stein loss carried by its
    worst window and worst day, and realised variances far below the asset's median."""
    rows = []
    for p, m in metas:
        z = np.load(p / "windows.npz", allow_pickle=False)
        names, date, sd = [str(x) for x in z["names"]], z["date"], z["sdiag"]
        roots = [str(x) for x in z["roots"]]
        low = sd < 1e-3 * np.median(sd, 0)
        row = {"run": m["run"], "replaced by sanitize": sum(sum(d.values()) for d in m["replaced_by_last_matrix"]),
               "test windows with a variance below 1/1000 of the asset's median": int(low.any(1).sum()),
               "assets": " ".join(sorted({roots[j] for j in np.flatnonzero(low.any(0))}))}
        for k in (MATRIX, GEO, BANK):
            x = z["stein"][names.index(k)]
            day = pd.Series(x).groupby(date).sum()
            i = int(np.argmax(x))
            row[f"{k}: worst window, share of total loss"] = f"{100 * x[i] / x.sum():.1f}% ({date[i]})"
            row[f"{k}: worst day"] = f"{100 * day.max() / x.sum():.1f}% ({day.idxmax()})"
        d = z["stein"][names.index(BANK)] - z["stein"][names.index(MATRIX)]
        i = int(np.argmax(np.abs(d)))
        row["largest window of the difference r3_rob_slot - har_matrix, share of the summed absolute difference"] = f"{100 * abs(d[i]) / np.abs(d).sum():.1f}% ({date[i]}, {'+' if d[i] > 0 else '-'})"
        rows.append(row)
    return md(pd.DataFrame(rows))


def by_source(f: Fig, comps: tuple = P.COMPARISONS) -> list:
    """Pooled, per period and per source (bars, ticks): every model against har_matrix and the comparisons, Stein loss."""
    cols = [c for c in f.cols]
    out = ["## Pooled, per period and per source (Stein loss, %): " + ", ".join(f"{c} = {len(f.sc[c])} series" for c in cols), ""]
    rows = [{"model vs har_matrix": m, **{c: pc(f.get(c, "stein", m, MATRIX)) for c in cols}} for m in f.t.models + f.t.optional if m != MATRIX]
    out += [md(pd.DataFrame(rows)), ""]
    rows = [{"A vs B": f"{a} vs {b}", **{c: pc(f.get(c, "stein", a, b)) for c in cols}} for a, b in comps]
    out += [md(pd.DataFrame(rows)), ""]
    rows = [{"step, % of the har_matrix loss": lab, **{c: pc(f.get(c, "stein", a, b, MATRIX)) for c in cols}} for lab, a, b in STEPS]
    out += [md(pd.DataFrame(rows)), ""]
    rows = [{"hedged variance (each asset against all others), A vs har_geocorr": m, **{c: pc(f.get(c, RES, m, GEO), 2) for c in cols}}
            for m in P.HEDGE_MODELS if m != GEO and f.get("pooled", RES, m, GEO) is not None]
    out += [md(pd.DataFrame(rows)), ""]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", nargs="+", required=True)
    ap.add_argument("--daily", nargs="+", default=[])
    ap.add_argument("--notes", default="results/r4_final/TEST_NOTES.md")
    ap.add_argument("--out", default="results/r4_final/TEST.md")
    args = ap.parse_args()
    pr, da = P.read([ROOT / f for f in args.primary]), P.read([ROOT / f for f in args.daily])
    for runs in pr.values():
        assert all(r.series in PRIMARY for r in runs), [r.name for r in runs]
    for runs in da.values():
        assert all(r.series in DAILY for r in runs), [r.name for r in runs]
    have_p, have_d = [r.series for r in pr["all"]], [r.series for r in da["all"]]
    miss_p, miss_d = [n for n in PRIMARY if n not in have_p], [n for n in DAILY if n not in have_d]
    prim, daily, side = Fig(pr["all"]), Fig(da["all"]), Fig(pr["xHG"], "xHG")
    body, table = predictions(prim, daily, side, have_p, have_d)
    partial = bool(miss_p)
    ran, metas = what_ran(args.primary + args.daily)
    final = "" if partial else " Final for A17: the primary set is complete."
    lines = ["# The test of round four on the two fresh periods (amendment A17)", "",
             f"Written {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} by experiments/r4_test.py from the runs of the frozen scorer "
             "(experiments/r4_final.py, hashes in results/r4_ladder/FROZEN.md). Stein loss unless stated; percent; negative = the first model "
             "is lower (better); brackets are 95% intervals (fold-level relative loss, test blocks resampled jointly inside a period, 5000 draws)." + final
             + " Columns: pooled; per period (f1 = 2018-20, f2 = 2016-18); per source (bars, ticks); per series.", "",
             f"Primary set: {len(have_p)} of {len(PRIMARY)} series there ({', '.join(have_p)})" + (f"; **missing: {', '.join(miss_p)}**" if miss_p else "") + ". "
             f"Daily set: {len(have_d)} of {len(DAILY)} ({', '.join(have_d)})" + (f"; missing: {', '.join(miss_d)}" if miss_d else "") + ".",
             "" if not partial else "**Every figure below is partial (the series named above only) until the missing series are run.**", "",
             "## Verdicts", "", md(pd.DataFrame(table)), "", "## The predictions, one by one", ""]
    lines += body
    lines += ["## What ran", "", ran, ""]
    notes = ROOT / args.notes
    lines += ["## Odd data, replaced forecasts, failed folds", ""]
    if notes.exists():
        lines += [notes.read_text().rstrip(), ""]
    lines += ["Counts per run (a window like the copper one of 2025-07-30 would show as a large share of a model's total loss in one window):", "", odd(metas), ""]
    lines += by_source(prim)
    lines += prim.t.everything("Primary set" + (" (partial)" if partial else "") + ", all roots")
    if side.runs:
        lines += side.t.everything("Primary set" + (" (partial)" if partial else "") + ", side run without copper")
    if daily.runs:
        lines += daily.t.everything("Daily series (secondary)" + (" (partial)" if miss_d else "") + ", all roots")
    (ROOT / args.out).write_text("\n".join(lines) + "\n")
    head = prim.headline("primary, all roots") + (side.headline("primary, without copper (side run)") if side.runs else []) \
        + (daily.headline("daily (secondary), all roots") if daily.runs else [])
    pd.DataFrame(head).to_csv((ROOT / args.out).with_name("HEADLINE.csv"), index=False)
    print(f"written {ROOT / args.out}", flush=True)
    print(md(pd.DataFrame(table)), flush=True)


if __name__ == "__main__":
    main()
