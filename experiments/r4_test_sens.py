"""r4_test_sens: how much of the figures of A17 rests on single windows (a labelled sensitivity, not a verdict).

    py -m experiments.r4_test_sens --folders results/r4_final/f1_bars results/r4_final/f2_bars
                                   --dates 2020-04-21 2017-09-06 [--out results/r4_final/sens.md]

(a) The pooled comparisons of prediction 1 again with the test blocks that contain one of --dates left out (the
    rule of A4 for odd windows: they stay in the test, and the result is also given without their folds). Same
    pooling as experiments.r4_pool; a block left out is a missing value for the series.
(b) Per series, from the scorer's windows.npz: r3_rob_slot against har_matrix (ratio of mean Stein loss - 1) on all
    test windows, without the day with the largest absolute summed difference, and without the three such days.
(c) Every test block left out in turn (all series of its period): the range of the pooled point, and the block
    that moves it most each way. `--dates` may be omitted; then (a) is skipped.
Nothing is fitted. All roots only.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from experiments import r4_pool as P
from experiments.r4_final import BANK, MATRIX, cell, md, pc
from spdcov.data import ROOT

REFS = (MATRIX, P.WINS, P.GEO, P.FIN, "B:asset")


def drop_blocks(r: P.FoldRun, dates: list) -> list:
    gone = [j for j, (d0, d1) in enumerate(r.fold_dates) if any(d0 <= d <= d1 for d in dates)]
    for key in r.mean:
        r.mean[key] = r.mean[key].copy()
        r.w[key] = r.w[key].copy()
        r.mean[key][gone] = np.nan
        r.w[key][gone] = 0.0
    return [r.fold_ids[j] for j in gone]


def point(runs: list, st: str, a: str, b: str, ref: str | None = None, skip: tuple | None = None) -> float:
    """The pooled point of experiments.r4_pool.pooled (mean over blocks, then over series); with skip = (period, block
    dates, j) block j of the series of that period is left out (also of the series mean in the denominator)."""
    vals = []
    for r in runs:
        if not r.has(st, a, b, ref):
            continue
        ma, mb, w = r.mean[st, a], r.mean[st, b], r.w[st, a]
        mr = mb if ref is None else r.mean[st, ref]
        keep = np.isfinite(ma) & np.isfinite(mb)
        if skip is not None and (r.period, r.fold_dates) == skip[:2]:
            keep[skip[2]] = False
        vals.append(float(((ma - mb)[keep] / ((mr[keep] * w[keep]).sum() / w[keep].sum())).mean()))
    return float(np.mean(vals))


def leave_one_block_out(runs: list, rows: list) -> pd.DataFrame:
    """rows: (label, statistic, a, b, ref). The pooled point with every block of every period left out in turn."""
    blocks = list(dict.fromkeys((r.period, r.fold_dates, j) for r in runs for j in range(len(r.fold_dates))))
    out = []
    for lab, st, a, b, ref in rows:
        if not any(r.has(st, a, b, ref) for r in runs):
            continue
        x = np.array([point(runs, st, a, b, ref, k) for k in blocks])
        lo, hi = int(np.argmin(x)), int(np.argmax(x))
        name = lambda k: f"{blocks[k][0]} {blocks[k][1][blocks[k][2]][0]}..{blocks[k][1][blocks[k][2]][1]}"
        out.append({"figure (pooled point, %)": lab, "all blocks": cell(point(runs, st, a, b, ref)), "lowest with one block left out": cell(x[lo]),
                    "block left out (lowest)": name(lo), "highest with one block left out": cell(x[hi]), "block left out (highest)": name(hi),
                    "blocks": len(blocks)})
    return pd.DataFrame(out)


LOO = tuple((f"{BANK} vs {ref}", "stein", BANK, ref, None) for ref in REFS[:4]) + (
    (f"{P.FIN} vs {MATRIX}", "stein", P.FIN, MATRIX, None), (f"r3_avg vs {MATRIX}", "stein", "r3_avg", MATRIX, None),
    ("H:full - H:asset, % of har_matrix", "stein", "H:full", "H:asset", MATRIX), (f"{BANK} - B:asset, % of har_matrix", "stein", BANK, "B:asset", MATRIX),
    (f"hedged variance: {BANK} vs {P.GEO}", "hedge|residual", BANK, P.GEO, None), (f"hedged variance: static vs {P.GEO}", "hedge|residual", "ref:static", P.GEO, None))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folders", nargs="+", required=True)
    ap.add_argument("--dates", nargs="+", default=[])
    ap.add_argument("--out", default="results/r4_final/sens.md")
    args = ap.parse_args()
    full = P.read([ROOT / f for f in args.folders])["all"]
    cut = P.read([ROOT / f for f in args.folders])["all"]
    gone = {r.name: drop_blocks(r, args.dates) for r in cut}
    lines = ["Sensitivity (labelled; the verdicts use every block). Test blocks left out because they contain one of "
             f"{', '.join(args.dates)}: " + "; ".join(f"{k}: block {v}" for k, v in gone.items()) + ".", ""]
    rows = []
    for ref in REFS if args.dates else ():
        row = {"A vs B (Stein, %)": f"{BANK} vs {ref}"}
        for lab, runs in (("all blocks", full), ("without those blocks", cut)):
            for sc, rs in P.scopes(runs, False).items():
                row[f"{sc}, {lab}"] = pc(P.pooled(rs, "stein", BANK, ref))
        rows.append(row)
    for lab, a, b in (("H:full - H:asset, % of har_matrix", "H:full", "H:asset"), ("r3_rob_slot - B:asset, % of har_matrix", BANK, "B:asset")):
        row = {"A vs B (Stein, %)": lab}
        for lab2, runs in (("all blocks", full), ("without those blocks", cut)):
            for sc, rs in P.scopes(runs, False).items():
                row[f"{sc}, {lab2}"] = pc(P.pooled(rs, "stein", a, b, MATRIX))
        rows.append(row)
    if args.dates:
        lines += [md(pd.DataFrame(rows)), ""]
    else:
        lines = ["Sensitivity (labelled; the verdicts use every block).", ""]
    lines += ["Every test block left out in turn (in all series of its period): the range of the pooled point.", "",
              md(leave_one_block_out(full, list(LOO))), ""]
    rows = []
    for r in full:
        z = np.load(r.path / "windows.npz", allow_pickle=False)
        names, date = [str(x) for x in z["names"]], z["date"]
        a, b = z["stein"][names.index(BANK)], z["stein"][names.index(MATRIX)]
        day = pd.Series(a - b).groupby(date).sum()
        order = day.abs().sort_values(ascending=False).index
        row = {"series": r.name, "test days": len(day), "all windows": cell(a.mean() / b.mean() - 1)}
        for k in (1, 3):
            keep = ~np.isin(date, list(order[:k]))
            row[f"without the {k} day(s) with the largest |difference|"] = cell(a[keep].mean() / b[keep].mean() - 1)
        row["those days (summed difference, share of the har_matrix total)"] = ", ".join(f"{d} ({100 * day[d] / b.sum():+.2f}%)" for d in order[:3])
        rows.append(row)
    lines += [f"`{BANK}` against `{MATRIX}`, ratio of mean Stein loss - 1 (%), per series, with single days taken out:", "", md(pd.DataFrame(rows)), ""]
    (ROOT / args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
