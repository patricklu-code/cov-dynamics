"""r5_fx_check: a diagnostic written AFTER the A18 runs, because the odd-data check of results/r5_final/TEST.md showed
currency futures at several hundred times their median variance around the quarterly contract changes of 2010-15.
Nothing here enters a verdict; no model is fitted; no series is rebuilt; the panels are only read.

    py -m experiments.r5_fx_check          -> results/r5_final/fx_days.json, results/r5_final/fx_days.md

Definition (mechanical, from the one-minute panel `data/panel/bars_1m_<period>.npz`): a day is a "bounce day" of a
currency root (6E 6J 6B 6A 6C) when the day's sum of squared one-minute returns is more than 20 times the root's
median over the period AND the lag-1 autocorrelation of the day's one-minute returns is below -0.3 (a price that
jumps away and back the next minute, many times in the day). A real news day has a large sum of squares and no such
autocorrelation. The broader count uses 3 times the median.

Tables: (1) per period and root, the bounce days; (2) per run of results/r5_final (and of the A17 bar runs for
comparison), the test windows on bounce days, the share of the har_matrix loss on them, and the main comparisons
on those windows and on the other windows separately (ratio of mean window losses minus one, in percent: a
window-level split, no interval; the training data contain the bounce days in both cases).
"""
from __future__ import annotations

import json

import numpy as np

from spdcov.data import ROOT

FX = ("6E", "6J", "6B", "6A", "6C")
OUT = ROOT / "results" / "r5_final"
PAIRS = (("r3_rob_slot", "har_matrix"), ("r3_rob_slot", "har_geocorr"), ("r3_rob_slot", "fin_riem_ar_xs"),
         ("fin_riem_ar_xs", "har_matrix"), ("r3_avg", "har_matrix"), ("har_geocorr", "har_matrix"))
RUNS = [("results/r4_final/f1_bars", "f1_half"), ("results/r4_final/f1_bars", "f1_w70"),
        ("results/r4_final/f1_bars_daily", "f1_daily"), ("results/r4_final/f2_bars", "f2_half"),
        ("results/r4_final/f2_bars", "f2_w70"), ("results/r4_final/f2_bars_daily", "f2_daily")] + [
    (f"results/r5_final/{p}_bars{'_daily' if s == 'daily' else ''}", f"{p}_{s}")
    for p in ("g1", "g2", "g3") for s in ("half", "w70", "daily")]


def bounce(period: str) -> tuple:
    z = np.load(ROOT / "data" / "panel" / f"bars_1m_{period}.npz", allow_pickle=True)
    ret, dates, roots = z["ret"], z["dates"].astype("datetime64[D]").astype(str), [str(r) for r in z["roots"]]
    ss = (ret ** 2).sum(1)
    ratio = ss / np.median(ss, axis=0)
    x, y = ret[:, :-1], ret[:, 1:]
    x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    ac = (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))
    rows, days, wide = [], set(), set()
    for a in FX:
        j = roots.index(a)
        b = (ratio[:, j] > 20) & (ac[:, j] < -0.3)
        w = (ratio[:, j] > 3) & (ac[:, j] < -0.3)
        real = (ratio[:, j] > 20) & ~b
        rows.append((period, a, int(b.sum()), int(w.sum()), int(real.sum()),
                     f"{np.median(ratio[b, j]):.0f}" if b.any() else "-", f"{ratio[:, j].max():.0f}",
                     dates[b][0] if b.any() else "-", dates[b][-1] if b.any() else "-"))
        days |= set(dates[b])
        wide |= set(dates[w])
    return rows, sorted(days), sorted(wide), len(dates)


def main() -> None:
    days, wide, lines = {}, {}, []
    lines += ["# Currency futures of 2010-15: one-minute prices that jump away and back (diagnostic, written after the runs)",
              "", "Definition" + __doc__.split("Definition", 1)[1].split("Tables:")[0].replace("\n", " ").rstrip(), "",
              "| period | root | bounce days (x20) | bounce days (x3) | other days above x20 (no bounce) | median "
              "ratio on bounce days | largest ratio | first | last |", "|---|---|---|---|---|---|---|---|---|"]
    counts = []
    for p in ("f1", "f2", "g1", "g2", "g3"):
        rows, days[p], wide[p], n = bounce(p)
        lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        counts.append(f"{p}: {len(days[p])} of {n} days with at least one currency root on a bounce day (x20), "
                      f"{len(wide[p])} with the x3 rule")
    lines += ["", "Days per period: " + "; ".join(counts) + ".", ""]
    lines += ["## Test windows on bounce days (x20 rule), per run", "",
              "| run | test windows | on bounce days | share of the har_matrix Stein loss on them | "
              + " | ".join(f"{a} vs {b}: bounce days / other days" for a, b in PAIRS) + " |",
              "|---|---|---|---|" + "---|" * len(PAIRS)]
    for folder, run in RUNS:
        f = ROOT / folder / run / "windows.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        names = [str(x) for x in z["names"]]
        on = np.isin(np.array([str(d)[:10] for d in z["date"]]), days[run[:2]])
        L = {m: z["stein"][names.index(m)] for m in names}
        cells = []
        for a, b in PAIRS:
            if a not in L or b not in L:
                cells.append("")
                continue
            part = [f"{100 * (L[a][k].mean() / L[b][k].mean() - 1):+.1f}" if k.any() else "-" for k in (on, ~on)]
            cells.append(" / ".join(part))
        share = L["har_matrix"][on].sum() / L["har_matrix"].sum()
        lines.append(f"| {run} | {len(on)} | {int(on.sum())} ({100 * on.mean():.0f}%) | {100 * share:.0f}% | "
                     + " | ".join(cells) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fx_days.json").write_text(json.dumps({"rule_x20": days, "rule_x3": wide}, indent=1))
    (OUT / "fx_days.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
