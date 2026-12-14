"""s_odd: what the odd days of the sector series do to the figures of A22 Part 1. A description, written after the
one run of each period; nothing is rerun, fitted or selected, and the figures of TEST.md are not changed by it.

    py -m experiments.s_odd            -> results/s_final/ODD.md, odd.csv

Reads the scorer's per-window losses (results/s_final/s<k>_tick/<series>/windows.npz) and the lists of the data build:
the four market-wide halt days of March 2020 (results/s_sectors/INVENTORY.md), the days the vendor marks degraded
(results/s_sectors/vendor_condition.json) and the share split of 2025-12-05.

Figure shown: ratio of the mean loss of A to the mean loss of B over a set of test windows, less one, in percent.
This is not the fold-level figure of TEST.md (no interval here); on all windows it is close to it.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from experiments import s_periods as sp
from experiments.r4_final import BANK, MATRIX, md
from spdcov.data import ROOT

OUT = ROOT / "results" / "s_final"
HALTS = ("2020-03-09", "2020-03-12", "2020-03-16", "2020-03-18")
SPLIT = "2025-12-05"
FIN = "fin_riem_ar_xs"
PAIRS = ((BANK, MATRIX), (FIN, MATRIX), (BANK, FIN))


def main() -> None:
    vc = json.loads((ROOT / "results" / "s_sectors" / "vendor_condition.json").read_text())
    degraded = sorted(x["date"] for x in vc["not_available"] if x["condition"] == "degraded")
    rows, halt_rows, top_rows = [], [], []
    for p in sp.PERIODS:
        name = f"{p}_tick_w70"
        with np.load(OUT / f"{p}_tick" / name / "windows.npz", allow_pickle=False) as z:
            names = [str(x) for x in z["names"]]
            date, fold, slot = z["date"].astype(str), z["fold"], z["slot"]
            loss = {"stein": dict(zip(names, z["stein"])), "frobenius": dict(zip(names, z["frob"]))}
        sets = {"all test windows": np.ones(len(date), bool), "without the four halt days of March 2020": ~np.isin(date, HALTS),
                "without the days the vendor marks degraded": ~np.isin(date, degraded)}
        if p == "s4":
            sets["before the split of 2025-12-05"] = date < SPLIT
            sets["from the split of 2025-12-05 on"] = date >= SPLIT
        for label, m in sets.items():
            if m.all() and label != "all test windows":
                continue
            row = {"series": name, "windows": label, "n": int(m.sum()), "days left out": " ".join(sorted(set(date[~m]))) if "without" in label else ""}
            for st in ("stein", "frobenius"):
                for a, b in PAIRS:
                    row[f"{st}: {a} vs {b}"] = f"{100 * (loss[st][a][m].mean() / loss[st][b][m].mean() - 1):+.2f}"
            rows.append(row)
        for st in ("stein", "frobenius"):
            x = loss[st][MATRIX]
            i = np.argsort(-x)[:3]
            top_rows.append({"series": name, "loss": st, "share of the har_matrix total in its largest window": f"{100 * x[i[0]] / x.sum():.1f}% ({date[i[0]]}, window {slot[i[0]] + 1})",
                             "in its three largest": f"{100 * x[i].sum() / x.sum():.1f}% ({', '.join(sorted(set(date[i])))})",
                             f"{BANK} / {MATRIX} on those three": f"{loss[st][BANK][i].sum() / x[i].sum():.2f}"})
        for d in HALTS:
            m = date == d
            if m.any():
                halt_rows.append({"day": d, "test block": int(fold[m][0]),
                                  "har_matrix Stein, four windows": " ".join(f"{v:.1f}" for v in loss["stein"][MATRIX][m]),
                                  "r3_rob_slot Stein": " ".join(f"{v:.1f}" for v in loss["stein"][BANK][m]),
                                  "share of the period's har_matrix Stein total": f"{100 * loss['stein'][MATRIX][m].sum() / loss['stein'][MATRIX].sum():.1f}%",
                                  "share of its Frobenius total": f"{100 * loss['frobenius'][MATRIX][m].sum() / loss['frobenius'][MATRIX].sum():.1f}%"})
    df = pd.DataFrame(rows).fillna("")
    df.to_csv(OUT / "odd.csv", index=False)
    L = ["# A22 Part 1: the odd days and the figures (a description, after the runs)", "",
         f"Written {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} by `experiments/s_odd.py` from the per-window losses of the one run of each period. "
         "Nothing was rerun. The figure is the ratio of mean losses over the windows named, less one, in percent (no interval; not the fold-level "
         "figure of `TEST.md`, which stays the result).", "",
         "## Leaving out the odd days", "", md(df), "",
         "## The four halt days of March 2020 (all in the test span of `s1`)", "", md(pd.DataFrame(halt_rows)) if halt_rows else "none in a test span", "",
         "## How much of a total sits in a few windows", "", md(pd.DataFrame(top_rows)), ""]
    (OUT / "ODD.md").write_text("\n".join(L))
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
