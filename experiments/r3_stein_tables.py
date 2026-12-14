"""Compact markdown tables for results/r3_stein/SUMMARY.md from a report_<tag>.json of experiments/r3_stein_report.py.

    py -m experiments.r3_stein_tables --tag <tag> --models a b ... --refs r1 r2 ... [--loss-rows a b ...]

Prints: mean Stein loss by series; per reference, loss ratio - 1 in % with the 95% block-bootstrap interval by series
and the pooled fold-level figure (definition of experiments/r3_test_score.py) with series and folds won. Reads only.
"""
from __future__ import annotations

import argparse
import json

from experiments import r3_stein_common as c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--refs", nargs="+", required=True)
    ap.add_argument("--loss-rows", nargs="*", default=None)
    args = ap.parse_args()
    js = json.loads((c.OUT / f"report_{args.tag}.json").read_text())
    cfg = js["configs"]
    short = [x.replace("hold_", "") for x in cfg]
    rows = args.loss_rows or (list(args.refs) + list(args.models))
    print("| model | " + " | ".join(short) + " |")
    print("|---|" + "---|" * len(cfg))
    for m in dict.fromkeys(rows):
        if m in js["mean"]:
            print(f"| `{m}` | " + " | ".join(f"{v:.3f}" for v in js["mean"][m]) + " |")
    for b in args.refs:
        print(f"\nAgainst `{b}`:\n")
        print("| model | " + " | ".join(short) + " | pooled | series, folds won |")
        print("|---|" + "---|" * (len(cfg) + 2))
        for m in args.models:
            if m == b:
                continue
            cells = []
            for x in cfg:
                r = js["compare"].get(f"{m}|{b}|{x}")
                cells.append("" if r is None else f"{100 * r['rel']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]")
            p = js["pooled"].get(f"{m}|{b}")
            tail = "" if not p else (f" **{100 * p['mean_rel']:+.1f} [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}]** | "
                                     f"{p['series_better']}/{p['n_series']}, {p['folds_better']}/{p['n_folds']} |")
            print(f"| `{m}` | " + " | ".join(cells) + " |" + tail)


if __name__ == "__main__":
    main()
