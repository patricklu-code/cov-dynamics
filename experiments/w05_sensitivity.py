"""w05: series of the wide universe WITHOUT its last contract (sensitivity; not part of the universe rule).

    py -m experiments.w05_sensitivity [--n 39]

Added on 2026-11-29 after the series of the largest universe (40 roots) were built and checked: the last contract
of the order, SR3 (three-month SOFR), has no mid-quote change at all in 21% of the 15-minute windows, 9% of the
35-minute windows and 3% of the 70-minute windows of 2024-26, so its variance is at the floor there (the
smallest positive variance of the contract, the existing zero-variance fix). The universe rule did not test for
this (it looked at trades, and at 70-minute windows), and it is not changed. This script only builds the same
series for the first 39 roots, on the days of the 40-root panel, so that the largest universe can be read with
and without that contract:

    wide_n39_<base>, hold_wide_n39_<base>      base = tick_daily, tick_w70, tick_w35, tick_w15, daily

Shrinkage: the same procedure as for the other sizes (the constant of the bar configuration for tick_daily and
tick_w70; for tick_w35 and tick_w15 the smallest weight of the grid that brings every correlation condition
number to 1000 or less on 2024-26), then the same constants on 2022-24. They are added to data/wide/shrink.json
under the keys n39_<base>. Output: results/w_wide/series_sensitivity.csv.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from experiments.w02_build import BASES
from spdcov import wide

OUT = wide.RESULTS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="default: the largest universe less one")
    args = ap.parse_args()
    uni = wide.load_universe()
    n = args.n or len(uni["order"]) - 1
    if n in uni["sizes"]:
        raise SystemExit(f"n = {n} is a size of the rule; nothing to do")
    fixed = json.loads(wide.shrink_path().read_text())
    rows = []
    for period in ("dev", "hold"):
        for base in BASES:
            const = {**wide.TICK_BASES, **wide.BAR_BASES}[base][1]
            key = f"n{n}_{base}"
            if period == "dev":
                row = wide.build_series(period, n, base, const, uni)
                fixed[key] = row["shrink"]
            else:
                row = wide.build_series(period, n, base, fixed[key], uni)
            rows.append(row)
            print(f"  {row['name']}: {row['days']} days x {row['per_day']}, shrink {row['shrink']} (needed here {row['needed_shrink']}), "
                  f"cond {row['cond_median']:.0f} / {row['cond_p99']:.0f} / {row['cond_max']:.0f}, zero variances {row['zero_variance_matrices']}, "
                  f"positive definite {row['positive_definite']}", flush=True)
    wide.shrink_path().write_text(json.dumps(fixed, indent=1))
    (OUT / "shrink.json").write_text(json.dumps(fixed, indent=1))
    pd.DataFrame(rows).to_csv(OUT / "series_sensitivity.csv", index=False)
    print("left out:", uni["order"][n:])


if __name__ == "__main__":
    main()
