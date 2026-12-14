"""The frozen run of the trend study (A14) on one period and series.

    python -m experiments.p_trend_final --period {dev,hold,pre17} --series {tick,bars}

Writes results/p_trend/final/<period>_<series>/: returns.npz (daily portfolio returns per rule and model),
weights.npz, weights_summary.csv, measures.csv, measures.md, paired.csv, families.csv, info.json.
Everything is in spdcov/trend.py; definitions in results/p_trend/DESIGN_NOTES.md. Nothing is fitted or chosen here.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from spdcov import trend as tr

OUT = Path(__file__).resolve().parents[1] / "results" / "p_trend" / "final"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", required=True, choices=["dev", "hold", "pre17"])
    ap.add_argument("--series", required=True, choices=["tick", "bars"])
    ap.add_argument("--out", default=None, help="another output folder (the development run writes to results/p_trend/dev)")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out) if args.out else OUT / f"{args.period}_{args.series}"
    run = tr.run_period(args.period, args.series)
    tab = tr.write_period(out, args.period, args.series, run)
    i = tab["info"]
    print(f"{args.period} {args.series} ({i['name']}): {i['test_days']} test days, {i['weekdays_in_span']} weekdays, {i['n_assets']} assets, "
          f"L = {i['L_rule_A']:.5f}; written to {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
