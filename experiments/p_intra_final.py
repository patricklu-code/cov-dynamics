"""The frozen run of the intraday resizing study (A15) on one period and window length.

    python -m experiments.p_intra_final --period {dev,hold,pre17} --windows {70,35}

Writes results/p_trend/intraday/final/<period>_w<minutes>/: returns.npz (weekday series, session returns, forecast
variances and multipliers per arm; shares and window profits of the unresized book), measures.csv, paired.csv,
checks.json. Everything is in spdcov/trend_intraday.py (which imports the frozen spdcov/trend.py); definitions in
results/p_trend/DESIGN_NOTES.md, section A15. Nothing is fitted or chosen here.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from spdcov import trend_intraday as ti

OUT = Path(__file__).resolve().parents[1] / "results" / "p_trend" / "intraday" / "final"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", required=True, choices=["dev", "hold", "pre17"])
    ap.add_argument("--windows", required=True, type=int, choices=[70, 35])
    ap.add_argument("--out", default=None, help="another output folder (the development run writes to results/p_trend/intraday/dev)")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out) if args.out else OUT / f"{args.period}_w{args.windows}"
    run = ti.run_period(args.period, args.windows)
    tab = ti.write_period(out, run)
    i = tab["info"]
    print(f"{args.period} w{args.windows} ({i['name']}): {i['test_days']} test days, {i['windows_per_day']} windows a day, arms {len(i['arms'])}; "
          f"none vs A14 largest difference {max(v for k, v in i['checks'].get('none_vs_A14', {'x': float('nan')}).items() if k != 'dates_equal'):.2e}; "
          f"written to {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
