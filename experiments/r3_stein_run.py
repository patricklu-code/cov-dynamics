"""Run development variants of the Stein-fit idea and print their scores against the frozen references.

    py -m experiments.r3_stein_run --configs <name ...> --variants <name ...> [--jobs 6] [--folds i j ...] [--no-save]

Development names only (`v2_*`, `tick_*`); the holdout names are run once by experiments/r3_stein_validate.py.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from experiments import r3_stein_common as c


def table(config: str, names: list[str], out=print) -> None:
    sc = c.score_config(config, names)
    per = sc["per"]
    out(f"{config}: {sc['n_test']} test windows, n = {sc['n']}")
    order = sorted(per, key=lambda m: per[m]["qlike"].mean())
    for m in order:
        r1 = c.compare(sc, m, "fin_riem_ar") if m != "fin_riem_ar" and "fin_riem_ar" in per else None
        r2 = c.compare(sc, m, "base_har_arith") if m != "base_har_arith" and "base_har_arith" in per else None
        out(f"  {m:18s} stein {per[m]['qlike'].mean():8.4f}  frob {per[m]['frobenius'].mean():10.4g}  ratio {per[m]['ratio'].mean():6.3f}"
            + (f"  vs riem_ar {c.fmt(r1)} t={r1['dm']:+.1f}" if r1 else "") + (f"  vs har_arith {c.fmt(r2)}" if r2 else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    for config in args.configs:
        if not config.startswith(("v2_", "tick_")):
            raise SystemExit(f"{config}: development names only")
    for config in args.configs:
        t0 = time.time()
        F, info = c.run_config(config, args.variants, args.jobs, args.folds, save=not args.no_save and args.folds is None)
        if args.folds is None and not args.no_save:
            table(config, None)
        else:
            for n in args.variants:
                d = [x for x in info[n] if x is not None]
                print(n, "sec", [x["sec"] for x in d], "h", [x["h"] for x in d], "iter", [x.get("n_iter") for x in d])
        print(f"{config} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
