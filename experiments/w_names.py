"""Print the configuration names of the wide universe, for the command line of a frozen script:

    py -m experiments.r3_<idea>_final --configs $(py -m experiments.w_names) --jobs 8
    py -m experiments.w_names --periods hold --sizes 36 43 --bases tick_w15 tick_w35

Defaults: both periods that are built (2024-26 `wide_`, 2022-24 `hold_wide_`), every nested size, the four tick
series (tick_w15, tick_w70, tick_daily, tick_w35), largest universe and shortest window first. Only names whose
series exists are printed. The test period (`pre_wide_`) is never printed unless `--periods pre` is given.
"""
from __future__ import annotations

import argparse

from spdcov import wide


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", default=["dev", "hold"], choices=list(wide.PERIODS))
    ap.add_argument("--sizes", nargs="+", type=int, default=None)
    ap.add_argument("--bases", nargs="+", default=["tick_w15", "tick_w70", "tick_daily", "tick_w35"])
    args = ap.parse_args()
    sizes = sorted(args.sizes or wide.load_universe()["sizes"], reverse=True)
    out = [c for b in args.bases for n in sizes for p in args.periods for c in wide.names((p,), [n], (b,))]
    print(" ".join(out))


if __name__ == "__main__":
    main()
