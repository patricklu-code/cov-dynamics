"""r4_ladder_roots_check: the frozen scorer on a development series with the root set of 2016-18 (a dry run of the
code path of a smaller root set; development data only, nothing of the fresh periods is loaded).

    py -m experiments.r4_ladder_roots_check [--series tick_half] [--folds 3] [--out /tmp/r4_roots_check]

experiments.r4_final is imported unchanged; its `load` is wrapped so that BTC, RTY (and ETH) are removed from the
development series, its output folders are pointed at --out, and the file model r3_avg is switched off (the stored
file has 18 assets). The first folds are run in this process for the all-roots run and the run without copper,
assembled, and the report is written. Passes when nothing raises and the pairs and groups are as expected.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import experiments.r4_final as R
from spdcov import r4_ladder as L

GONE = ("BTC", "RTY", "ETH")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="tick_half")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--out", default="/tmp/r4_roots_check")
    args = ap.parse_args()
    L.check_name(args.series)
    frozen_load = R.load
    R.load = lambda period, name, drop=(): frozen_load(period, name, tuple(drop) + GONE)
    R.OUT, R.FC, R.FILE_MODELS = Path(args.out) / "out", Path(args.out) / "fc", ()
    runs = []
    for drop in ((), (R.DROP,)):
        parts = [R.task("dev", args.series, drop, i) for i in range(args.folds)]
        R.assemble("dev", args.series, drop, parts)
        runs.append(R.Run("dev", R.run_name(args.series, drop)))
    R.report("dev", runs[:1], "all")
    R.report("dev", runs[1:], "xHG")
    for s in runs:
        print(s.name, "n", s.n, "pairs", s.pairs, "groups", {g: len(c) for g, c in s.groups.items()}, s.group_text)
    assert runs[0].n == 15 and runs[1].n == 14
    assert all("RTY" not in p and "BTC" not in p for s in runs for p in s.pairs)
    print("roots check passed")


if __name__ == "__main__":
    main()
