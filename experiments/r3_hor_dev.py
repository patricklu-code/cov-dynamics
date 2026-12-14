"""r3_hor_dev: every variant of amendment A11 on the development names (work item 2).

    py -m experiments.r3_hor_dev [--configs tick_daily v2_daily tick_daily@six] [--jobs 8] [--tag run1]

Writes the forecasts of the models of spdcov.horizon.ALL (or `--models`) for the horizons 1, 5 and 20 to
results/r3_horizon/dev/forecasts/<name>/h<h>/ and scores every file there with experiments/r3_hor_score.py into
results/r3_horizon/dev/scores_<tag>/ (refused if it exists). Development names only.

Runs made: run1 = the 20 variants written before any forecast was scored (2 trivial references, 6 benchmarks, 12
candidates); run2 = `--models` spdcov.horizon.SECOND, five more (4 benchmarks, 1 candidate) added after reading run1,
scored together with the 20. 25 variants in all.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from experiments import r3_hor_final as fin
from experiments import r3_hor_score as sc
from spdcov import horizon as hz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "r3_horizon" / "dev"
DEV = ("tick_daily", "v2_daily", "tick_daily@six")


def check_dev(name: str) -> None:
    base, _ = hz.split_six(name)
    if not (base.startswith("v2_") or base.startswith("tick_")):
        raise SystemExit(f"{name}: development names only")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(DEV))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--models", nargs="+", default=list(hz.ALL), help="models to (re)write; the scorer reads all files")
    ap.add_argument("--check-final", action="store_true", help="compare results/r3_horizon/forecasts with the development files")
    args = ap.parse_args()
    for c in args.configs:
        check_dev(c)
    if args.check_final:
        import numpy as np
        worst, n = 0.0, 0
        for c in args.configs:
            for h in hz.HORIZONS:
                for file, src in {**fin.FINAL, **{b: b for b in fin.BENCH}}.items():
                    a = np.load(fin.FORECASTS / c / f"h{h}" / f"{file}.npz")
                    b = np.load(OUT / "forecasts" / c / f"h{h}" / f"{src}.npz")
                    assert np.array_equal(a["origin"], b["origin"])
                    worst = max(worst, float(np.abs(a["F"] - b["F"]).max() / np.abs(b["F"]).max()))
                    n += 1
        print(f"{n} files of the frozen writer compared with the development files: largest relative difference {worst:.1e}")
        return
    scores = OUT / f"scores_{args.tag}"
    if (scores / "SCORES.md").exists():
        raise SystemExit(f"{scores} exists")
    t0 = time.time()
    if not args.score_only:
        res = fin.write_forecasts(args.configs, list(hz.HORIZONS), {m: m for m in args.models}, OUT / "forecasts", args.jobs)
        (OUT / f"timing_{args.tag}.json").write_text(json.dumps(res, indent=1))
    sc.run(args.configs, scores, OUT / "forecasts")
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
