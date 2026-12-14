"""r6_final: the frozen writers and the frozen scorer of A17 on the periods of A18 rebuilt on repaired bars (amendment
A19: h1, h2, h3), without editing a frozen file. A copy of experiments/r5_final.py (which is not changed and not
imported) with the periods h1, h2, h3 and its own output folders.

    py -m experiments.r6_final --period h1 --label bars --series h1_half h1_w70          -> results/r6_final/h1_bars/
    py -m experiments.r6_final --period h1 --label bars_daily --series h1_daily          -> results/r6_final/h1_bars_daily/
    py -m experiments.r6_final --period dev --series tick_half tick_w70 tick_w35 v2_w70  -> results/r6_final/dev/
    py -m experiments.r6_final --period dev --series tick_half tick_w70 tick_w35 v2_w70 --check
                                                                                         -> results/r6_final/CHECK.md

What the wrapper does, and nothing else:
  1. `experiments.r6_periods.register()` in every process (the names h<k>_half, h<k>_w70, h<k>_daily load through
     spdcov.data.standard_series; g1, g2, g3, f1 and f2 stay registered through it);
  2. at run time, adds h1, h2, h3 to the period table of the frozen scorer (`experiments.r4_final.PREFIX`: a period
     accepts only names with its own prefix; the g periods are not added, so no g name can be scored here) and
     points its two output folders at results/r6_final and results/r6_final_forecasts;
  3. runs the three frozen writers behind r3_avg on each name (experiments.r3_rob_final, r3_eig_final, r3_avg_final;
     r3_eig_final under joblib's fork backend so that its workers know the names), as experiments.r4_writers does;
     a name on which a writer fails is scored without r3_avg and the failure is printed;
  4. makes the calls of `experiments.r4_final.main` with the scorer's own functions: check of the names, refusal
     when the sha256 of the two frozen files are not those of results/r4_ladder/FROZEN.md (here for every period,
     dev included), one `task` per run and fold (at most 12 at a time), `assemble`, `report` for the all-roots runs and
     for the side runs without copper (only when HG is among the roots of the series; the roots are those of the
     panel);
  5. renames results/r6_final/<period>/ to results/r6_final/<period>_<label>/ (not for dev). Refuses to run when
     either folder exists: each name is run once.

`--check` (development names only, after the dev run above): the scorer's own development check (`check_dev`: first
ladder, frozen forecast files, 17-asset references of round three, pooled figures) on the wrapper's dev run, and the
wrapper's windows against those of the frozen scorer's own dev run (results/r4_final/dev). The tolerances are those
of the first check (results/r4_final/dev/check.json).

No model, rung, loss, fold rule or comparison is defined here.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import experiments.r4_final as R
from spdcov.data import ROOT, forecast_path, standard_folds

OUT = ROOT / "results" / "r6_final"
FC = ROOT / "results" / "r6_final_forecasts"
TOL = {"ladder18": 1e-12, "files18": 1e-8, "refs17": 1e-8, "pooled18": 1e-12, "windows": 1e-12}


def setup() -> None:
    """Idempotent; run in every process before a name is loaded."""
    from experiments import r6_periods
    r6_periods.register()
    for p in r6_periods.PERIODS:
        R.PREFIX[p] = (p + "_",)
    R.OUT, R.FC = OUT, FC


def task(period: str, name: str, drop: tuple, i: int) -> dict:
    setup()
    return R.task(period, name, drop, i)


def writers(names: list, jobs: int) -> None:
    import joblib
    from experiments import r3_avg_final, r3_eig_final, r3_rob_final
    for name in names:
        if forecast_path(name, "r3_avg").exists():
            print(f"{name}: r3_avg exists, writers skipped", flush=True)
            continue
        t0 = time.time()
        try:
            r3_rob_final.run_config(name, jobs)
            with joblib.parallel_backend("multiprocessing"):
                r3_eig_final.run_config(name, jobs)
            r3_avg_final.run_config(name)
            print(f"{name}: writers done in {time.time() - t0:.0f} s", flush=True)
        except Exception as e:  # noqa: BLE001  the scorer then runs without r3_avg for this name
            print(f"{name}: WRITER FAILED {type(e).__name__}: {e}; scored without r3_avg", flush=True)


def run(period: str, label: str, series: list, jobs: int) -> None:
    from joblib import Parallel, delayed
    from experiments.r6_final import task as worker   # by reference: the worker process imports this module
    setup()
    for name in series:
        R.check(period, name)
    if not R.frozen_ok():
        raise SystemExit(f"the hashes of {R.FROZEN_FILES} are not those of {R.FROZEN}; not run")
    target = OUT / ("dev" if period == "dev" else f"{period}_{label}")
    for d in {OUT / period, target}:
        if d.exists():
            raise SystemExit(f"{d} exists: not run (each name is run once)")
    t0 = time.time()
    if period != "dev":
        writers(series, jobs)
    sides = {}
    for name in series:
        roots = list(R.load(period, name).roots)
        sides[name] = [()] + ([(R.DROP,)] if R.DROP in roots else [])
    tasks = [(name, drop, i) for name in series for drop in sides[name] for i in range(len(standard_folds(R.load(period, name, drop))))]
    tasks.sort(key=lambda t: -t[2])
    res = Parallel(n_jobs=max(1, min(jobs, 12, len(tasks))))(delayed(worker)(period, n, d, i) for n, d, i in tasks)
    for name in series:
        for drop in sides[name]:
            R.assemble(period, name, drop, [r for (n, d, _), r in zip(tasks, res) if n == name and d == drop])
    print(f"writers, fits and scores in {time.time() - t0:.0f} s wall", flush=True)
    R.report(period, [R.Run(period, n) for n in series], "all")
    x = [R.Run(period, R.run_name(n, (R.DROP,))) for n in series if len(sides[n]) > 1]
    if x:
        R.report(period, x, "xHG")
    if period != "dev":
        os.rename(OUT / period, target)
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {period} {label}: {' '.join(series)} -> {target}", flush=True)


def check(names: list) -> None:
    setup()
    R.check_dev(names)                                             # writes results/r6_final/dev/check.json
    new = json.loads((OUT / "dev" / "check.json").read_text())["summary"]
    old = json.loads((ROOT / "results" / "r4_final" / "dev" / "check.json").read_text())["summary"]
    worst, where, n = 0.0, None, 0
    for name in names:
        for run in (name, R.run_name(name, (R.DROP,))):
            a = np.load(OUT / "dev" / run / "windows.npz", allow_pickle=False)
            b = np.load(ROOT / "results" / "r4_final" / "dev" / run / "windows.npz", allow_pickle=False)
            assert list(a["names"]) == list(b["names"]) and list(a["hnames"]) == list(b["hnames"]) and (a["test"] == b["test"]).all(), run
            for key in ("stein", "frob", "q", "res_real", "res_fore", "pair_real", "pair_fore", "mv_real", "mv_fore", "sdiag"):
                d = float(np.abs(np.asarray(a[key], float) - np.asarray(b[key], float)).max())
                n += 1
                if d >= worst:
                    worst, where = d, f"{run}|{key}"
    ok = all(new[k]["largest_abs_difference"] <= TOL[k] for k in new) and worst <= TOL["windows"]
    lines = ["# Check of the wrapper experiments/r6_final.py on the development series", "",
             f"Written {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. `py -m experiments.r6_final --period dev --series {' '.join(names)}` and then "
             "`--check`: the frozen scorer run through the wrapper (h1, h2, h3 and, through experiments.r6_periods, g1, g2, g3, f1, f2 registered; period table extended by h1, h2, h3; output folder "
             "results/r6_final) on the four development series, all roots and without copper.", "",
             "| check (largest absolute difference of per-window losses or pooled figures) | comparisons | through the wrapper | first check (r4_final) | tolerance |",
             "|---|---|---|---|---|"]
    text = {"ladder18": "first ladder, 18 assets (results/r4_ladder/raw)", "files18": "frozen forecast files, 18 assets (results/forecasts)",
            "refs17": "17-asset references of round three (results/r3_eigframe/refs17)", "pooled18": "pooled figures of the first ladder (ladder_pooled.csv)"}
    for k in new:
        lines.append(f"| {text[k]} | {new[k]['comparisons']} | {new[k]['largest_abs_difference']:.1e} ({new[k]['where']}) | "
                     f"{old[k]['largest_abs_difference']:.1e} | {TOL[k]:.0e} |")
    lines += [f"| every per-window array of the wrapper's dev run against the frozen scorer's own dev run (results/r4_final/dev) | {n} | "
              f"{worst:.1e} ({where}) | | {TOL['windows']:.0e} |", "",
              f"Result: **{'reproduces' if ok else 'DOES NOT REPRODUCE'}**. sha256 at the time of the check:", "", "```"]
    lines += [f"{R.sha256(p)}  {p}" for p in R.FROZEN_FILES + ("experiments/r6_final.py", "experiments/r6_periods.py", "experiments/r5_periods.py")]
    lines += ["```", ""]
    (OUT / "CHECK.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    if not ok:
        raise SystemExit("the development check does not reproduce")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", required=True)
    ap.add_argument("--label", default="bars")
    ap.add_argument("--series", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    setup()
    if args.period not in ("dev",) + tuple(p for p in R.PREFIX if p.startswith("h")):
        raise SystemExit(f"period {args.period}: this wrapper runs dev (the check) and the periods of A19 (h1, h2, h3)")
    if args.check:
        if args.period != "dev":
            raise SystemExit("--check is for the development series")
        return check(args.series)
    run(args.period, args.label, args.series, args.jobs)


if __name__ == "__main__":
    main()
