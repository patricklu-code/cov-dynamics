"""r4_writers: the three frozen round-three writers behind `r3_avg`, called on the names of the fresh periods (A17).

    py -m experiments.r4_writers --series f1_half f1_w70 ... [--jobs 12]

For every name, in this order and unchanged: experiments.r3_rob_final.run_config (writes r3_rob_slot and the other
final model of that line), experiments.r3_eig_final.run_config (r3_eig_aj, r3_eig_jd), experiments.r3_avg_final.
run_config (r3_avg = the mean of the stored r3_rob_slot and r3_eig_aj) -> results/forecasts/<name>/. Nothing of
the writers is edited or re-implemented. Two things are added around them:

  - `import experiments.r4_data_build` registers the periods f1 and f2 with spdcov.data (the frozen writers take any
    name standard_series knows);
  - r3_eig_final starts one process per fold that loads the series by name; a fresh interpreter (joblib's default
    workers) would not know the new names, so that call is made under joblib's `multiprocessing` backend (fork: the
    workers inherit the registration). The computation is the same.

Only `f1_*` and `f2_*` names are accepted. A name whose r3_avg file exists is skipped (each name is run once).
"""
from __future__ import annotations

import argparse
import time

import experiments.r4_data_build  # noqa: F401  (registers f1, f2; nothing is run)
from spdcov.data import forecast_path

PREFIX = ("f1_", "f2_")


def main() -> None:
    import joblib
    from experiments import r3_avg_final, r3_eig_final, r3_rob_final
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    for name in args.series:
        if not name.startswith(PREFIX):
            raise SystemExit(f"{name}: not a name of the fresh periods")
    jobs = max(1, min(args.jobs, 12))
    for name in args.series:
        if forecast_path(name, "r3_avg").exists():
            print(f"{name}: r3_avg exists, skipped", flush=True)
            continue
        t0 = time.time()
        r3_rob_final.run_config(name, jobs)
        with joblib.parallel_backend("multiprocessing"):
            r3_eig_final.run_config(name, jobs)
        r3_avg_final.run_config(name)
        print(f"{name}: writers done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
