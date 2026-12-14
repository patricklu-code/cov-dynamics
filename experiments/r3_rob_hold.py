"""r3_rob_hold: the single run of the four candidates on the validation names (2022-24).

    py -m experiments.r3_rob_hold [--jobs 6]

Runs experiments.r3_rob_models.candidates (four models) once on each of the eleven `hold_*` / `hold_tick_*` names
with the standard folds, and stores the per-window Stein and Frobenius losses in results/r3_robust/hold/<name>.npz
(chosen settings per fold in <name>.json). A name whose file exists is refused: the protocol allows one run per
candidate. The tables come from `py -m experiments.r3_rob_report --hold` (no model is run there). Every invocation
is appended to results/r3_robust/hold/RUNS.log with the model names and the time.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from experiments import r3_rob_common as C
from experiments import r3_rob_models as M
from spdcov.riem_round2 import run_folds, sanitize

OUT = C.OUT / "hold"


def run_config(config: str, n_jobs: int) -> None:
    t0 = time.time()
    path = OUT / f"{config}.npz"
    if path.exists():
        raise SystemExit(f"{config}: already run (results/r3_robust/hold/{config}.npz); the validation names are run once")
    series, folds, idx = C.setup(config, allow_hold=True)
    names = list(M.candidates(series.per_day))
    F, info = run_folds(M.candidates, series.cov, series.slot, folds, names=names, chunks=[names], n_jobs=n_jobs)
    replaced = sanitize(F, series.cov, idx)
    arrays = {"idx": idx}
    rows = []
    for n in names:
        L = C.losses(F[n][idx], series.cov[idx])
        arrays["q__" + n], arrays["f__" + n] = L["qlike"], L["frobenius"]
        rows.append((n, L["qlike"].mean()))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    C.write_json(OUT / f"{config}.json", {"config": config, "n": series.cov.shape[1], "per_day": series.per_day, "T": len(series),
                                          "n_test": len(idx), "folds": len(folds), "replaced": replaced, "info": info,
                                          "models": names, "seconds": round(time.time() - t0, 1)})
    line = f"{config}: {time.time() - t0:.0f}s  " + "  ".join(f"{n} {q:.4f}" for n, q in rows)
    with open(OUT / "RUNS.log", "a") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
    print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--configs", nargs="*", default=C.HOLD)
    args = ap.parse_args()
    for config in args.configs:
        if config not in C.HOLD:
            raise SystemExit(f"{config}: not a validation name")
        run_config(config, min(args.jobs, 6))


if __name__ == "__main__":
    main()
