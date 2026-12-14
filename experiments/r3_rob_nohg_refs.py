"""r3_rob_nohg_refs: the reference models on the development series with copper (HG) removed.

    py -m experiments.r3_rob_nohg_refs --configs nohg@tick_w35 ... [--jobs 6]

The protocol asks for every development comparison on the same series without copper (17 assets, or 5 where
copper is one of the six). The reference forecasts in results/forecasts/ are for the full asset list, and a
sub-block of an 18-asset forecast is not the forecast the model would make on 17 assets (the centres, the
regression and the scale factor all change), so the references are recomputed here with their own frozen code:

    base_har_arith, base_har_geocorr, base_har_wins99   experiments.f0_final.make_core, spdcov.base_models.run_core
    fin_riem_ar_xs                                      experiments.f1_final.make, spdcov.riem_round2.run_folds

Outputs: results/r3_robust/nohg/forecasts/<nohg_config>/<model>.npz (key F) and .json. Development names only.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from experiments import f0_final, f1_final
from experiments import r3_rob_common as C
from spdcov import base_models as bm
from spdcov.riem_round2 import run_folds, sanitize

HAR = ("base_har_arith", "base_har_geocorr", "base_har_wins99")


def _har(name: str, model: str):
    series, folds, idx = C.setup(name)
    ctx = bm.Ctx(series, C.get_panel(name), folds, cache_dir=None)
    f, meta = bm.run_core(ctx, f0_final.make_core(model), "none")
    return model, bm.check_spd(f, idx, model)


def run_config(name: str, n_jobs: int) -> None:
    from joblib import Parallel, delayed
    t0 = time.time()
    if "@" not in name:
        raise SystemExit("only for nohg@ names; the full-asset references are in results/forecasts/")
    series, folds, idx = C.setup(name)
    F = dict(Parallel(n_jobs=min(n_jobs, len(HAR)))(delayed(_har)(name, m) for m in HAR))
    G, info = run_folds(f1_final.make, series.cov, series.slot, folds, names=["fin_riem_ar_xs"], chunks=[["fin_riem_ar_xs"]], n_jobs=n_jobs)
    replaced = sanitize(G, series.cov, idx)
    F.update(G)
    rows = []
    for model, f in F.items():
        p = C.ref_path(name, model)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, F=f)
        L = C.losses(f[idx], series.cov[idx])
        C.write_json(p.with_suffix(".json"), {"config": name, "model": model, "assets": list(series.roots), "n_test": len(idx),
                                              "qlike": float(L["qlike"].mean()), "frobenius": float(L["frobenius"].mean()),
                                              "replaced_by_last_matrix": replaced.get(model, 0),
                                              "written_by": "experiments/r3_rob_nohg_refs.py"})
        rows.append(f"{model} {L['qlike'].mean():.4f}")
    print(f"{name}: {series.cov.shape[1]} assets, {time.time() - t0:.0f}s  " + "  ".join(rows), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    for name in args.configs:
        run_config(name, min(args.jobs, 6))


if __name__ == "__main__":
    main()
