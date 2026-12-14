"""r3_eig_refs17: the references re-run on the development series with copper (HG) removed (17 assets).

    py -m experiments.r3_eig_refs17 [--configs <dev names with HG>] [--jobs 6]

The 17-asset series is the principal submatrix of the 18-asset realized matrices (the realized covariance of the 17
assets; for the bar series with shrinkage it is the submatrix of the shrunk matrix). The references are run with
their own code, unchanged: base_har_arith, base_har_geocorr, base_har_wins99 (experiments/f0_final.make_core,
spdcov.base_models.run_core) and fin_riem_ar_xs (experiments/f1_final.make, spdcov.riem_round2.run_folds), on the
standard folds. Stored: per-window Stein and Frobenius losses, results/r3_eigframe/refs17/<config>.npz.
Development names only.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np

from experiments import r3_eig_common as rc
from spdcov import evaluate as ev

OUT = rc.OUT / "refs17"
HAR = ["base_har_arith", "base_har_geocorr", "base_har_wins99"]
RIEM = "fin_riem_ar_xs"


def _riem_only(per_day: int) -> dict:
    from experiments import f1_final
    return {RIEM: f1_final.make(per_day)[RIEM]}


def one(config: str, jobs: int) -> None:
    from experiments import f0_final
    from spdcov import base_models as bm
    from spdcov.data import panel_for
    from spdcov.riem_round2 import run_folds, sanitize
    t0 = time.time()
    data = rc.Data(config, drop=("HG",))
    roots = [data.roots[i] for i in data.keep]
    series = dataclasses.replace(data.series, cov=data.cov, roots=roots, label=(data.series.name + "_xHG"))
    out, meta = {}, {}
    F, _ = run_folds(_riem_only, data.cov, data.slot, data.folds, chunks=[[RIEM]], n_jobs=min(jobs, 6))
    meta["replaced_by_last_matrix"] = sanitize(F, data.cov, data.idx)
    out[RIEM] = F[RIEM][data.idx]
    ctx = bm.Ctx(series, panel_for(config), data.folds, cache_dir=None)
    for name in HAR:
        f, _ = bm.run_core(ctx, f0_final.make_core(name), "none")
        out[name] = bm.check_spd(f, data.idx, name)[data.idx]
    c = data.cov[data.idx]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{config}.npz", **{f"{m}|{k}": v for m, f in out.items()
                                                 for k, v in (("qlike", ev.loss_qlike(f, c)), ("frobenius", ev.loss_frobenius(f, c)))})
    meta.update({"config": config, "roots": roots, "seconds": round(time.time() - t0, 1),
                 "qlike": {m: float(ev.loss_qlike(f, c).mean()) for m, f in out.items()}})
    (OUT / f"{config}.json").write_text(json.dumps(meta, indent=1, default=str))
    print(config, meta["seconds"], meta["qlike"], flush=True)


def load(config: str) -> dict | None:
    p = OUT / f"{config}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return {m: {k.split("|")[1]: z[k] for k in z.files if k.startswith(m + "|")} for m in {k.split("|")[0] for k in z.files}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=[c for c in rc.DEV if "six" not in c])
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    for c in args.configs:
        rc.check_name(c)
        if (OUT / f"{c}.npz").exists():
            continue
        one(c, args.jobs)


if __name__ == "__main__":
    main()
