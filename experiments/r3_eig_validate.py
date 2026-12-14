"""r3_eig_validate: the single run of the candidate models on the validation names (`hold_*`, `hold_tick_*`).

    py -m experiments.r3_eig_validate [--jobs 6]

Exactly the four candidates of CANDIDATES below (fixed on development data before this script was first run), once
each, on the eleven validation series. The script refuses to run again once results/r3_eigframe/validation/RUN.json
exists. It stores per-window losses and the forecasts of every candidate (results/r3_eigframe/validation/<config>/),
so that the forecasts of the models that are chosen can be exported without a second run (`--export`).

    py -m experiments.r3_eig_validate --export aj_hl3:r3_eig_aj jd_hl3:r3_eig_jd

writes the stored forecasts of a candidate under a final model name with spdcov.data.save_forecast.

The rule for the choice, written before the run (RULE below, copied into RUN.json): the two final models are the better
of the two frame averages (aj_hl3, aj_grid) and the better of the two single frames (jd_hl3, asset_hl3), each by
the pooled fold-level Stein loss over the eleven validation series (experiments/r3_eig_report.py --set hold); a
difference below 0.2% of the loss goes to the simpler model (aj_hl3 over aj_grid) and to the frame the idea is
about (jd_hl3 over asset_hl3).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

import numpy as np

from experiments import r3_eig_common as rc
from experiments import r3_eig_dev as dev

STAGE = "validation"
MARK = rc.OUT / STAGE / "RUN.json"
# candidate name -> development variant with the same specification
RULE = ("final 1: the better of aj_hl3 and aj_grid; final 2: the better of jd_hl3 and asset_hl3; each by the pooled fold-level "
        "Stein loss over the eleven validation series; a difference below 0.2% goes to aj_hl3 and to jd_hl3")
CANDIDATES = {"aj_hl3": "H_asset+jd_hl3", "aj_grid": "H_asset+jd_hlgrid_plain", "jd_hl3": "E_jd_hl3", "asset_hl3": "E_asset_hl3"}


def export(pairs: list[str]) -> None:
    from spdcov.data import save_forecast
    for p in pairs:
        cand, model = p.split(":")
        if not model.startswith("r3_eig_"):
            raise SystemExit("final models are named r3_eig_<x>")
        spec, grid = dev.find(CANDIDATES[cand])
        for c in rc.HOLD:
            path = rc.variant_path(STAGE, c, cand)
            with np.load(path) as z:
                F = z["F"]
            rec = json.loads(path.with_suffix(".json").read_text())
            save_forecast(c, model, F, {"model": model, "source": "experiments/r3_eig_validate.py (the single validation run; "
                                        "the same specification as experiments/r3_eig_final.py)", "candidate": cand,
                                        "spec": asdict(spec), "grid": grid, "per_fold": rec["folds"], "fallback": rec["fallback"]})
            print(c, model, "written", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--export", nargs="+", default=None)
    args = ap.parse_args()
    if args.export:
        export(args.export)
        return
    if MARK.exists():
        raise SystemExit(f"the validation run was already made ({MARK}); it is not repeated")
    MARK.parent.mkdir(parents=True, exist_ok=True)
    variants = {name: dev.find(v) for name, v in CANDIDATES.items()}
    MARK.write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "candidates": CANDIDATES, "rule": RULE, "configs": rc.HOLD,
                                "specs": {n: {"spec": asdict(s), "grid": g} for n, (s, g) in variants.items()}}, indent=1, default=str))
    t0 = time.time()
    errors = rc.run_stage(rc.HOLD, variants, STAGE, allow_hold=True, jobs=args.jobs, keep_forecast=True)
    rec = json.loads(MARK.read_text())
    rec.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1), "errors": errors})
    MARK.write_text(json.dumps(rec, indent=1, default=str))
    for e in errors:
        print("ERROR", e, flush=True)
    print(f"validation run: {len(variants)} candidates on {len(rc.HOLD)} series, {len(errors)} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
