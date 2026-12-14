"""r3_avg_final: the averaged model of amendment A7 of results/CONFIRMATION_PLAN_2.md.

    py -m experiments.r3_avg_final --configs <names> [--no-save]

`r3_avg` = the equal-weight arithmetic mean of the stored one-step forecasts of `r3_rob_slot` and `r3_eig_aj`:

    F_avg[t] = (F_rob_slot[t] + F_eig_aj[t]) / 2

For every name the script reads results/forecasts/<name>/r3_rob_slot.npz and r3_eig_aj.npz (written by
experiments/r3_rob_final.py and experiments/r3_eig_final.py) and writes results/forecasts/<name>/r3_avg.npz and
.json with spdcov.data.save_forecast, in the format of every other model: `F` of shape (T, n, n), NaN where no
forecast is made. A row has a forecast where both components have one; where only one has, it is NaN and counted
in the record. It works on any name whose two component files exist; a name with a missing file is reported and
skipped, and the script then exits with an error after the other names.

The script loads no series and no realised matrix: its only inputs are the two forecast files. The forecast of
window t is a function of the components' forecasts of window t alone, so it uses nothing the components did not
use. Nothing is fitted or chosen here; there are no random numbers. The components and the equal weights were
fixed by the rule of A7 on the eleven development series (experiments/r3_avg_dev.py, results/r3_avg/SUMMARY.md):
of three equal-weight means, (r3_rob_slot, r3_eig_aj), (r3_rob_slot, fin_riem_ar_xs) and (r3_rob_slot, r3_eig_aj,
fin_riem_ar_xs), this one has the lowest pooled fold-level Stein loss, and it is below r3_rob_slot on 10 of 11
series. By the plan it is not run on the validation names; on the test it is reported apart from the three ideas.

The stored matrices are symmetrised ((F + F') / 2) and checked positive definite on every row with a forecast.
"""
from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np

from spdcov.data import forecast_path, save_forecast

MODEL = "r3_avg"
COMPONENTS = ("r3_rob_slot", "r3_eig_aj")
TEXT = ("equal-weight arithmetic mean of the stored forecasts of r3_rob_slot and r3_eig_aj (amendment A7 of "
        "results/CONFIRMATION_PLAN_2.md)")


def average(parts: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """The row-wise equal-weight mean of forecast arrays (T, n, n), symmetrised; NaN on a row where a part has no
    forecast. Returns the array and the row counts."""
    shape = parts[0].shape
    for p in parts:
        if p.shape != shape or p.ndim != 3 or shape[1] != shape[2]:
            raise ValueError(f"shapes {[q.shape for q in parts]}: the components must be (T, n, n) arrays of one shape")
        if not np.issubdtype(p.dtype, np.floating):
            raise ValueError(f"dtype {p.dtype}")
    finite = np.stack([np.isfinite(p).all((1, 2)) for p in parts])
    ok = finite.all(0)
    f = np.full(shape, np.nan)
    m = sum(np.asarray(p[ok], float) for p in parts) / len(parts)
    f[ok] = 0.5 * (m + m.transpose(0, 2, 1))
    if ok.any() and np.linalg.eigvalsh(f[ok])[:, 0].min() <= 0:
        raise ValueError("an averaged forecast is not positive definite (a component is not)")
    rows = np.flatnonzero(ok)
    return f, {"rows": int(shape[0]), "rows_with_forecast": int(ok.sum()), "rows_some_components_missing": int((finite.any(0) & ~ok).sum()),
               "rows_no_component": int((~finite.any(0)).sum()), "first_row_with_forecast": int(rows[0]) if len(rows) else None,
               "last_row_with_forecast": int(rows[-1]) if len(rows) else None}


def run_config(config: str, save: bool = True) -> dict:
    t0 = time.time()
    paths = {m: forecast_path(config, m) for m in COMPONENTS}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("missing component forecast: " + ", ".join(missing))
    parts, files = [], {}
    for m, p in paths.items():
        raw = p.read_bytes()
        files[m] = {"file": f"results/forecasts/{config}/{p.name}", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                    "modified_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(p.stat().st_mtime))}
        with np.load(p) as z:
            parts.append(z["F"])
    f, counts = average(parts)
    if not counts["rows_with_forecast"]:
        raise ValueError("no row has a forecast of both components")
    if save:
        save_forecast(config, MODEL, f, {
            "model": MODEL, "description": TEXT, "source": "experiments/r3_avg_final.py", "components": list(COMPONENTS),
            "weights": [1.0 / len(COMPONENTS)] * len(COMPONENTS), "mean": "arithmetic, then symmetrised",
            "selection": "nothing inside the script. Components and weights by the rule of amendment A7 on the eleven development "
                         "series only: the lowest pooled fold-level Stein loss of three equal-weight means, and below r3_rob_slot on "
                         "10 of 11 series (results/r3_avg/SUMMARY.md). Not run on the validation names.",
            "variants_tried": 3, "config": config, "n": int(f.shape[1]), **counts, "component_files": files,
            "seconds": round(time.time() - t0, 2)})
    print(f"{config}: {f.shape[0]} rows, n = {f.shape[1]}, {counts['rows_with_forecast']} with a forecast "
          f"(rows {counts['first_row_with_forecast']} to {counts['last_row_with_forecast']}), {counts['rows_some_components_missing']} "
          f"with only some components, all positive definite; {time.time() - t0:.1f}s" + ("" if save else "; nothing written"), flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    failed = []
    for config in args.configs:
        try:
            run_config(config, not args.no_save)
        except Exception as e:  # noqa: BLE001  one name failing must not stop the others
            print(f"{config}: FAILED {type(e).__name__}: {e}", flush=True)
            failed.append(config)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
