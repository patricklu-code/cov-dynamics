"""Equivariance reached numerically: S_t -> A S_t A' for all t should give F_t -> A F_t A'.

For each model the error is the affine-invariant distance between the forecast from the transformed series and the
transformed forecast, divided by sqrt(n), maximum over the test windows and over three draws of A. Three groups
of maps: any invertible A (condition number 25), rotations, and changes of units with a permutation of the assets.
Synthetic series (the generator of tests/test_eigframe.py); writes results/r3_eigframe/equivariance.md and .json.

    python -m experiments.r3_eig_equiv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import test_eigframe as te  # noqa: E402

from experiments import r3_eig_common as rc  # noqa: E402
from experiments.r3_eig_final import MODELS  # noqa: E402
from spdcov import eigframe as ef  # noqa: E402

S = ef.Spec
SPECS = {
    "pencil, slow 20 days, rest EWMA": S(frame="pencil", slow_days=20, rest="ewma"),
    "pencil, slow 5 days, refit daily, rest identity (pure form)": S(frame="pencil", slow_days=5, refit_days=1, rest="id"),
    "pencil, rest slow mean, fitted by Stein loss": S(frame="pencil", slow_days=10, refit_days=5, rest="slow", fit="stein"),
    "jd (joint diagonaliser), rest EWMA": S(frame="jd", slow_days=None, rest="ewma", rest_hl=3.0),
    "jd, norm-capped moment": S(frame="jd", slow_days=None, rest="ewma", rest_hl=3.0, jd_clip=0.9),
    "jd, rest tangent PCA": S(frame="jd", slow_days=None, rest="tpca"),
    "asset, rest EWMA": S(frame="asset", slow_days=None, rest="ewma", rest_hl=3.0),
    "asset + jd (average of the two forecasts)": S(frame="asset+jd", slow_days=None, rest="ewma", rest_hl=3.0),
    "eig (eigenvectors of the slow mean)": S(frame="eig", slow_days=20, rest="ewma"),
    "eigc (eigenvectors of the slow correlation matrix)": S(frame="eigc", slow_days=20, rest="ewma"),
    "lowdin (slow mean ^ -1/2)": S(frame="lowdin", slow_days=20, rest="ewma"),
    "hedge (slow mean ^ -1, each asset hedged)": S(frame="hedge", slow_days=20, rest="ewma"),
}
for _k, _v in MODELS.items():
    SPECS[f"final model {_k}"] = _v


def main() -> None:
    n = 4
    out = {}
    for name, spec in SPECS.items():
        rng = np.random.default_rng(10)
        err = {"general": 0.0, "rotation": 0.0, "units": 0.0}
        for _ in range(3):
            maps = {"general": te.rand_invertible(rng, n, 25.0), "rotation": np.linalg.qr(rng.standard_normal((n, n)))[0],
                    "units": np.diag(np.exp(rng.uniform(-2, 2, n)))[rng.permutation(n)]}
            for k, a in maps.items():
                err[k] = max(err[k], float(te.equivariance_error(spec, a, n=n)))
        out[name] = err
        print(name, {k: f"{v:.1e}" for k, v in err.items()}, flush=True)
    (rc.OUT / "equivariance.json").write_text(json.dumps(out, indent=1))
    lines = ["# Equivariance reached numerically", "",
             "Error = affine-invariant distance between the forecast of the transformed series (S -> A S A') and the "
             "transformed forecast (A F A'), divided by sqrt(n); maximum over the test windows and three draws of A. "
             "Synthetic series, n = 4, 125 days of 2 windows, one fold (105 training days). General A: condition number 25; "
             "units: diagonal with entries exp(U(-2, 2)) times a permutation. An error below 1e-5 is the stopping "
             "tolerance of the Frechet mean and of the optimiser (equivariant); an error of order 1e-2 or more means "
             "the forecast changes with the coordinates.", "",
             "| model | any invertible A | rotations | units and permutations |", "|---|---|---|---|"]
    for name, err in out.items():
        lines.append(f"| {name} | {err['general']:.1e} | {err['rotation']:.1e} | {err['units']:.1e} |")
    (rc.OUT / "equivariance.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
