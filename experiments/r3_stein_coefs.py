"""How the Stein-fitted lag coefficients differ from the least-squares ones (development names).

    py -m experiments.r3_stein_coefs [--variant st_ab] [config ...]

Reads the per-fold descriptions saved by r3_stein_run for one Stein-fitted variant: `a` (fitted by Stein loss) and
`ls_a` (least squares on the same rows with the same number of lags and ridge, the optimiser's start), and the
intercepts. Reports, averaged over the folds: the first coefficients, the implied weights on past matrices
(w_0 = 1 + a_0, w_j = a_j - a_{j-1}, w_p = -a_{p-1}; they sum to one), the mean age of the weights in windows, and
exp(b). Writes results/r3_stein/coefficients_<variant>.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from experiments import r3_stein_common as c
from spdcov.steinfit import implied_weights


def main() -> None:
    argv = sys.argv[1:]
    variant = "st_ab"
    if "--variant" in argv:
        i = argv.index("--variant")
        variant = argv[i + 1]
        del argv[i:i + 2]
    configs = argv or list(c.DEV)
    out = {}
    print(f"{variant}: Stein fit against least squares at the same lags and ridge, mean over folds")
    print(f"{'config':11s} {'fit':5s} {'a0':>7s} {'a1':>7s} {'a2':>7s} {'w0':>6s} {'w1':>6s} {'w2':>6s} {'w3':>6s} {'w>=8':>6s} {'age':>6s} {'exp(b)':>7s} {'lags':>5s}")
    for config in configs:
        c.guard(config)
        d = json.loads((c.FDIR / config / f"{variant}.json").read_text())["per_fold"]
        rec = {}
        for tag, key, bkey in (("stein", "a", "b"), ("ls", "ls_a", "ls_b")):
            rows = []
            for x in d:
                a = np.asarray(x[key], float)
                w = implied_weights(a)
                rows.append([a[0], a[1] if len(a) > 1 else np.nan, a[2] if len(a) > 2 else np.nan, w[0], w[1], w[2] if len(w) > 2 else np.nan,
                             w[3] if len(w) > 3 else np.nan, w[8:].sum(), float((np.arange(len(w)) * w).sum()),
                             float(np.exp(np.mean(x[bkey]))) if x.get(bkey) is not None else np.nan, len(a)])
            m = np.nanmean(np.array(rows), 0)
            rec[tag] = dict(zip(("a0", "a1", "a2", "w0", "w1", "w2", "w3", "w8plus", "mean_age", "exp_b", "lags"), m.tolist()))
            print(f"{config:11s} {tag:5s} " + " ".join(f"{v:7.3f}" for v in m[:3]) + " " + " ".join(f"{v:6.3f}" for v in m[3:8])
                  + f" {m[8]:6.2f} {m[9]:7.3f} {m[10]:5.0f}")
        out[config] = rec
    (c.OUT / f"coefficients_{variant}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
