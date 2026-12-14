"""Which hyperparameters the validation block chose, and the fitted calibration parameters, per variant and fold.

    py -m experiments.r3_stein_hyper <config> <variant ...>
"""
from __future__ import annotations

import collections
import json
import sys

import numpy as np

from experiments import r3_stein_common as c


def main() -> None:
    config = sys.argv[1]
    c.guard(config)
    for name in sys.argv[2:]:
        d = json.loads((c.FDIR / config / f"{name}.json").read_text())["per_fold"]
        hs = collections.Counter(json.dumps(x["h"], sort_keys=True) for x in d)
        print(f"{config} {name}: " + "; ".join(f"{k} x{v}" for k, v in hs.most_common()))
        for key in ("b", "g", "n_iter", "scale_half_life_days", "w0"):
            vals = [x.get(key) for x in d if x.get(key) is not None]
            if vals:
                arr = np.array([np.mean(v) for v in vals], float)
                print(f"    {key}: mean {arr.mean():.3f} min {arr.min():.3f} max {arr.max():.3f}" + (f"  per fold {np.round(np.array(vals), 2).tolist()}" if key == "g" else ""))


if __name__ == "__main__":
    main()
