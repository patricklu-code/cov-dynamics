"""Print compact views of the f2 result tables (a working aid; the report is experiments.f2_report).

    py -m experiments.f2_peek models|pairs|info [config ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from experiments.f2_common import CONFIGS, OUT, OUT_MODELS

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
LOSS = ["frobenius", "qlike", "airm", "logeuclid", "gmv_var"]


def piv(d):
    return d.pivot_table(index=["a", "b"], columns="loss", values="stat", sort=False)[LOSS].round(2)


def models(configs):
    tabs = {}
    for c in configs:
        p = OUT_MODELS / c
        s = pd.read_csv(p / "scores.csv").set_index("model")
        tabs[c] = s
        print(f"\n===== {c}")
        print(s[["frobenius", "qlike", "airm", "gmv_var", "stein_scale", "logdet_bias", "kappa_mean", "replaced", "sec"]].to_string(float_format=lambda x: f"{x:.4g}"))
        print(piv(pd.read_csv(p / "dm.csv")).to_string())
    print("\nqlike by config")
    print(pd.DataFrame({c: t["qlike"] for c, t in tabs.items()}).round(4).to_string())
    print("\nfrobenius relative to le_ewma")
    print(pd.DataFrame({c: t["frobenius"] / t.loc["le_ewma", "frobenius"] for c, t in tabs.items()}).round(4).to_string())


def _get(d, *keys):
    for k in keys:
        if k in d:
            return d[k]
    return None


def info(configs):
    for c in configs:
        p = OUT_MODELS / c
        inf = json.loads((p / "info.json").read_text())
        print(f"\n===== {c}")
        for name, folds in inf.items():
            f0 = folds[0]
            keys = [k for k in f0 if k not in ("val_table", "n_fit", "sec", "val_loss")]
            parts = []
            for k in keys:
                v = [f.get(k) for f in folds]
                if isinstance(v[0], dict):
                    for kk in v[0]:
                        x = [f[k].get(kk) for f in folds]
                        if isinstance(x[0], (int, float)) and x[0] is not None:
                            parts.append(f"{k}.{kk} med {np.median(x):.4g} [{min(x):.3g},{max(x):.3g}]")
                        else:
                            parts.append(f"{k}.{kk} {x[0]}..{x[-1]}")
                elif isinstance(v[0], (int, float)):
                    parts.append(f"{k} med {np.median(v):.4g} [{min(v):.3g},{max(v):.3g}]")
                elif isinstance(v[0], list) and len(np.shape(v[0])) == 1 and len(v[0]) <= 8 and len({len(x) for x in v}) == 1:
                    parts.append(f"{k} mean {np.round(np.mean(np.array(v, float), 0), 3).tolist()}")
            print(f"{name}: " + "; ".join(parts))


def pairs(configs):
    for c in configs:
        p = OUT / "pairs" / c
        print(f"\n===== {c}")
        s = pd.read_csv(p / "scores.csv")
        print(s.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        d = pd.read_csv(p / "dm.csv")
        print(piv(d).to_string())
        print(d[d.loss == "qlike"].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        for f in ("hybrids.csv", "rank.csv", "rescaled.csv", "slotcal.csv", "tails.csv", "spikes.csv"):
            if (p / f).exists():
                print("--", f)
                print(pd.read_csv(p / f).to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    part = sys.argv[1]
    configs = sys.argv[2:] or CONFIGS
    {"models": models, "pairs": pairs, "info": info}[part](configs)
