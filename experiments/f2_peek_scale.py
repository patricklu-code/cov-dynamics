"""Working aid: the scale factor by fold (py -m experiments.f2_peek_scale [config ...])."""
import json
import sys

import pandas as pd

from experiments.f2_common import CONFIGS, OUT_MODELS

for c in sys.argv[1:] or CONFIGS:
    inf = json.loads((OUT_MODELS / c / "info.json").read_text())
    pf = pd.read_csv(OUT_MODELS / c / "per_fold.csv")
    first = pf[pf.model == "riem_ar_k_all"].set_index("fold").first_day
    rows = []
    for i, d in enumerate(inf["riem_ar_k_all"]):
        rows.append({"fold": i, "first_day": first[i], "train": d["rho_train"], "h1": d["rho_train_first_half"], "h2": d["rho_train_second_half"],
                     "last40": d["rho_train_last40"], "train_med": d["rho_train_median"], "test": d["rho_test"], "test_med": d["rho_test_median"],
                     "shrink": inf["riem_ar_k_shrink"][i]["scale_par"], "last": inf["riem_ar_k_last"][i]["scale_par"], "online": inf["riem_ar_k_online"][i]["scale_par"]})
    print(c)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
