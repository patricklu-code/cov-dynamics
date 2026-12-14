"""Print the score table of one configuration of the f1 experiments (losses relative to the inline EWMA reference).

    py -m experiments.f1_peek <config> [substring ...]
"""
import sys

import pandas as pd

from experiments.f1_common import OUT


def main(argv):
    config, pats = argv[0], argv[1:]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    s = pd.read_csv(OUT / config / "scores.csv").set_index("model")
    dm = pd.read_csv(OUT / config / "dm.csv")
    ref = s.loc["ref_ewma"]
    t = pd.DataFrame({
        "frob/ewma": s.frobenius / ref.frobenius, "qlike": s.qlike, "airm": s.airm, "logeuclid": s.logeuclid,
        "gmv/ewma": s.gmv_var / ref.gmv_var,
    })
    for loss in ("frobenius", "qlike", "gmv_var"):
        d = dm[(dm.b == "ref_ewma") & (dm.loss == loss)].set_index("a")["stat"]
        t[f"t_{loss[:4]}"] = d.reindex(t.index)
    if pats:
        t = t[[any(p in m for p in pats) for m in t.index]]
    print(t.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
