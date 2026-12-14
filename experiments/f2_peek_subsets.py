"""Working aid: summary of the subsets run (py -m experiments.f2_peek_subsets)."""
import numpy as np
import pandas as pd

from experiments.f2_common import OUT

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
d = pd.read_csv(OUT / "subsets" / "subsets.csv")
print(d.shape, d.columns.tolist())
if "error" in d:
    print(d[d.error.notna()][["window", "subset", "n", "error"]].to_string(index=False))
ok = d[d["euc@ar"].notna()].copy()
ok["group"] = np.where(ok.subset == "six", "six", "random")
ok["hg"] = ok.roots.str.split().apply(lambda r: "HG" in r)
cols = ["euc@ar", "euc@frt", "le@ar", "le@frt", "centre", "domain", "total", "domain_ar", "gap_spread2"]
print(ok.groupby(["window", "group", "n"])[cols].mean().round(4).to_string())
print(ok.groupby(["window", "group", "n"])[["centre", "domain", "total"]].std().round(4).to_string())
print(ok[ok.group == "random"].groupby(["window", "hg"])[cols + ["n"]].mean().round(4).to_string())
print(ok.groupby(["window", "n", "hg"])[["centre", "domain", "total"]].agg(["mean", "count"]).round(4).to_string())
a = pd.read_csv(OUT / "subsets" / "assets.csv")
print(a.drop(columns="gap_by_slot").round(3).to_string(index=False))
