"""Working aid: Stein loss by alignment (py -m experiments.f3_peek_b)."""
import pandas as pd

from experiments.f3_common import CONFIGS, OUT

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
tab = {}
for c in CONFIGS:
    p = OUT / "b_alignment" / c / "scores.csv"
    if p.exists():
        tab[c] = pd.read_csv(p).set_index("model").qlike
t = pd.DataFrame(tab)
t["base"] = [m.split("_s_")[0].split("_f_")[0].split("_r_")[0].split("_sr_")[0] for m in t.index]
t["align"] = [m[len(b) + 1:] for m, b in zip(t.index, t.base)]
for c in tab:
    print(c)
    print(t.pivot(index="align", columns="base", values=c).round(4).to_string())
for c in tab:
    d = pd.read_csv(OUT / "b_alignment" / c / "dm.csv")
    d = d[d.loss.isin(["qlike", "airm", "frobenius"]) & d.a.str.startswith("riem_ewma")]
    print(c)
    print(d.pivot_table(index=["a", "b"], columns="loss", values="stat", sort=False).round(2).to_string())
