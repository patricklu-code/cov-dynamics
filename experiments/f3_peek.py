"""Print compact views of the f3 result tables (a working aid; the report is experiments.f3_report).

    py -m experiments.f3_peek a|b|c [config ...]
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from experiments.f3_common import CONFIGS, OUT

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
LOSS = ["frobenius", "qlike", "airm", "logeuclid", "gmv_var"]


def piv(d):
    return d.pivot_table(index=["a", "b"], columns="loss", values="stat", sort=False)[LOSS].round(2)


def part_a(configs):
    for c in configs:
        p = OUT / "a_ablation" / c
        print(f"\n===== {c}")
        s = pd.read_csv(p / "scores.csv")
        print(s[["model", "frobenius", "qlike", "airm", "logeuclid", "gmv_var", "stein_scale", "replaced"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print(piv(pd.read_csv(p / "dm.csv")).to_string())
        b = pd.read_csv(p / "bins.csv")
        m = b[b.kind == "mean"]
        print(m[m.a.isin(["riem_ar", "riem_ar_nt", "le_ar", "riem_ar_sw", "riem_ar_bc_dx", "riem_ar_nt_bc_dx", "le_ar_bc_dx"])].pivot_table(index="a", columns="class", values="qlike", sort=False).round(3).to_string())
        d = b[(b.kind == "dm") & (b.loss.isin(["qlike", "airm", "frobenius"]))]
        d = d[d.a.isin(["riem_ar", "riem_ar_bc_dx"]) & ~d.b.str.contains("amb")]
        print(d.pivot_table(index=["a", "b", "loss"], columns="class", values="stat", sort=False).round(2).to_string())
        r = pd.read_csv(p / "rotation.csv")
        print(r[r["class"] == "all"][["lag", "q_minus_i_rel", "max_angle_deg", "rms_angle_deg", "step_change_rel", "dist_base_points"]].round(3).to_string(index=False))
        print(r[r.lag.isin([1, 8, 64])].pivot_table(index="lag", columns="class", values="step_change_rel", sort=False).round(3).to_string())
        dv = pd.read_csv(p / "divergence.csv")
        print(dv.pivot_table(index=["a", "b"], columns="class", values="rel", sort=False).round(3).to_string())
        print(pd.read_csv(p / "equivariance.csv").to_string(index=False, float_format=lambda x: f"{x:.3g}"))


def part_b(configs):
    for c in configs:
        p = OUT / "b_alignment" / c
        print(f"\n===== {c}")
        s = pd.read_csv(p / "scores.csv")
        print(s[["model", "frobenius", "qlike", "airm", "gmv_var", "stein_scale", "kappa_mean", "replaced"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print(piv(pd.read_csv(p / "dm.csv")).to_string())
        for f in ("structure.csv", "rotations.csv", "equivariance.csv"):
            if (p / f).exists():
                print(pd.read_csv(p / f).to_string(index=False, float_format=lambda x: f"{x:.3g}"))


def part_c(configs):
    for c in configs:
        p = OUT / "c_holonomy" / c
        print(f"\n===== {c}")
        s = json.loads((p / "summary.json").read_text())
        for k in ("data", "small_triangle", "split_half", "spearman"):
            print(k, {a: round(b, 4) for a, b in s[k].items()})
        print("theta_on_steps", s["theta_on_steps"])
        print("days", {k: v for k, v in s["days"].items() if not k.startswith("top")})
        print("top_theta", [(d["date"], round(d["theta"], 3)) for d in s["days"]["top_theta"]])
        print("top_cycle", [(d["date"], round(d["cycle"], 3)) for d in s["days"]["top_cycle"]])
        for t, v in s["predict"].items():
            print(t, "| all r2", round(v["all"]["r2"], 4), "t", {a: round(b, 2) for a, b in v["all"]["t"].items()}, "| without theta r2", round(v["without_theta"]["r2"], 4),
                  "| theta only r2", round(v["theta_only"]["r2"], 4), "t", round(v["theta_only"]["t"]["theta"], 2), "| step only r2", round(v["step_only"]["r2"], 4),
                  "| spearman theta/d1/ncomm", round(v["spearman_theta"], 3), round(v["spearman_d1"], 3), round(v["spearman_ncomm"], 3))
        n = pd.read_csv(p / "nulls.csv")
        print(n.groupby(["null", "dist"], sort=False)[["theta", "theta_median", "comm", "ncomm", "d1", "cycle", "loop8", "corr_theta_with_data"]].mean().round(4).to_string())
        print(pd.read_csv(p / "reorder.csv").to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print(pd.read_csv(p / "scores.csv").to_string(index=False, float_format=lambda x: f"{x:.5g}"))
        print(piv(pd.read_csv(p / "dm.csv")).to_string())


if __name__ == "__main__":
    part = sys.argv[1]
    configs = sys.argv[2:] or CONFIGS
    {"a": part_a, "b": part_b, "c": part_c}[part]([c for c in configs if (OUT / {"a": "a_ablation", "b": "b_alignment", "c": "c_holonomy"}[part] / c).exists()])
