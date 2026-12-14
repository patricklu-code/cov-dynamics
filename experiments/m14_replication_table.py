"""Do the first-round conclusions hold on the holdout alone? One table: first period, holdout.

Reads the result files of m03/m04/m05/m07/m10 for the first period (daily, w70) and for the holdout
(--configs=hold_daily,hold_w70 --tag=hold) and computes two things directly from the distance matrices: the
shared 10 nearest neighbours between geometries (as m01) and what the two-cluster Euclidean partition of the
matrices with level and time of day removed isolates. The "holds if" column is the criterion written in
results/m_embedding/SUMMARY.md, section 13, before the holdout was loaded.

    py -m experiments.m14_replication_table
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments import m_common as mc
from spdcov import embed as em

PERIODS = {"first": ("", ("daily", "w70")), "holdout": ("_hold", ("hold_daily", "hold_w70"))}


def _read(period: str) -> dict:
    tag, (cd, cw) = PERIODS[period]
    base = mc.OUT
    drv = pd.read_csv(base / f"m04_remove_drivers{tag}" / "drivers.csv")
    summ = pd.read_csv(base / f"m05_regimes{tag}" / "summary_table.csv")
    m05 = json.loads((base / f"m05_regimes{tag}" / "results.json").read_text())
    m10 = json.loads((base / f"m10_drift_or_breaks{tag}" / "results.json").read_text())
    return {"drv": drv, "summ": summ, "m05": m05, "m10": m10, "daily": cd, "w70": cw}


def _phate_r2(drv, config, geometry):
    q = drv[(drv.config == config) & (drv["transform"] == "deslot_unitdet") & (drv.method == "phate2") & (drv.kernel == "knn") & (drv.geometry == geometry)]
    return float(q.r2_time_first3.iloc[0])


def _summ(summ, config, transform, col, geometry="airm"):
    q = summ[(summ.config == config) & (summ["transform"] == transform) & (summ.geometry == geometry)]
    return float(q[col].iloc[0])


def direct(config: str) -> dict:
    """Shared nearest neighbours and the content of the Euclidean partition, from the distance matrices."""
    data = mc.load(config)
    d = {g: mc.distance(data, "raw", g) for g in mc.GEOMETRIES}
    out = {"knn10_airm_euclid_raw": float(em.knn_overlap(d["airm"], d["euclid"], 10).mean()),
           "knn10_airm_logeuclid_raw": float(em.knn_overlap(d["airm"], d["logeuclid"], 10).mean())}
    x = data.matrices("deslot_unitdet")
    de = mc.distance(data, "deslot_unitdet", "euclid")
    lab = em.kmedoids(de, 2, seed=mc.SEED)[0]
    sizes = np.bincount(lab, minlength=2)
    small = int(np.argmin(sizes))
    idx = np.flatnonzero(lab == small)
    share = np.diagonal(x, axis1=-2, axis2=-1) / np.trace(x, axis1=-2, axis2=-1)[:, None]
    typical = np.median(share, axis=0)
    roots = data.series.roots
    members = []
    for i in idx[:40]:
        j = int(np.argmax(share[i]))
        members.append({"date": str(data.date[i]), "slot": int(data.series.slot[i]), "largest_asset": roots[j], "its_share_of_trace": float(share[i, j]),
                        "typical_share_of_that_asset": float(typical[j])})
    days = sorted({m["date"] for m in members})
    out["euclid_partition"] = {"sizes": sizes.tolist(), "small_cluster_points": int(len(idx)), "small_cluster_days": int(len(np.unique(data.series.day[idx]))),
                               "dates": days[:12], "members": members[:12],
                               "assets": sorted({m["largest_asset"] for m in members}),
                               "min_share_of_largest_asset": float(min(m["its_share_of_trace"] for m in members))}
    return out


def table() -> tuple[pd.DataFrame, dict]:
    rows, extra = [], {}
    cells = {}
    for period in PERIODS:
        r = _read(period)
        cd, cw = r["daily"], r["w70"]
        dd, dw = direct(cd), direct(cw)
        extra[period] = {cd: dd, cw: dw}
        s, m05, m10 = r["summ"], r["m05"], r["m10"]
        pers_w = m05[cw]["deslot_unitdet"]["airm"]["persistence"]
        kb = str(m05[cw]["deslot_unitdet"]["airm"]["k_best"])
        pers_raw_w = m05[cw]["raw"]["airm"]["persistence"][str(m05[cw]["raw"]["airm"]["k_best"])]
        ga = {c: m05[c]["deslot_unitdet"]["geometry_agreement"]["2"] for c in (cd, cw)}
        c = {
            "phate_r2_airm": (_phate_r2(r["drv"], cd, "airm"), _phate_r2(r["drv"], cw, "airm")),
            "phate_r2_euclid": (_phate_r2(r["drv"], cd, "euclid"), _phate_r2(r["drv"], cw, "euclid")),
            "raw_p_null": (_summ(s, cd, "raw", "p_tm"), _summ(s, cw, "raw", "p_tm")),
            "raw_k": (_summ(s, cd, "raw", "k"), _summ(s, cw, "raw", "k")),
            "raw_w70_ari_level": _summ(s, cw, "raw", "ari_level_bins"),
            "raw_w70_eta2_level": _summ(s, cw, "raw", "eta2_level"),
            "raw_w70_p_days": pers_raw_w["days"]["stay"]["p"],
            "raw_w70_stay": (pers_raw_w["days"]["stay"]["obs"], pers_raw_w["days"]["stay"]["null_mean"]),
            "shape_p_null": (_summ(s, cd, "deslot_unitdet", "p_tm"), _summ(s, cw, "deslot_unitdet", "p_tm")),
            "shape_k": (_summ(s, cd, "deslot_unitdet", "k"), _summ(s, cw, "deslot_unitdet", "k")),
            "shape_stay": (_summ(s, cd, "deslot_unitdet", "stay"), _summ(s, cw, "deslot_unitdet", "stay")),
            "shape_stay_null": (_summ(s, cd, "deslot_unitdet", "stay_null"), _summ(s, cw, "deslot_unitdet", "stay_null")),
            "shape_p_all": (_summ(s, cd, "deslot_unitdet", "p_all"), _summ(s, cw, "deslot_unitdet", "p_all")),
            "shape_w70_days": (pers_w[kb]["days"]["stay"]["null_mean"], pers_w[kb]["days"]["stay"]["p"]),
            "shape_eta2_level": (_summ(s, cd, "deslot_unitdet", "eta2_level"), _summ(s, cw, "deslot_unitdet", "eta2_level")),
            "shape_eta2_time": (_summ(s, cd, "deslot_unitdet", "eta2_time"), _summ(s, cw, "deslot_unitdet", "eta2_time")),
            "drift_p": (m10[cd]["drift_world"]["p_obs_larger"], m10[cw]["drift_world"]["p_obs_larger"]),
            "step_minus_poly": (m10[cd]["step_minus_poly_m123"], m10[cw]["step_minus_poly_m123"]),
            "r2_step3": (m10[cd]["r2_step"][2], m10[cw]["r2_step"][2]),
            "r2_poly3": (m10[cd]["r2_poly"][2], m10[cw]["r2_poly"][2]),
            "breaks3": (m10[cd]["break_dates"][2], m10[cw]["break_dates"][2]),
            "inside_p": (m10[cd]["inside_epochs"]["p"], m10[cw]["inside_epochs"]["p"]),
            "inside_stay_k2": tuple((m10[q]["inside_epochs"]["persistence"]["2"]["all"]["stay"], m10[q]["inside_epochs"]["persistence"]["2"]["all"]["null"],
                                     m10[q]["inside_epochs"]["persistence"]["2"]["all"]["p"]) for q in (cd, cw)),
            "ari_airm_logeuclid": (ga[cd]["ari_airm_logeuclid"], ga[cw]["ari_airm_logeuclid"]),
            "ari_airm_euclid": (ga[cd]["ari_airm_euclid"], ga[cw]["ari_airm_euclid"]),
            "knn_airm_euclid": (dd["knn10_airm_euclid_raw"], dw["knn10_airm_euclid_raw"]),
            "knn_airm_logeuclid": (dd["knn10_airm_logeuclid_raw"], dw["knn10_airm_logeuclid_raw"]),
            "euclid_partition": (dd["euclid_partition"], dw["euclid_partition"]),
        }
        cells[period] = c

    def f2(v):
        return " / ".join(f"{q:.2f}" for q in v)

    def f3(v):
        return " / ".join(f"{q:.3f}" for q in v)

    def part(v):
        return " | ".join(f"sizes {p['sizes']}: {p['small_cluster_days']} day(s) {', '.join(p['dates'][:4])}{' ...' if len(p['dates']) > 4 else ''} "
                          f"({', '.join(p['assets'])}; largest asset holds {p['min_share_of_largest_asset']:.0%}+ of the trace)" for p in v)

    h = cells["holdout"]
    ep = h["euclid_partition"]
    spec = [
        ("path ordered by date: R2 of 2-D PHATE on a cubic in time, shape, AIRM (daily / w70)", lambda c: f2(c["phate_r2_airm"]) + "; Euclidean " + f2(c["phate_r2_euclid"]),
         ">= 0.60 in both and above the Euclidean value", min(h["phate_r2_airm"]) >= 0.60 and all(a > e for a, e in zip(h["phate_r2_airm"], h["phate_r2_euclid"]))),
        ("raw clusters against the heavy-tailed unimodal null, p", lambda c: f3(c["raw_p_null"]) + f" (k = {int(c['raw_k'][0])} / {int(c['raw_k'][1])})",
         "p > 0.05 in both", min(h["raw_p_null"]) > 0.05),
        ("raw w70 clusters are level: ARI with level bins; level share; whole-day shuffle p", lambda c: f"{c['raw_w70_ari_level']:.2f}; {c['raw_w70_eta2_level']:.2f}; "
         f"{c['raw_w70_p_days']:.3f} (stay {c['raw_w70_stay'][0]:.3f} against {c['raw_w70_stay'][1]:.3f})",
         "ARI >= 0.5, level share >= 0.4, p > 0.05", h["raw_w70_ari_level"] >= 0.5 and h["raw_w70_eta2_level"] >= 0.4 and h["raw_w70_p_days"] > 0.05),
        ("shape clusters against the unimodal null, p", lambda c: f3(c["shape_p_null"]) + f" (k = {int(c['shape_k'][0])} / {int(c['shape_k'][1])})", "p <= 0.05 in both", max(h["shape_p_null"]) <= 0.05),
        ("shape clusters persistent: stay (shuffled), p; w70 whole-day shuffle (p)", lambda c: f"{f2(c['shape_stay'])} ({f2(c['shape_stay_null'])}), p {f3(c['shape_p_all'])}; "
         f"{c['shape_w70_days'][0]:.2f} (p {c['shape_w70_days'][1]:.3f})", "stay >= 0.85, p = 0.002; w70 whole-day p <= 0.01",
         min(h["shape_stay"]) >= 0.85 and max(h["shape_p_all"]) <= 0.0021 and h["shape_w70_days"][1] <= 0.01),
        ("shape clusters: share explained by level; by time", lambda c: f2(c["shape_eta2_level"]) + "; " + f2(c["shape_eta2_time"]), "level <= 0.10; time >= 0.50",
         max(h["shape_eta2_level"]) <= 0.10 and min(h["shape_eta2_time"]) >= 0.50),
        ("smooth drift rejected in favour of breaks: p at 1, 2, 3 breaks", lambda c: " / ".join("(" + ", ".join(f"{q:.3f}" for q in v) + ")" for v in c["drift_p"]),
         "p <= 0.05 at two or three breaks in both", all(min(v[1], v[2]) <= 0.05 for v in h["drift_p"])),
        ("no cluster structure inside the epochs: p for k = 2..6", lambda c: " / ".join("(" + ", ".join(f"{q:.2f}" for q in v) + ")" for v in c["inside_p"]),
         "p > 0.05 for every k in both", all(min(v) > 0.05 for v in h["inside_p"])),
        ("AIRM and log-Euclidean partitions agree (shape, k = 2), ARI", lambda c: f2(c["ari_airm_logeuclid"]), "ARI >= 0.90", min(h["ari_airm_logeuclid"]) >= 0.90),
        ("the Euclidean partition differs (shape, k = 2), ARI with AIRM", lambda c: f2(c["ari_airm_euclid"]), "ARI <= 0.20", max(h["ari_airm_euclid"]) <= 0.20),
        ("shared 10 nearest neighbours, AIRM and Euclidean, raw", lambda c: f2(c["knn_airm_euclid"]), "0.20-0.45 / 0.10-0.30",
         0.20 <= h["knn_airm_euclid"][0] <= 0.45 and 0.10 <= h["knn_airm_euclid"][1] <= 0.30),
        ("shared 10 nearest neighbours, AIRM and log-Euclidean, raw", lambda c: f2(c["knn_airm_logeuclid"]), ">= 0.75", min(h["knn_airm_logeuclid"]) >= 0.75),
        ("what the Euclidean partition of the shape matrices isolates", lambda c: part(c["euclid_partition"]), "at most three days, each dominated by one asset",
         all(p["small_cluster_days"] <= 3 and p["min_share_of_largest_asset"] > 0.5 for p in ep)),
    ]
    for name, fmt, rule, ok in spec:
        rows.append({"conclusion": name, "first period (daily / w70)": fmt(cells["first"]), "holdout (hold_daily / hold_w70)": fmt(cells["holdout"]),
                     "holds if (written in advance)": rule, "holds": "yes" if ok else "no"})
    extra["cells"] = cells
    return pd.DataFrame(rows), extra


def main() -> None:
    out = mc.out_dir("m14_replication")
    tab, extra = table()
    tab.to_csv(out / "replication_table.csv", index=False)
    (out / "replication_table.md").write_text("| " + " | ".join(tab.columns) + " |\n|" + "---|" * len(tab.columns) + "\n" +
                                              "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in tab.to_numpy()) + "\n")
    mc.save_json(out / "results.json", extra)
    pd.set_option("display.width", 300, "display.max_colwidth", 120)
    print(tab.to_string())
    print("holds:", int((tab.holds == "yes").sum()), "of", len(tab))


if __name__ == "__main__":
    main()
