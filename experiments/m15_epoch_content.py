"""Content of the eight epochs of the four years, and the days that dominate the Euclidean picture (description
only; both added after the results of m12 and m14 were read).

The return test of m12 calls the epoch 2025-10-02 to 2026-03-05 (L3) closer to the epoch 2024-04-01 to 2024-10-31
(E4) than to its own neighbours in time. This script tabulates the market descriptors of the eight epochs (breaks
from m12_four_years/results.json) and, for the tangent vector from each later epoch's time neighbours to the
epoch itself, which descriptors L3 shares with E4. It also lists, for the four years, the holdout and the first
period, the five days farthest from the centre of the classical MDS of the Euclidean distances (level and time of
day removed) with the asset that holds the largest share of the trace. Nothing is tested here.

    py -m experiments.m15_epoch_content            # all_daily
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments import m_common as mc
from experiments import m05_regimes as m05
from spdcov import embed as em

CONFIG = mc.CONFIGS[0] if mc.CONFIGS != mc.BAR_CONFIGS else "all_daily"


def farthest_euclid_days(configs=("all_daily", "hold_daily", "v2_daily")) -> dict:
    out = {}
    for config in configs:
        data = mc.load(config)
        x = data.matrices("deslot_unitdet")
        y = em.classical_mds(mc.distance(data, "deslot_unitdet", "euclid"), 2).coords
        r2 = ((y - y.mean(0)) ** 2).sum(1)
        share = np.diagonal(x, axis1=-2, axis2=-1) / np.trace(x, axis1=-2, axis2=-1)[:, None]
        out[config] = [{"date": str(data.date[i]), "share_of_mds_variance": float(r2[i] / r2.sum()), "largest_asset": data.series.roots[int(np.argmax(share[i]))],
                        "its_share_of_trace": float(share[i].max())} for i in np.argsort(-r2)[:5]]
    return out


def main() -> None:
    src = mc.out_dir("m12_four_years")
    out = mc.out_dir("m15_epoch_content")
    res = json.loads((src / "results.json").read_text())[CONFIG]
    n_early = res["n_early"]
    seg = res["segmentation"]["per_period"]
    data = mc.load(CONFIG)
    breaks = seg["earlier"]["3"]["breaks"] + [n_early] + [n_early + b for b in seg["later"]["3"]["breaks"]]
    lab_day = em.epoch_labels(breaks, data.n_days)
    lab = lab_day[data.series.day]
    names = ["E1", "E2", "E3", "E4", "L1", "L2", "L3", "L4"]
    tab = m05.content_table(lab, 8, data)
    tab = tab.rename(columns={f"mean_{i}": n for i, n in enumerate(names)} | {f"z_{i}": f"z_{n}" for i, n in enumerate(names)})
    tab.to_csv(out / f"epoch_content_{CONFIG}.csv", float_format="%.4f")
    # descriptors on which L3 and E4 are on the same side of every other epoch's mean, by the size of the common departure
    z = tab[[f"z_{n}" for n in names]].drop(index=["calendar_time"], errors="ignore")
    others = z[[f"z_{n}" for n in names if n not in ("E4", "L3")]]
    both_high = (z[["z_E4", "z_L3"]].min(1) - others.max(1)).sort_values(ascending=False)
    both_low = (others.min(1) - z[["z_E4", "z_L3"]].max(1)).sort_values(ascending=False)
    dm = np.array(res["return_test"]["3"]["epoch_mean_distances"])
    centrality = {n: float(dm[i][np.arange(8) != i].mean()) for i, n in enumerate(names)}
    summary = {"epochs": res["return_test"]["3"]["epochs"], "mean_distance_to_the_other_epochs": centrality,
               "E4_and_L3_above_all_other_epochs": {k: float(v) for k, v in both_high[both_high > 0].items()},
               "E4_and_L3_below_all_other_epochs": {k: float(v) for k, v in both_low[both_low > 0].items()}}
    mc.save_json(out / f"summary_{CONFIG}.json", summary)
    pd.set_option("display.width", 250)
    show = ["rel_logvar_SI", "rel_logvar_GC", "rel_logvar_HG", "rel_logvar_g_metals", "corr_metals_metals", "rel_logvar_CL", "corr_energy_metals",
            "corr_energy_equity", "rel_logvar_g_fx", "rel_logvar_g_grains", "rel_logvar_g_crypto", "rel_logvar_g_equity", "avg_corr", "corr_cross_groups", "level"]
    print(tab.loc[[s for s in show if s in tab.index], names + ["eta2"]].round(2).to_string())
    print(json.dumps(mc.to_jsonable(summary["mean_distance_to_the_other_epochs"])))
    if CONFIG == "all_daily":
        far = farthest_euclid_days()
        mc.save_json(out / "euclid_mds_farthest_days.json", far)
        print(json.dumps(far, indent=1))


if __name__ == "__main__":
    main()
