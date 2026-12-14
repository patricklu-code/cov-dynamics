"""f3d: analog forecasting with transported steps (spdcov.riem_analog).

    py -m experiments.f3d_analog [config ...] [--jobs 8]

For the base point G_t (the last matrix, or a smoothed level) the k nearest earlier base points are found, the
steps taken from them are brought to the tangent space at G_t, averaged with kernel weights and applied at G_t.
The three ways of bringing a step to G_t (parallel transport; none; the log-Euclidean chart) use the same
neighbours and weights. Variants (Stein scale factor, k and the smoother weight validated on Stein loss):

    an_last_{pt,nt,le}       base = last matrix, in time-of-day aligned coordinates (frtw)
    an_ew_{pt,nt,le}         base = smoothed level (EWMA of logs, weights 0.08 / 0.18 / 0.35), aligned coordinates
    an_ew_pt_g1              as an_ew_pt with the most recent one day excluded instead of five
    an_last_{pt,nt,le}_raw   base = last matrix, no time-of-day alignment (neighbours then come from the same
    an_ew_{pt,nt,le}_raw     time of day by themselves, and base points of different slots are far apart)
    references               ew_ref (the smoother of an_ew with c = 0), le_ewma, riem_ar (step autoregression
                             with direct transport), persistence; all with the same alignment and scale factor

Outputs in results/f3_transport/d_analog/<config>/: scores.csv, dm.csv, info.json (k, weight, c, rotation size,
neighbour distance per fold), equivariance.csv (fixed k = 30, weight 0.18, exact neighbours, no alignment; G random
and a change of units), preselect.csv (effect of preselecting 300 candidates by log distance), perobs.npz, meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f1_common import transforms
from experiments.f3_common import out_dir, pop_jobs, write_json
from spdcov import airm
from spdcov.airm import sym
from spdcov.data import standard_folds, standard_series
from spdcov.evaluate import test_index
from spdcov.riem_analog import Analog
from spdcov.riem_models import EWMA, Deseason, DiffAR, Persistence
from spdcov.riem_round2 import dm_table, mean_table, per_obs_losses, run_folds, sanitize, stein_scale

CONFIGS = ("six35", "daily", "half", "w70")
MODE = {"pt": "transport", "nt": "none", "le": "le"}
ALPHAS = (0.08, 0.18, 0.35)
LAGS = (1, 2, 4, 8, 16, 32, 64)


def make(per_day: int) -> dict:
    q = dict(bc=True, val="qlike")
    d = lambda m: Deseason(m, "frtw")
    out = {}
    for tag, mode in MODE.items():
        out[f"an_last_{tag}"] = d(Analog(mode, "last", **q))
        out[f"an_ew_{tag}"] = d(Analog(mode, "ewma", alphas=ALPHAS, **q))
        out[f"an_last_{tag}_raw"] = Analog(mode, "last", **q)
        out[f"an_ew_{tag}_raw"] = Analog(mode, "ewma", alphas=ALPHAS, **q)
    out["an_ew_pt_g1"] = d(Analog("transport", "ewma", alphas=ALPHAS, gap_days=1, **q))
    out["ew_ref"] = d(EWMA("le", alphas=ALPHAS, **q))
    out["ew_ref_raw"] = EWMA("le", alphas=ALPHAS, **q)
    out["le_ewma"] = d(EWMA("le", **q))
    out["riem_ar"] = d(DiffAR("airm", lags=LAGS, bc=True))
    out["persistence"] = d(Persistence(bc=True))
    return out


GROUPS = [[f"an_last_{t}_raw" for t in MODE], [f"an_ew_{t}_raw" for t in MODE] + ["ew_ref_raw"]]
CHUNKS = [[f"an_last_{t}" for t in MODE], [f"an_ew_{t}" for t in MODE], ["an_ew_pt_g1"], ["ew_ref", "le_ewma", "persistence"], ["riem_ar"]]


def make_fixed(per_day: int) -> dict:
    out = {}
    for tag, mode in MODE.items():
        out[f"last_{tag}"] = Analog(mode, "last", ks=(30,), pre=None)
        out[f"ew_{tag}"] = Analog(mode, "ewma", ks=(30,), alphas=(0.18,), pre=None)
        out[f"last_{tag}_pre"] = Analog(mode, "last", ks=(30,), pre=300)
        out[f"ew_{tag}_pre"] = Analog(mode, "ewma", ks=(30,), alphas=(0.18,), pre=300)
    return out


FIXED_GROUPS = [[f"last_{t}" for t in MODE], [f"ew_{t}" for t in MODE], [f"last_{t}_pre" for t in MODE], [f"ew_{t}_pre" for t in MODE]]


def run_config(config: str, n_jobs: int = 8) -> None:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = test_index(folds)
    cov = series.cov
    out = out_dir("d_analog", config)
    F, info = run_folds(make, cov, series.slot, folds, groups=GROUPS, chunks=CHUNKS, n_jobs=n_jobs)
    t_run = time.time() - t0
    names = list(F)
    replaced = sanitize(F, cov, idx)
    po = per_obs_losses(F, cov, idx)
    rows = mean_table(po)
    for row in rows:
        nme = row["model"]
        row["stein_scale"] = float(stein_scale(F[nme][idx], cov[idx]).mean())
        row["replaced"] = replaced[nme]
        inf = info[nme]
        for key in ("c", "r2", "rot_rel", "dist_k", "step_norm", "analog_norm"):
            if key in inf[0]:
                row[key] = float(np.mean([d[key] for d in inf]))
        if "k" in inf[0]["h"]:
            row["k_folds"] = " ".join(str(d["h"]["k"]) for d in inf)
        if inf[0]["h"].get("alpha") is not None:
            row["alpha_folds"] = " ".join(f"{d['h']['alpha']:g}" for d in inf)
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)

    pairs = []
    for b, sfx in (("an_last", ""), ("an_ew", ""), ("an_last", "_raw"), ("an_ew", "_raw")):
        pairs += [(f"{b}_pt{sfx}", f"{b}_nt{sfx}"), (f"{b}_pt{sfx}", f"{b}_le{sfx}"), (f"{b}_nt{sfx}", f"{b}_le{sfx}")]
    pairs += [("an_ew_pt", "ew_ref"), ("an_ew_le", "ew_ref"), ("an_ew_pt", "le_ewma"), ("an_ew_pt", "riem_ar"), ("an_last_pt", "riem_ar"),
              ("an_last_pt", "persistence"), ("an_last_pt", "le_ewma"), ("an_ew_pt_g1", "an_ew_pt"), ("an_ew_pt_g1", "ew_ref"),
              ("an_ew_pt_raw", "ew_ref_raw"), ("an_ew_pt_raw", "an_ew_pt"), ("an_last_pt_raw", "an_last_pt")]
    pd.DataFrame(dm_table(po, pairs)).to_csv(out / "dm.csv", index=False)

    # equivariance and the effect of the preselection, fixed hyperparameters, no alignment
    tf = transforms(series)
    F0, _ = run_folds(make_fixed, cov, series.slot, folds, groups=FIXED_GROUPS, n_jobs=n_jobs)
    exact = [k for k in F0 if not k.endswith("_pre")]
    rows = []
    for gname in ("random", "units"):
        g = tf[gname]
        gi = np.linalg.inv(g)
        Fg, _ = run_folds(make_fixed, sym(g @ cov @ g.T), series.slot, folds, names=exact, groups=FIXED_GROUPS, n_jobs=n_jobs)
        for nme in exact:
            dd = airm.dist(F0[nme][idx], sym(gi @ Fg[nme][idx] @ gi.T))
            err = airm.dist(F0[nme][idx], cov[idx])
            rows.append({"config": config, "G": gname, "model": nme, "mean_dist": float(dd.mean()), "max_dist": float(dd.max()),
                         "rel": float(dd.mean() / err.mean())})
    pd.DataFrame(rows).to_csv(out / "equivariance.csv", index=False)
    rows = []
    for nme in exact:
        dd = airm.dist(F0[nme][idx], F0[nme + "_pre"][idx])
        err = airm.dist(F0[nme][idx], cov[idx])
        rows.append({"config": config, "model": nme, "mean_dist": float(dd.mean()), "rel": float(dd.mean() / err.mean()),
                     "share_identical": float((dd < 1e-9).mean())})
    pd.DataFrame(rows).to_csv(out / "preselect.csv", index=False)

    write_json(out / "info.json", info)
    np.savez_compressed(out / "perobs.npz", names=np.array(names), idx=idx, **{k: np.stack([po[nme][k] for nme in names]) for k in po[names[0]]})
    write_json(out / "meta.json", {"config": config, "T": len(series), "n": cov.shape[1], "per_day": series.per_day, "folds": len(folds),
                                   "n_test": len(idx), "variants": names, "ks": (10, 30, 100), "alphas": ALPHAS, "gap_days": 5,
                                   "preselected": 300, "seconds_models": round(t_run, 1), "seconds_total": round(time.time() - t0, 1)})
    sc = {r["model"]: r for r in mean_table(po)}
    print(f"{config}: {time.time() - t0:.0f}s  qlike " + ", ".join(f"{k} {sc[k]['qlike']:.4f}" for k in names), flush=True)


def main(argv: list[str]) -> None:
    argv, n_jobs = pop_jobs(argv)
    for config in argv or CONFIGS:
        run_config(config, n_jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
