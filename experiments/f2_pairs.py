"""f2 (a): matched pairs of arithmetic and log-domain smoothers, and where the difference comes from.

    py -m experiments.f2_pairs [config ...] [--jobs 8]

Everything is identical within a pair except the domain of the averages: the time of day is removed with the
equivariant alignment (every slot's Frechet mean carried to the common mean, then whitening, mode "frtw"), the scale
factor kappa is the training mean of tr(F^-1 S)/n, and every choice is made by validation Stein loss.

    euc_ewma / le_ewma / riem_ewma     EWMA of the matrices / of their logs / geodesic recursion; decay validated
    euc_har / le_har                   HAR on horizons 1, K, 5K, 22K with non-negative weights fitted by Stein loss
    euc_ls / le_ls                     EWMA with a separate decay for the scalar level (trace / log-determinant)
    euc_ewma_nk / le_ewma_nk           the EWMA pair without the scale factor
    <g>_ewma_c_<mode>                  the EWMA pair with another centre for the time-of-day alignment: ar (arithmetic
                                       slot mean, as the classical baseline ewma_slotm), arl (arithmetic mean of the
                                       shapes at the geometric mean level), art (arithmetic mean without the 5% highest
                                       levels), vol / vg (arithmetic / geometric slot means of the variances, diagonal)

Then, in the aligned coordinates (where the comparison is made):
    hybrids.csv      the eight forecasts that take level, relative eigenvalue spectrum and eigenvectors from the
                     arithmetic or the log-domain forecast, with the Shapley split of the Stein difference
    rank.csv         mean of q_i' S q_i / lambda_i by rank of the forecast eigenvalue (calibration per direction)
    spikes.csv       the Stein difference by classes of the largest recent level spike (outlier windows)
    slotcal.csv      per model and slot: Stein loss, tr(F^-1 S)/n and the mean log-level error
    tails.csv        per asset and slot: log of the arithmetic over the geometric mean of the realized variance
    rescaled.csv     Stein loss after the best scalar multiple on the test set (removes any difference in level)
Outputs in results/f2_mechanism/pairs/<config>/ (also scores.csv, dm.csv, info.json, perobs.npz). Deterministic.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f2_common import CONFIGS, out_dir, pop_jobs, write_json
from spdcov.airm import sym
from spdcov.data import standard_folds, standard_series
from spdcov.evaluate import block_bootstrap_mean_diff, loss_qlike, test_index
from spdcov.riem_models import EWMA, Deseason
from spdcov.riem_models2 import LevelShape, SteinHAR
from spdcov.riem_round2 import (METRICS, Align, Aligned, dm_table, labels_slot, hybrid_table, mean_table, per_obs_losses, rank_calibration, run_folds,
                                stein_scale)

PAIRS = [("le_ewma", "euc_ewma"), ("riem_ewma", "euc_ewma"), ("riem_ewma", "le_ewma"), ("le_har", "euc_har"), ("le_ls", "euc_ls"),
         ("le_ewma_nk", "euc_ewma_nk"), ("euc_ewma", "euc_ewma_nk"), ("le_ewma", "le_ewma_nk"), ("euc_ls", "euc_ewma"), ("le_ls", "le_ewma"),
         ("le_har", "le_ewma"), ("euc_har", "euc_ewma"), ("le_ewma", "euc_ls"), ("le_ewma", "euc_har")]
CENTRES = ("ar", "arl", "art", "vol", "vg")
SPIKE_BINS = (("0-50%", 0.0, 0.5), ("50-80%", 0.5, 0.8), ("80-95%", 0.8, 0.95), ("95-100%", 0.95, 1.0))


def make(per_day: int) -> dict:
    d = lambda m: Deseason(m, "frtw")
    extra = {}
    if per_day > 1:
        for g in ("euc", "le"):
            for mode in CENTRES:
                extra[f"{g}_ewma_c_{mode}"] = Aligned(EWMA(g, bc=True, val="qlike"), labels_slot, mode)
    return {**_main(d), **extra}


def _main(d) -> dict:
    return {
        "euc_ewma": d(EWMA("euc", bc=True, val="qlike")), "le_ewma": d(EWMA("le", bc=True, val="qlike")),
        "riem_ewma": d(EWMA("airm", bc=True, val="qlike")),
        "euc_har": d(SteinHAR("euc", bc=True)), "le_har": d(SteinHAR("le", bc=True)),
        "euc_ls": d(LevelShape("euc", bc=True, val="qlike")), "le_ls": d(LevelShape("le", bc=True, val="qlike")),
        "euc_ewma_nk": d(EWMA("euc", val="qlike")), "le_ewma_nk": d(EWMA("le", val="qlike")),
    }


def aligned(series, folds, F: dict, names) -> tuple[dict, np.ndarray]:
    """Forecasts and realized matrices on the test indices in the aligned coordinates of each fold."""
    cov, slot = series.cov, series.slot
    Z = {n: [] for n in names}
    C = []
    for f in folds:
        al = Align("frtw", cov, slot, f.train)
        a = al.a[al.pos[f.test]]
        at = np.swapaxes(a, -1, -2)
        C.append(al.z[f.test])
        for n in names:
            Z[n].append(sym(a @ F[n][f.test] @ at))
    return {n: np.concatenate(v) for n, v in Z.items()}, np.concatenate(C)


def recent_spike(series, idx: np.ndarray) -> np.ndarray:
    """For target t: the largest level (log det / n, slot mean of the earlier windows removed by a five-day median)
    among the last per_day windows before t, minus the median level of the 5 * per_day windows before t."""
    lev = np.linalg.slogdet(series.cov)[1] / series.cov.shape[1]
    k = series.per_day
    out = np.empty(len(idx))
    for i, t in enumerate(idx):
        past = lev[max(t - 5 * k, 0):t]
        out[i] = lev[max(t - max(k, 2), 0):t].max() - np.median(past)
    return out


def run_config(config: str, n_jobs: int = 8) -> None:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = test_index(folds)
    cov = series.cov
    n = cov.shape[1]
    out = out_dir("pairs", config)
    F, info = run_folds(make, cov, series.slot, folds, n_jobs=n_jobs)
    names = list(F)
    po = per_obs_losses(F, cov, idx)
    rows = mean_table(po)
    for row in rows:
        nm = row["model"]
        row["stein_scale"] = float(stein_scale(F[nm][idx], cov[idx]).mean())
        row["logdet_bias"] = float((np.linalg.slogdet(F[nm][idx])[1] - np.linalg.slogdet(cov[idx])[1]).mean() / n)
        row["kappa_mean"] = float(np.mean([d["kappa"] for d in info[nm]]))
        row["h_folds"] = " ".join("/".join(str(v) for v in d["h"].values()) for d in info[nm])
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    pairs = PAIRS + [(f"{g}_ewma", f"{g}_ewma_c_{m}") for g in ("euc", "le") for m in CENTRES] + [(f"le_ewma_c_{m}", f"euc_ewma_c_{m}") for m in CENTRES]
    pairs += [(f"{g}_ewma_c_{a}", f"{g}_ewma_c_{b}") for g in ("euc", "le") for a, b in (("arl", "ar"), ("art", "ar"), ("vg", "vol"), ("vg", "ar"))]
    dm = dm_table(po, pairs)
    for r in dm:
        if r["loss"] == "qlike":
            bb = block_bootstrap_mean_diff(po[r["a"]]["qlike"], po[r["b"]]["qlike"], block=5 * series.per_day, seed=0)
            r["rel_diff"] = r["mean_diff"] / r["mean_b"]
            r["ci_lo"], r["ci_hi"] = bb["ci95"][0] / r["mean_b"], bb["ci95"][1] / r["mean_b"]
    pd.DataFrame(dm).to_csv(out / "dm.csv", index=False)
    write_json(out / "info.json", info)
    np.savez_compressed(out / "perobs.npz", names=np.array(names), idx=idx, **{k: np.stack([po[nm][k] for nm in names]) for k in METRICS})

    # ---- where the difference is: hybrids, calibration by rank, test-optimal scale, outlier windows
    Z, C = aligned(series, folds, F, names)
    hyb, rank, resc = [], [], []
    for a, g in (("euc_ewma", "le_ewma"), ("euc_har", "le_har"), ("euc_ls", "le_ls"), ("euc_ewma", "riem_ewma")):
        h = hybrid_table(Z[a], Z[g], C, loss_qlike)
        hyb.append({"arith": a, "log": g, **{"loss_" + k: v for k, v in h["loss"].items()}, **{"shapley_" + k: v for k, v in h["shapley"].items()},
                    "total": h["total"], **{"share_" + k: v / h["total"] for k, v in h["shapley"].items()}})
    for nm in names:
        rc = rank_calibration(Z[nm], C)
        rank += [{"model": nm, "rank": i + 1, "ratio": float(v)} for i, v in enumerate(rc)]
        s = stein_scale(Z[nm], C).mean()
        resc.append({"model": nm, "qlike": float(po[nm]["qlike"].mean()), "test_scale": float(s),
                     "qlike_test_scaled": float(loss_qlike(s * Z[nm], C).mean())})
    pd.DataFrame(hyb).to_csv(out / "hybrids.csv", index=False)
    pd.DataFrame(rank).to_csv(out / "rank.csv", index=False)
    pd.DataFrame(resc).to_csv(out / "rescaled.csv", index=False)

    sl = series.slot[idx]
    ldc = np.linalg.slogdet(cov[idx])[1]
    pd.DataFrame([{"model": nm, "slot": int(j), "n": int((sl == j).sum()), "qlike": float(po[nm]["qlike"][sl == j].mean()),
                   "stein_scale": float(stein_scale(F[nm][idx][sl == j], cov[idx][sl == j]).mean()),
                   "logdet_bias": float((np.linalg.slogdet(F[nm][idx][sl == j])[1] - ldc[sl == j]).mean() / n)}
                  for nm in names for j in np.unique(sl)]).to_csv(out / "slotcal.csv", index=False)
    tr = folds[-1].train
    dg = np.einsum("tii->ti", cov[tr])
    st = series.slot[tr]
    pd.DataFrame([{"asset": series.roots[i], "slot": int(j), "log_arith_over_geo": float(np.log(dg[st == j, i].mean()) - np.log(dg[st == j, i]).mean()),
                   "log_geo": float(np.log(dg[st == j, i]).mean()), "sd_log": float(np.log(dg[st == j, i]).std())}
                  for i in range(n) for j in np.unique(st)]).to_csv(out / "tails.csv", index=False)

    sp = recent_spike(series, idx)
    rows = []
    for a, g in (("euc_ewma", "le_ewma"), ("euc_har", "le_har"), ("euc_ls", "le_ls"), ("euc_ewma", "euc_ls")):
        d = po[a]["qlike"] - po[g]["qlike"]
        for name, lo, hi in SPIKE_BINS:
            x0, x1 = np.quantile(sp, lo), np.quantile(sp, hi)
            m = (sp >= x0) & ((sp < x1) if hi < 1 else (sp <= x1))
            rows.append({"arith": a, "log": g, "class": name, "n": int(m.sum()), "spike_lo": float(x0), "spike_hi": float(x1),
                         "qlike_arith": float(po[a]["qlike"][m].mean()), "qlike_log": float(po[g]["qlike"][m].mean()),
                         "diff": float(d[m].mean()), "share_of_total": float(d[m].sum() / d.sum())})
    pd.DataFrame(rows).to_csv(out / "spikes.csv", index=False)
    write_json(out / "meta.json", {"config": config, "T": len(series), "n": n, "per_day": series.per_day, "window": series.window,
                                   "folds": len(folds), "n_test": len(idx), "variants": names, "seconds": round(time.time() - t0, 1)})
    sc = {r["model"]: r["qlike"] for r in mean_table(po)}
    print(f"{config}: {time.time() - t0:.0f}s  qlike " + ", ".join(f"{k} {v:.4f}" for k, v in sc.items()), flush=True)


def main(argv: list[str]) -> None:
    argv, n_jobs = pop_jobs(argv)
    for config in argv or CONFIGS:
        run_config(config, n_jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
