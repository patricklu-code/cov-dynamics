"""f2 (models): the level/shape model, the filter, the scale factor and the parametric decay (round two, items 2-5).

    py -m experiments.f2_models [config ...] [--jobs 8]

Every variant runs on the series with the time of day removed by the equivariant alignment ("frtw") and, unless
stated, with the Stein scale factor kappa (training mean of tr(F^-1 S)/n) and Stein validation.

reference     le_ewma, riem_ewma   EWMA of logs / geodesic EWMA (one decay)
              riem_ar, le_ar       step autoregression, free coefficients, p <= 64 (validation by the model's own
                                   distance, as in round one);  *_vq: validation by Stein loss;  riem_ar_p128: p <= 128
level/shape   le_ls, riem_ls       EWMA with a separate decay for the level (log det / n)
              le_lsh, riem_lsh     level by a HAR regression of the log level, shape by an EWMA
              le_har               Stein-fitted HAR of the logs (joint model);  le_ar_tf, riem_ar_tf  separate
                                   coefficients for the trace and trace-free parts of the steps
filter        le_kf                local-level filter, one gain from the step autocovariances (no validation)
              le_kf_ls / _pc       gains for level and shape / for bands of principal directions
              le_kf_slot, le_kf_ls_slot   signal variance by slot of the target (overnight step)
              le_kf_mr, le_kf_ls_mr       mean-reverting state
scale factor  riem_ewma_k_* and riem_ar_k_*: all (training mean, the default), last (last W training days),
              shrink (kappa^lambda), online (exponentially weighted, keeps updating in the test block), logmean,
              eig (one factor per eigen-direction of the forecast)
decay         riem_ard1, riem_ard2 (one / two geometric rates), riem_ard1s, riem_ard2s (+ same-slot term),
              le_ard1, le_ard2, le_ard2s

Outputs in results/f1_riemannian/round2/<config>/: scores.csv, dm.csv, per_fold.csv, info.json, perobs.npz, meta.json.
Deterministic.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f2_common import CONFIGS, OUT_MODELS, out_dir, pop_jobs, write_json
from spdcov.data import standard_folds, standard_series
from spdcov.evaluate import test_index
from spdcov.riem_models import EWMA, Deseason, DiffAR
from spdcov.riem_models2 import DecayAR, LevelShape, LocalLevel, Rescaled, SteinHAR
from spdcov.riem_round2 import METRICS, dm_table, mean_table, per_obs_losses, run_folds, sanitize, stein_scale

LAGS = (1, 2, 4, 8, 16, 32, 64)
SCALE_GRIDS = {"all": (None,), "last": (20, 40, 80, 160), "shrink": (0.0, 0.25, 0.5, 0.75, 1.0), "online": (5, 10, 20, 40, 80),
               "logmean": (None,), "eig": (None,)}


def make(per_day: int) -> dict:
    d = lambda m: Deseason(m, "frtw")
    q = dict(bc=True, val="qlike")
    out = {
        "le_ewma": d(EWMA("le", **q)), "riem_ewma": d(EWMA("airm", **q)),
        "riem_ar": d(DiffAR("airm", lags=LAGS, bc=True)), "le_ar": d(DiffAR("le", lags=LAGS, bc=True)),
        "riem_ar_vq": d(DiffAR("airm", lags=LAGS, **q)), "le_ar_vq": d(DiffAR("le", lags=LAGS, **q)),
        "riem_ar_p128": d(DiffAR("airm", lags=LAGS + (128,), **q)),
        "le_ls": d(LevelShape("le", **q)), "riem_ls": d(LevelShape("airm", **q)),
        "le_lsh": d(LevelShape("le", level="har", **q)), "riem_lsh": d(LevelShape("airm", level="har", **q)),
        "le_har": d(SteinHAR("le", bc=True)),
        "le_ar_tf": d(DiffAR("le", lags=LAGS, struct="tf", **q)), "riem_ar_tf": d(DiffAR("airm", lags=LAGS, struct="tf", **q)),
        "le_kf": d(LocalLevel("scalar", bc=True)), "le_kf_ls": d(LocalLevel("ls", bc=True)), "le_kf_pc": d(LocalLevel("pc", bc=True)),
        "le_kf_mr": d(LocalLevel("scalar", revert=True, bc=True)), "le_kf_ls_mr": d(LocalLevel("ls", revert=True, bc=True)),
        "riem_ard1": d(DecayAR("airm", 1, **q)), "riem_ard2": d(DecayAR("airm", 2, **q)),
        "le_ard1": d(DecayAR("le", 1, **q)), "le_ard2": d(DecayAR("le", 2, **q)),
    }
    if per_day > 1:
        out.update({
            "le_kf_slot": d(LocalLevel("scalar", slot_q=True, bc=True)), "le_kf_ls_slot": d(LocalLevel("ls", slot_q=True, bc=True)),
            "riem_ard1s": d(DecayAR("airm", 1, slot_term=True, **q)), "riem_ard2s": d(DecayAR("airm", 2, slot_term=True, **q)),
            "le_ard2s": d(DecayAR("le", 2, slot_term=True, **q)),
        })
    for method, grid in SCALE_GRIDS.items():
        out[f"riem_ewma_k_{method}"] = d(Rescaled(EWMA("airm", **q), method, grid))
        if method in ("all", "last", "shrink", "online", "eig"):
            out[f"riem_ar_k_{method}"] = d(Rescaled(DiffAR("airm", lags=LAGS, **q), method, grid))
    return out


def chunks_for(names: list[str]) -> list[list[str]]:
    groups = [
        [n for n in names if n in ("riem_ar", "riem_ar_vq", "riem_ar_tf") or n.startswith("riem_ar_k_")],
        ["riem_ar_p128"],
        [n for n in names if n.startswith("riem_ard")],
        [n for n in names if n.startswith("le_kf")],
        [n for n in names if n in ("le_ls", "riem_ls", "le_lsh", "riem_lsh", "le_har")],
    ]
    return [g for g in groups if g]


def pairs_for(names: list[str]) -> list[tuple[str, str]]:
    pairs = [(n, "le_ewma") for n in names if n.startswith("le_") and n != "le_ewma"]
    pairs += [(n, "riem_ewma") for n in names if n.startswith("riem_") and n != "riem_ewma"]
    pairs += [(n, "riem_ar_vq") for n in names if n.startswith("riem_ar") and n != "riem_ar_vq"]
    pairs += [("riem_ls", "le_ls"), ("riem_lsh", "le_lsh"), ("le_lsh", "le_ls"), ("riem_lsh", "riem_ls"), ("le_kf_ls", "le_kf"), ("le_kf_pc", "le_kf"),
              ("le_kf_slot", "le_kf"), ("le_kf_ls_slot", "le_kf_ls"), ("le_kf_mr", "le_kf"), ("le_kf_ls_mr", "le_kf_ls"), ("le_kf_ls", "le_ls"),
              ("riem_ard2", "riem_ard1"), ("riem_ard1s", "riem_ard1"), ("riem_ard2s", "riem_ard2"), ("le_ard2", "le_ard1"), ("le_ard2s", "le_ard2"),
              ("riem_ard1", "le_ard1"), ("riem_ard2", "le_ard2"), ("riem_ard2", "riem_ar_vq"), ("riem_ard2", "riem_ar"), ("le_ard2", "le_ar_vq"),
              ("riem_ar_vq", "le_ar_vq"), ("riem_ar", "le_ar"), ("riem_ard2", "riem_ls"), ("riem_ard2", "le_lsh"), ("riem_ar_tf", "le_ar_tf")]
    pairs += [(f"{b}_k_{m}", f"{b}_k_all") for b in ("riem_ewma", "riem_ar") for m in SCALE_GRIDS if m != "all"]
    have = set(names)
    return [p for p in dict.fromkeys(pairs) if p[0] in have and p[1] in have]


def run_config(config: str, n_jobs: int = 8) -> None:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = test_index(folds)
    cov = series.cov
    n = cov.shape[1]
    out = out_dir("", config, OUT_MODELS)
    names = list(make(series.per_day))
    F, info = run_folds(make, cov, series.slot, folds, n_jobs=n_jobs, chunks=chunks_for(names))
    t_run = time.time() - t0
    replaced = sanitize(F, cov, idx)
    po = per_obs_losses(F, cov, idx)
    rows = mean_table(po)
    for row in rows:
        nm = row["model"]
        row["stein_scale"] = float(stein_scale(F[nm][idx], cov[idx]).mean())
        row["logdet_bias"] = float((np.linalg.slogdet(F[nm][idx])[1] - np.linalg.slogdet(cov[idx])[1]).mean() / n)
        row["kappa_mean"] = float(np.mean([d["kappa"] for d in info[nm]]))
        row["replaced"] = replaced[nm]
        row["sec"] = float(np.sum([d["sec"] for d in info[nm]]))
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(dm_table(po, pairs_for(names))).to_csv(out / "dm.csv", index=False)
    fold_of = np.concatenate([np.full(len(f.test), i) for i, f in enumerate(folds)])
    pd.DataFrame([{"model": nm, "fold": i, "first_day": str(series.dates[series.day[f.test[0]]]),
                   **{k: float(po[nm][k][fold_of == i].mean()) for k in METRICS},
                   "stein_scale": float(stein_scale(F[nm][f.test], cov[f.test]).mean()), "kappa": info[nm][i]["kappa"]}
                  for nm in names for i, f in enumerate(folds)]).to_csv(out / "per_fold.csv", index=False)
    write_json(out / "info.json", info)
    np.savez_compressed(out / "perobs.npz", names=np.array(names), idx=idx, fold=fold_of, **{k: np.stack([po[nm][k] for nm in names]) for k in METRICS})
    write_json(out / "meta.json", {"config": config, "T": len(series), "n": n, "per_day": series.per_day, "window": series.window,
                                   "folds": len(folds), "n_test": len(idx), "variants": names, "scale_grids": SCALE_GRIDS,
                                   "seconds_models": round(t_run, 1), "seconds_total": round(time.time() - t0, 1)})
    sc = sorted(((r["qlike"], r["model"]) for r in rows))
    print(f"{config}: {time.time() - t0:.0f}s  lowest qlike: " + ", ".join(f"{m} {v:.4f}" for v, m in sc[:8]), flush=True)


def main(argv: list[str]) -> None:
    argv, n_jobs = pop_jobs(argv)
    for config in argv or CONFIGS:
        run_config(config, n_jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
