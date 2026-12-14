"""f3e: carrying a fitted tangent-space model to a new base point instead of refitting it.

    py -m experiments.f3e_carry [config ...] [--jobs 4]

Rolling scheme: 200 training days, 20-day test blocks, the training window moves with the block (so the last block's
window shares no day with the first). The model is the filter with a gain per band of principal directions
(spdcov.riem_models2.LocalLevel "pc") in coordinates whitened at the Frechet mean M_f of the block's window, with
the time of day aligned. What is fitted: the principal directions (an orthonormal basis of the tangent space at M_f),
four gains, the scale factor. For block f >= 1:

    refit        everything fitted on the window of block f (the standard procedure)
    frozen       everything from block 0, including its base point and time-of-day alignment
    carry_pt     base point and alignment of block f; the basis, gains and scale factor of block 0, the basis moved
                 from T_{M_0} to T_{M_f} by parallel transport (in whitened coordinates B -> Q B Q', Q the rotation
                 of the geodesic from M_0 to M_f)
    carry_none   as carry_pt without moving the basis (the whitened coordinates at M_0 are read as whitened
                 coordinates at M_f)
    carry_gains  base point, alignment and basis of block f; only the gains and scale factor of block 0
    scalar       refit with one gain for all directions (no basis to carry): what the directions are worth

Outputs in results/f3_transport/e_carry/<config>/: scores.csv (blocks 1.. only), dm.csv, folds.csv (distance of the
base points, size of Q, overlap of the carried and the refitted principal subspaces, losses per block), meta.json.
Deterministic.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f3_common import out_dir, pop_jobs, write_json
from spdcov import airm
from spdcov.airm import sym
from spdcov.data import standard_series
from spdcov.evaluate import walk_forward
from spdcov.riem_holonomy import rotation
from spdcov.riem_models import Ctx, SlotTransform
from spdcov.riem_models2 import LocalLevel
from spdcov.riem_round2 import dm_table, mean_table, per_obs_losses, sanitize

CONFIGS = ("daily", "half", "w70", "six35")
VARIANTS = ("refit", "frozen", "carry_pt", "carry_none", "carry_gains", "scalar")
TOP = (1, 5, 20)


def rotate_basis(basis: np.ndarray, q: np.ndarray) -> np.ndarray:
    b = airm.unvech(basis.T)                               # (d, n, n)
    return airm.vech(sym(q @ b @ q.T)).T


def overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Share of the span of the first k columns of a inside the span of the first k columns of b."""
    return float(((a[:, :k].T @ b[:, :k]) ** 2).sum() / k)


def with_basis(p0: dict, basis: np.ndarray) -> dict:
    p = {k: v for k, v in p0.items() if k != "gain_mean"}
    p["basis"] = np.array(basis, copy=True)              # a new array: the filter cache is keyed by the basis object
    return p


def fold_task(config: str, f: int) -> dict:
    series = standard_series(config)
    folds = walk_forward(series, 200, 20, max_train_days=200)
    cov, slot = series.cov, series.slot
    ctx = Ctx(cov, slot)
    n = cov.shape[1]
    pc, sc = LocalLevel("pc", bc=True), LocalLevel("scalar", bc=True)
    tf0, tff = SlotTransform("frtw", ctx, folds[0].train), SlotTransform("frtw", ctx, folds[f].train)
    p0 = pc.fit(tf0.ctx, folds[0].train)
    pf = pc.fit(tff.ctx, folds[f].train)
    ps = sc.fit(tff.ctx, folds[f].train)
    m0, mf = airm.frechet_mean(cov[folds[0].train]), airm.frechet_mean(cov[folds[f].train])
    q = rotation(m0, mf)
    idx = folds[f].test
    b_pt = rotate_basis(p0["basis"], q)
    pg = with_basis(pf, pf["basis"])
    pg["par"], pg["kappa"] = p0["par"], p0["kappa"]
    F = {
        "refit": tff.inverse(pc.predict(tff.ctx, pf, idx), slot[idx]),
        "frozen": tf0.inverse(pc.predict(tf0.ctx, p0, idx), slot[idx]),
        "carry_pt": tff.inverse(pc.predict(tff.ctx, with_basis(p0, b_pt), idx), slot[idx]),
        "carry_none": tff.inverse(pc.predict(tff.ctx, with_basis(p0, p0["basis"]), idx), slot[idx]),
        "carry_gains": tff.inverse(pc.predict(tff.ctx, pg, idx), slot[idx]),
        "scalar": tff.inverse(sc.predict(tff.ctx, ps, idx), slot[idx]),
    }
    ang = np.abs(np.angle(np.linalg.eigvals(q)))
    row = {"fold": f, "first_day": str(series.dates[series.day[idx[0]]]), "dist_base_points": float(airm.dist(m0, mf)),
           "level_shift": float((np.linalg.slogdet(mf)[1] - np.linalg.slogdet(m0)[1]) / n),
           "q_minus_i_rel": float(np.linalg.norm(q - np.eye(n)) / np.sqrt(2 * n)), "max_angle_deg": float(np.degrees(ang.max())),
           "basis_change_rel": float(np.linalg.norm(b_pt - p0["basis"]) / np.linalg.norm(p0["basis"])),
           "kappa_refit": pf["kappa"], "kappa_0": p0["kappa"],
           "gains_refit": " ".join(f"{p['gain']:.3f}" for p in pf["par"]), "gains_0": " ".join(f"{p['gain']:.3f}" for p in p0["par"])}
    for k in TOP:
        row[f"overlap{k}_pt"] = overlap(pf["basis"], b_pt, k)
        row[f"overlap{k}_none"] = overlap(pf["basis"], p0["basis"], k)
    return {"row": row, "F": F, "idx": idx}


def run_config(config: str, n_jobs: int = 4) -> None:
    from joblib import Parallel, delayed
    t0 = time.time()
    series = standard_series(config)
    folds = walk_forward(series, 200, 20, max_train_days=200)
    cov = series.cov
    out = out_dir("e_carry", config)
    res = Parallel(n_jobs=n_jobs)(delayed(fold_task)(config, f) for f in range(1, len(folds)))
    idx = np.concatenate([r["idx"] for r in res])
    F = {v: np.full(cov.shape, np.nan) for v in VARIANTS}
    for r in res:
        for v in VARIANTS:
            F[v][r["idx"]] = r["F"][v]
    replaced = sanitize(F, cov, idx)
    po = per_obs_losses(F, cov, idx)
    rows = mean_table(po)
    for row in rows:
        row["replaced"] = replaced[row["model"]]
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    pairs = [("carry_pt", "carry_none"), ("carry_pt", "refit"), ("carry_none", "refit"), ("frozen", "refit"), ("carry_pt", "frozen"),
             ("carry_gains", "refit"), ("scalar", "refit"), ("carry_pt", "scalar"), ("carry_none", "scalar")]
    pd.DataFrame(dm_table(po, pairs)).to_csv(out / "dm.csv", index=False)
    fold_of = np.concatenate([np.full(len(r["idx"]), r["row"]["fold"]) for r in res])
    frows = []
    for r in res:
        row = dict(r["row"])
        for v in VARIANTS:
            row["qlike_" + v] = float(po[v]["qlike"][fold_of == row["fold"]].mean())
        frows.append(row)
    pd.DataFrame(frows).to_csv(out / "folds.csv", index=False)
    write_json(out / "meta.json", {"config": config, "T": len(series), "n": cov.shape[1], "per_day": series.per_day, "blocks": len(res),
                                   "n_test": len(idx), "scheme": "rolling 200 training days, 20-day blocks", "variants": VARIANTS,
                                   "seconds_total": round(time.time() - t0, 1)})
    sc = {r["model"]: r for r in rows}
    fr = pd.DataFrame(frows)
    print(f"{config}: {time.time() - t0:.0f}s  qlike " + ", ".join(f"{v} {sc[v]['qlike']:.4f}" for v in VARIANTS)
          + f" | dist {fr.dist_base_points.iloc[-1]:.3f} q {fr.q_minus_i_rel.iloc[-1]:.4f} overlap5 pt {fr.overlap5_pt.mean():.3f} none {fr.overlap5_none.mean():.3f}", flush=True)


def main(argv: list[str]) -> None:
    argv, n_jobs = pop_jobs(argv)
    for config in argv or CONFIGS:
        run_config(config, n_jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
