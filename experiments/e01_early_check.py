"""Early check from the proposal: are the realized covariance matrices usable as points of SPD(n),
and do affine-invariant distances differ from Euclidean ones?

For each window length and return horizon: number of matrices, conditioning, correlation between
the Euclidean, log-Euclidean and affine-invariant pairwise distances, and how close consecutive
matrices are compared with matrices at the same time of day on other days and with random pairs.

    OMP_NUM_THREADS=1 python -m experiments.e01_early_check
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from spdcov import airm
from spdcov.rcov import realized_cov, to_corr

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [(15, 1), (30, 1), (57, 1), (95, 1), (95, 5), (285, 1), (285, 5)]  # (window minutes, return minutes)
MAX_POINTS = 3000


def summarize(ret: np.ndarray, window: int, step: int, rng: np.random.Generator) -> dict:
    c = realized_cov(ret, window, step)
    days, k, n, _ = c.shape
    x = c.reshape(-1, n, n)
    eig = np.linalg.eigvalsh(x)
    out = {"window_min": window, "return_min": step, "returns_per_window": window // step, "matrices": len(x),
           "windows_per_day": k, "share_spd": float((eig[:, 0] > 1e-14 * eig[:, -1]).mean()),
           "median_condition": float(np.median(eig[:, -1] / np.maximum(eig[:, 0], 1e-300)))}
    if out["share_spd"] < 1.0:
        return out

    idx = np.sort(rng.choice(len(x), min(len(x), MAX_POINTS), replace=False))
    xs = x[idx]
    iu = np.triu_indices(len(xs), 1)
    d_air = airm.pairwise_dist(xs, n_jobs=-1)[iu]
    d_le = airm.log_euclid_dist(xs)[iu]
    flat = xs.reshape(len(xs), -1)
    d_euc = np.sqrt(np.maximum((flat ** 2).sum(1)[:, None] + (flat ** 2).sum(1)[None] - 2 * flat @ flat.T, 0))[iu]
    cs = to_corr(xs)
    d_air_corr = airm.pairwise_dist(cs, n_jobs=-1)[iu]
    cflat = cs.reshape(len(cs), -1)
    d_euc_corr = np.sqrt(np.maximum((cflat ** 2).sum(1)[:, None] + (cflat ** 2).sum(1)[None] - 2 * cflat @ cflat.T, 0))[iu]
    sub = rng.choice(len(d_air), min(len(d_air), 500_000), replace=False)
    out.update({
        "pearson_airm_euclid": float(np.corrcoef(d_air, d_euc)[0, 1]),
        "spearman_airm_euclid": float(spearmanr(d_air[sub], d_euc[sub])[0]),
        "pearson_airm_logeuclid": float(np.corrcoef(d_air, d_le)[0, 1]),
        "spearman_airm_logeuclid": float(spearmanr(d_air[sub], d_le[sub])[0]),
        "median_ratio_logeuclid_over_airm": float(np.median(d_le / d_air)),
        "corr_matrices_pearson_airm_euclid": float(np.corrcoef(d_air_corr, d_euc_corr)[0, 1]),
        "corr_matrices_spearman_airm_euclid": float(spearmanr(d_air_corr[sub], d_euc_corr[sub])[0]),
        "median_airm_random_pair": float(np.median(d_air)),
    })
    # consecutive windows inside a day, next day at the same time, and the first window after the last
    if k > 1:
        out["median_airm_next_window"] = float(np.median(airm.dist(c[:, :-1], c[:, 1:])))
    out["median_airm_next_day_same_time"] = float(np.median(airm.dist(c[:-1], c[1:])))
    return out


def main() -> None:
    z = np.load(ROOT / "data" / "panel" / "bars_1m.npz")
    ret = z["ret"]
    rng = np.random.default_rng(0)
    print(f"panel: {ret.shape[0]} days x {ret.shape[1]} minutes x {ret.shape[2]} assets, {z['dates'][0]} to {z['dates'][-1]}")
    rows = []
    for window, step in CONFIGS:
        row = summarize(ret, window, step, rng)
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = ROOT / "results" / "e01_early_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"panel": {"days": int(ret.shape[0]), "minutes": int(ret.shape[1]), "assets": [str(r) for r in z["roots"]],
                                         "first": str(z["dates"][0]), "last": str(z["dates"][-1])}, "configs": rows}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
