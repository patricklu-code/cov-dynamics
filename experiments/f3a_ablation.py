"""f3a: does parallel transport matter inside the step autoregression?

    py -m experiments.f3a_ablation [config ...] [--jobs 8]

The step autoregression of the proposal forecasts S_t = Exp_{S_{t-1}}(sum_k a_k X[t, k]) where X[t, k] is the past
step V_s = Log_{S_s}(S_{s+1}), s = t-2-k, brought to the tangent space at S_{t-1}. Five ways to bring it there,
everything else identical (lags, ridge grid, validation block, fitting norm):

    riem_ar       parallel transport along the geodesic from S_s to S_{t-1}                         ("direct")
    riem_ar_sw    parallel transport step by step along the observed path                           ("stepwise")
    riem_ar_nt    no transport: the whitened step S_s^-1/2 V_s S_s^-1/2 is used as it is             ("none")
    riem_ar_amb   no transport: the symmetric matrix V_s itself is read as a tangent vector at S_{t-1} ("ambient")
    le_ar         the log-Euclidean chart: differences of matrix logs, added to logm(S_{t-1})

Each in four forms: hyperparameters validated (p in 1..64, ridge), fixed p = 8, fixed p = 64 (no ridge; removes the
choice of hyperparameters from the comparison), and `_bc_dx`: with the Stein scale factor and the time-of-day
alignment in whitened coordinates (round one's best form).

Outputs in results/f3_transport/a_ablation/<config>/:
    scores.csv       mean losses
    dm.csv           Diebold-Mariano tests, direct transport against each alternative (negative favours transport)
    bins.csv         the same means and tests on classes of the distance of S_{t-1} from the training Frechet mean
    rotation.csv     size of the transport rotation Q as a function of the lag, overall and by class
    divergence.csv   distance between the forecasts of two variants relative to the forecast error
    equivariance.csv forecasts for G S G' mapped back, against the forecasts for S (fixed p = 8)
    info.json, perobs.npz, meta.json
Deterministic apart from the matrix G of the equivariance check (seed 0, experiments.f1_common.transforms).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f1_common import transforms
from experiments.f3_common import BINS, CONFIGS, dist_from_train_mean, out_dir, pop_jobs, quantile_bins, write_json
from spdcov import airm
from spdcov.airm import sym
from spdcov.data import standard_folds, standard_series
from spdcov.evaluate import test_index
from spdcov.riem_models import Deseason, DiffAR, roots
from spdcov.riem_round2 import METRICS, dm_table, mean_table, per_obs_losses, run_folds, sanitize, stein_scale

LAGS = (1, 2, 4, 8, 16, 32, 64)
KINDS = {"riem_ar": ("airm", "direct"), "riem_ar_sw": ("airm", "stepwise"), "riem_ar_nt": ("airm", "none"),
         "riem_ar_amb": ("airm", "ambient"), "le_ar": ("le", "direct")}
FORMS = ("", "_p8", "_p64", "_bc_dx")
ROT_LAGS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


def make(per_day: int) -> dict:
    out = {}
    for name, (g, tr) in KINDS.items():
        out[name] = DiffAR(g, lags=LAGS, transport=tr)
        out[name + "_p8"] = DiffAR(g, lags=(8,), ridges=(0.0,), P=max(LAGS), transport=tr)
        out[name + "_p64"] = DiffAR(g, lags=(64,), ridges=(0.0,), P=max(LAGS), transport=tr)
        out[name + "_bc_dx"] = Deseason(DiffAR(g, lags=LAGS, bc=True, transport=tr), "frtw")
    return out


def make_p8(per_day: int) -> dict:
    return {name + "_p8": DiffAR(g, lags=(8,), ridges=(0.0,), transport=tr) for name, (g, tr) in KINDS.items()}


GROUPS = [[k, k + "_p8", k + "_p64"] for k in KINDS]


def rotation_rows(cov: np.ndarray, idx: np.ndarray, bins: dict, config: str) -> list[dict]:
    """Size of Q (transport from S_s to S_{t-1} in whitened coordinates) for base points `lag` windows apart."""
    n = cov.shape[-1]
    r, ir = roots(cov)
    W = airm.logm(sym(ir[:-1] @ cov[1:] @ ir[:-1]))
    rows = []
    for lag in ROT_LAGS:
        t = idx
        s = t - 1 - lag
        ok = s >= 0
        t, s = t[ok], s[ok]
        Q = ir[t - 1] @ r[s] @ airm.sqrtm(sym(ir[s] @ cov[t - 1] @ ir[s]))
        dq = np.sqrt(((Q - np.eye(n)) ** 2).sum((-1, -2)))
        ang = np.abs(np.angle(np.linalg.eigvals(Q)))
        w = W[s]
        rel = np.sqrt(((sym(Q @ w @ np.swapaxes(Q, -1, -2)) - w) ** 2).sum((-1, -2)) / (w ** 2).sum((-1, -2)))
        d = airm.dist(cov[s], cov[t - 1])
        for name, mask in [("all", np.ones(len(t), bool))] + [(k, v[ok]) for k, v in bins.items()]:
            rows.append({"config": config, "lag": lag, "class": name, "n": int(mask.sum()),
                         "q_minus_i": float(dq[mask].mean()), "q_minus_i_rel": float(dq[mask].mean() / np.sqrt(2 * n)),
                         "max_angle_deg": float(np.degrees(ang.max(-1)[mask].mean())),
                         "rms_angle_deg": float(np.degrees(np.sqrt((ang ** 2).mean(-1))[mask].mean())),
                         "step_change_rel": float(rel[mask].mean()), "dist_base_points": float(d[mask].mean())})
    return rows


def run_config(config: str, n_jobs: int = 8) -> None:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = test_index(folds)
    cov = series.cov
    out = out_dir("a_ablation", config)
    F, info = run_folds(make, cov, series.slot, folds, groups=GROUPS, n_jobs=n_jobs)
    t_run = time.time() - t0
    names = list(F)
    replaced = sanitize(F, cov, idx)              # forecasts that blew up are replaced by the last matrix and counted
    po = per_obs_losses(F, cov, idx)

    rows = mean_table(po)
    for row in rows:
        f = F[row["model"]][idx]
        row["stein_scale"] = float(stein_scale(f, cov[idx]).mean())
        row["replaced"] = replaced[row["model"]]
        row["p_folds"] = " ".join(str(d["h"].get("p")) for d in info[row["model"]])
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)

    pairs = []
    for form in FORMS:
        pairs += [("riem_ar" + form, k + form) for k in KINDS if k != "riem_ar"]
        pairs += [("riem_ar_nt" + form, "le_ar" + form), ("riem_ar_amb" + form, "le_ar" + form), ("riem_ar_sw" + form, "le_ar" + form)]
    pd.DataFrame(dm_table(po, pairs)).to_csv(out / "dm.csv", index=False)

    d = dist_from_train_mean(cov, folds)
    bins = quantile_bins(d)
    rows = []
    for bname, mask in bins.items():
        for nme in names:
            rows.append({"class": bname, "n": int(mask.sum()), "dist_lo": float(d[mask].min()), "dist_hi": float(d[mask].max()),
                         "kind": "mean", "a": nme, "b": "", **{k: float(po[nme][k][mask].mean()) for k in METRICS}})
        for r in dm_table(po, pairs, mask=mask, label=bname):
            rows.append({"class": bname, "n": int(mask.sum()), "kind": "dm", "a": r["a"], "b": r["b"], "loss": r["loss"],
                         "mean_a": r["mean_a"], "mean_b": r["mean_b"], "stat": r["stat"], "p": r["p"]})
    pd.DataFrame(rows).to_csv(out / "bins.csv", index=False)

    pd.DataFrame(rotation_rows(cov, idx, bins, config)).to_csv(out / "rotation.csv", index=False)

    rows = []
    for form in FORMS:
        ref = F["riem_ar" + form][idx]
        err = airm.dist(ref, cov[idx])
        for k in KINDS:
            if k == "riem_ar":
                continue
            dd = airm.dist(ref, F[k + form][idx])
            for bname, mask in [("all", np.ones(len(idx), bool))] + list(bins.items()):
                rows.append({"a": "riem_ar" + form, "b": k + form, "class": bname, "dist_forecasts": float(dd[mask].mean()),
                             "dist_error": float(err[mask].mean()), "rel": float(dd[mask].mean() / err[mask].mean()),
                             "rel_sq": float((dd[mask] ** 2).mean() / (err[mask] ** 2).mean())})
    pd.DataFrame(rows).to_csv(out / "divergence.csv", index=False)

    # equivariance of the fixed-p models under one generic G and under a change of units
    tf = transforms(series)
    F8, _ = run_folds(make_p8, cov, series.slot, folds, groups=[[k + "_p8"] for k in KINDS], n_jobs=n_jobs)
    sanitize(F8, cov, idx)
    rows = []
    for gname in ("random", "units"):
        g = tf[gname]
        gi = np.linalg.inv(g)
        Fg, _ = run_folds(make_p8, sym(g @ cov @ g.T), series.slot, folds, groups=[[k + "_p8"] for k in KINDS], n_jobs=n_jobs)
        sanitize(Fg, sym(g @ cov @ g.T), idx)
        for nme in F8:
            back = sym(gi @ Fg[nme][idx] @ gi.T)
            dd = airm.dist(F8[nme][idx], back)
            err = airm.dist(F8[nme][idx], cov[idx])
            rows.append({"config": config, "G": gname, "model": nme, "mean_dist": float(dd.mean()), "max_dist": float(dd.max()),
                         "rel": float(dd.mean() / err.mean())})
    pd.DataFrame(rows).to_csv(out / "equivariance.csv", index=False)

    write_json(out / "info.json", info)
    np.savez_compressed(out / "perobs.npz", names=np.array(names), idx=idx, dist=d,
                        **{k: np.stack([po[nme][k] for nme in names]) for k in METRICS})
    write_json(out / "meta.json", {"config": config, "T": len(series), "n": cov.shape[1], "per_day": series.per_day,
                                   "folds": len(folds), "n_test": len(idx), "variants": names, "lags": LAGS,
                                   "classes": [b[0] for b in BINS], "seconds_models": round(t_run, 1),
                                   "seconds_total": round(time.time() - t0, 1)})
    sc = {r["model"]: r for r in mean_table(po)}
    print(f"{config}: {time.time() - t0:.0f}s  qlike " + ", ".join(f"{k} {sc[k]['qlike']:.4f}" for k in names if k.endswith("_bc_dx") or k in KINDS), flush=True)


def main(argv: list[str]) -> None:
    argv, n_jobs = pop_jobs(argv)
    for config in argv or CONFIGS:
        run_config(config, n_jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
