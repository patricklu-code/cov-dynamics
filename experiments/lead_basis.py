"""Check: does a forecaster's accuracy depend on the basis in which the assets are written?

A change of basis of the assets (units, portfolios) is a congruence S -> A S A'. Stein loss and the affine-invariant
distance do not change under it, so the loss of a forecaster in two bases can be compared directly. A forecaster
built from Log, Exp and parallel transport returns the same forecasts in every basis; one built in a flat chart
does not. This script measures how much the flat ones move.

    py -m experiments.lead_basis daily half w70 six35 [--jobs 12]

Bases (A applied to the return vector):
    returns   the identity (the basis of every other experiment)
    dollar    diagonal: approximate notional value of one contract (profit and loss per contract)
    spreads   one anchor per asset group, every other asset as its spread against the anchor (unimodular)
    white     A = M^-1/2, M the Frechet mean of the first 200 days (the tangent chart at the mean)
    num_<k>   change of numeraire from the dollar to asset k: r_i - r_k for i != k, and -r_k for the dollar itself
    k<c>s<i>  random: A = U diag(c^u) V', u uniform on [-1/2, 1/2], U and V random rotations, seed i
"""
import json
import sys
from pathlib import Path

import numpy as np

from spdcov import airm, evaluate as ev
from spdcov.data import standard_folds, standard_series
from spdcov.riem_run import all_variants, run_models

OUT = Path(__file__).resolve().parents[1] / "results" / "lead_checks" / "basis"

NOTIONAL = {"BTC": 475e3, "ETH": 150e3, "6E": 137e3, "6J": 83e3, "6B": 81e3, "6A": 65e3, "6C": 72e3, "CL": 68e3, "NG": 35e3,
            "GC": 330e3, "SI": 190e3, "HG": 115e3, "ZC": 22e3, "ZS": 52e3, "ZW": 27e3, "ES": 310e3, "NQ": 450e3, "RTY": 112e3}
ANCHOR = {"ETH": "BTC", "6J": "6E", "6B": "6E", "6A": "6E", "6C": "6E", "NG": "CL", "SI": "GC", "HG": "GC", "ZS": "ZC",
          "ZW": "ZC", "NQ": "ES", "RTY": "ES"}

# transport-built (same forecast in every basis), flat chart, and the classical arithmetic smoother
MODELS = ["riem_ar", "le_ar", "riem_ar_vq", "le_ar_vq", "riem_ewma_vq", "le_ewma_vq", "euc_ewma_vq",
          "riem_ar_bc_dt", "riem_ar_bc_ds", "le_ar_bc_dl", "le_ar_bc_ds",
          "riem_ewma_bc_dt", "riem_ewma_bc_ds", "le_ewma_bc_dl", "le_ewma_bc_ds", "le_har_bc_dl"]


def bases(series) -> dict:
    roots = list(series.roots)
    n = len(roots)
    out = {"returns": np.eye(n)}
    d = np.array([NOTIONAL[r] for r in roots])
    out["dollar"] = np.diag(d / np.exp(np.log(d).mean()))
    a = np.eye(n)
    for i, r in enumerate(roots):
        if r in ANCHOR and ANCHOR[r] in roots:
            a[i, roots.index(ANCHOR[r])] = -1.0
    out["spreads"] = a
    first = np.flatnonzero(series.day < 200)
    out["white"] = airm.invsqrtm(airm.frechet_mean(series.cov[first]))
    for k in ("6E", "6J", "GC", "BTC", "ES"):       # change of numeraire: every return measured against asset k
        if k in roots:
            a = np.eye(n)
            a[:, roots.index(k)] -= 1.0
            a[roots.index(k), roots.index(k)] = -1.0
            out[f"num_{k}"] = a
    for c in (10, 100, 1000):
        for seed in (0, 1):
            rng = np.random.default_rng(1000 * c + seed)
            u = np.linalg.qr(rng.standard_normal((n, n)))[0]
            v = np.linalg.qr(rng.standard_normal((n, n)))[0]
            e = rng.uniform(-0.5, 0.5, n)
            out[f"k{c}s{seed}"] = u @ np.diag(float(c) ** (e - e.mean())) @ v.T
    return out


def run(cfg: str, n_jobs: int, only=None, tag: str = "") -> dict:
    s = standard_series(cfg)
    folds = standard_folds(s)
    idx = ev.test_index(folds)
    names = [m for m in MODELS if m in all_variants(s.per_day)]
    res = {"config": cfg, "models": names, "bases": {}}
    ref_loss, ref_f = {}, {}
    for bname, a in bases(s).items():
        if only and bname != "returns" and not any(bname.startswith(o) for o in only):
            continue
        cov = airm.sym(a @ s.cov @ a.T)
        try:
            F, _ = run_models(cov, s.slot, folds, names=names, n_jobs=n_jobs)
        except Exception as e:                      # numerical failure in an ill-conditioned basis
            res["bases"][bname] = {"cond_A": float(np.linalg.cond(a)), "failed": repr(e)[:200]}
            print(cfg, bname, "failed:", repr(e)[:120], flush=True)
            continue
        ai = np.linalg.inv(a)
        row = {"cond_A": float(np.linalg.cond(a)), "median_cond_S": float(np.median(np.linalg.cond(cov[idx])))}
        for m in names:
            f = F[m][idx]
            ok = np.isfinite(f).all() and np.linalg.eigvalsh(airm.sym(f))[:, 0].min() > 0
            if not ok:
                row[m] = {"qlike": None}
                continue
            lo = ev.LOSSES["qlike"](f, cov[idx])
            back = airm.sym(ai @ f @ ai.T)      # the forecast written in the return basis
            if bname == "returns":
                ref_loss[m], ref_f[m] = lo, back
                row[m] = {"qlike": float(lo.mean())}
                continue
            dm = ev.diebold_mariano(lo, ref_loss[m])
            t = [v for k, v in dm.items() if k in ("stat", "t", "statistic")]
            move = airm.dist(back, ref_f[m])    # distance between the two forecasts of the same window
            err = airm.dist(ref_f[m], s.cov[idx])
            row[m] = {"qlike": float(lo.mean()), "rel": float(lo.mean() / ref_loss[m].mean() - 1), "dm_t": float(t[0]) if t else None,
                      "forecast_move": float(np.sqrt((move ** 2).mean() / (err ** 2).mean()))}
        res["bases"][bname] = row
        print(cfg, bname, "cond(A) %.1f" % row["cond_A"], " ".join(
            f"{m}:{row[m]['qlike']:.3f}" + (f"({100 * row[m]['rel']:+.1f}%)" if "rel" in row[m] else "") if row[m]["qlike"] is not None else f"{m}:fail"
            for m in names), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{cfg}{tag}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    argv = sys.argv[1:]
    jobs = 12
    if "--jobs" in argv:
        i = argv.index("--jobs")
        jobs = int(argv[i + 1])
        del argv[i:i + 2]
    only, tag = None, ""
    if "--only" in argv:
        i = argv.index("--only")
        only = argv[i + 1].split(",")
        tag = "_" + argv[i + 1].replace(",", "_")
        del argv[i:i + 2]
    for cfg in argv:
        run(cfg, jobs, only, tag)
