"""f2 (combinations): the candidate designs for the final list, with the options that helped singly combined.

    py -m experiments.f2_combo [config ...] [--jobs 8]

Bases (all with the Stein scale factor): ar = step autoregression with direct transport, free coefficients, p <= 64;
ard2 = the same with a two-rate geometric decay; kf = filter with a gain per band of principal directions.
Options: x = time of day aligned by transport to the common mean (whitened); xs = the same with the dispersions of
the slots equalised; scale factor: training mean (default), ks = shrunk kappa^lambda, ko = exponentially weighted and
updated online, kw = mean of the ratios capped at a training quantile (all three chosen on the validation block).

Also the windows that dominate the training scale factor: results/.../top_rho.csv lists, for the last fold, the ten
training windows with the largest rho_t = tr(F^-1 S)/n of the unscaled `ar_x` forecast, their share of the excess
of the mean over the median, and the asset with the largest ratio S_ii / F_ii.

Outputs in results/f1_riemannian/round2_combo/<config>/: scores.csv, dm.csv, info.json, top_rho.csv, meta.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f2_common import CONFIGS, pop_jobs, write_json
from spdcov.data import ROOT, standard_folds, standard_series
from spdcov.evaluate import test_index
from spdcov.riem_models import Ctx, Deseason, DiffAR
from spdcov.riem_models2 import DecayAR, LocalLevel, Rescaled
from spdcov.riem_round2 import Aligned, dm_table, labels_slot, mean_table, per_obs_losses, run_folds, sanitize, stein_scale

OUT = ROOT / "results" / "f1_riemannian" / "round2_combo"
LAGS = (1, 2, 4, 8, 16, 32, 64)
GRIDS = {"ks": ("shrink", (0.0, 0.25, 0.5, 0.75, 1.0)), "ko": ("online", (5, 10, 20, 40, 80)), "kw": ("wins", (0.9, 0.95, 0.975, 0.99, 1.0))}


def bases() -> dict:
    return {"ar": lambda: DiffAR("airm", lags=LAGS, bc=True), "ard2": lambda: DecayAR("airm", 2, bc=True, val="qlike"),
            "kf": lambda: LocalLevel("pc", bc=True)}


def make(per_day: int) -> dict:
    out = {}
    for b, new in bases().items():
        for al, stretch in (("x", False), ("xs", True)):
            out[f"{b}_{al}"] = Aligned(new(), labels_slot, "frtw", stretch=stretch)
            for k, (method, grid) in GRIDS.items():
                if k == "kw" and (b != "ar" or stretch):
                    continue
                out[f"{b}_{al}_{k}"] = Aligned(Rescaled(new(), method, grid), labels_slot, "frtw", stretch=stretch)
    return out


def chunks_for(names):
    return [[n for n in names if n == f"{b}_{al}" or n.startswith(f"{b}_{al}_")] for b in bases() for al in ("x", "xs")]


def top_rho(series, folds) -> pd.DataFrame:
    cov, slot = series.cov, series.slot
    n = cov.shape[1]
    m = Deseason(DiffAR("airm", lags=LAGS, bc=True), "frtw")
    ctx = Ctx(cov, slot)
    train = folds[-1].train
    p = m.fit(ctx, train)
    rows = train[train >= max(LAGS) + 1]
    f = m.predict(ctx, p, rows) / p["base"]["kappa"]
    rho = np.trace(np.linalg.solve(f, cov[rows]), axis1=1, axis2=2) / n
    ratio = np.einsum("tii->ti", cov[rows]) / np.einsum("tii->ti", f)
    med, mean = float(np.median(rho)), float(rho.mean())
    order = np.argsort(rho)[::-1][:10]
    out = []
    for i in order:
        a = int(np.argmax(ratio[i]))
        out.append({"date": str(series.dates[series.day[rows[i]]]), "slot": int(slot[rows[i]]), "rho": float(rho[i]),
                    "share_of_excess": float((rho[i] - med) / ((mean - med) * len(rho))), "asset": series.roots[a], "asset_ratio": float(ratio[i, a])})
    df = pd.DataFrame(out)
    df.attrs.update(mean=mean, median=med, n=len(rho), q99=float(np.quantile(rho, 0.99)),
                    mean_without_top10=float(np.delete(rho, order).mean()), mean_capped_q99=float(np.minimum(rho, np.quantile(rho, 0.99)).mean()))
    return df


def run_config(config: str, n_jobs: int = 8) -> None:
    t0 = time.time()
    series = standard_series(config)
    folds = standard_folds(series)
    idx = test_index(folds)
    cov = series.cov
    out = OUT / config
    out.mkdir(parents=True, exist_ok=True)
    names = list(make(series.per_day))
    F, info = run_folds(make, cov, series.slot, folds, n_jobs=n_jobs, chunks=chunks_for(names))
    replaced = sanitize(F, cov, idx)
    po = per_obs_losses(F, cov, idx)
    rows = mean_table(po)
    for row in rows:
        nm = row["model"]
        row["stein_scale"] = float(stein_scale(F[nm][idx], cov[idx]).mean())
        row["replaced"] = replaced[nm]
        if "scale_par" in info[nm][0]:
            row["scale_par_folds"] = " ".join(f"{d['scale_par']:g}" for d in info[nm])
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    pairs = []
    for b in bases():
        pairs += [(f"{b}_xs", f"{b}_x")] + [(f"{b}_{al}_{k}", f"{b}_{al}") for al in ("x", "xs") for k in GRIDS if f"{b}_{al}_{k}" in F]
        pairs += [(f"{b}_xs_ko", f"{b}_x"), (f"{b}_xs_ks", f"{b}_x")]
    pairs += [("ard2_x", "ar_x"), ("kf_x", "ar_x"), ("ard2_xs_ko", "ar_xs_ko"), ("kf_xs_ko", "ar_xs_ko"), ("kf_xs_ko", "ard2_xs_ko")]
    pd.DataFrame(dm_table(po, pairs)).to_csv(out / "dm.csv", index=False)
    write_json(out / "info.json", info)
    top = top_rho(series, folds)
    top.to_csv(out / "top_rho.csv", index=False)
    write_json(out / "meta.json", {"config": config, "variants": names, "grids": {k: list(v[1]) for k, v in GRIDS.items()}, "top_rho": top.attrs,
                                   "seconds_total": round(time.time() - t0, 1)})
    sc = {r["model"]: r for r in rows}
    print(f"{config}: {time.time() - t0:.0f}s  qlike " + ", ".join(f"{k} {sc[k]['qlike']:.4f}" for k in names), flush=True)
    print(top.round(3).to_string(index=False), top.attrs, flush=True)


def main(argv: list[str]) -> None:
    argv, n_jobs = pop_jobs(argv)
    for config in argv or CONFIGS:
        run_config(config, n_jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
