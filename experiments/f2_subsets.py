"""f2 (c): the matched pair on asset subsets: how the Stein gain depends on the number of assets and on the window.

    py -m experiments.f2_subsets [--jobs 8]

For every window length (280, 140, 70, 35 minutes; diagonal shrinkage 0, 0, 0.05, 0.05 as in the standard
configurations) and every subset (sizes 6, 9, 12, 15: eight random subsets each, seeds 1000 * size + i; all 18; the
six liquid contracts of `six35`; the 17 contracts other than copper, HG; the six liquid contracts plus HG), four forecasts on the standard folds, all with the Stein scale factor and the decay
chosen by validation Stein loss:

    euc@ar    arithmetic EWMA, time of day removed with arithmetic slot means   (the classical construction)
    euc@frt   arithmetic EWMA, time of day removed with Frechet slot means carried to the common mean
    le@ar     EWMA of logs, arithmetic slot means
    le@frt    EWMA of logs, Frechet slot means

centre effect = euc@frt against euc@ar, domain effect = le@frt against euc@frt, total = le@frt against euc@ar
(relative differences of the mean Stein loss; negative = the log-domain choice is better).

assets.csv describes each asset at each window length on the whole sample (a description, not used by any
forecast): for slot j, gap_j = log(arithmetic mean of the realized variance) - mean(log realized variance), the
amount by which the arithmetic slot mean sits above the typical value. `gap_spread` is the standard deviation of
gap_j over the slots: if it is zero the two centres remove the same time-of-day pattern. Each subset row carries
the mean over its assets of gap_spread^2 (`gap_spread2`), and regress.csv the regression across subsets of the
centre effect (difference of Stein loss per asset) on it.

Output: results/f2_mechanism/subsets/subsets.csv (one row per window and subset), summary.csv (means by window
and size, with the standard deviation across subsets), assets.csv, regress.csv.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.f2_common import out_dir, pop_jobs
from spdcov.data import SIX, cov_series, load_panel, standard_folds
from spdcov.evaluate import diebold_mariano, loss_qlike, test_index
from spdcov.riem_models import EWMA, Deseason
from spdcov.riem_round2 import Aligned, labels_slot, run_folds, stein_scale

WINDOWS = {280: 0.0, 140: 0.0, 70: 0.05, 35: 0.05}
SIZES = (6, 9, 12, 15)
N_SUB = 8


def make(per_day: int) -> dict:
    q = dict(bc=True, val="qlike")
    return {"euc@ar": Aligned(EWMA("euc", **q), labels_slot, "ar"), "euc@frt": Deseason(EWMA("euc", **q), "frtw"),
            "le@ar": Aligned(EWMA("le", **q), labels_slot, "ar"), "le@frt": Deseason(EWMA("le", **q), "frtw")}


def subsets(roots: list[str]) -> list[tuple[str, list[str]]]:
    out = [("all18", list(roots)), ("six", list(SIX)), ("no_hg17", [r for r in roots if r != "HG"]), ("six_hg", list(SIX) + ["HG"])]
    for size in SIZES:
        for i in range(N_SUB):
            rng = np.random.default_rng(1000 * size + i)
            pick = sorted(rng.choice(len(roots), size, replace=False))
            out.append((f"n{size}_{i}", [roots[j] for j in pick]))
    return out


def asset_table(panel, window: int, shrink: float) -> pd.DataFrame:
    from spdcov.rcov import realized_cov
    v = np.einsum("dkii->dki", realized_cov(panel.ret, window, 1))                # (days, slots, assets)
    rows = []
    for i, root in enumerate(panel.roots):
        x = v[:, :, i]
        ok = x > 0
        gap = np.array([np.log(x[:, j].mean()) - np.log(x[ok[:, j], j]).mean() for j in range(x.shape[1])])
        lx = np.log(np.where(ok, x, np.nan))
        kurt = np.array([pd.Series(lx[:, j]).kurt() for j in range(x.shape[1])])
        rows.append({"window": window, "root": root, "gap_mean": float(gap.mean()), "gap_min": float(gap.min()), "gap_max": float(gap.max()),
                     "gap_spread": float(gap.std()), "zero_share": float(1 - ok.mean()), "log_var_sd": float(np.nanstd(lx, 0).mean()),
                     "log_var_excess_kurtosis": float(kurt.mean()), "gap_by_slot": " ".join(f"{g:.3f}" for g in gap)})
    return pd.DataFrame(rows)


def task(window: int, shrink: float, label: str, roots: list[str]) -> dict:
    t0 = time.time()
    panel = load_panel().select(roots)
    row = {"window": window, "subset": label, "n": len(roots), "roots": " ".join(roots)}
    try:
        series = cov_series(panel, window, 1, shrink)
    except ValueError as e:
        return {**row, "error": str(e)}
    folds = standard_folds(series)
    idx = test_index(folds)
    F, info = run_folds(make, series.cov, series.slot, folds, n_jobs=1)
    c = series.cov[idx]
    loss = {k: loss_qlike(f[idx], c) for k, f in F.items()}
    for k in F:
        row[k] = float(loss[k].mean())
        row["scale_" + k] = float(stein_scale(F[k][idx], c).mean())
        row["alpha_" + k] = float(np.median([d["h"]["alpha"] for d in info[k]]))
    for name, a, b in (("centre", "euc@frt", "euc@ar"), ("domain", "le@frt", "euc@frt"), ("total", "le@frt", "euc@ar"), ("domain_ar", "le@ar", "euc@ar")):
        row[name] = row[a] / row[b] - 1
        row["t_" + name] = diebold_mariano(loss[a], loss[b])["stat"]
    row["per_day"], row["T"], row["sec"] = series.per_day, len(series), round(time.time() - t0, 1)
    return row


def main(argv: list[str]) -> None:
    from joblib import Parallel, delayed
    argv, n_jobs = pop_jobs(argv)
    out = out_dir("subsets")
    roots = load_panel().roots
    jobs = [(w, s, label, r) for w, s in WINDOWS.items() for label, r in subsets(roots)]
    rows = Parallel(n_jobs=n_jobs)(delayed(task)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    panel = load_panel()
    assets = pd.concat([asset_table(panel, w, s) for w, s in WINDOWS.items()])
    assets.to_csv(out / "assets.csv", index=False)
    g2 = {(w, r): g ** 2 for w, r, g in zip(assets.window, assets.root, assets.gap_spread)}
    df["gap_spread2"] = [np.mean([g2[(w, r)] for r in rs.split()]) for w, rs in zip(df.window, df.roots)]
    df.to_csv(out / "subsets.csv", index=False)
    reg = []
    for w, d in df[df["euc@ar"].notna()].groupby("window"):
        y = ((d["euc@frt"] - d["euc@ar"]) / d["n"]).values
        x = d["gap_spread2"].values
        if x.std() < 1e-12:                                  # one window per day: nothing to centre
            continue
        slope, icpt = np.polyfit(x, y, 1)
        reg.append({"window": w, "subsets": len(d), "corr": float(np.corrcoef(x, y)[0, 1]), "slope": float(slope), "intercept": float(icpt),
                    "corr_with_n": float(np.corrcoef(d["n"], y)[0, 1])})
    pd.DataFrame(reg).to_csv(out / "regress.csv", index=False)
    print(pd.DataFrame(reg).round(3).to_string(index=False))
    ok = df[df["euc@ar"].notna()] if "error" in df else df
    ok = ok.assign(group=np.where(ok.subset.isin(["six", "six_hg", "no_hg17"]), ok.subset, "random"), has_hg=ok.roots.str.split().apply(lambda r: "HG" in r))
    agg = ok.groupby(["window", "group", "has_hg", "n"]).agg(subsets=("subset", "count"), **{k: (k, "mean") for k in ("euc@ar", "euc@frt", "le@ar", "le@frt", "centre", "domain", "total", "domain_ar")},
                                                   centre_sd=("centre", "std"), domain_sd=("domain", "std"), total_sd=("total", "std")).reset_index()
    agg.to_csv(out / "summary.csv", index=False)
    print(agg.round(4).to_string(index=False))
    if "error" in df:
        print(df[df.error.notna()][["window", "subset", "n", "error"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
