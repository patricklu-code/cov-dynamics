"""Headline tables of the reconstruction experiment, from a01_summary.csv and a01_rows.csv.

    py -m experiments.a06_tables

Writes results/a_autoencoder/a06_headline.csv and a06_headline.md: for each configuration and
latent dimension the out-of-sample reconstruction error (mean squared AIRM distance, mean over
folds; sd over seeds) of tangent PCA, the autoencoder (lambda 0), the autoencoder started at
tangent PCA, GRAE (lambda 1 and 100) and the split latent, the paired difference with tangent PCA
(mean over folds, standard error over folds, number of folds won), and the measurement-noise floor
of one matrix where it is known. Also a06_by_fold.csv: the same differences fold by fold.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "a_autoencoder"
MODELS = ["tpca", "ae", "ae_airmloss", "ae_pcainit", "grae_l1", "grae_l100", "grae_split2_l1", "phate_knn"]
# noise share of the squared distance between consecutive windows for the tick series
# (results/t_ticks/SUMMARY.md: simulation-calibrated, additive); noise of one matrix = share x consecutive d2 / 2
TICK_SHARE = {"tick_w70": (0.28, 0.33), "tick_w15": (0.55, 0.66), "tick_six15": (0.43, 0.56)}


def floors(summ: pd.DataFrame) -> dict:
    out = {}
    g = ROOT / "results" / "g_geometry" / "g03_curvature" / "numbers.json"
    geo = json.loads(g.read_text()) if g.exists() else {}
    a4 = OUT / "a04_noise_floor.json"
    gauss = json.loads(a4.read_text()) if a4.exists() else {}
    for c in summ.config.unique():
        name = c[:-5] if c.endswith("+slot") else c
        row = {}
        if name in geo:
            row["noise_split_half"] = geo[name]["dispersion"]["noise_variance_per_matrix"]
        if name in gauss:
            row["noise_gaussian"] = gauss[name]["gaussian_sampling_noise_airm2"]
        if name in TICK_SHARE:
            q = summ[(summ.config == name) & (summ.model == "mean")]
            if len(q) and "consec_d2_train" in q and np.isfinite(q.consec_d2_train.iloc[0]):
                lo, hi = (s * float(q.consec_d2_train.iloc[0]) / 2 for s in TICK_SHARE[name])
                row["noise_tick_low"], row["noise_tick_high"] = lo, hi
        out[c] = row
    return out


def main() -> None:
    s = pd.read_csv(OUT / "a01_summary.csv")
    rows = pd.read_csv(OUT / "a01_rows.csv")
    fl = floors(s)
    order = [c for c in ("daily", "half", "half+slot", "w70", "w70+slot", "six35", "six35+slot", "tick_w70", "tick_w70+slot",
                         "tick_w15", "tick_w15+slot", "tick_six15", "tick_six15+slot") if c in set(s.config)]
    order += [c for c in sorted(s.config.unique()) if c not in order]
    table, lines = [], []
    for c in order:
        base = s[(s.config == c) & (s.model == "mean")]
        mean_only = float(base.airm2.iloc[0])
        n_train = rows[(rows.config == c)].groupby("fold").n_train.first()
        folds = sorted(int(f) for f in n_train.index)
        f = fl.get(c, {})
        floor_txt = ", ".join(f"{k.replace('noise_', '').replace('_', ' ')} {v:.2f}" for k, v in f.items()) or "not estimated"
        lines += [f"\n**{c}**: folds {folds}, {int(n_train.min())} to {int(n_train.max())} training matrices; Frechet mean only {mean_only:.2f}; "
                  f"measurement noise of one matrix: {floor_txt}.\n",
                  "| d | model | test error | sd over seeds | minus tangent PCA | se over folds | folds better | Spearman | kNN overlap |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for d in (2, 3, 8):
            for m in MODELS:
                q = s[(s.config == c) & (s.model == m) & (s.d == d)]
                if q.empty:
                    continue
                r = q.iloc[0]
                rec = dict(config=c, d=d, model=m, airm2=r.airm2, sd_seeds=r.get("airm2_sd_seeds"), minus_tpca=r.airm2_minus_tpca,
                           se_folds=r.airm2_minus_tpca_se_folds, folds_better=int(r.folds_better_than_tpca_airm2), n_folds=int(r.n_folds),
                           dist_spearman=r.dist_spearman, knn_overlap=r.knn_overlap, trust=r.trust, mean_only=mean_only, **f)
                table.append(rec)
                sd = "" if pd.isna(rec["sd_seeds"]) else f"{rec['sd_seeds']:.2f}"
                diff = "" if m == "tpca" else f"{r.airm2_minus_tpca:+.2f}"
                se = "" if m == "tpca" or pd.isna(r.airm2_minus_tpca_se_folds) else f"{r.airm2_minus_tpca_se_folds:.2f}"
                won = "" if m == "tpca" else f"{rec['folds_better']}/{rec['n_folds']}"
                lines.append(f"| {d} | {m} | {r.airm2:.2f} | {sd} | {diff} | {se} | {won} | {r.dist_spearman:.3f} | {r.knn_overlap:.3f} |")
    pd.DataFrame(table).to_csv(OUT / "a06_headline.csv", index=False)
    (OUT / "a06_headline.md").write_text("\n".join(lines) + "\n")
    # fold by fold (seed-averaged) differences with tangent PCA
    pf = rows[rows.model.isin(MODELS)].groupby(["config", "model", "d", "fold"]).airm2.mean().reset_index()
    pf = pf.merge(pf[pf.model == "tpca"].drop(columns="model"), on=["config", "d", "fold"], suffixes=("", "_tpca"))
    pf["minus_tpca"] = pf.airm2 - pf.airm2_tpca
    pf.to_csv(OUT / "a06_by_fold.csv", index=False)
    print("\n".join(lines))
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        q = pf[pf.model.isin(["ae", "ae_pcainit", "grae_l1"])].pivot_table(index=["config", "d", "model"], columns="fold", values="minus_tpca")
        print(q.round(2).to_string())


if __name__ == "__main__":
    main()
