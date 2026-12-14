"""Figure for the forecasts through the latent space, from the tables written by a03_forecast.

One row per configuration, one panel per loss (Frobenius, Stein / QLIKE, squared AIRM distance):
mean test loss of each model divided by that of the Euclidean EWMA of the raw matrices. Bars are
the mean over seeds, the whisker is the sd over seeds (network models only).

    py -m experiments.a05_figures --configs daily w70 w70+slot

Also writes a05_encoder_dm.csv: Diebold-Mariano tests between the three encoders inside the best
recipe (ridge HAR on the codes + EWMA of residuals + level correction), from the saved seed-0
forecasts in results/forecasts, for every configuration in a03_scores.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "a_autoencoder"
MODELS = [
    ("persistence", "persistence", "gray"),
    ("ewma_euclid", "EWMA of raw matrices", "black"),
    ("ewma_euclid_ds", "EWMA of deseasonalised matrices", "dimgray"),
    ("full_ewma_dec", "EWMA in the chart (all 171 coordinates)", "tab:olive"),
    ("full_ewma_decb", "  + level correction", "tab:olive"),
    ("full_ar_decb", "ridge HAR in the chart + level correction", "tab:olive"),
    ("tpca8_pers_dec", "tangent PCA 8: denoised last matrix", "tab:green"),
    ("tpca8_ewma_dec", "tangent PCA 8: EWMA of scores, decoded", "tab:green"),
    ("tpca8_ar_res", "tangent PCA 8: HAR of scores + residual EWMA", "tab:green"),
    ("tpca8_ar_resb", "  + level correction", "tab:green"),
    ("ae8_pers_dec", "autoencoder 8: denoised last matrix", "tab:blue"),
    ("ae8_ewma_dec", "autoencoder 8: EWMA of codes, decoded", "tab:blue"),
    ("ae8_ar_res", "autoencoder 8: HAR of codes + residual EWMA", "tab:blue"),
    ("ae8_ar_resb", "  + level correction", "tab:blue"),
    ("grae8_pers_dec", "GRAE 2+6: denoised last matrix", "tab:orange"),
    ("grae8_ewma_dec", "GRAE 2+6: EWMA of codes, decoded", "tab:orange"),
    ("grae8_ar_res", "GRAE 2+6: HAR of codes + residual EWMA", "tab:orange"),
    ("grae8_ar_resb", "  + level correction", "tab:orange"),
    ("grae8_ewma_tr", "GRAE 2+6: decoded step transported to last matrix", "tab:red"),
]
LOSSES = [("frobenius", "Frobenius"), ("qlike", "Stein / QLIKE"), ("airm", "squared AIRM distance")]


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["daily", "w70", "w70+slot"])
    args = ap.parse_args()
    s = pd.read_csv(OUT / "a03_scores.csv")
    fig, axes = plt.subplots(len(args.configs), len(LOSSES), figsize=(4.4 * len(LOSSES) + 2.5, 4.6 * len(args.configs)), squeeze=False)
    for i, c in enumerate(args.configs):
        q = s[s.config == c].set_index("model")
        rows = [(m, lab, col) for m, lab, col in MODELS if m in q.index][::-1]
        for j, (key, lab) in enumerate(LOSSES):
            ax = axes[i, j]
            base = q.loc["ewma_euclid", key]
            vals = [q.loc[m, key] / base for m, _, _ in rows]
            sds = [0.0 if pd.isna(q.loc[m, key + "_sd_seeds"]) else q.loc[m, key + "_sd_seeds"] / base for m, _, _ in rows]
            ax.barh(range(len(rows)), vals, xerr=sds, color=[col for _, _, col in rows], alpha=0.8, height=0.7, error_kw=dict(lw=1, capsize=2))
            ax.axvline(1.0, color="black", lw=0.8)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([lab_ for _, lab_, _ in rows] if j == 0 else [], fontsize=7)
            ax.set_xlim(min(0.5, min(vals) - 0.05), min(max(vals) + 0.05, 2.6))
            ax.set_xlabel(f"{lab} loss / loss of the EWMA of raw matrices", fontsize=8)
            ax.set_title(f"{c}: {lab}", fontsize=9)
            ax.grid(axis="x", alpha=0.3)
    fig.suptitle("One-step forecasts on the test indices of all standard folds (below 1 = better than the Euclidean EWMA)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "a05_forecast_losses.png", dpi=150)
    print("saved", OUT / "a05_forecast_losses.png")
    encoder_tests(sorted(s.config.unique()))


def encoder_tests(configs) -> None:
    import numpy as np
    from spdcov.data import forecast_path, standard_folds, standard_series
    from spdcov.evaluate import diebold_mariano, score, test_index

    rows = []
    for c in configs:
        tag, by_slot = (c[:-5], True) if c.endswith("+slot") else (c, False)
        series = standard_series(tag)
        idx = test_index(standard_folds(series))
        names = {e: ("ae_slot_" if by_slot else "ae_") + f"{e}_ar_resb" for e in ("tpca8", "ae8", "grae8")}
        if not all(forecast_path(tag, n).exists() for n in names.values()):
            continue
        per = score({n: np.load(forecast_path(tag, n))["F"] for n in names.values()}, series, idx)["per_obs"]
        for a, b in (("ae8", "tpca8"), ("grae8", "tpca8"), ("grae8", "ae8")):
            for m in ("frobenius", "qlike", "airm"):
                dm = diebold_mariano(per[names[a]][m], per[names[b]][m])
                rows.append(dict(config=c, recipe="ar_resb", model=a, against=b, loss=m, mean_a=float(per[names[a]][m].mean()),
                                 mean_b=float(per[names[b]][m].mean()), mean_diff=dm["mean_diff"], stat=dm["stat"], p=dm["p"], n=dm["n"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "a05_encoder_dm.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df.round(4).to_string(index=False))
    against_other_agents(configs)


OTHERS = ("ewma", "ewma_slotm", "har_slotm_q", "riem_har_bc_dt", "le_har_bc_dl", "riem_ewma_bc_dt")


def against_other_agents(configs) -> None:
    """The best saved forecasts of this folder against the strongest of the other forecasts stored in
    results/forecasts (read only; whichever of OTHERS exist), same test index, Diebold-Mariano tests."""
    import numpy as np
    from spdcov.data import forecast_path, standard_folds, standard_series
    from spdcov.evaluate import diebold_mariano, score, test_index

    rows = []
    for tag in sorted({c[:-5] if c.endswith("+slot") else c for c in configs}):
        series = standard_series(tag)
        idx = test_index(standard_folds(series))
        mine = [n for n in ("ae_slot_tpca8_ar_resb", "ae_slot_ae8_ar_resb", "ae_slot_grae8_ar_resb", "ae_tpca8_ar_resb") if forecast_path(tag, n).exists()]
        theirs = [n for n in OTHERS if forecast_path(tag, n).exists()]
        if not mine or not theirs:
            continue
        per = score({n: np.load(forecast_path(tag, n))["F"] for n in mine + theirs}, series, idx)["per_obs"]
        for a in mine:
            for b in theirs:
                for m in ("frobenius", "qlike", "airm"):
                    dm = diebold_mariano(per[a][m], per[b][m])
                    rows.append(dict(config=tag, model=a, against=b, loss=m, mean_a=float(per[a][m].mean()), mean_b=float(per[b][m].mean()),
                                     ratio=float(per[a][m].mean() / per[b][m].mean()), stat=dm["stat"], p=dm["p"], n=dm["n"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "a05_vs_other_agents.csv", index=False)
    if len(df):
        with pd.option_context("display.width", 200, "display.max_rows", 400):
            print(df[df.loss != "frobenius"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
