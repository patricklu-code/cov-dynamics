"""Predictive check with no lookahead: does the regime label of the current window say anything about the next
window's covariance beyond what the current level says?

Design (spdcov.embed.regime_forecasts; standard walk-forward folds, everything fitted on the fold's training
indices, a window labelled by its nearest training medoid):
  - every model forecasts the level of the next window in the same way (AR(1) of the within-slot level);
  - the models differ only in the forecast of the shape (unit-determinant matrix in deslotted coordinates):
      none      the mean training shape                      (no information about the present)
      regime    the mean training shape that followed the current regime
      levelbin  the same with k bins of the current level instead of the regime (is 'regime' more than level?)
      rolling   the mean shape of the previous 20 days       (the recent past without any label)
  - scalar targets (next level, next average correlation, next step size, next shape step) are regressed on
    the current level, the target's own last value and the slot, with and without regime dummies.
Regime labels: k-medoids with k = 2, 3, 5 under each geometry, on the shapes ('shape') or on the raw matrices
('raw'). Nothing was tuned: k and the 20-day window were fixed before the run, and all variants are reported.

Losses: QLIKE and Frobenius (robust to the noise of the realized matrix) and the two geodesic losses (not
robust; reported for completeness). Diebold-Mariano tests on the pooled test windows.

    py -m experiments.m06_predictive
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments import m_common as mc
from spdcov import embed as em
from spdcov import evaluate as ev
from spdcov.data import standard_folds

KS = (2, 3, 5)
VARIANTS = [("airm", "shape"), ("logeuclid", "shape"), ("euclid", "shape"), ("airm", "raw"), ("euclid", "raw")]
ROLLING_DAYS = 20


def _run(config: str, geometry: str, on: str, k: int) -> dict:
    data = mc.load(config)
    s = data.series
    folds = standard_folds(s)
    out = em.regime_forecasts(s.cov, s.day, s.slot, folds, k=k, geometry=geometry, on=on, rolling_days=ROLLING_DAYS, seed=mc.SEED)
    test = out["test"]
    assert np.array_equal(np.sort(test), np.sort(ev.test_index(folds)))
    c = s.cov[test]
    losses = {m: {name: fn(f[test], c) for name, fn in ev.LOSSES.items()} for m, f in out["F"].items()}
    row = {"config": config, "geometry": geometry, "on": on, "k": k, "n_test": len(test), "n_folds": len(folds)}
    for m in losses:
        for name in ev.LOSSES:
            row[f"{name}_{m}"] = float(losses[m][name].mean())
    for a, b in (("regime", "none"), ("regime", "levelbin"), ("regime", "rolling"), ("rolling", "none"), ("levelbin", "none")):
        for name in ("qlike", "frobenius", "airm"):
            dm = ev.diebold_mariano(losses[a][name], losses[b][name])
            row[f"dm_{name}_{a}_vs_{b}_stat"] = dm["stat"]
            row[f"dm_{name}_{a}_vs_{b}_p"] = dm["p"]
            if name == "qlike":
                row[f"qlike_gain_{a}_vs_{b}_pct"] = 100 * (1 - losses[a][name].mean() / losses[b][name].mean())
    # share of test windows whose label is the most common one of its fold, and label persistence
    lab = out["label"][test]
    row["label_stay"] = float((lab[1:] == lab[:-1]).mean())
    for q, v in out["scalar"].items():
        y, base, reg = v["y"][test], v["base"][test], v["regime"][test]
        e0, e1 = (y - base) ** 2, (y - reg) ** 2
        dm = ev.diebold_mariano(e1, e0)
        row[f"{q}_r2_base"] = float(1 - e0.mean() / y.var())
        row[f"{q}_mse_gain_pct"] = float(100 * (1 - e1.mean() / e0.mean()))
        row[f"{q}_dm_p"] = dm["p"]
        row[f"{q}_dm_stat"] = dm["stat"]
    return row


def main() -> None:
    out = mc.out_dir("m06_predictive")
    plt = mc.setup_matplotlib()
    jobs = [(c, g, on, k) for c in mc.CONFIGS for g, on in VARIANTS for k in KS]
    rows = Parallel(n_jobs=mc.N_JOBS)(delayed(_run)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 320)
    show = ["config", "geometry", "on", "k", "n_test", "qlike_none", "qlike_regime", "qlike_levelbin", "qlike_rolling",
            "qlike_gain_regime_vs_none_pct", "dm_qlike_regime_vs_none_p", "dm_qlike_regime_vs_levelbin_p",
            "qlike_gain_regime_vs_rolling_pct", "dm_qlike_regime_vs_rolling_p"]
    print(df[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    show2 = ["config", "geometry", "on", "k"] + [c for c in df.columns if c.endswith("_mse_gain_pct") or c.endswith("_dm_p") and "_vs_" not in c or c.endswith("_r2_base")]
    print(df[show2].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    fro = ["config", "geometry", "on", "k", "frobenius_none", "frobenius_regime", "frobenius_levelbin", "frobenius_rolling",
           "dm_frobenius_regime_vs_none_p", "dm_frobenius_regime_vs_rolling_p", "airm_none", "airm_regime", "airm_rolling", "dm_airm_regime_vs_none_p"]
    print(df[fro].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    fig, axes = plt.subplots(1, len(mc.CONFIGS), figsize=(3.2 * len(mc.CONFIGS), 3.0), sharey=False)
    for ax, config in zip(axes, mc.CONFIGS):
        q = df[(df.config == config) & (df.k == 3)]
        labels = [f"{mc.GEO_LABEL[g][:10]}\n{on}" for g, on in zip(q.geometry, q.on)]
        pos = np.arange(len(q))
        ax.bar(pos - 0.27, q.qlike_gain_regime_vs_none_pct, 0.27, color="tab:blue", label="regime label")
        ax.bar(pos, 100 * (1 - q.qlike_levelbin / q.qlike_none), 0.27, color="tab:gray", label="level bins")
        ax.bar(pos + 0.27, 100 * (1 - q.qlike_rolling / q.qlike_none), 0.27, color="tab:orange", label="rolling 20 days")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, fontsize=5.5)
        ax.set_title(f"{config} (k = 3, {int(q.n_test.iloc[0])} test windows)")
    axes[0].set_ylabel("QLIKE reduction against the\nunconditional shape (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("Forecast of the next window's shape: what the current regime label adds (same level forecast in all models)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "qlike_gain.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
