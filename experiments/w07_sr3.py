"""w07: why the last contract of the 40-root universe (SR3) moves the scores: its variances and the condition numbers.

    py -m experiments.w07_sr3

Diagnostic only, written after the n = 40 scores were seen; nothing here enters a series or a forecast. For each
period (2024-26, 2022-24) and window (15, 35, 70, 280 minutes) it reads the stored tick matrices of the largest
universe before regularisation (data/wide/est/) and the regularised series of n = 40 and of n = 39, and writes

results/w_wide/sr3_variance.csv   per window: the share of windows in which the realised variance of the last
    contract is exactly zero (no mid-quote change in any sampled return of the window; set to the floor, the
    contract's smallest positive variance, by the zero-variance fix), the share below 1% and below 10% of the
    contract's own median variance, the floor over the median; and the same for the other 39 contracts (the
    largest value over them, with its root).
results/w_wide/sr3_condition.csv  per window and n in (39, 40): condition number of the covariance matrices of the
    series (largest over smallest eigenvalue) and of their correlation matrices: median, 99% and maximum; and the
    median and largest ratio of the largest to the smallest variance on the diagonal.
results/w_wide/sr3_loss_split.csv per window (15, 35, 70) and model: the mean Stein loss of the stored n = 40 forecasts
    on the test windows in which the last contract's variance is at the floor, on those just after such a window,
    and on the others.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from spdcov import wide

OUT = wide.RESULTS
WINDOWS = {15: "tick_w15", 35: "tick_w35", 70: "tick_w70", 280: "tick_daily"}


def variance_rows(period: str, window: int, roots: list[str]) -> dict:
    raw = np.load(wide.est_path(period, window))["tick"]
    d = np.diagonal(raw, axis1=-2, axis2=-1).reshape(-1, len(roots))
    pos = np.where(d > 0, d, np.nan)
    med = np.nanmedian(pos, axis=0)
    zero = (d <= 0).mean(0)
    below1 = (d < 0.01 * med).mean(0)
    below10 = (d < 0.10 * med).mean(0)
    floor = np.nanmin(pos, axis=0) / med
    last = len(roots) - 1
    rest = np.arange(last)
    row = {"period": period, "window": window, "windows": len(d), "last_root": roots[last],
           "last_zero_share": zero[last], "last_below_1pct_of_median": below1[last], "last_below_10pct_of_median": below10[last],
           "last_floor_over_median": floor[last]}
    for name, v in (("zero_share", zero), ("below_1pct_of_median", below1), ("below_10pct_of_median", below10)):
        j = rest[np.argmax(v[rest])]
        row[f"others_max_{name}"] = v[j]
        row[f"others_max_{name}_root"] = roots[j]
        row[f"others_median_{name}"] = float(np.median(v[rest]))
    return row


def condition_rows(period: str, window: int, n: int) -> dict:
    s = wide.series(wide.config_name(period, n, WINDOWS[window]))
    w = np.linalg.eigvalsh(s.cov)
    cond = w[:, -1] / w[:, 0]
    corr = wide.corr_condition(s.cov)
    d = np.diagonal(s.cov, axis1=-2, axis2=-1)
    spread = d.max(1) / d.min(1)
    return {"period": period, "window": window, "n": n, "matrices": len(s.cov), "shrink": float(s.shrink),
            "cov_cond_median": float(np.median(cond)), "cov_cond_p99": float(np.quantile(cond, 0.99)), "cov_cond_max": float(cond.max()),
            "corr_cond_median": float(np.median(corr)), "corr_cond_p99": float(np.quantile(corr, 0.99)), "corr_cond_max": float(corr.max()),
            "variance_spread_median": float(np.median(spread)), "variance_spread_max": float(spread.max())}


SPLIT_MODELS = ("base_har_arith", "base_har_geocorr", "fin_riem_ar_xs", "fin_riem_ard_xs", "ae_final_tpca", "r3_rob_slot", "r3_eig_aj")


def loss_split(period: str, window: int, n_max: int) -> list[dict]:
    """Mean Stein loss of the stored forecasts of the largest universe on three groups of test windows: the last
    contract's realised variance is at the floor in the window itself; it is not, but was in the window before; the rest."""
    from spdcov import evaluate as ev
    from spdcov.data import forecast_path, standard_folds
    name = wide.config_name(period, n_max, WINDOWS[window])
    s = wide.series(name)
    raw = np.load(wide.est_path(period, window))["tick"]
    floored = (np.diagonal(raw, axis1=-2, axis2=-1).reshape(-1, raw.shape[-1])[:, n_max - 1] <= 0)
    idx = ev.test_index(standard_folds(s))
    now, before = floored[idx], floored[idx - 1]
    groups = {"floored in the window": now, "floored in the window before only": ~now & before, "neither": ~now & ~before}
    rows = []
    for m in SPLIT_MODELS:
        path = forecast_path(name, m)
        if not path.exists():
            continue
        with np.load(path) as z:
            loss = ev.loss_qlike(z["F"][idx], s.cov[idx])
        for g, mask in groups.items():
            rows.append({"period": period, "window": window, "model": m, "group": g, "share_of_test_windows": float(mask.mean()),
                         "mean_stein": float(loss[mask].mean()) if mask.any() else np.nan,
                         "share_of_total_loss": float(loss[mask].sum() / loss.sum())})
    return rows


def main() -> None:
    roots = wide.load_universe()["order"]
    n_max = len(roots)
    sp = pd.DataFrame([r for p in ("dev", "hold") for w in (15, 35, 70) for r in loss_split(p, w, n_max)])
    sp.to_csv(OUT / "sr3_loss_split.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 300, "display.float_format", "{:.3g}".format):
        print(sp.pivot_table(index=["period", "window", "model"], columns="group", values="mean_stein", sort=False).to_string())
    v = pd.DataFrame([variance_rows(p, w, roots) for p in ("dev", "hold") for w in WINDOWS])
    c = pd.DataFrame([condition_rows(p, w, n) for p in ("dev", "hold") for w in WINDOWS for n in (n_max - 1, n_max)])
    v.to_csv(OUT / "sr3_variance.csv", index=False)
    c.to_csv(OUT / "sr3_condition.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 40, "display.float_format", "{:.3g}".format):
        print(v.to_string(index=False))
        print(c.to_string(index=False))


if __name__ == "__main__":
    main()
