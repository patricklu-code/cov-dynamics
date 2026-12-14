"""Write the tick-based covariance series for the rest of the project to data/cov/<name>.npz.

    python -m experiments.t04_series

Reads the matrices stored by experiments.t03_estimators. For every estimator in SERIES, every window length and
both panels it writes `<estimator>_w<window>_<panel>` (panel n18 or six) in the layout of spdcov.data.CovSeries
(load with spdcov.rk.load_cov_series(name)).

Regularisation. A matrix "needs regularisation" when its correlation matrix has a condition number above 1e3 (or
a zero variance). The series is shrunk toward its diagonal, (1 - a) C + a diag(C), with one weight a for the
whole series: the smallest a in {0, .01, .02, .05, .1, .2} for which every matrix is below 1e3. An asset whose
price did not change inside a window has zero variance, which shrinking cannot repair; its variance is set to the
smallest positive variance of that asset in the series (covariances stay zero) and the matrix is counted.

Aliases for the standard configurations of the brief, built from the recommended estimator (`main_for(window)`:
mid-quotes at 30 seconds for windows of 70 minutes and more, at 15 seconds for shorter windows) with exactly
the shrinkage of the bar configuration, so that the two are comparable (the manifest shows the conditioning):
    tick_daily (n18, 280, 0), tick_half (n18, 140, 0), tick_w70 (n18, 70, 0.05), tick_six35 (six, 35, 0.05)
and tick_w35 (n18, 35), tick_w15 (n18, 15), tick_six15 (six, 15) with the needed shrinkage.

The manifest results/t_ticks/cov_series.csv lists every file; cov_series_regularised.json lists the windows
(date, slot) that needed regularisation in each series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments import t_common as tc
from experiments.t03_estimators import EST_DIR
from spdcov import rk
from spdcov.data import SIX
from spdcov.rcov import shrink_to_diagonal

SERIES = ["cal_mid_10s", "cal_mid_15s", "cal_mid_30s", "cal_mid_60s", "rt_rk", "rt_rk_x2"]


def main_for(window: int) -> str:
    """The recommended estimator for a window length (evidence in results/t_ticks/SUMMARY.md)."""
    return "cal_mid_30s" if window >= 70 else "cal_mid_15s"


DESCRIPTION = {
    "cal_mid": "mid-quotes (bbo-1s), previous tick, {s}-second returns, averaged over the {s} one-second grid offsets",
    "rt_rk": "trades at refresh times, Parzen realized kernel, bandwidth mean_i 3.5134 (omega_i^2 / IV_i)^(2/5) m^(3/5)",
    "rt_rk_x2": "trades at refresh times, Parzen realized kernel, twice the rule bandwidth",
}
STEP_MIN = {"rt_rk": 0.0, "rt_rk_x2": 0.0}
ALIASES = {"tick_daily": ("n18", 280, 0.0), "tick_half": ("n18", 140, 0.0), "tick_w70": ("n18", 70, 0.05),
           "tick_six35": ("six", 35, 0.05), "tick_w35": ("n18", 35, None), "tick_w15": ("n18", 15, None),
           "tick_six15": ("six", 15, None)}
MAX_COND = 1e3


def describe(est: str) -> tuple[str, float]:
    if est.startswith("cal_mid_"):
        s = int(est.split("_")[2][:-1])
        return DESCRIPTION["cal_mid"].format(s=s), s / 60.0
    return DESCRIPTION[est], STEP_MIN[est]


def fix_zero_variance(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Set non-positive variances to the smallest positive variance of that asset in the series."""
    v = np.diagonal(c, axis1=-2, axis2=-1)
    bad = v <= 0
    if not bad.any():
        return c, bad.any(-1)
    floor = np.where(v > 0, v, np.inf).min(axis=(0, 1))
    c = c.copy()
    i = np.arange(c.shape[-1])
    c[..., i, i] = np.where(bad, floor, v)
    return c, bad.any(-1)


def build(est: str, panel: str, window: int, shrink: float | None, name: str, dates: np.ndarray, roots: list[str]) -> dict:
    z = np.load(EST_DIR / f"{panel}_w{window}.npz")
    raw = z[est]
    if not np.isfinite(raw).all():
        raise ValueError(f"{name}: {int((~np.isfinite(raw).all((1, 2, 3))).sum())} days without data")
    c, zero = fix_zero_variance(raw)
    cond0 = rk.corr_condition(c)
    needed = rk.needed_shrink(c, MAX_COND)
    a = needed if shrink is None else shrink
    out = shrink_to_diagonal(c, a) if a else c
    cond1 = rk.corr_condition(out)
    text, step = describe(est)
    flagged = (cond0 > MAX_COND) | zero
    extra = {"estimator": est, "description": text, "panel": panel, "needed_shrink": needed, "max_cond_rule": MAX_COND,
             "matrices_needing_regularisation": int(flagged.sum()), "zero_variance_matrices": int(zero.sum()),
             "refresh_points_per_window": float(z["n_refresh"].mean()) if est.startswith("rt_") else None,
             "kernel_h_mean": float(np.nanmean(z["h_rk"])) * (2.0 if est.endswith("x2") else 1.0) if est.startswith("rt_rk") else None}
    path = rk.save_cov_series(name, out, dates, roots, window, step, a, est, extra)
    d, s = np.nonzero(flagged)
    return {"name": name, "estimator": est, "panel": panel, "n": len(roots), "window": window, "matrices": int(out.shape[0] * out.shape[1]),
            "per_day": int(out.shape[1]), "days": int(out.shape[0]), "shrink": a, "needed_shrink": needed,
            "needing_regularisation": int(flagged.sum()), "share_needing": float(flagged.mean()), "zero_variance": int(zero.sum()),
            "cond_median_raw": float(np.median(cond0[np.isfinite(cond0)])), "cond_max_raw": float(cond0.max()),
            "cond_median": float(np.median(cond1)), "cond_p99": float(np.quantile(cond1, 0.99)), "cond_max": float(cond1.max()),
            "size_mb": path.stat().st_size / 1e6, "description": text,
            "_flagged": [(str(dates[i]), int(j)) for i, j in zip(d, s)]}


def main() -> None:
    dates = np.load(tc.PANEL)["dates"]
    panels = {"n18": tc.roots_all(), "six": SIX}
    rows = []
    for est in SERIES:
        for panel, roots in panels.items():
            for w in tc.WINDOWS:
                rows.append(build(est, panel, w, None, f"{est}_w{w}_{panel}", dates, roots))
    for alias, (panel, w, shrink) in ALIASES.items():
        rows.append(build(main_for(w), panel, w, shrink, alias, dates, panels[panel]))
    flagged = {r["name"]: r.pop("_flagged") for r in rows}
    df = pd.DataFrame(rows)
    df.to_csv(tc.OUT / "cov_series.csv", index=False)
    tc.save_json("cov_series_regularised.json", {k: v for k, v in flagged.items() if v})
    # check that every file loads as a CovSeries and is positive definite
    for name in df.name:
        s = rk.load_cov_series(name)
        w = np.linalg.eigvalsh(s.cov)
        assert (w[:, 0] > 0).all() and len(s) == s.per_day * len(s.dates), name
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3g}".format):
        print(df.drop(columns=["description", "panel", "days", "needed_shrink"]).to_string(index=False))
    print(f"wrote {len(df)} series to {rk.COV}")


if __name__ == "__main__":
    main()
