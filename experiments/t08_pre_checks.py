"""Descriptive checks of the third period (the test of round three): the two bar panels and every `pre_*` and
`pre17_*` series. No forecasting model, no selection, no embedding is run here; the series are only loaded and
described (shape, positive definiteness, conditioning, extreme returns).

    python -m experiments.t08_pre_checks panels     # after pipeline.panel: results/d_pre/panels.json, extremes_*.csv
    python -m experiments.t08_pre_checks series     # after experiments.t07_holdout for pre and pre17: series.csv, ...

panels
    panels.json           per panel: weekdays with data, days kept and dropped, by year, by rule, by root, by root alone;
                          what ETH costs (days the 17-root panel keeps and the 18-root panel does not); the plan's
                          rule for the primary test set (18 roots if at least 380 days)
    extremes_<panel>.csv  the ten largest absolute one-minute returns: root, date, Chicago time, the return, the two
                          returns around it, the day's largest other move of the root, and (once the tick tables
                          exist) the mid-quote and the last-trade return of the same minute
    dropped_*.csv         copies of the builder's tables of dropped days
series
    series.csv            per name: shape, days, shrinkage, positive definite, smallest over largest eigenvalue,
                          condition number of the correlation matrix (median, 99%, max), matrices above 1,000 before
                          shrinkage, zero variances; `panel_for(name)` checked against the panel file. The holdout
                          names are listed next to them for comparison.
    noise_share.csv       split-half noise share, bars and ticks, third period against the second and the first
    bar_check.csv         one-minute returns of the trade grid against the bar panel, per root and panel
    series_checks.json    the above in one file, with what failed
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import data as sd
from spdcov import rk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "d_pre"
PANELS = {"pre": sd.PANEL_PRE, "pre17": sd.PANEL_PRE17}
BASES = ["daily", "half", "w70", "six35"]
MIN_DAYS_PRIMARY = 380   # results/CONFIRMATION_PLAN_2.md: 200 training days and at least nine test blocks
MAX_COND = 1e3


def hhmm(minute_of_day: int) -> str:
    return f"{minute_of_day // 60:02d}:{minute_of_day % 60:02d}"


def extremes(period: str, top: int = 10) -> pd.DataFrame:
    """The largest absolute one-minute returns of a panel."""
    z = np.load(PANELS[period])
    ret, dates, roots, minutes = z["ret"], z["dates"], [str(r) for r in z["roots"]], z["minutes"]
    ticks = ROOT / "data" / "ticks" / period
    grids = {k: np.load(ticks / f"grid_{k}.npy", mmap_mode="r") for k in ("quotes", "trades") if (ticks / f"grid_{k}.npy").exists()}
    order = np.argsort(-np.abs(ret), axis=None)[:top]
    rows = []
    for d, m, a in zip(*np.unravel_index(order, ret.shape)):
        r = ret[d, :, a]
        rest = np.abs(np.delete(r, m))
        row = {"panel": period, "rank": len(rows) + 1, "root": roots[a], "date": str(dates[d]), "minute_ending": hhmm(int(minutes[m])),
               "return": float(r[m]), "previous_return": float(r[m - 1]) if m > 0 else np.nan,
               "next_return": float(r[m + 1]) if m + 1 < len(r) else np.nan,
               "two_minute_return": float(r[m] + r[m + 1]) if m + 1 < len(r) else np.nan,
               "largest_other_abs_return_that_day": float(rest.max()),
               "day_volatility_over_root_median": float(np.sqrt((r ** 2).sum()) / np.median(np.sqrt((ret[:, :, a] ** 2).sum(1)))),
               "rank_of_contract": int(z["rank"][d, a]), "traded_that_minute": bool(z["traded"][d, m, a])}
        for k, g in grids.items():
            row[f"{k[:-1]}_grid_return"] = float(g[d, 60 * (m + 1), a] - g[d, 60 * m, a])
        rows.append(row)
    return pd.DataFrame(rows)


def panel_summary(period: str) -> dict:
    path = PANELS[period]
    z = np.load(path)
    dates = pd.DatetimeIndex(z["dates"])
    roots = [str(r) for r in z["roots"]]
    report = json.loads(path.with_name(path.stem + "_report.json").read_text())
    reasons = pd.read_csv(path.with_name(path.stem + "_dropped_reasons.csv"), parse_dates=["date"])
    rules = [c for c in reasons.columns if c not in ("date", "weekday", "root", "activity", "longest_gap", "roots_failing")]
    by_day = reasons.groupby("date")
    n_fail = by_day.size()
    alone = reasons[reasons.date.map(n_fail) == 1]
    # a day on which nearly every root fails is a market holiday or an early close, not a problem of one contract
    holiday = n_fail[n_fail >= 3].index
    out = {"file": str(path.relative_to(ROOT)), "roots": roots, "n_roots": len(roots), "shape_ret": list(z["ret"].shape),
           "first_day": report["first_day"], "last_day": report["last_day"], "weekdays_with_data": report["weekdays_with_data"],
           "kept": report["kept"], "dropped": report["dropped"], "first_kept": str(dates[0].date()), "last_kept": str(dates[-1].date()),
           "kept_by_year": report["kept_by_year"], "dropped_by_year": report["dropped_by_year"],
           "dropped_days_by_rule": report["dropped_days_by_rule"], "dropped_days_by_root": report["dropped_days_by_root"],
           "dropped_days_one_root_only": report["dropped_days_one_root_only"],
           "dropped_days_by_root_and_rule": report["dropped_days_by_root_and_rule"],
           "dropped_days_by_number_of_roots_failing": report["dropped_days_by_number_of_roots_failing"],
           "dropped_days_with_three_or_more_roots_failing": int(len(holiday)),
           "dropped_one_root_only_by_year": {r: {str(y): int(n) for y, n in g.date.dt.year.value_counts().sort_index().items()}
                                             for r, g in alone.groupby("root")},
           "dropped_one_root_only_by_rule": {r: {rule: int(g[rule].sum()) for rule in rules} for r, g in alone.groupby("root")},
           "per_root": report["per_root"], "command": report["command"],
           "walk_forward_test_blocks": max(0, (report["kept"] - 200) // 20), "days_after_training": max(0, report["kept"] - 200),
           "finite": bool(np.isfinite(z["ret"]).all()), "dates_increasing": bool((np.diff(z["dates"].astype(int)) > 0).all()),
           "minutes_per_day": int(z["ret"].shape[1]), "days_on_second_ranked": {r: int((z["rank"][:, i] == 1).sum()) for i, r in enumerate(roots)}}
    return out


def eth_cost(summ: dict) -> dict:
    """What ETH costs: days of the 18-root range that the 17-root panel keeps and the 18-root panel does not."""
    d18 = pd.DatetimeIndex(np.load(PANELS["pre"])["dates"])
    d17 = pd.DatetimeIndex(np.load(PANELS["pre17"])["dates"])
    in_range = d17[d17 >= pd.Timestamp(summ["pre"]["first_day"])]
    lost = in_range.difference(d18)
    extra = d18.difference(d17)
    reasons = pd.read_csv(PANELS["pre"].with_name(PANELS["pre"].stem + "_dropped_reasons.csv"), parse_dates=["date"])
    eth = reasons[(reasons.root == "ETH") & reasons.date.isin(lost)]
    rules = ["low_activity", "long_gap", "no_price", "two_contracts", "flat_window"]
    by_month = pd.Series(1, index=lost).groupby(lost.to_period("M")).sum()
    kept_month = pd.Series(1, index=d18).groupby(d18.to_period("M")).sum()
    return {"range": [summ["pre"]["first_day"], summ["pre"]["last_day"]],
            "days_kept_by_17_roots_in_the_18_root_range": int(len(in_range)), "days_kept_by_18_roots": int(len(d18)),
            "days_lost_to_eth": int(len(lost)), "days_lost_to_eth_by_year": {str(y): int(n) for y, n in pd.Series(lost.year).value_counts().sort_index().items()},
            "days_lost_to_eth_by_month": {str(k): int(v) for k, v in by_month.items()},
            "days_kept_by_18_roots_by_month": {str(k): int(v) for k, v in kept_month.items()},
            "days_lost_to_eth_by_rule": {rule: int(eth[rule].sum()) for rule in rules},
            "eth_activity_on_lost_days_median": float(eth.activity.median()) if len(eth) else None,
            "days_in_18_not_in_17": [str(d.date()) for d in extra],
            "pre17_days_before_the_18_root_range": int((d17 < pd.Timestamp(summ["pre"]["first_day"])).sum())}


def panels() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summ = {p: panel_summary(p) for p in PANELS}
    summ["eth_cost"] = eth_cost(summ)
    kept = summ["pre"]["kept"]
    summ["primary_rule"] = {"rule": f"pre_* if the 18-root panel keeps at least {MIN_DAYS_PRIMARY} days, else pre17_*",
                            "days_kept_18_roots": kept, "primary": "pre" if kept >= MIN_DAYS_PRIMARY else "pre17",
                            "secondary": "pre17" if kept >= MIN_DAYS_PRIMARY else "pre"}
    ext = []
    for p in PANELS:
        e = extremes(p)
        e.to_csv(OUT / f"extremes_{p}.csv", index=False)
        ext.append(e)
        for suffix in ("_dropped_days.csv", "_dropped_reasons.csv", "_report.json"):
            shutil.copy(PANELS[p].with_name(PANELS[p].stem + suffix), OUT / (PANELS[p].stem + suffix))
    (OUT / "panels.json").write_text(json.dumps(summ, indent=1, default=str))
    for p in PANELS:
        s = summ[p]
        print(f"{p}: {s['n_roots']} roots, {s['first_day']} to {s['last_day']}, {s['weekdays_with_data']} weekdays, {s['kept']} kept, "
              f"{s['dropped']} dropped; kept by year {s['kept_by_year']}; test blocks {s['walk_forward_test_blocks']}")
        print("  dropped days by rule:", s["dropped_days_by_rule"])
        print("  dropped days by root:", s["dropped_days_by_root"])
        print("  dropped, one root only:", {k: v for k, v in s["dropped_days_one_root_only"].items() if v})
        print("  one root only, by year:", s["dropped_one_root_only_by_year"])
        print("  days with three or more roots failing:", s["dropped_days_with_three_or_more_roots_failing"])
    print("ETH:", json.dumps(summ["eth_cost"], indent=1))
    print("primary:", summ["primary_rule"])
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format):
        print(pd.concat(ext).to_string(index=False))


def describe(name: str, expect_panel: Path | None) -> dict:
    row = {"name": name}
    try:
        s = sd.standard_series(name)
    except Exception as exc:  # reported, not repaired
        row.update({"loads": False, "error": f"{type(exc).__name__}: {exc}"})
        return row
    ev = np.linalg.eigvalsh(s.cov)
    cond = rk.corr_condition(s.cov)
    v = np.diagonal(s.cov, axis1=-2, axis2=-1)
    row.update({"loads": True, "kind": "ticks" if "tick_" in name else "bars", "matrices": int(len(s)), "n": int(s.cov.shape[1]),
                "days": int(len(s.dates)), "per_day": int(s.per_day), "window": int(s.window), "shrink": float(s.shrink),
                "first_date": str(s.dates[0]), "last_date": str(s.dates[-1]), "finite": bool(np.isfinite(s.cov).all()),
                "symmetric": bool(np.allclose(s.cov, np.swapaxes(s.cov, -1, -2), rtol=0, atol=0)),
                "positive_definite": bool((ev[:, 0] > 0).all()), "not_positive_definite": int((ev[:, 0] <= 0).sum()),
                "min_eigenvalue_over_max": float((ev[:, 0] / ev[:, -1]).min()),
                "cond_median": float(np.median(cond)), "cond_p99": float(np.quantile(cond, 0.99)), "cond_max": float(cond.max()),
                "above_1000_after_shrinkage": int((cond > MAX_COND).sum()), "zero_variance_after": int((v <= 0).any(-1).sum()),
                "layout_ok": bool(len(s) == s.per_day * len(s.dates) and (np.diff(s.day) >= 0).all()
                                  and np.array_equal(s.slot, np.tile(np.arange(s.per_day), len(s.dates)))),
                "roots": " ".join(s.roots)})
    panel = sd.panel_for(name)
    row["panel_days"], row["panel_roots"] = int(len(panel.dates)), int(len(panel.roots))
    row["dates_equal_panel"] = bool(np.array_equal(np.asarray(s.dates).astype("datetime64[D]"), np.asarray(panel.dates).astype("datetime64[D]")))
    row["roots_in_panel"] = bool(set(s.roots) <= set(panel.roots))
    if expect_panel is not None:
        z = np.load(expect_panel)
        row["panel_for_is_expected_file"] = bool(np.array_equal(panel.ret, z["ret"]) and np.array_equal(panel.dates, z["dates"])
                                                 and panel.roots == [str(r) for r in z["roots"]])
    if "tick_" in name:   # what the builder recorded before shrinkage
        t = rk.load_cov_series(name)
        row.update({"estimator": t.estimator, "above_1000_before_shrinkage": int(t.extra.get("matrices_needing_regularisation", -1)),
                    "zero_variance_floored": int(t.extra.get("zero_variance_matrices", -1)), "needed_shrink": float(t.extra.get("needed_shrink", np.nan))})
    else:                 # the same matrices without the shrinkage of the configuration
        cfg = sd.CONFIGS[sd.split_name(name)[1]]
        p = panel.select(cfg["roots"]) if cfg["roots"] is not None else panel
        raw = sd.cov_series(p, cfg["window"], cfg["step"], 0.0, check_spd=False).cov
        c0 = rk.corr_condition(raw)
        row.update({"estimator": "bar_1m", "above_1000_before_shrinkage": int((c0 > MAX_COND).sum()),
                    "zero_variance_floored": 0, "zero_variance_before": int((np.diagonal(raw, axis1=-2, axis2=-1) <= 0).any(-1).sum()),
                    "needed_shrink": rk.needed_shrink(raw, MAX_COND), "cond_max_before_shrinkage": float(c0.max())})
    return row


def series() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for prefix, panel in (("pre_", sd.PANEL_PRE), ("pre17_", sd.PANEL_PRE17), ("hold_", sd.PANEL_HOLD)):
        for base in BASES + sd.TICK_CONFIGS:
            rows.append(describe(prefix + base, panel))
            print({k: rows[-1].get(k) for k in ("name", "loads", "matrices", "n", "positive_definite", "cond_median", "cond_p99", "cond_max", "error")}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "series.csv", index=False)

    noise, bars, extra = [], [], {}
    for period in PANELS:
        res = ROOT / "results" / "t_ticks" / period
        ns = pd.read_csv(res / "noise_share.csv")
        ns.insert(0, "build", period)
        noise.append(ns)
        bc = pd.read_csv(res / "bar_check.csv")
        bc.insert(0, "panel", period)
        bars.append(bc)
        extra[period] = json.loads((res / "checks.json").read_text())
        for f in ("cov_series.csv", "cov_series_regularised.json", "mechanical_cases.csv", "variance_ratio.csv", "coverage.csv",
                  "coverage_by_half_year.csv", "bar_flat_windows.csv", "quote_coverage.png"):
            if (res / f).exists():
                shutil.copy(res / f, OUT / f"{period}_{f}")
    noise = pd.concat(noise, ignore_index=True)
    cols = ["build", "period", "panel", "window", "estimator", "days", "matrices", "consec_d2_s0.05", "split_d2_s0.05", "sim_factor_s0.05",
            "noise_share_sim_s0.05", "noise_share_additive_s0.05", "noise_share_half_s0.05", "consec_d2_s0", "split_d2_s0",
            "noise_share_sim_s0", "noise_share_additive_s0", "cond_median", "cond_p99", "cond_max", "share_singular", "needed_shrink"]
    noise[[c for c in cols if c in noise]].to_csv(OUT / "noise_share.csv", index=False)
    pd.concat(bars, ignore_index=True).to_csv(OUT / "bar_check.csv", index=False)

    test = df[df.name.str.startswith(("pre_", "pre17_"))]
    ok_cols = ["loads", "finite", "positive_definite", "layout_ok", "dates_equal_panel", "roots_in_panel", "panel_for_is_expected_file"]
    failed = {r["name"]: [c for c in ok_cols if not bool(r.get(c, False))] for _, r in test.iterrows()}
    failed = {k: v for k, v in failed.items() if v}
    (OUT / "series_checks.json").write_text(json.dumps({
        "names_checked": list(test.name), "all_load": bool(test.loads.all()), "failed": failed,
        "errors": {r["name"]: r["error"] for _, r in test.iterrows() if not r["loads"]},
        "tick_build_checks": extra}, indent=1, default=str))
    with pd.option_context("display.width", 280, "display.max_rows", 200, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        show = ["name", "matrices", "n", "days", "shrink", "positive_definite", "min_eigenvalue_over_max", "cond_median", "cond_p99", "cond_max",
                "above_1000_before_shrinkage", "zero_variance_floored", "needed_shrink", "dates_equal_panel", "panel_for_is_expected_file"]
        print(df[[c for c in show if c in df]].to_string(index=False))
        pick = noise[((noise.estimator == "bar_1m") | noise.estimator.str.startswith("cal_mid")) & noise.window.isin([280, 140, 70, 35, 15])]
        print(pick[[c for c in ("build", "period", "panel", "window", "estimator", "noise_share_sim_s0.05", "noise_share_additive_s0.05",
                                "noise_share_sim_s0", "noise_share_additive_s0", "consec_d2_s0.05") if c in pick]]
              .sort_values(["panel", "window", "estimator", "build", "period"], ascending=[True, False, True, True, True]).to_string(index=False))
        print(pd.concat(bars, ignore_index=True).to_string(index=False))
    print("failed checks:", failed or "none")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["panels", "series"])
    args = ap.parse_args()
    {"panels": panels, "series": series}[args.command]()


if __name__ == "__main__":
    main()
