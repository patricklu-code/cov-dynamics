"""w02: the wide panel, the mid-quote tables, the matrices and the series of one period, with the checks.

    py -m experiments.w02_build --period dev  [--jobs 8] [--steps panel quotes grid est series checks]
    py -m experiments.w02_build --period hold

`dev` (2024-11-01 to 2026-11-01) must be built first: it fixes the shrinkage of every series (data/wide/shrink.json)
by the procedure of the existing tick series; `hold` and `pre` read those constants and choose nothing.

Shrinkage procedure (results/t_ticks/SUMMARY.md, experiments/t04_series.py): tick_daily 0 and tick_half 0 and
tick_w70 0.05 (the constants of the bar configurations); tick_w35 and tick_w15 the smallest weight in
{0, .01, .02, .05, .1, .2} that brings the correlation condition number of every matrix of the series to 1,000 or
less. The rule is applied to each series (each n) of 2024-26. Bar-based: daily 0, half 0, w70 0.05.

Outputs in results/w_wide/: panel_<period>.json, dropped_days_<period>.csv, quotes_<period>.csv, series_<period>.csv,
regularised_<period>.json, checks_<period>.json, noise_<period>.csv, timing_<period>.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from spdcov import airm, wide
from spdcov.rcov import shrink_to_diagonal

OUT = wide.RESULTS
TICK_WINDOWS = (280, 70, 35, 15)
BASES = ("tick_daily", "tick_w70", "tick_w35", "tick_w15", "daily")
STEPS = ("panel", "quotes", "grid", "est", "series", "checks")


def step_panel(period: str, jobs: int) -> dict:
    uni = wide.load_universe()
    res = wide.build_panel(period, uni["order"], jobs)
    a = res["arrays"]
    res["dropped"].to_csv(OUT / f"dropped_days_{period}.csv", index_label="date")
    ok = res["ok"]
    info = {"period": period, "dates": list(wide.PERIODS[period]), "roots": uni["order"], "weekdays_with_data": int(len(res["weekdays"])),
            "days_kept": int(len(a["dates"])), "first_day": str(a["dates"][0]), "last_day": str(a["dates"][-1]),
            "days_kept_by_size": {str(n): int(ok[uni["order"][:n]].all(axis=1).sum()) for n in uni["sizes"]},
            "failing_days_by_root": {r: int((~ok[r]).sum()) for r in uni["order"]},
            "days_only_added_roots_fail": int((ok[wide.ORIGINAL].all(axis=1) & ~ok.all(axis=1)).sum()),
            "share_minutes_traded": {r: float(a["traded"][..., i].mean()) for i, r in enumerate(uni["order"])},
            "share_zero_returns": {r: float((a["ret"][..., i] == 0).mean()) for i, r in enumerate(uni["order"])},
            "vol_annual": {r: float(np.sqrt((a["ret"][..., i] ** 2).sum(1).mean() * 252)) for i, r in enumerate(uni["order"])},
            "days_on_v1": {r: int((a["rank"][:, i] == 1).sum()) for i, r in enumerate(uni["order"])}}
    (OUT / f"panel_{period}.json").write_text(json.dumps(info, indent=1))
    print(f"panel {period}: {info['weekdays_with_data']} weekdays, {info['days_kept']} kept ({info['first_day']} to {info['last_day']}), "
          f"{len(uni['order'])} roots; by size {info['days_kept_by_size']}", flush=True)
    return info


def step_quotes(period: str, jobs: int) -> None:
    from joblib import Parallel, delayed
    roots = wide.panel_info(period)["roots"]
    size = {r: sum(f["path"].stat().st_size for f in wide.quote_files(r, period)) for r in roots}
    order = sorted(roots, key=size.get, reverse=True)
    print(f"quotes {period}: {sum(size.values()) / 1e9:.1f} GB of raw bbo-1s files for {len(roots)} roots", flush=True)
    t0 = time.time()
    out = Parallel(n_jobs=min(jobs, 8))(delayed(wide.extract_root)(r, period) for r in order)
    lines = [x for o in out for x in o]
    bad = [x for x in lines if "FAILED" in x or "incomplete" in x or "MISSING" in x]
    print(f"extract: {len(lines)} files in {time.time() - t0:.0f} s; {len(bad)} failed, incomplete or missing", flush=True)
    for x in bad:
        print("  " + x)
    t0 = time.time()
    res = Parallel(n_jobs=min(jobs, 8))(delayed(wide.consolidate_root)(r, period) for r in roots)
    stats = pd.concat([r["stats"] for r in res], ignore_index=True)
    stats.to_csv(wide.quotes_dir(period) / "stats.csv", index=False)
    rows = []
    for r in res:
        s = r["stats"]
        tot = max(int(s["rows"].sum()), 1)
        rows.append({"root": r["root"], "days": len(s), "days_with_quotes": int((s["kept"] > 0).sum()), "rows_read": int(s["rows"].sum()),
                     "share_dropped": float((s["no_quote"].sum() + s["crossed"].sum() + s["stale"].sum() + s["wide"].sum()) / tot),
                     "share_crossed": float(s["crossed"].sum() / tot), "share_stale": float(s["stale"].sum() / tot), "share_wide": float(s["wide"].sum() / tot),
                     "missing_parts": " ".join(r["missing"])})
    pd.DataFrame(rows).to_csv(OUT / f"quotes_{period}.csv", index=False)
    if bad or any(r["missing"] for r in res):
        raise SystemExit("quote files failed or are missing; see above")
    print(f"consolidate: {time.time() - t0:.0f} s", flush=True)


def step_grid(period: str, jobs: int) -> None:
    t0 = time.time()
    g = wide.build_grid(period, jobs)
    nan_days = {r: int(np.isnan(g["grid"][:, 0, i]).sum()) for i, r in enumerate(g["roots"])}
    late = {r: {"days_first_quote_after_start": int((g["first_valid_s"][:, i] > 0).sum()), "max_seconds": int(g["first_valid_s"][:, i].max())}
            for i, r in enumerate(g["roots"])}
    q = pd.read_csv(OUT / f"quotes_{period}.csv")
    q["fresh_share_median"] = np.median(g["fresh"], axis=0)
    q["fresh_share_min"] = g["fresh"].min(axis=0)
    q["days_without_valid_quote"] = [nan_days[r] for r in q.root]
    q["days_first_quote_after_start"] = [late[r]["days_first_quote_after_start"] for r in q.root]
    q["latest_first_quote_s"] = [late[r]["max_seconds"] for r in q.root]
    q.to_csv(OUT / f"quotes_{period}.csv", index=False)
    print(f"grid {period}: {g['grid'].shape}, NaN share {np.isnan(g['grid']).mean():.6f}, {time.time() - t0:.0f} s", flush=True)
    if any(nan_days.values()):
        raise SystemExit(f"days without a valid quote: { {r: v for r, v in nan_days.items() if v} }")


def step_est(period: str) -> None:
    grid = np.load(wide.grid_path(period), mmap_mode="r")
    for w in TICK_WINDOWS:
        t0 = time.time()
        wide.build_estimates(period, w, grid)
        print(f"matrices {period} window {w}: {time.time() - t0:.0f} s", flush=True)


def step_series(period: str) -> pd.DataFrame:
    uni = wide.load_universe()
    fixed = json.loads(wide.shrink_path().read_text()) if wide.shrink_path().exists() else {}
    if period != "dev" and not fixed:
        raise SystemExit("build the dev period first: it fixes the shrinkage")
    rows = []
    for base in BASES:
        const = {**wide.TICK_BASES, **wide.BAR_BASES}[base][1]
        for n in uni["sizes"]:
            key = f"n{n}_{base}"
            if period == "dev":
                row = wide.build_series(period, n, base, const, uni)
                fixed[key] = row["shrink"]
                row["shrink_rule"] = "constant of the bar configuration" if const is not None else "data rule on 2024-26"
            else:
                row = wide.build_series(period, n, base, fixed[key], uni)
                row["shrink_rule"] = "fixed on 2024-26"
            rows.append(row)
            print(f"  {row['name']}: {row['days']} days x {row['per_day']}, shrink {row['shrink']} (needed here {row['needed_shrink']}), "
                  f"cond {row['cond_median']:.0f} / {row['cond_p99']:.0f} / {row['cond_max']:.0f}, zero variances {row['zero_variance_matrices']}, "
                  f"positive definite {row['positive_definite']}", flush=True)
    if period == "dev":
        wide.shrink_path().write_text(json.dumps(fixed, indent=1))
        (OUT / "shrink.json").write_text(json.dumps(fixed, indent=1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"series_{period}.csv", index=False)
    return df


# ---------------------------------------------------------------- checks

def d2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared affine-invariant distance, NaN where either matrix is not usable (as in t03_estimators)."""
    ok = (wide.corr_condition(a) < 1e8) & (wide.corr_condition(b) < 1e8)
    out = np.full(a.shape[:-2], np.nan)
    if ok.any():
        out[ok] = airm.dist(a[ok], b[ok]) ** 2
    return out


def noise_share(c: np.ndarray, a: np.ndarray, b: np.ndarray, s: float) -> dict:
    """Split-half noise share of the squared distance between consecutive windows (t03_estimators.metrics):
    additive = 1 - (cross - split) / consecutive, with `cross` the distance between half-sample estimates of
    consecutive windows. c, a, b: (days, k, n, n) before regularisation; s the shrinkage used for all three."""
    days, k = c.shape[:2]
    sh = (lambda x: shrink_to_diagonal(x, s)) if s else (lambda x: x)
    cs, ha, hb = sh(c), sh(a), sh(b)
    if k > 1:
        d = np.repeat(np.arange(days), k - 1)
        j = np.tile(np.arange(k - 1), days)
        i0, i1 = (d, j), (d, j + 1)
    else:
        d = np.arange(days - 1)
        z = np.zeros(days - 1, int)
        i0, i1 = (d, z), (d + 1, z)
    con = d2(cs[i0], cs[i1])
    split = d2(ha, hb)
    cross = 0.25 * (d2(ha[i0], hb[i1]) + d2(hb[i0], ha[i1]) + d2(ha[i0], ha[i1]) + d2(hb[i0], hb[i1]))
    out = {"shrink_used": s, "consec_d2": float(np.nanmean(con)), "consec_d_median": float(np.sqrt(np.nanmedian(con))),
           "split_d2": float(np.nanmean(split)), "cross_half_d2": float(np.nanmean(cross)), "split_used": float(np.isfinite(split).mean())}
    out["noise_share_additive"] = 1.0 - (out["cross_half_d2"] - out["split_d2"]) / out["consec_d2"]
    out["noise_share_half"] = out["split_d2"] / out["cross_half_d2"]
    return out


def compare_existing(period: str, base: str) -> dict:
    """The n = 18 wide series against the existing series of the same construction, on the common days."""
    from spdcov import data as sd
    name = wide.config_name(period, 18, base)
    old_name = {"dev": "", "hold": "hold_", "pre": "pre_"}[period] + base
    if not base.startswith("tick_"):
        old_name = {"dev": "v2_", "hold": "hold_", "pre": "pre_"}[period] + base
    new = wide.series(name)
    try:
        old = sd.standard_series(old_name)
    except Exception as e:  # noqa: BLE001
        return {"series": name, "existing": old_name, "status": f"existing series not available: {type(e).__name__}"}
    common = np.intersect1d(new.dates, old.dates)
    k = new.per_day
    rows = lambda s: (np.searchsorted(s.dates, common)[:, None] * k + np.arange(k)[None]).ravel()  # noqa: E731
    a, b = new.cov[rows(new)], old.cov[rows(old)]
    rel = np.abs(a - b).max((1, 2)) / np.abs(b).max((1, 2))
    return {"series": name, "existing": old_name, "status": "ok", "roots_equal": list(new.roots) == list(old.roots),
            "days_new": int(len(new.dates)), "days_existing": int(len(old.dates)), "common_days": int(len(common)),
            "shrink_new": float(new.shrink), "shrink_existing": float(old.shrink), "matrices_compared": int(len(a)),
            "max_relative_difference": float(rel.max()), "matrices_differing_above_1e-9": int((rel > 1e-9).sum()),
            "median_relative_difference": float(np.median(rel))}


def step_checks(period: str) -> None:
    uni = wide.load_universe()
    checks = {"period": period, "against_existing": [compare_existing(period, b) for b in BASES]}
    for c in checks["against_existing"]:
        print("  ", c, flush=True)
    rows = []
    for w in TICK_WINDOWS:
        z = np.load(wide.est_path(period, w))
        base = {280: "tick_daily", 70: "tick_w70", 35: "tick_w35", 15: "tick_w15"}[w]
        for n in uni["sizes"]:
            s_series = float(wide.series(wide.config_name(period, n, base)).shrink)
            for s in sorted({0.05, s_series}):
                if s == 0.0 and w < 280:
                    continue
                t0 = time.time()
                r = noise_share(z["tick"][:, :, :n, :n], z["tick_a"][:, :, :n, :n], z["tick_b"][:, :, :n, :n], s)
                rows.append({"period": period, "source": "mid-quotes", "window": w, "n": n, "series_shrink": s_series, **r})
                print(f"  noise {period} window {w} n {n} shrink {s}: additive {r['noise_share_additive']:.3f}, split/cross {r['noise_share_half']:.3f}, "
                      f"consecutive {r['consec_d2']:.2f}, halves usable {r['split_used']:.3f} ({time.time() - t0:.0f} s)", flush=True)
            if w == 280:
                r = noise_share(z["bar"][:, :, :n, :n], z["bar_a"][:, :, :n, :n], z["bar_b"][:, :, :n, :n], 0.05)
                rows.append({"period": period, "source": "one-minute bars", "window": w, "n": n, "series_shrink": 0.0, **r})
    pd.DataFrame(rows).to_csv(OUT / f"noise_{period}.csv", index=False)
    # zero variances and windows above 1,000 by root and date, for the largest universe
    flagged = {}
    dates = np.load(wide.panel_path(period))["dates"]
    for w in TICK_WINDOWS:
        z = np.load(wide.est_path(period, w))
        v = np.diagonal(z["tick"], axis1=-2, axis2=-1)
        d, k, a = np.nonzero(v <= 0)
        flagged[f"w{w}"] = {"zero_variance_by_root": pd.Series([uni["order"][i] for i in a]).value_counts().to_dict() if len(a) else {},
                            "zero_variance_windows": [(str(dates[i]), int(j), uni["order"][q]) for i, j, q in zip(d, k, a)][:400]}
    checks["zero_variances"] = flagged
    (OUT / f"checks_{period}.json").write_text(json.dumps(checks, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", required=True, choices=list(wide.PERIODS))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    timing_path = OUT / f"timing_{args.period}.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    for step in STEPS:
        if step not in args.steps:
            continue
        t0 = time.time()
        if step == "panel":
            step_panel(args.period, args.jobs)
        elif step == "quotes":
            step_quotes(args.period, args.jobs)
        elif step == "grid":
            step_grid(args.period, args.jobs)
        elif step == "est":
            step_est(args.period)
        elif step == "series":
            df = step_series(args.period)
            with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3g}".format):
                print(df[["name", "days", "per_day", "shrink", "needed_shrink", "above_1000_before", "zero_variance_matrices", "cond_median", "cond_p99",
                          "cond_max", "min_eig_over_max", "positive_definite", "size_mb"]].to_string(index=False))
        elif step == "checks":
            step_checks(args.period)
        timing[step + "_s"] = round(time.time() - t0, 1)
        timing_path.write_text(json.dumps(timing, indent=1))
        print(f"step {step}: {timing[step + '_s']} s", flush=True)


if __name__ == "__main__":
    main()
