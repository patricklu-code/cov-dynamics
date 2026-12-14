"""s_forecasts: the per-window forecasts of the eleven sector funds for the trade of amendment A22 (Part 2).

    py -m experiments.s_forecasts                 export s1..s4, check, manifest and notes
    py -m experiments.s_forecasts --notes         rewrite the notes from the stored manifest

The sector counterpart of experiments/o_forecasts.py (not edited; its `at_floor`, `sha256`, model list and output
folder are imported; the clock is computed here, see `clock_ny`). No score, no selection: the script writes out forecasts that already exist. Per period
it writes data/forecasts_opt/s<k>_tick_w70.npz (stays on the instance) with the keys of the futures export and, in
addition, the New York times, the weights w of the test day, every window's realised matrix and the weights of
every day; and in results/s_final/: FORECASTS.md, FORECASTS_MANIFEST.csv/.json, FORECASTS_CHECKS.csv.

Source of every forecast: results/s_final_forecasts/<period>/<series>/forecasts.npz, the matrices the frozen scorer
stored for every test window in the run of experiments/s_final.py (`source` = scorer). Read as they are.
Weights: data/eq_grid/side/<period>_weights.npz (experiments/s_build.py; results/s_sectors/DATA.md section 5).

Checks (FORECASTS_CHECKS.csv), all on the file read back:
    Stein loss per window of the five models against results/s_final/<period>_tick/<series>/windows.npz (`stein`)
    realised variances against the scorer's `sdiag`; test index and fold against the scorer's
    average correlation rho(F), rho(C) with the exported w against results/s_final/corr/windows_<series>.npz
    w of a test window against the side file's row of its day
    New York start of every window = 09:35 + 70 minutes x slot on the session date
A period with a difference above the tolerance is not exported. Reads only; no market data beyond the stored series.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import s_periods as sp
from experiments.o_forecasts import DATA, MODELS, TOL_WINDOW, YEAR_MIN, at_floor, sha256
from experiments.s_corr import avg_corr
from spdcov import evaluate as ev
from spdcov.data import ROOT, standard_folds, standard_series

NOTES = ROOT / "results" / "s_final"
FC = ROOT / "results" / "s_final_forecasts"
SIDE = ROOT / "data" / "eq_grid" / "side"
NY, CHI = "America/New_York", "America/Chicago"
START_MIN = 9 * 60 + 35                                            # 09:35:00 New York = 08:35:00 Chicago
SESSION_MIN = 280
FMT = "%Y-%m-%dT%H:%M:%S%z"
YEARS = {p: f"{a[:7]} to {b[:7]}" for p, (a, b) in sp.PERIODS.items()}


def clock_ny(dates: np.ndarray, slot: np.ndarray, window: int):
    """Start and end of each window from the New York wall clock: text in New York, Chicago and UTC, and UTC
    nanoseconds. Not `experiments.o_forecasts.clock`: with the pandas of this environment its `asi8` is in
    microseconds (the index has microsecond resolution), so the futures files' `*_utc_ns` hold microseconds; here
    the index is cast to nanoseconds first and the unit is asserted."""
    d = pd.DatetimeIndex(np.asarray(dates).astype("datetime64[D]"))
    start = (d + pd.to_timedelta(START_MIN + np.asarray(slot) * window, unit="m")).tz_localize(NY)
    end = start + pd.Timedelta(minutes=window)
    text = lambda x, f: np.array(list(x.strftime(f)), dtype=str)
    ns = lambda x: x.tz_convert("UTC").tz_localize(None).to_numpy().astype("datetime64[ns]").astype(np.int64)
    out = {"start_new_york": text(start, FMT), "end_new_york": text(end, FMT),
           "start_chicago": text(start.tz_convert(CHI), FMT), "end_chicago": text(end.tz_convert(CHI), FMT),
           "start_utc": text(start.tz_convert("UTC"), "%Y-%m-%dT%H:%M:%SZ"), "end_utc": text(end.tz_convert("UTC"), "%Y-%m-%dT%H:%M:%SZ"),
           "start_utc_ns": ns(start), "end_utc_ns": ns(end)}
    assert (out["start_utc_ns"] > 10 ** 18).all() and (out["end_utc_ns"] - out["start_utc_ns"] == window * 60 * 10 ** 9).all()
    return out, start, end


def export(period: str) -> tuple[dict, list[dict]]:
    t0 = time.time()
    name = f"{period}_tick_w70"
    s = standard_series(name)
    if s.window * s.per_day != SESSION_MIN:
        raise ValueError(f"{name}: {s.per_day} windows of {s.window} minutes do not tile the session")
    folds = standard_folds(s)
    test = ev.test_index(folds)
    fold = np.concatenate([np.full(len(f.test), i) for i, f in enumerate(folds)])
    models = [m for m, _ in MODELS]
    p_fc = FC / period / name / "forecasts.npz"
    with np.load(p_fc, allow_pickle=False) as z:
        names = [str(x) for x in z["names"]]
        if not np.array_equal(z["test"], test):
            raise ValueError(f"{name}: the scorer's test index is not that of the standard folds")
        stack = np.stack([np.asarray(z["F"][names.index(m)], float) for m in models])
    if not (np.isfinite(stack).all() and np.linalg.eigvalsh(stack)[..., 0].min() > 0):
        raise ValueError(f"{name}: a forecast is missing or not positive definite")
    c = s.cov[test]
    v_all = np.diagonal(s.cov, axis1=1, axis2=2).copy()
    fl_all = at_floor(v_all)
    days_all = np.asarray(s.dates).astype("datetime64[D]")
    dates_all = days_all[s.day]
    with np.load(ROOT / "data" / "cov" / f"{name}.npz", allow_pickle=True) as z:
        estimator = str(z["estimator"]) if "estimator" in z.files else ""
        extra = json.loads(str(z["extra"])) if "extra" in z.files else {}
    p_w = SIDE / f"{period}_weights.npz"
    with np.load(p_w, allow_pickle=False) as z:
        if not np.array_equal(z["dates"].astype("datetime64[D]"), days_all) or [str(x) for x in z["sectors"]] != list(s.roots):
            raise ValueError(f"{name}: days or sectors of {p_w} are not those of the series")
        w_day, r2_day, sum_day, used_day = np.asarray(z["w"], float), np.asarray(z["r2"], float), np.asarray(z["sum_w"], float), np.asarray(z["days_used"])
    day = s.day[test]
    w = w_day[day]
    if not np.isfinite(w).all():
        raise ValueError(f"{name}: a test day has no weights")
    ck, st, en = clock_ny(dates_all[test], s.slot[test], s.window)
    text = lambda x: np.array(list(x.strftime(FMT)), dtype=str)
    DATA.mkdir(parents=True, exist_ok=True)
    tmp, path = DATA / f"{name}.tmp.npz", DATA / f"{name}.npz"
    np.savez_compressed(
        tmp, series=name, period=period, window_minutes=s.window, windows_per_day=s.per_day, return_seconds=round(s.step * 60), estimator=estimator,
        shrink=s.shrink, unit="variance of log returns over the window (not annualised, not per minute)", roots=np.array(s.roots),
        models=np.array(models), source=np.array(["scorer"] * len(models)), test=test, fold=fold, date=dates_all[test].astype(str), slot=s.slot[test],
        **ck, fvar=np.diagonal(stack, axis1=2, axis2=3).copy(), rvar=v_all[test], rvar_at_floor=fl_all[test], F=stack, C=c,
        w=w, w_r2=r2_day[day], w_sum=sum_day[day], w_days_used=used_day[day],
        all_date=dates_all.astype(str), all_slot=s.slot, all_day=s.day, all_rvar=v_all, all_rvar_at_floor=fl_all, all_C=s.cov,
        day_date=days_all.astype(str), day_w=w_day, day_w_r2=r2_day, day_w_sum=sum_day, day_w_days_used=used_day)

    rows = []

    def add(m, kind, ref, n, diff, tol):
        rows.append({"series": name, "model": m, "kind": kind, "reference": ref, "compared": int(n), "largest_abs_difference": float(diff),
                     "tolerance": tol, "ok": bool(diff <= tol)})

    rel = lambda p: str(p.relative_to(ROOT))
    with np.load(tmp, allow_pickle=False) as z:                # every check reads the written file (no pickled array in it)
        assert all(z[k].dtype != object for k in z.files)
        zF, zC, zw = z["F"], z["C"], z["w"]
        same = bool(np.array_equal(zC, c) and np.array_equal(z["fvar"], np.diagonal(zF, axis1=2, axis2=3)) and np.array_equal(z["all_C"][z["test"]], zC))
        p = NOTES / f"{period}_tick" / name / "windows.npz"
        with np.load(p, allow_pickle=False) as q:
            qn = [str(x) for x in q["names"]]
            if not np.array_equal(q["test"], z["test"]):
                raise ValueError(f"{name}: test index of windows.npz")
            for i, m in enumerate(models):
                add(m, "Stein loss per window", rel(p), len(test), np.abs(ev.loss_qlike(zF[i], zC) - q["stein"][qn.index(m)]).max(), TOL_WINDOW)
            add("(realised)", "realised variances, absolute", rel(p) + " sdiag", len(test), np.abs(z["rvar"] - q["sdiag"]).max(), 0.0)
            add("(folds)", "windows whose fold, date or slot differs", rel(p), len(test),
                int((z["fold"] != q["fold"]).sum() + (z["date"] != q["date"].astype(str)).sum() + (z["slot"] != q["slot"]).sum()), 0.0)
        p = NOTES / "corr" / f"windows_{name}.npz"
        with np.load(p, allow_pickle=False) as q:
            qn = [str(x) for x in q["models"]]
            rf, _ = avg_corr(zF, zw)
            rc, _ = avg_corr(zC, zw)
            for i, m in enumerate(models):
                add(m, "average correlation per window", rel(p), len(test), np.abs(rf[i] - q["rho_fore"][qn.index(m)]).max(), 1e-12)
            add("(realised)", "average correlation per window", rel(p), len(test), np.abs(rc - q["rho_real"]).max(), 1e-12)
        add("(weights)", "w of the window against the side file's row of its day", rel(p_w), len(test), np.abs(zw - w_day[z["all_day"][z["test"]]]).max(), 0.0)
        naive = lambda k: pd.DatetimeIndex(pd.to_datetime(pd.Series(z[k]).str.slice(0, 19)))
        to_ns = lambda x: x.to_numpy().astype("datetime64[ns]").astype(np.int64)
        ny, chi = naive("start_new_york"), naive("start_chicago")
        with_offset = pd.DatetimeIndex(pd.to_datetime(pd.Series(z["start_new_york"]), format=FMT, utc=True)).tz_localize(None)
        bad = int(((ny.hour * 60 + ny.minute).to_numpy() != START_MIN + s.window * z["slot"]).sum()
                  + (np.asarray(ny.strftime("%Y-%m-%d"), dtype=str) != z["date"]).sum()
                  + (z["end_utc_ns"] - z["start_utc_ns"] != s.window * 60 * 10 ** 9).sum()
                  + (to_ns(naive("start_utc")) != z["start_utc_ns"]).sum() + (to_ns(naive("end_utc")) != z["end_utc_ns"]).sum()
                  + (to_ns(with_offset) != z["start_utc_ns"]).sum() + (to_ns(ny) - to_ns(chi) != 3600 * 10 ** 9).sum())
        add("(clock)", "windows whose New York start is not 09:35 + 70 min x slot on the session date, that are not 70 minutes long, or whose UTC text, "
            "UTC nanoseconds, New York offset and Chicago text do not name the same instant", "the file", len(test), bad, 0.0)
        offsets = sorted(set(pd.Series(z["start_new_york"]).str.slice(19).tolist()))
    ok = same and all(r["ok"] for r in rows)
    if ok:
        tmp.replace(path)
    else:
        tmp.unlink()
    days = np.unique(dates_all[test])
    man = {"series": name, "period": period, "years": YEARS[period], "exported": ok, "window_minutes": int(s.window), "windows_per_day": int(s.per_day),
           "estimator": estimator, "return_seconds": int(round(s.step * 60)), "shrink_to_diagonal": float(s.shrink), "days": int(len(s.dates)),
           "rows": int(len(s.cov)), "test_days": int(len(days)), "test_windows": int(len(test)), "folds": len(folds),
           "first_test_date": str(days[0]), "last_test_date": str(days[-1]), "n_roots": len(s.roots), "roots": " ".join(s.roots),
           "sources": " ".join(f"{m}=scorer" for m in models), "zero_variance_matrices_in_series": int(extra.get("zero_variance_matrices", -1)),
           "entries_at_floor_series": int(fl_all.sum()), "entries_at_floor_test": int(fl_all[test].sum()),
           "sum_w_min_test": float(sum_day[day].min()), "sum_w_max_test": float(sum_day[day].max()), "smallest_weight_test": float(w.min()),
           "test_days_with_a_negative_weight": int(len(np.unique(dates_all[test][(w < 0).any(1)]))), "days_used_min_test": int(used_day[day].min()),
           "days_without_weights_in_series": int((~np.isfinite(w_day).all(1)).sum()), "utc_offsets_new_york": " ".join(offsets),
           "largest_check_difference": max(r["largest_abs_difference"] for r in rows),
           "file": rel(path) if ok else "", "bytes": path.stat().st_size if ok else 0, "sha256": sha256(path) if ok else "",
           "first_window": f"{text(st)[0]} to {text(en)[0]}", "forecast_file": rel(p_fc), "weights_file": rel(p_w), "seconds": round(time.time() - t0, 1)}
    print(f"{name}: {'exported' if ok else 'NOT exported'}, {man['test_windows']} windows, {man['n_roots']} roots, largest check difference "
          f"{man['largest_check_difference']:.2e}, {man['seconds']} s", flush=True)
    return man, rows


def write_notes() -> None:
    man = json.loads((NOTES / "FORECASTS_MANIFEST.json").read_text())
    checks = pd.read_csv(NOTES / "FORECASTS_CHECKS.csv")
    rows = man["series"]
    t = lambda m: f"{m // 60:02d}:{m % 60:02d}"
    L = ["# Forecasts of the eleven sector funds for the trade of A22 (Part 2): where everything is", "",
         f"Written {man['written_utc']} by `experiments/s_forecasts.py` (sha256 `{man['script_sha256'][:16]}...`). No score and no selection: the files "
         "hold the forecasts the frozen scorer stored in the one run of each period (`experiments/s_final.py`). The npz files stay on the "
         "instance.", "",
         "## Files", "",
         "| what | where (on the instance) |", "|---|---|",
         "| forecasts for the trade, one file per period | `data/forecasts_opt/s<k>_tick_w70.npz`, k = 1..4 (next to the futures files of A20) |",
         "| all 19 models' forecast matrices as the scorer stored them | `results/s_final_forecasts/s<k>/s<k>_tick_w70/forecasts.npz` (`names`, `test`, `F`) |",
         "| per-window losses, folds, dates of the scorer | `results/s_final/s<k>_tick/s<k>_tick_w70/windows.npz`, `folds.csv`, `meta.json` |",
         "| realised matrices (the series) | `data/cov/s<k>_tick_w70.npz`; read with `experiments.s_periods.register()` then `spdcov.data.standard_series(name)` |",
         "| weights w per day | `data/eq_grid/side/s<k>_weights.npz` (`experiments/s_build.py`; `results/s_sectors/DATA.md` section 5) |",
         "| 12 x 12 realised matrices with SPY, unshrunk; five-minute returns; minute quotes | `data/eq_grid/side/s<k>_cov12_w70.npz`, `s<k>_ret5m.npz`, `s<k>_minute_quotes.npz` |",
         "| average correlation and index variance per window, realised and by model | `results/s_final/corr/windows_s<k>_tick_w70.npz`, `CORR.md` |",
         "| this note, manifest (sha256, sizes), checks | `results/s_final/FORECASTS.md`, `FORECASTS_MANIFEST.csv`, `FORECASTS_CHECKS.csv` |", "",
         "## What was exported", "",
         "| series | period | days | test days | test windows | first test day | last test day | MB | largest check difference | exported |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| `{r['series']}` | {r['years']} | {r['days']} | {r['test_days']} | {r['test_windows']} | {r['first_test_date']} | {r['last_test_date']} | "
                 f"{r['bytes'] / 1e6:.1f} | {r['largest_check_difference']:.1e} | {'yes' if r['exported'] else 'NO'} |")
    L += ["", f"Order of the funds in every matrix: {rows[0]['roots']}. SPY is not in the matrices. Models (order of the first axis): "
          + ", ".join(f"`{m}`" for m, _ in MODELS) + "; all `source` = scorer. `har_matrix` is the classical HAR (file name `base_har_arith` in round "
          "three). The other 14 models of the scorer (`bank_nofactor`, `har_wins99`, the ladder rungs) are in the scorer's own file, same test "
          "index. The first test day is day 201 of each series (200 training days, then 20-day blocks).", "",
          "## Check of the written files", "",
          "Every figure is recomputed from the file read back. Differences only.", "",
          "| series | check | compared | largest absolute difference |", "|---|---|---|---|"]
    for (name, kind), g in checks.groupby(["series", "kind"], sort=False):
        L.append(f"| `{name}` | {kind} ({', '.join(g.model)}) | {int(g.compared.iloc[0])} each | {g.largest_abs_difference.max():.1e} |")
    L += ["", "## Content of `data/forecasts_opt/s<k>_tick_w70.npz`", "",
          "The keys of the futures export (`results/o_options/forecasts/README.md`) and, in addition, the New York times, the weights and every "
          "window's realised matrix. W test windows in time order, n = 11 funds, M = 5 models, T = all windows of the series, D = its days.", "",
          "| key | shape | content |", "|---|---|---|",
          "| `roots`, `models`, `source` | n, M, M | names; where each model's forecast comes from |",
          "| `date`, `slot`, `fold`, `test` | W | session date, window of the session (0 = first), test block, row of the series |",
          "| `start_new_york`, `end_new_york` | W | wall time with the offset, e.g. `2019-08-26T09:35:00-0400` (new) |",
          "| `start_utc`, `end_utc`, `start_utc_ns`, `end_utc_ns` | W | the same instants in UTC (text and nanoseconds) |",
          "| `start_chicago`, `end_chicago` | W | the same instants on the Chicago clock (kept so that the code of A20 reads the file) |",
          "| `fvar` | M, W, n | forecast variance: diagonal of the forecast matrix |",
          "| `rvar` | W, n | realised variance: diagonal of the realised matrix |",
          "| `rvar_at_floor` | W, n | true where a realised variance sits on the zero-variance floor; none in these series |",
          "| `F` | M, W, n, n | full forecast matrices |",
          "| `C` | W, n, n | realised matrices as the scorer uses them (covariances shrunk 0.05, variances untouched) |",
          "| `w` | W, n | the weights of the window's day (new): least squares without intercept of SPY's five-minute session returns on the sectors' "
          "over the 60 days before the day; the same row for the four windows of a day |",
          "| `w_r2`, `w_sum`, `w_days_used` | W | of that fit: 1 - SSR / sum of squared SPY returns, sum of the eleven weights, days in the fit (60 on every test day) |",
          "| `all_date`, `all_slot`, `all_day`, `all_rvar`, `all_rvar_at_floor` | T (, n) | every window of the series, training days included |",
          "| `all_C` | T, n, n | every window's realised matrix (new): for the mean realised matrix of the earlier 60 days of the slot (A22's reference "
          "with no model and the `var-only` signals); `all_C[test]` is `C` |",
          "| `day_date`, `day_w`, `day_w_r2`, `day_w_sum`, `day_w_days_used` | D (, n) | the weights of every day of the series (new); row `all_day` of a window |",
          "| `window_minutes`, `windows_per_day`, `return_seconds`, `estimator`, `shrink`, `unit`, `series`, `period` | scalar | |", "",
          "No array is pickled (`np.load(path)` with the default `allow_pickle=False` reads every key).", "",
          "A forecast of window t is one step ahead: it uses every window before t, the one that ends at the start of t included, so it exists only "
          "at the window's start (the first window of a day: after 14:15 of the day before). The fitted parameters come from the days before the "
          "20-day test block (`fold`). The weights of a day use only earlier days.", "",
          "A22's quantities from the file, for a matrix M (a forecast `F[m, t]` or the realised `C[t]`) and `w[t]`: index variance `w @ M @ w`; cross "
          "term `w @ M @ w - (w**2 * diag(M)).sum()`; with a sector left out of the short leg, only its own-variance term leaves the sum (A22: "
          "f = w'Fw - sum over the leg of w_i^2 F_ii). `C` carries the 0.05 shrinkage of the covariances: its cross term is 0.95 times that of the "
          "unshrunk realised matrix, and the forecasts were fitted to the shrunk matrices. The unshrunk realised matrices, with SPY as a twelfth "
          "fund, are in `data/eq_grid/side/s<k>_cov12_w70.npz` (same rows as `all_C`).", "",
          "## Weights on the test days", "",
          "| series | sum of weights: min | max | smallest single weight | test days with a negative weight | days in the fit: min | days of the series without weights |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| `{r['series']}` | {r['sum_w_min_test']:.3f} | {r['sum_w_max_test']:.3f} | {r['smallest_weight_test']:+.4f} | {r['test_days_with_a_negative_weight']} | "
                 f"{r['days_used_min_test']} | {r['days_without_weights_in_series']} |")
    L += ["", "The weights are used as stored: not rescaled to sum to one, negative weights kept. The sum drifts below one from 2024 and small negative "
          "weights occur (table); five funds split 2-for-1 on 2025-12-05 (prices in the side files are not adjusted; no "
          "return crosses the night, so the series are unaffected). See `results/s_sectors/INVENTORY.md`, points 1 and 2. Days without weights "
          "are the first days of `s1` (no 20 earlier days), all before the first test day.", "",
          "## Clock times", "",
          "Session 09:35:00 to 14:15:00 New York on every day (the same instants as 08:35:00 to 13:15:00 Chicago), daylight saving included: the UTC "
          "columns move by an hour with it. UTC offsets that occur in the files: "
          + "; ".join(f"`{r['period']}` {r['utc_offsets_new_york']}" for r in rows) + ".", "",
          "**Unit of `start_utc_ns`, `end_utc_ns`.** In these four files they are nanoseconds since 1970 (asserted, and checked against the text "
          "columns). In the fifteen futures files of A20 (`data/forecasts_opt/*tick_*.npz`, written by `experiments/o_forecasts.py`) the keys of "
          "the same name hold **microseconds**: the pandas of this environment keeps these time stamps at microsecond resolution and the "
          "script did not convert. The text columns of the futures files (`start_utc`, `start_chicago`, ...) are right, and the trade code "
          "`experiments/o_trade.py` tests the unit and reads the text stamps (its `start_utc_ns_unit`). The futures files and `o_forecasts.py` "
          "were not touched here (another task is reading them).", "",
          "| slot | New York | Chicago | UTC in summer (-0400) | UTC in winter (-0500) |", "|---|---|---|---|---|"]
    for k in range(4):
        a, b = START_MIN + 70 * k, START_MIN + 70 * (k + 1)
        L.append(f"| {k} | {t(a)}-{t(b)} | {t(a - 60)}-{t(b - 60)} | {t(a + 240)}-{t(b + 240)} | {t(a + 300)}-{t(b + 300)} |")
    L += ["", "## Unit and conversion to an annualised volatility", "",
          "`fvar`, `rvar`, `F`, `C` are variances and covariances of the log return over the whole 70-minute window: sums of products of 30-second "
          "log returns of the mid-quote, not annualised, not per minute, not in percent. A value of 1e-6 is a standard deviation of 0.1% over "
          "the window.", "",
          f"- Calendar time (the convention of A20's implied variance): an annualised implied volatility s implies the variance s^2 x 70 / 525,600 "
          f"for the window, so v is the annualised volatility sqrt(v x {YEAR_MIN / 70:,.1f}) = {np.sqrt(YEAR_MIN / 70):.2f} x sqrt(v).",
          f"- Session time (252 sessions of 280 minutes): sqrt(v x {252 * SESSION_MIN / 70:,.0f}) = {np.sqrt(252 * SESSION_MIN / 70):.2f} x sqrt(v). "
          "This ignores the variance outside 09:35-14:15 (the open, the close and the night).", "",
          "## How the realised matrix is defined", "",
          "As `tick_w70` of the futures, by the same frozen functions (`results/s_sectors/DATA.md` section 4): mid-quotes of the listing venue's "
          "one-second best bid and offer (kept when both sides are present, bid > 0, ask > bid and the spread is at most 10 times the day's median "
          "session spread); the log mid-quote at every second from 09:35:00 to 14:15:00, the last kept quote at or before that second; 30-second "
          "returns, the sum of products averaged over the 30 one-second offsets (`cal_mid_30s`), not demeaned; then (1 - 0.05) C + 0.05 diag(C). "
          "No return crosses a window boundary or the night. A quote is carried through a trading halt, so the returns inside it are zero and the "
          "reopening jump falls in the window where it happens (2020-03-09, 03-12, 03-16, 03-18, all in the test span of `s1`).", ""]
    (NOTES / "FORECASTS.md").write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", action="store_true")
    args = ap.parse_args()
    sp.register()
    if not args.notes:
        mans, checks, failed = [], [], {}
        for period in sp.PERIODS:
            try:
                m, rows = export(period)
                mans.append(m)
                checks += rows
            except Exception as e:                             # a period that cannot be read or reproduced is reported, not exported
                failed[period] = f"{type(e).__name__}: {e}"
                print(f"{period}: NOT exported ({failed[period]})", flush=True)
        pd.DataFrame(checks).to_csv(NOTES / "FORECASTS_CHECKS.csv", index=False)
        pd.DataFrame(mans).to_csv(NOTES / "FORECASTS_MANIFEST.csv", index=False)
        (NOTES / "FORECASTS_MANIFEST.json").write_text(json.dumps({
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": "experiments/s_forecasts.py",
            "script_sha256": sha256(Path(__file__)), "models": [m for m, _ in MODELS], "series": mans, "failed": failed}, indent=1))
        if failed:
            raise SystemExit(f"not exported: {failed}")
    write_notes()
    print(f"notes in {(NOTES / 'FORECASTS.md').relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
