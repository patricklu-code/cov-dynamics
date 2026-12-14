"""o_forecasts: the per-window forecasts for the option test (amendment A20 of results/CONFIRMATION_PLAN_2.md).

    py -m experiments.o_forecasts [--series <name ...>] [--jobs 6]      export, check, manifest and notes
    py -m experiments.o_forecasts --notes                              rewrite the notes from the stored manifest

No score, no loss table, no selection: the script writes out forecasts that already exist. Per series it writes
data/forecasts_opt/<series>.npz (stays on the instance) and, in results/o_options/forecasts/, MANIFEST.csv/.json,
CHECKS.csv and README.md. The only loss computed is the reproduction check: the Stein loss of the exported matrices
against the loss stored when the forecast was scored; the terminal and the notes show differences, never a loss.

Series: tick_w70, tick_half, tick_w35 of the five periods
    dev    `tick_*`        2024-26 (development)
    hold   `hold_tick_*`   2022-24 (validation holdout of round three)
    pre17  `pre17_tick_*`  2020-22 (test of round three)
    f1     `f1_tick_*`     2018-20 (fresh period of A17)
    f2     `f2_tick_*`     2016-18 (fresh period of A17)
Models (name here = name in the frozen scorer experiments/r4_final.py; file of round three in results/forecasts):
    har_matrix = base_har_arith, har_geocorr = base_har_geocorr, fin_riem_ar_xs, r3_rob_slot, r3_avg

Where a forecast comes from (`source` in the file and in the manifest):
    scorer    dev, f1, f2: results/r4_final_forecasts/<period>/<series>/forecasts.npz, the matrices the frozen scorer
              stored for every test window (written by experiments.r4_final.assemble). The file is read as it is.
    file      hold, pre17 (the frozen scorer refuses these prefixes): results/forecasts/<series>/<model>.npz, the
              forecast files of round three, read as the scorer reads a file model: the rows of the test index of
              spdcov.data.standard_folds, symmetrised with spdcov.r4_ladder.sym.
    computed  only where no file exists (hold_tick_half: r3_rob_slot, r3_avg). r3_rob_slot by the frozen writer's own
              calls (experiments.r3_rob_final.run_config: riem_round2.run_folds on r3_rob_models.final, then
              sanitize), r3_avg by experiments.r3_avg_final.average of it and the stored r3_eig_aj. Nothing is
              written to results/forecasts.

Check (CHECKS.csv). Stein loss (spdcov.evaluate.loss_qlike) of the exported matrices, read back from the written
file, against the realised matrices of spdcov.data.standard_series:
    dev, f1, f2   per window against results/r4_final/<folder>/<series>/windows.npz (`stein`)
    pre17         per fold and pooled mean against results/test_run/primary/per_fold.csv and models.csv
    hold          har_matrix, har_geocorr, fin_riem_ar_xs: per fold and pooled mean against
                  results/f9_scores/final/<series>/per_fold.csv and models.csv; r3_rob_slot: per window against the
                  validation run results/r3_robust/hold/<series>.npz (`q__slot_rob`); r3_avg: no loss was ever stored
                  (A7: not run on the validation names), so none is computed: the matrices are compared with the
                  mean of the two component forecasts instead.
A series with a difference above the tolerance (1e-8 per window, 1e-9 on a mean) is not exported.

Frozen files are imported, not edited. Reads only; uses no market data beyond the stored covariance series.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import evaluate as ev
from spdcov import r4_ladder as L
from spdcov.data import ROOT, forecast_path, standard_folds, standard_series

DATA = ROOT / "data" / "forecasts_opt"
NOTES = ROOT / "results" / "o_options" / "forecasts"
PERIODS = {"dev": ("", "2024-26 development"), "hold": ("hold_", "2022-24 holdout (validation of round three)"),
           "pre17": ("pre17_", "2020-22 (test of round three)"), "f1": ("f1_", "2018-20 (fresh, A17)"), "f2": ("f2_", "2016-18 (fresh, A17)")}
BASES = ("tick_w70", "tick_half", "tick_w35")
MODELS = (("har_matrix", "base_har_arith"), ("har_geocorr", "base_har_geocorr"), ("fin_riem_ar_xs", "fin_riem_ar_xs"),
          ("r3_rob_slot", "r3_rob_slot"), ("r3_avg", "r3_avg"))
SCORER = {"dev": "dev", "f1": "f1_ticks", "f2": "f2_ticks"}      # folder of the scorer's windows.npz under results/r4_final
COMPUTABLE = ("r3_rob_slot", "r3_avg")
SESSION_START_MIN = 8 * 60 + 35                                    # 08:35:00 America/Chicago (pipeline.ticks.SESSION_START)
SESSION_MIN = 280                                                  # to 13:15:00
TZ = "America/Chicago"
TOL_WINDOW, TOL_MEAN = 1e-8, 1e-9
YEAR_MIN = 365 * 24 * 60


def period_of(name: str) -> str:
    for p, (prefix, _) in PERIODS.items():
        if prefix and name.startswith(prefix):
            return p
    return "dev"


def all_series() -> list[str]:
    return [prefix + b for b in BASES for prefix, _ in PERIODS.values()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_series(name: str):
    if period_of(name) in ("f1", "f2"):
        import experiments.r4_data_build  # noqa: F401  (registers f1, f2 with spdcov.data; nothing is run)
    return standard_series(name)


def clock(dates: np.ndarray, slot: np.ndarray, window: int) -> dict:
    """Start and end of each window: Chicago wall time, UTC, and UTC nanoseconds."""
    d = pd.DatetimeIndex(np.asarray(dates).astype("datetime64[D]"))
    start = (d + pd.to_timedelta(SESSION_START_MIN + slot * window, unit="m")).tz_localize(TZ)
    end = start + pd.Timedelta(minutes=window)
    fmt = "%Y-%m-%dT%H:%M:%S%z"
    text = lambda x, f: np.array(list(x.strftime(f)), dtype=str)
    return {"start_chicago": text(start, fmt), "end_chicago": text(end, fmt),
            "start_utc": text(start.tz_convert("UTC"), "%Y-%m-%dT%H:%M:%SZ"), "end_utc": text(end.tz_convert("UTC"), "%Y-%m-%dT%H:%M:%SZ"),
            "start_utc_ns": start.tz_convert("UTC").asi8, "end_utc_ns": end.tz_convert("UTC").asi8}


def at_floor(v: np.ndarray) -> np.ndarray:
    """(T, n) realised variances -> the entries that sit on the zero-variance floor of the builder
    (experiments.t04_series.fix_zero_variance: a zero variance is set to the smallest positive variance of that asset
    in the series). An entry is marked when it equals the asset's minimum and that minimum occurs more than once, so
    the one genuine smallest window is marked with the floored ones."""
    mn = v.min(0)
    eq = v == mn
    return eq & (eq.sum(0) > 1)


def bank_forecast(s, folds, jobs: int) -> np.ndarray:
    """r3_rob_slot as experiments.r3_rob_final.run_config computes it (nothing saved)."""
    from experiments import r3_rob_models as M
    from spdcov.riem_round2 import run_folds, sanitize
    name = "r3_rob_slot"
    F, _ = run_folds(M.final, s.cov, s.slot, folds, names=[name], chunks=[[name]], n_jobs=jobs)
    sanitize(F, s.cov, ev.test_index(folds))
    return F[name]


def forecasts(name: str, s, folds, test: np.ndarray, jobs: int) -> tuple[dict, dict, dict]:
    """model -> (W, n, n) forecast on the test windows, model -> source, and what the stored copies say."""
    period = period_of(name)
    F, src, info = {}, {}, {}
    if period in SCORER:
        p = ROOT / "results" / "r4_final_forecasts" / period / name / "forecasts.npz"
        with np.load(p) as z:
            names = [str(x) for x in z["names"]]
            if not np.array_equal(z["test"], test):
                raise ValueError(f"{name}: the scorer's test index is not that of the standard folds")
            for m, _ in MODELS:
                F[m], src[m] = np.asarray(z["F"][names.index(m)], float), "scorer"
        info["forecast_file"] = str(p.relative_to(ROOT))
        cross = {}                                             # the round-three file of the same model, where it exists
        for m, fm in MODELS:
            q = forecast_path(name, fm)
            if q.exists():
                with np.load(q) as z:
                    ff = L.sym(np.asarray(z["F"][test], float))
                cross[m] = float((np.abs(ff - F[m]) / np.abs(F[m]).max((1, 2), keepdims=True)).max())
        info["scorer_vs_round3_file_max_rel"] = cross
        return F, src, info
    full = {}
    for m, fm in MODELS:
        q = forecast_path(name, fm)
        if q.exists():
            with np.load(q) as z:
                F[m], src[m] = L.sym(np.asarray(z["F"][test], float)), "file"
        elif m == "r3_rob_slot":
            full[m] = bank_forecast(s, folds, jobs)
            F[m], src[m] = L.sym(full[m][test]), "computed"
        elif m == "r3_avg":
            from experiments.r3_avg_final import average
            with np.load(forecast_path(name, "r3_eig_aj")) as z:
                eig = np.asarray(z["F"], float)
            if "r3_rob_slot" in full:
                rob = full["r3_rob_slot"]
            else:
                with np.load(forecast_path(name, "r3_rob_slot")) as z:
                    rob = np.asarray(z["F"], float)
            F[m], src[m] = L.sym(average([rob, eig])[0][test]), "computed"
        else:
            raise FileNotFoundError(f"{name}: no stored forecast of {m} ({q})")
    return F, src, info


def references(name: str, s, folds, test: np.ndarray, F: dict, src: dict) -> list[dict]:
    """The reproduction check of one series: rows (model, kind, reference, compared, largest difference, tolerance)."""
    period = period_of(name)
    c = s.cov[test]
    fold = np.concatenate([np.full(len(f.test), i) for i, f in enumerate(folds)])
    loss = lambda m: ev.loss_qlike(F[m], c)
    rows = []

    def add(m, kind, ref, n, diff, tol):
        rows.append({"series": name, "model": m, "source": src.get(m, "series"), "kind": kind, "reference": ref, "compared": int(n),
                     "largest_abs_difference": float(diff), "tolerance": tol, "ok": bool(diff <= tol)})

    def fold_and_mean(m, fm, folder):
        q = loss(m)
        pf = pd.read_csv(folder / "per_fold.csv")
        pf = pf[(pf.config == name) & (pf.model == fm)].sort_values("fold")
        if len(pf) != len(folds):
            raise ValueError(f"{name} {fm}: {len(pf)} stored folds, {len(folds)} folds")
        mine = np.array([q[fold == i].mean() for i in pf.fold])
        add(m, "fold mean", str((folder / "per_fold.csv").relative_to(ROOT)), len(pf), np.abs(mine - pf.qlike.to_numpy()).max(), TOL_MEAN)
        mo = pd.read_csv(folder / "models.csv")
        mo = mo[(mo.config == name) & (mo.model == fm)]
        add(m, "pooled mean", str((folder / "models.csv").relative_to(ROOT)), int(mo.n_test.iloc[0]), abs(q.mean() - float(mo.qlike.iloc[0])), TOL_MEAN)

    if period in SCORER:
        p = ROOT / "results" / "r4_final" / SCORER[period] / name / "windows.npz"
        with np.load(p) as w:
            names = [str(x) for x in w["names"]]
            if not np.array_equal(w["test"], test):
                raise ValueError(f"{name}: test index of windows.npz")
            for m, _ in MODELS:
                add(m, "per window", str(p.relative_to(ROOT)), len(test), np.abs(loss(m) - w["stein"][names.index(m)]).max(), TOL_WINDOW)
            d = np.abs(np.diagonal(c, axis1=1, axis2=2) - w["sdiag"]).max()
            add("(realised)", "realised variances, absolute", str(p.relative_to(ROOT)) + " sdiag", len(test), d, 0.0)
    elif period == "pre17":
        for m, fm in MODELS:
            fold_and_mean(m, fm, ROOT / "results" / "test_run" / "primary")
    else:
        for m, fm in MODELS[:3]:
            fold_and_mean(m, fm, ROOT / "results" / "f9_scores" / "final" / name)
        p = ROOT / "results" / "r3_robust" / "hold" / f"{name}.npz"
        with np.load(p) as z:
            if not np.array_equal(z["idx"], test):
                raise ValueError(f"{name}: test index of {p}")
            add("r3_rob_slot", "per window", str(p.relative_to(ROOT)) + " q__slot_rob", len(test), np.abs(loss("r3_rob_slot") - z["q__slot_rob"]).max(), TOL_WINDOW)
        parts = []
        for comp in ("r3_rob_slot", "r3_eig_aj"):
            if comp == "r3_rob_slot" and src[comp] == "computed":
                parts.append(F[comp])
            else:
                with np.load(forecast_path(name, comp)) as z:
                    parts.append(L.sym(np.asarray(z["F"][test], float)))
        mean = 0.5 * (parts[0] + parts[1])
        d = (np.abs(F["r3_avg"] - mean) / np.abs(mean).max((1, 2), keepdims=True)).max()
        add("r3_avg", "matrices against the mean of the two components, relative (no loss stored, none computed)",
            f"results/forecasts/{name}/r3_rob_slot.npz, r3_eig_aj.npz", len(test), d, 1e-12)
    return rows


def export(name: str, jobs: int) -> tuple[dict, list[dict]]:
    t0 = time.time()
    period = period_of(name)
    s = load_series(name)
    if s.window * s.per_day != SESSION_MIN:
        raise ValueError(f"{name}: {s.per_day} windows of {s.window} minutes do not tile the session")
    folds = standard_folds(s)
    test = ev.test_index(folds)
    F, src, info = forecasts(name, s, folds, test, jobs)
    models = [m for m, _ in MODELS]
    stack = np.stack([F[m] for m in models])
    if not (np.isfinite(stack).all() and np.linalg.eigvalsh(stack)[..., 0].min() > 0):
        raise ValueError(f"{name}: a forecast is missing or not positive definite")
    c = s.cov[test]
    v_all = np.diagonal(s.cov, axis1=1, axis2=2).copy()
    fl_all = at_floor(v_all)
    dates_all = np.asarray(s.dates)[s.day].astype("datetime64[D]")
    with np.load(ROOT / "data" / "cov" / f"{name}.npz", allow_pickle=True) as z:
        estimator, extra = str(z["estimator"]), json.loads(str(z["extra"]))
    ck = clock(dates_all[test], s.slot[test], s.window)
    DATA.mkdir(parents=True, exist_ok=True)
    tmp, path = DATA / f"{name}.tmp.npz", DATA / f"{name}.npz"
    np.savez_compressed(
        tmp, series=name, period=period, window_minutes=s.window, windows_per_day=s.per_day, return_seconds=round(s.step * 60), estimator=estimator,
        shrink=s.shrink, unit="variance of log returns over the window (not annualised, not per minute)", roots=np.array(s.roots),
        models=np.array(models), source=np.array([src[m] for m in models]), test=test,
        fold=np.concatenate([np.full(len(f.test), i) for i, f in enumerate(folds)]), date=dates_all[test].astype(str), slot=s.slot[test], **ck,
        fvar=np.diagonal(stack, axis1=2, axis2=3).copy(), rvar=v_all[test], rvar_at_floor=fl_all[test], F=stack, C=c,
        all_date=dates_all.astype(str), all_slot=s.slot, all_rvar=v_all, all_rvar_at_floor=fl_all)
    with np.load(tmp) as z:                                    # the check reads the written file (no pickled array in it)
        assert all(z[k].dtype != object for k in z.files)
        back = {m: z["F"][i] for i, m in enumerate(models)}
        same = bool(np.array_equal(z["C"], c) and np.array_equal(z["fvar"], np.diagonal(z["F"], axis1=2, axis2=3)))
    rows = references(name, s, folds, test, back, src)
    ok = same and all(r["ok"] for r in rows)
    if ok:
        tmp.replace(path)
    else:
        tmp.unlink()
    days = np.unique(dates_all[test])
    man = {"series": name, "period": period, "years": PERIODS[period][1], "exported": ok, "window_minutes": int(s.window), "windows_per_day": int(s.per_day),
           "estimator": estimator, "return_seconds": int(round(s.step * 60)), "shrink_to_diagonal": float(s.shrink), "days": int(len(s.dates)),
           "rows": int(len(s.cov)), "test_days": int(len(days)), "test_windows": int(len(test)), "folds": len(folds),
           "first_test_date": str(days[0]), "last_test_date": str(days[-1]), "n_roots": len(s.roots), "roots": " ".join(s.roots),
           "sources": " ".join(f"{m}={src[m]}" for m in models), "zero_variance_matrices_in_series": int(extra.get("zero_variance_matrices", -1)),
           "entries_at_floor_series": int(fl_all.sum()), "entries_at_floor_test": int(fl_all[test].sum()),
           "largest_check_difference": max(r["largest_abs_difference"] for r in rows),
           "file": str(path.relative_to(ROOT)) if ok else "", "bytes": path.stat().st_size if ok else 0, "sha256": sha256(path) if ok else "",
           "first_window": f"{ck['start_chicago'][0]} to {ck['end_chicago'][0]}", "info": info, "seconds": round(time.time() - t0, 1)}
    print(f"{name}: {'exported' if ok else 'NOT exported'}, {man['test_windows']} windows, {man['n_roots']} roots, largest check difference "
          f"{man['largest_check_difference']:.2e}, {man['seconds']} s", flush=True)
    return man, rows


def slots_text(window: int) -> str:
    t = lambda m: f"{m // 60:02d}:{m % 60:02d}"
    k = SESSION_MIN // window
    return ", ".join(f"{i}: {t(SESSION_START_MIN + i * window)}-{t(SESSION_START_MIN + (i + 1) * window)}" for i in range(k))


def write_notes() -> None:
    man = json.loads((NOTES / "MANIFEST.json").read_text())
    checks = pd.read_csv(NOTES / "CHECKS.csv")
    rows = man["series"]
    L_ = ["# Forecasts for the option test (amendment A20)", "",
          f"Written {man['written_utc']} by `experiments/o_forecasts.py` (sha256 `{man['script_sha256'][:16]}...`). No score and no selection: "
          "the files hold forecasts that already existed. The npz files stay on the instance in `data/forecasts_opt/`.", "",
          "## What was exported", "",
          "| series | period | window | days | test days | test windows | first test day | last test day | roots | MB | largest check difference | exported |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L_.append(f"| `{r['series']}` | {r['years']} | {r['window_minutes']} min | {r['days']} | {r['test_days']} | {r['test_windows']} | {r['first_test_date']} | "
                  f"{r['last_test_date']} | {r['n_roots']} | {r['bytes'] / 1e6:.1f} | {r['largest_check_difference']:.1e} | {'yes' if r['exported'] else 'NO'} |")
    roots = {}
    for r in rows:
        roots.setdefault(r["roots"], []).append(r["period"])
    L_ += ["", "Roots (order of the matrices):", ""]
    L_ += [f"- {', '.join(sorted(set(v), key=list(PERIODS).index))}: {k}" for k, v in roots.items()]
    L_ += ["", "Sha256 and sizes: `MANIFEST.csv`. The first test day is day 201 of each series (200 training days, then 20-day blocks).", "",
           "## Where each forecast comes from", "",
           "- `scorer` (dev, f1, f2): the matrices the frozen scorer `experiments/r4_final.py` stored for every test window "
           "(`results/r4_final_forecasts/<period>/<series>/forecasts.npz`); read as they are. For the development series the scorer's "
           "run with all 18 roots (`tick_*`, not `tick_*_xHG`).",
           "- `file` (hold, pre17): the forecast files of round three, `results/forecasts/<series>/<model>.npz`, on the test index of the standard "
           "folds, symmetrised as the scorer does for a file model. The frozen scorer refuses these two prefixes, so it was not called.",
           "- `computed`: only `hold_tick_half`, models `r3_rob_slot` and `r3_avg`, for which no file had been written. `r3_rob_slot` by the calls "
           "of the frozen writer `experiments/r3_rob_final.py` (nothing saved to `results/forecasts`), `r3_avg` as the mean of it and the stored "
           "`r3_eig_aj` (`experiments/r3_avg_final.average`).",
           "- The holdout files of `r3_rob_slot` and `r3_avg` (`hold_tick_w70`, `hold_tick_w35`) were written on 2026-11-29 22:00 to 22:34 UTC by "
           "another task, after round three; they agree per window with the validation run of round three (check below).",
           "- Model names: `har_matrix` is the classical HAR, file name `base_har_arith`; `har_geocorr` is `base_har_geocorr`.", "",
           "| series | " + " | ".join(m for m, _ in MODELS) + " |", "|---" * (1 + len(MODELS)) + "|"]
    for r in rows:
        s = dict(x.split("=") for x in r["sources"].split())
        L_.append(f"| `{r['series']}` | " + " | ".join(s[m] for m, _ in MODELS) + " |")
    L_ += ["", "## Check: Stein loss of the exported matrices against the stored loss", "",
           "The loss is recomputed from the matrices read back from the written file. Differences only; no loss is shown.", "",
           "| series | kind of stored figure | comparisons | largest absolute difference |", "|---|---|---|---|"]
    for (name, kind), g in checks[checks.model != "(realised)"].groupby(["series", "kind"], sort=False):
        L_.append(f"| `{name}` | {kind} | {', '.join(g.model)}: {int(g.compared.iloc[0])} each | {g.largest_abs_difference.max():.1e} |")
    real = checks[checks.model == "(realised)"]
    L_ += ["", f"Realised variances against the scorer's stored diagonal (`sdiag`, dev f1 f2): largest absolute difference {real.largest_abs_difference.max():.1e}.",
           "Where a round-three file of the same model exists (development: all five; f1, f2: `r3_rob_slot`, `r3_avg`) the scorer's matrices "
           "were also compared with it: largest relative difference of an entry "
           + f"{max(max((r['info'].get('scorer_vs_round3_file_max_rel') or {'-': 0}).values()) for r in rows):.1e}.",
           "`r3_avg` on the holdout has no stored loss (amendment A7: not run on the validation names), so none was computed; its matrices are "
           "compared with the mean of the two component forecasts. All rows: `CHECKS.csv`.", "",
           "## Content of `data/forecasts_opt/<series>.npz`", "",
           "W test windows in time order, n roots, M = 5 models (order in `models`).", "",
           "| key | shape | content |", "|---|---|---|",
           "| `roots`, `models`, `source` | n, M, M | names; where each model's forecast comes from |",
           "| `date`, `slot`, `fold`, `test` | W | session date, window of the session (0 = first), test block, row of the series |",
           "| `start_chicago`, `end_chicago` | W | wall time with the offset, e.g. `2025-08-18T08:35:00-0500` |",
           "| `start_utc`, `end_utc`, `start_utc_ns`, `end_utc_ns` | W | the same instants in UTC (text and nanoseconds) |",
           "| `fvar` | M, W, n | forecast variance: diagonal of the forecast matrix |",
           "| `rvar` | W, n | realised variance: diagonal of the realised matrix the scorer uses |",
           "| `rvar_at_floor` | W, n | true where the realised variance is the zero-variance floor (see below) |",
           "| `F` | M, W, n, n | full forecast matrices |",
           "| `C` | W, n, n | realised matrices (with the series' shrinkage) |",
           "| `all_date`, `all_slot`, `all_rvar`, `all_rvar_at_floor` | T (, n) | every window of the series, training days included: for the "
           "60-day slot mean of A20's no-model reference |",
           "| `window_minutes`, `windows_per_day`, `return_seconds`, `estimator`, `shrink`, `unit`, `series`, `period` | scalar | |", "",
           "A forecast of window t is one step ahead: it uses every window before t, the one that ends at the start of t included, so it "
           "exists only at the window's start (the first window of a day: after the last window of the day before). The fitted parameters "
           "come from the days before the 20-day test block (`fold`).", "",
           "## Unit and conversion to an annualised volatility", "",
           "`fvar` and `rvar` are the variance of the log return over the whole window: a sum of squared log returns, not annualised, not per "
           "minute, not in percent. A value of 1e-6 is a standard deviation of 0.1% over the window.", "",
           "- Calendar time (the convention of A20's implied variance): an option with annualised implied volatility s implies the variance "
           "s^2 x L / 525,600 for a window of L minutes (365 days of 1,440 minutes). So v over the window is the annualised volatility "
           "sqrt(v x 525,600 / L).",
           "- Session time: if a year is 252 sessions of 280 minutes, the volatility is sqrt(v x 252 x 280 / L). This ignores the variance "
           "outside 08:35-13:15.", "",
           "| window | calendar: sqrt(v x K) | K | session: sqrt(v x K) | K |", "|---|---|---|---|---|"]
    for w in (70, 140, 35):
        L_.append(f"| {w} min | {np.sqrt(YEAR_MIN / w):.2f} x sqrt(v) | {YEAR_MIN / w:,.1f} | {np.sqrt(252 * SESSION_MIN / w):.2f} x sqrt(v) | {252 * SESSION_MIN / w:,.0f} |")
    L_ += ["", "The two differ by a factor 2.73 in volatility because variance does not accrue evenly over the calendar: these windows are the "
           "active hours of the day and nights and weekends are quiet. A calendar-annualised window volatility can therefore sit above the "
           "option's implied volatility even when the forecast is exact (not measured in this stage); in the comparison of A20, "
           "x = log(f / b), this is a level of x.", "",
           "## Clock times of the windows", "",
           "Session 08:35:00 to 13:15:00 America/Chicago on every day, daylight saving included (the UTC columns move by an hour with it). "
           "Window k covers the seconds [k x 60 L, (k + 1) x 60 L] after 08:35:00; the windows tile the session without gap or overlap and no "
           "return crosses a window boundary or the night.", "",
           "| series | slot: start-end (Chicago) |", "|---|---|"]
    L_ += [f"| `*tick_{b}` ({w} min) | {slots_text(w)} |" for b, w in (("w70", 70), ("half", 140), ("w35", 35))]
    L_ += ["", "## How the realised variance of the tick series is defined", "",
           "Code: `pipeline/ticks.py` (quotes), `spdcov/rk.py` (`quote_grid`, `calendar_cov`), `spdcov/rcov.py` (`realized_cov`), "
           "`experiments/t04_series.py` (shrinkage, floor); the same for all five periods.", "",
           "1. Prices: mid-quotes (bid + ask) / 2 of the vendor's one-second best-bid-offer records of the contract the bar panel holds for the "
           "root on that day. A quote is kept when bid > 0, ask > bid and the spread is at most 10 times the day's median session spread; for "
           "corn, soybeans and wheat only after the 08:30:00 reopening.",
           "2. Grid: the log mid-quote at every whole second from 08:35:00 to 13:15:00 (16,801 points), the last kept quote at or before that "
           "second, looking back to 08:30:00 at most; seconds before the first kept quote take that first quote (a zero return).",
           "3. Returns: over 30 seconds for the 70- and 140-minute series (`cal_mid_30s`), over 15 seconds for the 35-minute series "
           "(`cal_mid_15s`). Not demeaned.",
           "4. Averaged over offsets: for each of the 30 (15) one-second offsets o of the grid, the sum of squared non-overlapping returns that "
           "start o seconds into the window, scaled by window / (covered length) to the full window; the estimate is the mean over the offsets.",
           "5. Shrinkage (1 - a) C + a diag(C) toward the diagonal: a = 0.05 for `tick_w70`, 0 for `tick_half`, 0 or 0.01 for `tick_w35` (table). "
           "It leaves every variance unchanged; only covariances shrink.",
           "6. Floor: a root whose mid-quote did not move inside a window has zero variance; it is set to the smallest positive variance of that "
           "root in the series (limit-locked grains). Such entries are not realised variances: `rvar_at_floor` marks them (and the one genuine "
           "smallest window of that root with them).", "",
           "| series | estimator | return | shrinkage a | floored matrices in the series | entries marked at floor: series / test |", "|---|---|---|---|---|---|"]
    for r in rows:
        L_.append(f"| `{r['series']}` | {r['estimator']} | {r['return_seconds']} s | {r['shrink_to_diagonal']:g} | {r['zero_variance_matrices_in_series']} | "
                  f"{r['entries_at_floor_series']} / {r['entries_at_floor_test']} |")
    L_ += ["", "Against a futures path sampled each minute: both measure the same quantity (the quadratic variation of the log price over the "
           "window), and under a random walk they have the same expectation. They differ in three ways: (a) mid-quote, not trade or settlement "
           "price, so no bid-ask bounce; (b) 30-second (15-second) returns give two (four) times as many terms as one-minute returns and the "
           "mean over offsets uses every second as a starting point, so the sampling error is smaller; (c) short-lived reversals inside a minute raise this figure and not the one-minute one, and "
           "momentum inside a minute does the opposite. The squared return of the window from start to end (what a straddle held over the "
           "window pays on) has the same expectation only if returns are uncorrelated within the window, and is far noisier.", ""]
    (NOTES / "README.md").write_text("\n".join(L_))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="+", default=[])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--notes", action="store_true")
    args = ap.parse_args()
    NOTES.mkdir(parents=True, exist_ok=True)
    if not args.notes:
        names = args.series or all_series()
        mans, checks, failed = [], [], {}
        for name in names:
            try:
                m, rows = export(name, args.jobs)
                mans.append(m)
                checks += rows
            except Exception as e:                             # a series that cannot be read or reproduced is reported, not exported
                failed[name] = f"{type(e).__name__}: {e}"
                print(f"{name}: NOT exported ({failed[name]})", flush=True)
        pd.DataFrame(checks).to_csv(NOTES / "CHECKS.csv", index=False)
        pd.DataFrame([{k: v for k, v in m.items() if k != "info"} for m in mans]).to_csv(NOTES / "MANIFEST.csv", index=False)
        (NOTES / "MANIFEST.json").write_text(json.dumps({
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": "experiments/o_forecasts.py",
            "script_sha256": sha256(Path(__file__)), "models": dict(MODELS), "series": mans, "failed": failed}, indent=1))
    write_notes()
    print(f"notes in {NOTES.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
