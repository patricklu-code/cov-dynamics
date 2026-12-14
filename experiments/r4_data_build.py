"""r4_data: the two earlier periods of amendment A16, built with the frozen pipeline of `pre17_*`.

    f1   2018-11-01 to 2020-10-31   (request 2018-11-01 .. 2020-11-01)
    f2   2016-11-01 to 2018-10-31   (request 2016-11-01 .. 2018-11-01)

No frozen file is edited. This script adds the two periods, at run time, to the tables that the frozen modules
read (spdcov.data.TICK_PERIODS, PANELS and the prefixes of split_name) and then calls the frozen code:

    py -m experiments.r4_data_build panel --period f1        # pipeline.panel (its command line), with the root rule
    py -m experiments.r4_data_build ticks --period f1        # pipeline.ticks extract + consolidate, quotes only
    py -m experiments.r4_data_build series --period f1       # one-second grid, matrices, the seven tick series
    py -m experiments.r4_data_build inventory --period f1    # also --period pre17 (read only), for comparison
    py -m experiments.r4_data_build tables                   # results/r4_data/tables.md from the three inventories
    py -m experiments.r4_data_build series --period pre17 --check-dir /tmp/r4chk
                                                             # the driver against the existing pre17 files (writes
                                                             # only under the check folder)

Other code can use the names after `import experiments.r4_data_build` (the import registers the periods):
`spdcov.data.standard_series("f1_tick_w70")`, `standard_series("f1_daily")`, `panel_for("f1_w70")`.

Root rule (results/r4_data/PLAN.md, written before the data was seen). The panel is built with the 17 roots of
pre17 and the unchanged day rules. If it keeps fewer than 380 days (the threshold of the plan), the root with
the most failing days is removed (ties: the one later in the list) and the panel is rebuilt, until at least 380
days are kept. Every intermediate panel stays on disk as data/panel/bars_1m_<period>_n<roots>.npz.

What is NOT run on f1 / f2 (A16: no forecast, no loss). experiments.t07_holdout.main() is not called: its check
section calls t03_estimators.metrics, which scores window t as a forecast of a proxy of window t + 1
(next_qlike, next_frob_std, next_corr_frob). `series` below makes the same calls as t07_holdout.main() for the
matrices and the series (its sections 1 and 2) and stops there. `noise_rows` is t03_estimators.metrics up to and
without that block and without the cross-estimator distances; `inventory --period pre17` checks that it
reproduces results/t_ticks/pre17/noise_share.csv. Only the shares are written, not the distances.

Outputs: data/panel/bars_1m_<period>*.npz, data/ticks/<period>/, data/cov/<period>_tick_*.npz and
results/r4_data/<period>/ (panel_rule.json, cov_series.csv, cov_series_regularised.json, mechanical_cases.csv,
build.json, inventory.json, series.csv, noise_share.csv).
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "r4_data"
ROOTS17 = ["BTC", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]
PERIODS = {"f1": {"request": ("2018-11-01", "2020-11-01"), "days": ("2018-11-01", "2020-10-31")},
           "f2": {"request": ("2016-11-01", "2018-11-01"), "days": ("2016-11-01", "2018-10-31")}}
MIN_DAYS = 380            # results/CONFIRMATION_PLAN_2.md: 200 training days and at least nine test blocks
PANEL_ARGS = ["--session", "08:35", "13:15", "--flat-window", "70", "--report"]   # the call that built pre17


def panel_path(period: str) -> Path:
    return ROOT / "data" / "panel" / f"bars_1m_{period}.npz"


def register() -> None:
    """Make the frozen modules know f1 and f2: the tick period table, the panel table, the name prefixes."""
    from spdcov import data as sd
    for p in PERIODS:
        sd.TICK_PERIODS[p] = (p + "_", panel_path(p))
        sd.PANELS[p + "_"] = panel_path(p)
    if not getattr(sd.split_name, "_r4", False):
        frozen = sd.split_name

        def split_name(name: str) -> tuple[str, str]:
            for p in PERIODS:
                if name.startswith(p + "_"):
                    return p + "_", name[len(p) + 1:]
            return frozen(name)

        split_name._r4 = True
        sd.split_name = split_name


register()


def use_period(period: str):
    """Set SPDCOV_TICK_PERIOD and import the frozen modules, which read it when they are imported."""
    from spdcov import data as sd
    if period not in sd.TICK_PERIODS:
        raise SystemExit(f"period must be one of {sorted(sd.TICK_PERIODS)}")
    if "spdcov.rk" in sys.modules and sys.modules["spdcov.rk"].PERIOD != period:
        raise SystemExit("one period per process")
    os.environ["SPDCOV_TICK_PERIOD"] = period
    from experiments import t03_estimators as t03
    from experiments import t04_series as t04
    from experiments import t07_holdout as t07
    from experiments import t_common as tc
    from spdcov import rk
    assert rk.PERIOD == period and tc.PANEL == sd.TICK_PERIODS[period][1]
    return sd, rk, tc, t03, t04, t07


# ------------------------------------------------------------------ panel


def job_ids(period: str) -> list[str]:
    """The ohlcv-1m batch jobs of the period, rank 0 then rank 1, from the registries of pipeline.download."""
    start, end = PERIODS[period]["request"]
    key = f"ohlcv-1m|{start}|{end}|{','.join(ROOTS17)}"
    out = []
    for name in ("batch_jobs.json", "batch_jobs_v1.json"):
        job = json.loads((ROOT / "data" / "raw" / name).read_text())[key]
        if not job.get("downloaded"):
            raise SystemExit(f"{key} in {name}: not downloaded yet")
        out.append(job["id"])
    return out


def run_panel(period: str, roots: list[str], out: str) -> dict:
    """pipeline.panel through its own command line (frozen), as for pre17. Returns kept days and failing days by root."""
    start, end = PERIODS[period]["days"]
    cmd = [sys.executable, "-W", "ignore", "-m", "pipeline.panel", *PANEL_ARGS, "--batch-jobs", *job_ids(period),
           "--roots", *roots, "--start", start, "--end", end, "--out", out]
    log = ROOT / "logs" / f"r4_data_panel_{Path(out).stem}.log"
    with open(log, "w") as fh:
        code = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    path = ROOT / out
    z = np.load(path)
    kept = int(len(z["dates"]))
    rep = path.with_name(path.stem + "_report.json")
    if code == 0 and rep.exists():
        r = json.loads(rep.read_text())
        fails, weekdays = r["dropped_days_by_root"], r["weekdays_with_data"]
    else:   # the builder's report needs at least one kept day; its table of dropped days is written before it
        d = pd.read_csv(path.with_name(path.stem + "_dropped_days.csv"))
        text = d["assets_failing"].fillna("")
        fails = {r: int(text.str.contains(rf"(?:^| ){r}\(", regex=True).sum()) for r in roots}
        weekdays = int(len(d)) + kept
    return {"out": out, "roots": list(roots), "n_roots": len(roots), "exit_code": code, "weekdays_with_data": int(weekdays), "kept": kept,
            "first_kept": str(z["dates"][0]) if kept else None, "last_kept": str(z["dates"][-1]) if kept else None,
            "failing_days_by_root": {r: int(fails[r]) for r in roots}, "command": " ".join(cmd[1:]), "log": str(log.relative_to(ROOT))}


def cmd_panel(period: str) -> None:
    out_dir = RES / period
    out_dir.mkdir(parents=True, exist_ok=True)
    roots, trail = list(ROOTS17), []
    while True:
        step = run_panel(period, roots, f"data/panel/bars_1m_{period}_n{len(roots)}.npz")
        trail.append(step)
        print(f"{period} n={len(roots)}: {step['kept']} of {step['weekdays_with_data']} weekdays kept "
              f"({step['first_kept']} .. {step['last_kept']}); failing days {step['failing_days_by_root']}", flush=True)
        if step["kept"] >= MIN_DAYS or len(roots) <= 2:
            break
        fails = step["failing_days_by_root"]
        worst = max(roots, key=lambda r: (fails[r], roots.index(r)))
        step["removed_next"] = worst
        print(f"  below {MIN_DAYS} days: removing {worst} ({fails[worst]} failing days)", flush=True)
        roots.remove(worst)
    final = run_panel(period, roots, f"data/panel/bars_1m_{period}.npz")
    a, b = np.load(ROOT / trail[-1]["out"]), np.load(panel_path(period))
    same = all(np.array_equal(a[k], b[k]) for k in a.files)
    summary = {"period": period, "rule": f"17 roots; below {MIN_DAYS} kept days the root with the most failing days is removed (ties: later in the list)",
               "min_days": MIN_DAYS, "steps": trail, "final": final, "final_equals_last_step": bool(same),
               "roots_kept": roots, "roots_removed": [r for r in ROOTS17 if r not in roots], "passes": bool(final["kept"] >= MIN_DAYS)}
    (out_dir / "panel_rule.json").write_text(json.dumps(summary, indent=1))
    for suffix in ("_dropped_days.csv", "_dropped_reasons.csv", "_report.json"):
        for step in trail + [final]:
            src = (ROOT / step["out"]).with_name(Path(step["out"]).stem + suffix)
            if src.exists():
                (out_dir / src.name).write_bytes(src.read_bytes())
    print(f"{period}: panel {final['out']}, {len(roots)} roots, {final['kept']} days, removed {summary['roots_removed']}, "
          f"equal to the last step: {same}", flush=True)


# ------------------------------------------------------------------ tick tables (quotes only)


def cmd_ticks(period: str, jobs: int) -> None:
    use_period(period)
    import joblib
    from pipeline import ticks
    assert ticks.PERIOD == period and ticks.TICKS == ROOT / "data" / "ticks" / period
    # worker processes are forks of this one, so they see the registered periods (a fresh interpreter would not)
    config = getattr(joblib, "parallel_config", None) or joblib.parallel_backend
    for command in ("extract", "consolidate"):
        sys.argv = ["pipeline.ticks", command, "--kinds", "quotes", "--jobs", str(jobs)]
        with config(backend="multiprocessing"):
            ticks.main()


# ------------------------------------------------------------------ series: sections 1 and 2 of t07_holdout.main()


def cmd_series(period: str, check_dir: str | None) -> None:
    sd, rk, tc, t03, t04, t07 = use_period(period)
    from spdcov.data import SIX
    t0 = time.time()
    check = Path(check_dir) if check_dir else None
    if check is None and period not in PERIODS:
        raise SystemExit("an existing period is only rebuilt into a check folder (--check-dir)")
    out_dir = RES / period if check is None else check / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cov_dir = rk.COV
    if check is not None:      # nothing of the existing period is written: matrices and series go to the check folder
        t03.EST_DIR = t04.EST_DIR = check / "est"
        cov_dir = check / "cov"
        rk.save_cov_series = functools.partial(rk.save_cov_series, base=cov_dir)
    t03.EST_DIR.mkdir(parents=True, exist_ok=True)
    dates = np.load(tc.PANEL)["dates"]
    n_days = len(dates)
    roots = tc.roots_all()
    full = t07.full_panel(roots)
    panels = {full: roots}
    no_six = [r for r in SIX if r not in roots]
    if not no_six:
        panels["six"] = SIX
    aliases = {alias: cfg for alias, cfg in t07.alias_configs(full).items() if cfg[0] in panels}
    skipped = [tc.PREFIX + alias for alias, cfg in t07.alias_configs(full).items() if cfg[0] not in panels]
    q = tc.quote_grid_cached(rebuild=check is None)
    assert q.shape == (n_days, rk.SESSION_S + 1, len(roots))
    print(f"period '{period}': {n_days} days, {len(roots)} roots, series {tc.PREFIX}tick_*; not built: {skipped or 'none'}", flush=True)
    print(f"quote grid {q.shape}, NaN share {np.isnan(q).mean():.6f}", flush=True)

    # 1. the matrices
    configs = sorted({(panel, w) for panel, w, _ in aliases.values()})
    for panel, w in configs:
        np.savez(t03.EST_DIR / f"{panel}_w{w}.npz", **t07.compute(panel, panels[panel], w))
        print(f"computed {panel} window {w} ({t04.main_for(w)}): {time.time() - t0:.0f} s", flush=True)

    # 2. the series, with the rules of t04_series
    rows, cases = [], []
    grid_rows, late = t07.grid_cases(dates, roots)
    cases += grid_rows
    for alias, (panel, w, shrink) in aliases.items():
        name = tc.PREFIX + alias
        row = t04.build(t04.main_for(w), panel, w, shrink, name, dates, panels[panel])
        row["shrink_rule"] = "needed (data-dependent rule)" if shrink is None else "constant of the bar configuration"
        rows.append(row)
        cases += t07.zero_variance_cases(name, panel, w, dates, panels[panel])
    flagged = {r["name"]: r.pop("_flagged") for r in rows}
    df = pd.DataFrame(rows)
    equal = {}
    for name in df.name:
        s = sd.standard_series(name) if check is None else rk.load_cov_series(name, cov_dir)
        ev = np.linalg.eigvalsh(s.cov)
        assert (ev[:, 0] > 0).all(), f"{name}: not positive definite"
        assert len(s) == s.per_day * n_days and [str(d) for d in s.dates] == [str(d) for d in dates], name
        df.loc[df.name == name, "min_eigenvalue_over_max"] = float((ev[:, 0] / ev[:, -1]).min())
        if check is not None:  # against the file that the frozen run wrote
            old = np.load(rk.COV / f"{name}.npz")
            new = np.load(cov_dir / f"{name}.npz")
            equal[name] = bool(all(np.array_equal(old[k], new[k]) for k in old.files if k != "extra") and set(old.files) == set(new.files))
    df.to_csv(out_dir / "cov_series.csv", index=False)
    (out_dir / "cov_series_regularised.json").write_text(json.dumps({k: v for k, v in flagged.items() if v}, indent=1))
    cs = pd.DataFrame(cases, columns=["series", "rule", "date", "slot", "asset"])
    cs.to_csv(out_dir / "mechanical_cases.csv", index=False)
    (out_dir / "build.json").write_text(json.dumps({
        "period": period, "roots": roots, "full_panel": full, "days": n_days, "first_date": str(dates[0]), "last_date": str(dates[-1]),
        "series": list(df.name), "not_built": skipped, "six_asset_roots_missing": no_six,
        "quote_grid_nan_share": float(np.isnan(q).mean()), "first_quote_after_session_start": late,
        "mechanical_cases_by_rule_and_series": cs.groupby(["series", "rule"]).size().reset_index(name="n").to_dict("records") if len(cs) else [],
        "equal_to_existing_files": equal, "seconds": time.time() - t0}, indent=1))
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3g}".format):
        print(df.drop(columns=["description", "panel", "needed_shrink", "per_day"]).to_string(index=False))
    if check is not None:
        print("equal to the existing files:", equal, flush=True)
        assert all(equal.values()) and len(equal) == len(t04.ALIASES), "the driver does not reproduce the existing series"
    print(f"done in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ inventory


def noise_rows(t03, t04, panel: str, window: int, sim: pd.DataFrame) -> list[dict]:
    """The split-half noise share of t03_estimators.metrics for the bars and the delivered estimator: its lines
    up to the next-window block (not run here). Only shares are returned."""
    from spdcov.rcov import shrink_to_diagonal
    z = np.load(t03.EST_DIR / f"{panel}_w{window}.npz")
    rows = []
    for name in ("bar_1m", t04.main_for(window)):
        c = z[name]
        days, k, n, _ = c.shape
        ok = np.isfinite(c).all((1, 2, 3))
        row = {"panel": panel, "window": window, "estimator": name, "days": int(ok.sum()), "matrices": int(ok.sum() * k)}
        i0, i1 = t03.consecutive_pairs(ok, k)
        a, b = z[name + "_a"], z[name + "_b"]
        for s in (t03.SHRINK, 0.0):
            tag = f"_s{s:g}"
            cs = shrink_to_diagonal(c, s) if s else c
            if s == 0.0 and not t03.usable(cs[ok]).all():
                continue
            con = t03.d2(cs[i0], cs[i1])
            row["consec_used" + tag] = float(np.isfinite(con).mean())
            consec = float(np.nanmean(con))
            ha, hb = (shrink_to_diagonal(a, s), shrink_to_diagonal(b, s)) if s else (a, b)
            split = t03.d2(ha[ok], hb[ok])
            row["split_used" + tag] = float(np.isfinite(split).mean())
            if row["split_used" + tag] < 0.9:
                continue
            split_d2 = float(np.nanmean(split))
            cross = 0.25 * (t03.d2(ha[i0], hb[i1]) + t03.d2(hb[i0], ha[i1]) + t03.d2(ha[i0], ha[i1]) + t03.d2(hb[i0], hb[i1]))
            cross_d2 = float(np.nanmean(cross))
            row["noise_share_half" + tag] = split_d2 / cross_d2
            row["noise_share_additive" + tag] = 1.0 - (cross_d2 - split_d2) / consec
            f = sim[(sim.panel == panel) & (sim.window == window) & (sim.estimator == t03.SIM_NAME.get(name, name))]
            col = "split_over_indep" + tag
            if len(f) and col in f and np.isfinite(f[col].iloc[0]):
                row["sim_factor" + tag] = float(f[col].iloc[0])
                row["noise_share_sim" + tag] = split_d2 / row["sim_factor" + tag] / consec
        rows.append(row)
    return rows


def vendor_conditions(z, first: str, last: str, fresh: np.ndarray | None = None) -> list[dict]:
    """Days of the period that the vendor does not mark `available` (condition.json of the batch jobs), with what
    the panel did with them: kept or not and, when kept, the lowest share of minutes with a trade and the longest
    run of minutes without one over the roots, and (with `fresh`, the share of session seconds with a new valid
    quote per day and root) the lowest ratio of the day's share to the root's median. The rules do not read the marks."""
    marks: dict[str, dict] = {}
    for schema in ("ohlcv-1m", "bbo-1s"):
        for f in sorted((ROOT / "data" / "raw" / "GLBX.MDP3" / schema).glob("*/condition.json")):
            try:
                rows = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            for r in rows:
                if first <= str(r.get("date")) <= last and r.get("condition") != "available":
                    marks.setdefault(str(r["date"]), {})[schema] = r.get("condition")
    dates = [str(d) for d in z["dates"]]
    roots = [str(r) for r in z["roots"]]
    out = []
    for day in sorted(marks):
        row = {"date": day, "weekday": pd.Timestamp(day).day_name(), **marks[day], "kept": day in dates}
        if row["kept"]:
            t = z["traded"][dates.index(day)]                         # (minutes, roots)
            gap = []
            for i in range(t.shape[1]):
                run = best = 0
                for x in t[:, i]:
                    run = 0 if x else run + 1
                    best = max(best, run)
                gap.append(best)
            act = t.mean(0)
            row.update({"lowest_traded_share": float(act.min()), "lowest_traded_share_root": roots[int(act.argmin())],
                        "longest_gap_minutes": int(max(gap)), "longest_gap_root": roots[int(np.argmax(gap))]})
            if fresh is not None:
                ratio = fresh[dates.index(day)] / np.median(fresh, axis=0)
                row.update({"lowest_quote_share_over_root_median": float(ratio.min()), "lowest_quote_share_root": roots[int(ratio.argmin())]})
        out.append(row)
    return out


def cmd_inventory(period: str) -> None:
    sd, rk, tc, t03, t04, t07 = use_period(period)
    from experiments import t08_pre_checks as t08
    from spdcov.data import SIX
    t0 = time.time()
    out_dir = RES / period
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(tc.PANEL)
    dates, roots = z["dates"], [str(r) for r in z["roots"]]
    full = t07.full_panel(roots)
    rep_path = tc.PANEL.with_name(tc.PANEL.stem + "_report.json")
    rep = json.loads(rep_path.read_text())
    panel = {"file": str(tc.PANEL.relative_to(ROOT)), "roots": roots, "n_roots": len(roots), "minutes_per_day": int(z["ret"].shape[1]),
             "first_weekday": rep["first_day"], "last_weekday": rep["last_day"], "weekdays_with_data": rep["weekdays_with_data"],
             "kept": rep["kept"], "dropped": rep["dropped"], "first_kept": str(dates[0]), "last_kept": str(dates[-1]),
             "kept_by_year": rep["kept_by_year"], "dropped_days_by_rule": rep["dropped_days_by_rule"],
             "dropped_days_by_root": rep["dropped_days_by_root"], "dropped_days_one_root_only": rep["dropped_days_one_root_only"],
             "dropped_days_by_number_of_roots_failing": rep["dropped_days_by_number_of_roots_failing"],
             "walk_forward_test_blocks_of_20": max(0, (rep["kept"] - 200) // 20), "days_after_training": max(0, rep["kept"] - 200),
             "finite": bool(np.isfinite(z["ret"]).all()), "days_on_second_ranked": {r: int((z["rank"][:, i] == 1).sum()) for i, r in enumerate(roots)},
             "traded_share": {r: rep["per_root"][r]["traded_share"] for r in roots},
             "zero_return_share": {r: rep["per_root"][r]["zero_return_share"] for r in roots}}

    # every name of the period, described by the code that described pre17 (loads, symmetric, positive definite, ...)
    rows = [t08.describe(tc.PREFIX + base, tc.PANEL) for base in t08.BASES + sd.TICK_CONFIGS]
    for row in rows:
        if not row["loads"]:
            row["error"] = row["error"].replace("\n", " ")[:160]

    # zero and missing variances before any floor or shrinkage, from the stored matrices of the build
    variances, noise, bar_cases = [], [], []
    panels = {full: roots, "six": SIX}
    sim = t07.sim_for(full)
    est_files = sorted(t03.EST_DIR.glob("*_w*.npz"))
    for f in est_files:
        pname, w = f.stem.split("_w")[0], int(f.stem.split("_w")[1])
        e = np.load(f)
        for est in ("bar_1m", t04.main_for(w)):
            c = e[est]
            v = np.diagonal(c, axis1=-2, axis2=-1)
            fin = np.isfinite(c).all((-1, -2))
            zero = v <= 0
            by_root = {panels[pname][i]: int(zero[..., i].sum()) for i in range(v.shape[-1]) if zero[..., i].any()}
            variances.append({"panel": pname, "window": w, "estimator": est, "matrices": int(fin.size), "variances": int(v.size),
                              "missing_matrices": int((~fin).sum()), "zero_variances": int(zero.sum()),
                              "share_zero_variances": float(zero.mean()), "matrices_with_a_zero_variance": int(zero.any(-1).sum()),
                              "zero_by_root": json.dumps(by_root)})
            base = {(full, 280): "daily", (full, 140): "half", (full, 70): "w70", ("six", 35): "six35"}.get((pname, w))
            if est == "bar_1m" and base:   # the windows that make a bar series singular (the bar series have no floor)
                bar_cases += [{"series": tc.PREFIX + base, "date": str(dates[d]), "slot": int(s), "asset": panels[pname][i]}
                              for d, s, i in zip(*np.nonzero(zero))]
        noise += noise_rows(t03, t04, pname, w, sim)
    ns = pd.DataFrame(noise)
    check = None
    old = ROOT / "results" / "t_ticks" / period / "noise_share.csv"
    if old.exists():   # a period built by the frozen run: this copy of the noise share against its table
        o = pd.read_csv(old)
        o = o[o.period == t07.PERIOD_LABEL.get(period, period)]
        m = ns.merge(o, on=["panel", "window", "estimator"], suffixes=("", "_frozen"))
        cols = [c for c in ns.columns if c.startswith("noise_share") or c.startswith("sim_factor")]
        diff = {c: float(np.nanmax(np.abs(m[c] - m[c + "_frozen"]))) for c in cols if c + "_frozen" in m}
        nan_same = all(bool((m[c].isna() == m[c + "_frozen"].isna()).all()) for c in cols if c + "_frozen" in m)
        check = {"rows_compared": int(len(m)), "rows_here": int(len(ns)), "max_abs_difference": diff, "missing_values_agree": nan_same}
        print("noise share against the frozen table:", check, flush=True)

    build = out_dir / "build.json"
    fresh_path = tc.TICKS / "grid_quotes_fresh.npy"
    quotes = None
    grid = tc.TICKS / "grid_quotes.npy"
    if grid.exists():
        g = np.load(grid, mmap_mode="r")
        stats = pd.read_csv(tc.TICKS / "stats_quotes.csv")
        have = stats.groupby("root")["have"].sum()
        quotes = {"grid_shape": list(g.shape), "grid_nan_share": float(np.isnan(g).mean()),
                  "days_with_quotes_by_root": {r: int(have[r]) for r in roots}, "days": int(len(dates))}
    inv = {"period": period, "prefix": tc.PREFIX, "panel": panel, "series": rows, "variances": variances, "bar_zero_variance_windows": bar_cases,
           "vendor_conditions": vendor_conditions(z, rep["first_day"], rep["last_day"],
                                                  np.load(fresh_path) if fresh_path.exists() else None),
           "noise_share": ns.to_dict("records"), "noise_share_check_against_frozen_table": check, "quotes": quotes,
           "build": json.loads(build.read_text()) if build.exists() else None, "seconds": time.time() - t0}
    (out_dir / "inventory.json").write_text(json.dumps(inv, indent=1, default=str))
    pd.DataFrame(rows).to_csv(out_dir / "series.csv", index=False)
    ns.to_csv(out_dir / "noise_share.csv", index=False)
    pd.DataFrame(variances).to_csv(out_dir / "variances.csv", index=False)
    with pd.option_context("display.width", 280, "display.max_rows", 200, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        show = ["name", "loads", "matrices", "n", "days", "shrink", "symmetric", "positive_definite", "min_eigenvalue_over_max", "cond_median",
                "cond_p99", "cond_max", "above_1000_before_shrinkage", "zero_variance_floored", "needed_shrink", "dates_equal_panel"]
        df = pd.DataFrame(rows)
        print(df[[c for c in show if c in df]].to_string(index=False))
        print(pd.DataFrame(variances).drop(columns=["zero_by_root"], errors="ignore").to_string(index=False))
        print(ns[[c for c in ns if c in ("panel", "window", "estimator") or c.startswith("noise_share")]].to_string(index=False))
    print(f"{period}: {panel['kept']} days, {len(roots)} roots, inventory in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ tables for INVENTORY.md


def fmt(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    if isinstance(x, bool) or isinstance(x, np.bool_):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.{digits}g}"
    return str(x)


def cmd_tables(periods: list[str]) -> None:
    inv = {p: json.loads((RES / p / "inventory.json").read_text()) for p in periods if (RES / p / "inventory.json").exists()}
    ps = list(inv)
    lines = ["<!-- written by experiments/r4_data_build.py tables -->", "", "### Panels", "",
             "| | " + " | ".join(f"`{inv[p]['prefix']}*`" for p in ps) + " |", "|---" * (len(ps) + 1) + "|"]
    rows = [("panel file", lambda v: f"`{v['file']}`"), ("roots", lambda v: f"{v['n_roots']}: {' '.join(v['roots'])}"),
            ("weekdays with data", lambda v: f"{v['weekdays_with_data']} ({v['first_weekday']} to {v['last_weekday']})"),
            ("days kept", lambda v: f"**{v['kept']}** ({', '.join(f'{y}: {n}' for y, n in v['kept_by_year'].items())})"),
            ("first and last kept day", lambda v: f"{v['first_kept']}, {v['last_kept']}"), ("days dropped", lambda v: str(v["dropped"])),
            ("dropped, by rule (a day can fail several)", lambda v: ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in v["dropped_days_by_rule"].items())),
            ("dropped with three or more roots failing", lambda v: str(sum(n for k, n in v["dropped_days_by_number_of_roots_failing"].items() if int(k) >= 3))),
            ("dropped, one root alone", lambda v: ", ".join(f"{r} {n}" for r, n in v["dropped_days_one_root_only"].items() if n) or "none"),
            ("failing days by root", lambda v: ", ".join(f"{r} {n}" for r, n in v["dropped_days_by_root"].items())),
            ("one-minute returns per day", lambda v: str(v["minutes_per_day"])),
            ("walk-forward: days after 200 training days, blocks of 20", lambda v: f"{v['days_after_training']}, {v['walk_forward_test_blocks_of_20']}")]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(inv[p]["panel"]) for p in ps) + " |")

    lines += ["", "### Series", ""]
    cols = [("name", "name"), ("kind", "kind"), ("n", "roots"), ("window", "window, min"), ("days", "days"), ("matrices", "matrices"),
            ("finite", "finite"), ("symmetric", "symmetric"), ("positive_definite", "positive definite"),
            ("min_eigenvalue_over_max", "smallest / largest eigenvalue, min"), ("shrink", "shrinkage"), ("needed_shrink", "rule needs"),
            ("cond", "condition number: median / 99% / max"), ("above_1000_before_shrinkage", "above 1,000 before shrinkage"),
            ("zero", "matrices with a zero variance")]
    for base in ["daily", "half", "w70", "six35", "tick_daily", "tick_half", "tick_w70", "tick_w35", "tick_w15", "tick_six35", "tick_six15"]:
        lines += [f"`*_{base}`", "", "| " + " | ".join(h for _, h in cols) + " |", "|---" * len(cols) + "|"]
        for p in ps:
            r = next((x for x in inv[p]["series"] if x["name"] == inv[p]["prefix"] + base), None)
            if r is None:
                continue
            if not r["loads"]:
                lines.append(f"| `{r['name']}` | does not exist: {r['error']} |" + " |" * (len(cols) - 2))
                continue
            cells = []
            for key, _ in cols:
                if key == "name":
                    cells.append(f"`{r['name']}`")
                elif key == "cond":
                    cells.append(f"{fmt(r['cond_median'])} / {fmt(r['cond_p99'])} / {fmt(r['cond_max'])}")
                elif key == "zero":
                    cells.append(f"{fmt(r['zero_variance_floored'])} floored" if r["kind"] == "ticks" else fmt(r.get("zero_variance_before")))
                elif key == "min_eigenvalue_over_max":
                    cells.append(f"{r[key]:.1e}")
                else:
                    cells.append(fmt(r.get(key)))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["### Zero and missing variances before any floor or shrinkage", "",
              "| panel | window | estimator | " + " | ".join(f"`{inv[p]['prefix']}*`: matrices, missing, zero variances (share), by root" for p in ps) + " |",
              "|---" * (3 + len(ps)) + "|"]
    keys = sorted({(("six" if v["panel"] == "six" else "all"), -v["window"], v["estimator"]) for p in ps for v in inv[p]["variances"]})
    for pan, w, est in keys:
        cells = []
        for p in ps:
            v = next((x for x in inv[p]["variances"] if ("six" if x["panel"] == "six" else "all") == pan and x["window"] == -w and x["estimator"] == est), None)
            cells.append("not built" if v is None else f"{v['matrices']:,}, {v['missing_matrices']}, {v['zero_variances']} ({v['share_zero_variances']:.2e})"
                         + (f", {' '.join(f'{r} {n}' for r, n in json.loads(v['zero_by_root']).items())}" if v["zero_variances"] else ""))
        lines.append(f"| {'six' if pan == 'six' else 'all roots'} | {-w} | {est} | " + " | ".join(cells) + " |")

    lines += ["", "### Split-half noise share (calibrated with the first-period simulation factor; additive estimate in brackets)", "",
              "| panel | window | estimator | shrinkage | " + " | ".join(f"`{inv[p]['prefix']}*`" for p in ps) + " |", "|---" * (4 + len(ps)) + "|"]
    for pan, w, est in keys:
        for tag in ("_s0.05", "_s0"):
            cells = []
            for p in ps:
                v = next((x for x in inv[p]["noise_share"] if ("six" if x["panel"] == "six" else "all") == pan and x["window"] == -w and x["estimator"] == est), None)
                a, b = (v or {}).get("noise_share_sim" + tag), (v or {}).get("noise_share_additive" + tag)
                ok = lambda x: x is not None and np.isfinite(x)
                cells.append("not built" if v is None else (f"{a:.2f}" if ok(a) else "-") + (f" ({b:.2f})" if ok(b) else " (-)"))
            if any(c not in ("not built", "- (-)") for c in cells):
                lines.append(f"| {'six' if pan == 'six' else 'all roots'} | {-w} | {est} | {tag[2:]} | " + " | ".join(cells) + " |")
    lines += ["", "### Days the vendor does not mark `available` (condition.json of the batch jobs)", "",
              "| series | date | weekday | ohlcv-1m | bbo-1s | in the panel | lowest share of minutes with a trade (root) | longest run without a trade, minutes (root) "
              "| lowest share of seconds with a new quote over the root's median (root) |", "|---" * 9 + "|"]
    for p in ps:
        for r in inv[p].get("vendor_conditions", []):
            kept = r["kept"]
            lines.append(f"| `{inv[p]['prefix']}*` | {r['date']} | {r['weekday']} | {r.get('ohlcv-1m', '')} | {r.get('bbo-1s', '')} | {'kept' if kept else 'no'} | "
                         + (f"{r['lowest_traded_share']:.2f} ({r['lowest_traded_share_root']}) | {r['longest_gap_minutes']} ({r['longest_gap_root']}) | "
                            + (f"{r['lowest_quote_share_over_root_median']:.2f} ({r['lowest_quote_share_root']}) |" if "lowest_quote_share_root" in r else " |")
                            if kept else " | | |"))
    (RES / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["panel", "ticks", "series", "inventory", "tables", "ready"])
    ap.add_argument("--period", default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--check-dir", default=None, help="series: rebuild an existing period into this folder and compare")
    ap.add_argument("--periods", nargs="+", default=["f1", "f2", "pre17"], help="tables: the periods, in column order")
    args = ap.parse_args()
    if args.command == "tables":
        return cmd_tables(args.periods)
    if args.command == "ready":   # exit code 0 once both bbo-1s jobs of the period are downloaded (for a waiting shell loop)
        start, end = PERIODS[args.period]["request"]
        key = f"bbo-1s|{start}|{end}|{','.join(ROOTS17)}"
        done = [json.loads((ROOT / "data" / "raw" / name).read_text()).get(key, {}).get("downloaded", False)
                for name in ("batch_jobs.json", "batch_jobs_v1.json")]
        raise SystemExit(0 if all(done) else 1)
    if args.command in ("panel", "ticks") and args.period not in PERIODS:
        raise SystemExit(f"--period must be one of {sorted(PERIODS)}")
    if args.command == "panel":
        cmd_panel(args.period)
    elif args.command == "ticks":
        cmd_ticks(args.period, args.jobs)
    elif args.command == "series":
        cmd_series(args.period, args.check_dir)
    else:
        cmd_inventory(args.period)


if __name__ == "__main__":
    main()
