"""r5_data: the three earlier bar-only periods of amendment A18 (g1, g2, g3), built with the frozen panel builder.

    py -m experiments.r5_data_build panel --period g1       # pipeline.panel with the root rule of results/r5_data/PLAN.md
    py -m experiments.r5_data_build check                   # the nine names load, are finite, symmetric, positive definite
    py -m experiments.r5_data_build inventory --period g1   # also f1, f2 (read only), for comparison
    py -m experiments.r5_data_build tables                  # results/r5_data/tables.md from the inventories
    py -m experiments.r5_data_build emptycheck              # the no-file case on the f2 jobs, written to /tmp only

No frozen file is edited. Nothing here forecasts, fits, scores or compares matrices: the inventory holds counts,
dates, eigenvalue ratios of single matrices and zero variances.

Root rule (results/r5_data/PLAN.md = results/r4_data/PLAN.md, written before the data). The panel is built with
the 17 roots and the day rules of f1, f2. If it keeps fewer than 380 days, the root with the most failing days is
removed (ties: the one later in the list) and the panel is rebuilt, until at least 380 days are kept. Every
intermediate panel stays on disk as data/panel/bars_1m_<period>_n<roots>.npz. Stop: a panel of 8 roots below 380
days ends the period; no final panel is written then.

The no-file case (PLAN.md). The frozen builder stops with `FileNotFoundError: no ohlcv-1m files for ROOT.v.rank`
when the batch jobs hold no file for a root (bitcoin and RTY before 2017). Every step is first run through the
frozen command line; only if it stops with that error the step is run by `builder-empty`: the frozen
pipeline.panel.main() with the same arguments, where the loader returns a table without bars for a root and rank
that has no file. The builder treats that root as on any day without bars. The step records which way built it.

Outputs: data/panel/bars_1m_<period>*.npz (with the builder's csv / json next to them), logs/r5_data_*.log and
results/r5_data/<period>/ (panel_rule.json, the builder's dropped-day tables and reports, inventory.json),
results/r5_data/check.json, results/r5_data/tables.md.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import r5_periods
from experiments.r5_periods import PERIODS, ROOT

RES = ROOT / "results" / "r5_data"
R4 = ROOT / "results" / "r4_data"
ROOTS17 = ["BTC", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]
MIN_DAYS = 380            # results/CONFIRMATION_PLAN_2.md: 200 training days and at least nine test blocks
MIN_ROOTS = 8             # the task: a period that does not reach 380 days with at least 8 roots stops
PANEL_ARGS = ["--session", "08:35", "13:15", "--flat-window", "70", "--report"]   # the call that built pre17, f1, f2
RULES = ("low_activity", "long_gap", "no_price", "two_contracts", "flat_window")
OWN_OUT = re.compile(r"^data/panel/bars_1m_g[123](_n\d+)?\.npz$")
F_PERIODS = {"f1": {"request": ("2018-11-01", "2020-11-01"), "days": ("2018-11-01", "2020-10-31")},
             "f2": {"request": ("2016-11-01", "2018-11-01"), "days": ("2016-11-01", "2018-10-31")}}
NO_FILE = "FileNotFoundError: no ohlcv-1m files for"


# ------------------------------------------------------------------ panel


def job_ids(period: str) -> list[str]:
    """The ohlcv-1m batch jobs of the period, rank 0 then rank 1. g periods: the registries of experiments.r5_download;
    f periods: the registries of pipeline.download (read only)."""
    own = period in PERIODS
    start, end = (PERIODS if own else F_PERIODS)[period]["request"]
    key = f"ohlcv-1m|{start}|{end}|{','.join(ROOTS17)}"
    out = []
    for name in (("r5_batch_jobs.json", "r5_batch_jobs_v1.json") if own else ("batch_jobs.json", "batch_jobs_v1.json")):
        job = json.loads((ROOT / "data" / "raw" / name).read_text())[key]
        if not job.get("downloaded"):
            raise SystemExit(f"{key} in {name}: not downloaded yet")
        out.append(job["id"])
    return out


def builder_empty(argv: list[str]) -> None:
    """The frozen pipeline.panel.main() with `argv`; a root and rank without any file gets a table without bars."""
    from pipeline import panel as pp
    frozen = pp.load_root

    def load_root(root: str, rank: int = 0, jobs: list[str] | None = None) -> pd.DataFrame:
        try:
            return frozen(root, rank, jobs)
        except FileNotFoundError as exc:
            if not str(exc).startswith("no ohlcv-1m files for"):
                raise
            print(f"r5 empty table: {root}.v.{rank}", flush=True)
            return pd.DataFrame({"instrument_id": np.zeros(0, np.uint32), "close": np.zeros(0, float), "volume": np.zeros(0, np.uint64)},
                                index=pd.DatetimeIndex([], tz=pp.TZ, name="ts_event"))

    pp.load_root = load_root
    sys.argv = ["pipeline.panel", *argv]
    pp.main()


def read_step(path: Path, roots: list[str]) -> dict:
    """Kept days and failing days by root and rule of a built panel, from the builder's own files."""
    z = np.load(path)
    kept = int(len(z["dates"]))
    dropped = pd.read_csv(path.with_name(path.stem + "_dropped_days.csv"))
    rs = pd.read_csv(path.with_name(path.stem + "_dropped_reasons.csv"), dtype={"root": str})
    year = rs["date"].astype(str).str[:4]
    out = {"weekdays_with_data": int(len(dropped)) + kept, "kept": kept, "dropped": int(len(dropped)),
           "first_kept": str(z["dates"][0]) if kept else None, "last_kept": str(z["dates"][-1]) if kept else None,
           "failing_days_by_root": {r: int((rs.root == r).sum()) for r in roots},
           "failing_days_by_root_and_rule": {r: {k: int(rs.loc[rs.root == r, k].astype(bool).sum()) for k in RULES} for r in roots},
           "failing_days_by_root_and_year": {r: {str(y): int(n) for y, n in year[rs.root == r].value_counts().sort_index().items()} for r in roots},
           "weekdays_by_year": {str(y): int(n) for y, n in pd.concat([dropped["date"].astype(str).str[:4], pd.Series([str(d)[:4] for d in z["dates"]])])
                                .value_counts().sort_index().items()}}
    rep = path.with_name(path.stem + "_report.json")
    if rep.exists():   # the builder's report is written only when at least one day is kept
        r = json.loads(rep.read_text())
        out["equal_to_builder_report"] = bool(r["dropped_days_by_root"] == out["failing_days_by_root"] and r["kept"] == kept
                                              and r["weekdays_with_data"] == out["weekdays_with_data"])
    return out


def run_panel(days: tuple[str, str], jobs: list[str], roots: list[str], out: str, tag: str = "r5_data_panel") -> dict:
    """One call of the frozen builder (its command line, as for f1 / f2; `builder-empty` only after the no-file stop)."""
    if not (OWN_OUT.match(out) or out.startswith("/tmp/")):
        raise SystemExit(f"{out}: not an output of r5_data")
    path = ROOT / out
    if path.exists():
        raise SystemExit(f"{path} exists: nothing is overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    args = [*PANEL_ARGS, "--batch-jobs", *jobs, "--roots", *roots, "--start", days[0], "--end", days[1], "--out", out]
    cmd = [sys.executable, "-W", "ignore", "-m", "pipeline.panel", *args]
    log = ROOT / "logs" / f"{tag}_{path.stem}.log"
    with open(log, "w") as fh:
        code = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    built_by, empty = "frozen command line", []
    if code != 0 and not path.exists() and NO_FILE in log.read_text():
        cmd = [sys.executable, "-W", "ignore", "-m", "experiments.r5_data_build", "builder-empty", *args]
        log = ROOT / "logs" / f"{tag}_{path.stem}_empty.log"
        with open(log, "w") as fh:
            code = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        empty = [line.split(": ")[1] for line in log.read_text().splitlines() if line.startswith("r5 empty table: ")]
        built_by = "frozen pipeline.panel.main(), table without bars for the roots without files"
    if not path.exists():
        raise SystemExit(f"{out}: the builder wrote no panel (exit {code}); see {log}")
    return {"out": out, "roots": list(roots), "n_roots": len(roots), "built_by": built_by, "no_file": empty, "exit_code": code,
            **read_step(path, roots), "command": " ".join(cmd[1:]), "log": str(log.relative_to(ROOT))}


def cmd_panel(period: str) -> None:
    out_dir = RES / period
    out_dir.mkdir(parents=True, exist_ok=True)
    days, jobs = PERIODS[period]["days"], job_ids(period)
    roots, trail, removed = list(ROOTS17), [], []
    while True:
        step = run_panel(days, jobs, roots, f"data/panel/bars_1m_{period}_n{len(roots)}.npz")
        trail.append(step)
        print(f"{period} n={len(roots)} ({step['built_by']}): {step['kept']} of {step['weekdays_with_data']} weekdays kept "
              f"({step['first_kept']} .. {step['last_kept']}); failing days {step['failing_days_by_root']}", flush=True)
        if step["kept"] >= MIN_DAYS or len(roots) <= MIN_ROOTS:
            break
        fails = step["failing_days_by_root"]
        worst = max(roots, key=lambda r: (fails[r], roots.index(r)))
        step["removed_next"] = worst
        step["tied_with"] = [r for r in roots if fails[r] == fails[worst] and r != worst]
        print(f"  below {MIN_DAYS} days: removing {worst} ({fails[worst]} failing days; tied with {step['tied_with'] or 'none'})", flush=True)
        roots.remove(worst)
        removed.append(worst)
    passes = trail[-1]["kept"] >= MIN_DAYS
    final, same = None, None
    if passes:   # the panel of the period, under its name, by the same call; compared with the last step
        final = run_panel(days, jobs, roots, f"data/panel/bars_1m_{period}.npz")
        a, b = np.load(ROOT / trail[-1]["out"]), np.load(r5_periods.panel_path(period))
        same = bool(set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files))
    # a root's failing days do not depend on the other roots: the same count in every step that has the root
    counts = {r: sorted({s["failing_days_by_root"][r] for s in trail if r in s["roots"]}) for r in ROOTS17}
    summary = {"period": period, "request": PERIODS[period]["request"], "days": days, "jobs": jobs,
               "rule": f"17 roots; below {MIN_DAYS} kept days the root with the most failing days is removed (ties: later in the list); "
                       f"stop at {MIN_ROOTS} roots",
               "min_days": MIN_DAYS, "min_roots": MIN_ROOTS, "steps": trail, "final": final, "final_equals_last_step": same,
               "roots_kept": roots, "roots_removed_in_order": removed, "passes": bool(passes),
               "failing_days_by_root_over_the_steps": counts, "failing_days_same_in_every_step": bool(all(len(v) == 1 for v in counts.values()))}
    (out_dir / "panel_rule.json").write_text(json.dumps(summary, indent=1))
    for suffix in ("_dropped_days.csv", "_dropped_reasons.csv", "_report.json"):
        for step in trail + ([final] if final else []):
            src = (ROOT / step["out"]).with_name(Path(step["out"]).stem + suffix)
            if src.exists():
                (out_dir / src.name).write_bytes(src.read_bytes())
    print(f"{period}: passes {passes}; {len(roots)} roots, {trail[-1]['kept']} days, removed in order {removed}; "
          f"final equal to the last step: {same}; failing days the same in every step: {summary['failing_days_same_in_every_step']}", flush=True)


def cmd_emptycheck() -> None:
    """PLAN.md check (a): the 15 roots of f2 plus a root that has no file in the f2 jobs (ETH). The panel must keep no
    day and each of the 15 roots must fail on the days of the existing bars_1m_f2_n15 report. Writes to /tmp only."""
    old = json.loads((ROOT / "data" / "panel" / "bars_1m_f2_n15_report.json").read_text())
    roots = [str(r) for r in np.load(ROOT / "data" / "panel" / "bars_1m_f2_n15.npz")["roots"]]
    out = f"/tmp/r5_emptycheck/bars_1m_f2_n15_plus_ETH_{int(time.time())}.npz"
    step = run_panel(F_PERIODS["f2"]["days"], job_ids("f2"), roots + ["ETH"], out, tag="r5_data_emptycheck")
    same = {r: step["failing_days_by_root"][r] == old["dropped_days_by_root"][r] for r in roots}
    res = {"out": out, "built_by": step["built_by"], "no_file": step["no_file"], "exit_code": step["exit_code"], "kept": step["kept"],
           "weekdays_with_data": step["weekdays_with_data"], "weekdays_with_data_f2_n15": old["weekdays_with_data"],
           "ETH_failing_days": step["failing_days_by_root"]["ETH"], "failing_days_15_roots": {r: step["failing_days_by_root"][r] for r in roots},
           "failing_days_f2_n15_report": old["dropped_days_by_root"], "equal_by_root": same,
           "passes": bool(all(same.values()) and step["kept"] == 0 and step["failing_days_by_root"]["ETH"] == step["weekdays_with_data"]
                          and step["weekdays_with_data"] == old["weekdays_with_data"])}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "emptycheck.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


# ------------------------------------------------------------------ the names


def describe(name: str) -> dict:
    """What the inventory may say of a series: counts, dates, and for each single matrix whether it is finite,
    symmetric, positive definite, singular, or has a zero variance. Nothing between matrices."""
    from spdcov import data as sd
    row = {"name": name}
    prefix, base = sd.split_name(name)
    cfg = sd.CONFIGS[base]
    try:
        panel = sd.panel_for(name)
        if cfg["roots"] is not None:
            panel = panel.select(cfg["roots"])
        raw = sd.cov_series(panel, cfg["window"], cfg["step"], 0.0, check_spd=False).cov       # before shrinkage
        ev0 = np.linalg.eigvalsh(raw)
        row.update({"zero_variance_matrices_before_shrinkage": int((np.diagonal(raw, axis1=-2, axis2=-1) <= 0).any(-1).sum()),
                    "singular_before_shrinkage": int((ev0[:, 0] <= 1e-12 * ev0[:, -1]).sum())})
        s = sd.standard_series(name)
    except Exception as exc:  # reported, not repaired
        row.update({"loads": False, "error": f"{type(exc).__name__}: {exc}".replace("\n", " ")[:160]})
        return row
    ev = np.linalg.eigvalsh(s.cov)
    folds = sd.standard_folds(s)
    days = int(len(s.dates))
    row.update({"loads": True, "n": int(s.cov.shape[1]), "roots": " ".join(s.roots), "window": int(s.window), "shrink": float(s.shrink),
                "days": days, "first_date": str(s.dates[0]), "last_date": str(s.dates[-1]), "per_day": int(s.per_day), "matrices": int(len(s)),
                "finite": bool(np.isfinite(s.cov).all()),
                "symmetric": bool(np.array_equal(s.cov, np.swapaxes(s.cov, -1, -2))),
                "positive_definite": bool((ev[:, 0] > 0).all()), "not_positive_definite": int((ev[:, 0] <= 0).sum()),
                "min_eigenvalue_over_max": float((ev[:, 0] / ev[:, -1]).min()),
                "singular": int((ev[:, 0] <= 1e-12 * ev[:, -1]).sum()),
                "zero_variance_matrices": int((np.diagonal(s.cov, axis1=-2, axis2=-1) <= 0).any(-1).sum()),
                "layout_ok": bool(len(s) == s.per_day * days and np.array_equal(s.slot, np.tile(np.arange(s.per_day), days))
                                  and np.array_equal(s.day, np.repeat(np.arange(days), s.per_day))),
                "dates_equal_panel": bool(np.array_equal(np.asarray(s.dates).astype("datetime64[D]"),
                                                         np.load(sd.PANELS[prefix])["dates"].astype("datetime64[D]"))),
                "label": s.label, "days_after_training": max(0, days - 200), "full_test_blocks_of_20": max(0, (days - 200) // 20),
                "folds": int(len(folds)), "days_in_last_fold": int(len(folds[-1].test) // s.per_day) if folds else 0})
    return row


def cmd_check() -> None:
    """Step 4: after register() the nine names load through spdcov.data.standard_series like f1_half, and are
    finite, symmetric and positive definite; the frozen scorer's loader returns the same arrays; f1, f2 still load;
    worker processes see the names when they are forks, or when the task calls register()."""
    r5_periods.register()
    r5_periods.register()                      # idempotent
    from spdcov import data as sd
    rows = [describe(name) for name in r5_periods.NAMES]
    ok = {r["name"]: bool(r["loads"] and r["finite"] and r["symmetric"] and r["positive_definite"] and r["layout_ok"] and r["dates_equal_panel"])
          for r in rows}
    for r in rows:
        print({k: r.get(k) for k in ("name", "loads", "n", "days", "matrices", "finite", "symmetric", "positive_definite",
                                     "min_eigenvalue_over_max", "error")}, flush=True)
    f_names = [f"{p}_{b}" for p in F_PERIODS for b in r5_periods.BASES]
    f_rows = {n: list(sd.standard_series(n).cov.shape) for n in f_names}
    # the loader of the frozen scorer, with the periods added to its table in this process only (the file is not edited)
    from experiments import r4_final
    r4_final.PREFIX.update({p: (p + "_",) for p in PERIODS})
    scorer = {}
    for name in r5_periods.NAMES:
        if ok[name]:
            a, b = r4_final.load(name[:2], name), sd.standard_series(name)
            scorer[name] = bool(np.array_equal(a.cov, b.cov) and a.roots == b.roots and a.label == name)
    # worker processes
    import joblib
    from joblib import Parallel, delayed
    parallel_config = getattr(joblib, "parallel_config", None) or joblib.parallel_backend
    names = [n for n in r5_periods.NAMES if ok[n]]
    with parallel_config(backend="multiprocessing"):
        forked = Parallel(n_jobs=2)(delayed(_shape)(n, False) for n in names)
    fresh = Parallel(n_jobs=2)(delayed(_shape)(n, True) for n in names)
    shapes = [list(sd.standard_series(n).cov.shape) for n in names]
    res = {"names": rows, "passes_by_name": ok, "all_nine_pass": bool(all(ok.values()) and len(ok) == 9), "f_names_still_load": f_rows,
           "frozen_scorer_loader_returns_the_same_series": scorer, "forked_workers_load": forked == shapes,
           "fresh_workers_load_after_register_in_the_task": fresh == shapes,
           "split_name": {n: list(sd.split_name(n)) for n in ("g1_half", "g3_w70", "f1_half", "f2_tick_w70", "pre17_daily", "v2_w70", "w70")}}
    (RES / "check.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "names"}, flush=True)


def _shape(name: str, call_register: bool) -> list[int]:
    if call_register:
        from experiments import r5_periods as rp
        rp.register()
    from spdcov import data as sd
    return list(sd.standard_series(name).cov.shape)


# ------------------------------------------------------------------ inventory


def vendor_conditions(jobs: list[str], first: str, last: str, dates: list[str]) -> list[dict]:
    """Days of the period that the vendor does not mark `available` (condition.json of the bar jobs) and whether the
    panel keeps them. The rules do not read the marks."""
    marks: dict[str, str] = {}
    for j in jobs:
        f = ROOT / "data" / "raw" / "GLBX.MDP3" / "ohlcv-1m" / j / "condition.json"
        try:
            rows = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for r in rows:
            if first <= str(r.get("date")) <= last and r.get("condition") != "available":
                marks[str(r["date"])] = str(r.get("condition"))
    return [{"date": d, "weekday": pd.Timestamp(d).day_name(), "condition": marks[d], "kept": d in dates} for d in sorted(marks)]


def cmd_inventory(period: str) -> None:
    r5_periods.register()
    from spdcov import data as sd
    own = period in PERIODS
    out_dir = RES / period
    out_dir.mkdir(parents=True, exist_ok=True)
    rule = json.loads(((RES if own else R4) / period / "panel_rule.json").read_text())
    path = sd.PANELS[period + "_"]
    inv = {"period": period, "prefix": period + "_", "rule": rule, "panel": None, "series": [], "vendor_conditions": []}
    if path.exists():
        z = np.load(path)
        dates, roots = [str(d) for d in z["dates"]], [str(r) for r in z["roots"]]
        rep = json.loads(path.with_name(path.stem + "_report.json").read_text())
        inv["panel"] = {"file": str(path.relative_to(ROOT)), "roots": roots, "n_roots": len(roots), "minutes_per_day": int(z["ret"].shape[1]),
                        "first_weekday": rep["first_day"], "last_weekday": rep["last_day"], "weekdays_with_data": rep["weekdays_with_data"],
                        "kept": rep["kept"], "dropped": rep["dropped"], "first_kept": dates[0], "last_kept": dates[-1],
                        "kept_by_year": rep["kept_by_year"], "dropped_by_year": rep["dropped_by_year"],
                        "dropped_days_by_rule": rep["dropped_days_by_rule"], "dropped_days_by_root": rep["dropped_days_by_root"],
                        "dropped_days_by_root_and_rule": rep["dropped_days_by_root_and_rule"],
                        "dropped_days_one_root_only": rep["dropped_days_one_root_only"],
                        "dropped_days_by_number_of_roots_failing": rep["dropped_days_by_number_of_roots_failing"],
                        "days_after_training": max(0, rep["kept"] - 200), "full_test_blocks_of_20": max(0, (rep["kept"] - 200) // 20),
                        "finite": bool(np.isfinite(z["ret"]).all()),
                        "days_on_second_ranked": {r: int((z["rank"][:, i] == 1).sum()) for i, r in enumerate(roots)}}
        # weekdays of the period for which the jobs hold no bar of any root of the panel (holidays, vendor gaps)
        have = set(dates) | set(pd.read_csv(path.with_name(path.stem + "_dropped_days.csv"))["date"].astype(str))
        first, last = (PERIODS if own else F_PERIODS)[period]["days"]
        calendar = [str(d.date()) for d in pd.bdate_range(first, last)]
        inv["panel"].update({"weekdays_in_period": len(calendar), "weekdays_without_any_bar": [d for d in calendar if d not in have]})
        inv["series"] = [describe(f"{period}_{b}") for b in ("daily", "half", "w70", "six35")]
        inv["vendor_conditions"] = vendor_conditions(job_ids(period), rep["first_day"], rep["last_day"], dates)
    (out_dir / "inventory.json").write_text(json.dumps(inv, indent=1, default=str))
    for r in inv["series"]:
        print({k: r.get(k) for k in ("name", "loads", "n", "days", "first_date", "last_date", "matrices", "finite", "symmetric",
                                     "positive_definite", "min_eigenvalue_over_max", "singular", "zero_variance_matrices_before_shrinkage",
                                     "full_test_blocks_of_20", "error")}, flush=True)
    print(f"{period}: inventory written ({'no final panel' if inv['panel'] is None else str(inv['panel']['kept']) + ' days'})", flush=True)


# ------------------------------------------------------------------ tables


def fmt(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:g}"
    return str(x)


def cmd_tables(periods: list[str]) -> None:
    inv = {p: json.loads((RES / p / "inventory.json").read_text()) for p in periods if (RES / p / "inventory.json").exists()}
    ps = list(inv)
    lines = ["<!-- written by experiments/r5_data_build.py tables -->", "", "### The root rule, step by step", "",
             "| period | panel | roots | built by | weekdays with data | days kept | first and last kept day | failing days by root | removed next |",
             "|---" * 9 + "|"]
    for p in ps:
        rule = inv[p]["rule"]
        for s in rule["steps"]:
            nxt = s.get("removed_next")
            by = s.get("built_by", "frozen command line")
            by = "frozen command line" if by == "frozen command line" else f"no file for {' '.join(s['no_file'])}: table without bars"
            cell = ""
            if nxt:
                cell = f"**{nxt}** ({s['failing_days_by_root'][nxt]} failing days"
                if s.get("tied_with"):
                    cell += f"; tie with {' '.join(s['tied_with'])}, the later in the list goes"
                cell += ")"
            elif s["kept"] >= rule["min_days"]:
                cell = "none: passes"
            else:
                cell = f"none: stop at {s['n_roots']} roots"
            lines.append(f"| `{p}` | `{s['out']}` | {s['n_roots']} | {by} | {s['weekdays_with_data']} | **{s['kept']}** | "
                         f"{s['first_kept'] or '-'}, {s['last_kept'] or '-'} | {', '.join(f'{r} {n}' for r, n in s['failing_days_by_root'].items())} | {cell} |")
    lines += ["", "### Panels", "", "| | " + " | ".join(f"`{p}_*`" for p in ps) + " |", "|---" * (len(ps) + 1) + "|"]

    def removed(p):
        rule = inv[p]["rule"]
        return rule.get("roots_removed_in_order") or [s["removed_next"] for s in rule["steps"] if s.get("removed_next")]

    def cell(p, fn):
        v = inv[p]["panel"]
        return "no panel passes" if v is None else fn(v)

    rows = [("panel file", lambda v: f"`{v['file']}`"), ("roots kept", lambda v: f"{v['n_roots']}: {' '.join(v['roots'])}"),
            ("weekdays with data", lambda v: f"{v['weekdays_with_data']} ({v['first_weekday']} to {v['last_weekday']})"),
            ("weekdays of the period without a bar of any root", lambda v: f"{len(v['weekdays_without_any_bar'])} of {v['weekdays_in_period']}: "
                                                                           + " ".join(v["weekdays_without_any_bar"])),
            ("days kept", lambda v: f"**{v['kept']}** ({', '.join(f'{y}: {n}' for y, n in v['kept_by_year'].items())})"),
            ("first and last kept day", lambda v: f"{v['first_kept']}, {v['last_kept']}"), ("days dropped", lambda v: str(v["dropped"])),
            ("dropped, by rule (a day can fail several)", lambda v: ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in v["dropped_days_by_rule"].items())),
            ("dropped with three or more roots failing", lambda v: str(sum(n for k, n in v["dropped_days_by_number_of_roots_failing"].items() if int(k) >= 3))),
            ("dropped, one root alone", lambda v: ", ".join(f"{r} {n}" for r, n in v["dropped_days_one_root_only"].items() if n) or "none"),
            ("failing days by root", lambda v: ", ".join(f"{r} {n}" for r, n in v["dropped_days_by_root"].items())),
            ("one-minute returns per day", lambda v: str(v["minutes_per_day"])),
            ("days after 200 training days, full test blocks of 20", lambda v: f"{v['days_after_training']}, **{v['full_test_blocks_of_20']}**")]
    lines.append("| roots removed, in order | " + " | ".join(" ".join(removed(p)) or "none" for p in ps) + " |")
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(cell(p, fn) for p in ps) + " |")

    lines += ["", "### Days dropped by root and reason (panel of the period; a day can fail several rules and several roots)", "",
              "| period | root | failing days | low activity | long gap | no price | two contracts | flat window | alone |", "|---" * 9 + "|"]
    for p in ps:
        v = inv[p]["panel"]
        if v is None:
            continue
        for r in v["roots"]:
            b = v["dropped_days_by_root_and_rule"][r]
            lines.append(f"| `{p}` | {r} | {v['dropped_days_by_root'][r]} | " + " | ".join(str(b[k]) for k in RULES) + f" | {v['dropped_days_one_root_only'][r]} |")

    lines += ["", "### Removed roots: failing days by reason in the step that removed them", "",
              "| period | root | panel | weekdays | failing days | low activity | long gap | no price | two contracts | flat window | failing days by year |",
              "|---" * 11 + "|"]
    for p in ps:
        for s in inv[p]["rule"]["steps"]:
            r = s.get("removed_next")
            if r and "failing_days_by_root_and_rule" in s:
                b = s["failing_days_by_root_and_rule"][r]
                lines.append(f"| `{p}` | {r} | n{s['n_roots']} | {s['weekdays_with_data']} | {s['failing_days_by_root'][r]} | "
                             + " | ".join(str(b[k]) for k in RULES)
                             + " | " + ", ".join(f"{y}: {n} of {s['weekdays_by_year'].get(y, '?')}" for y, n in s["failing_days_by_root_and_year"][r].items()) + " |")

    lines += ["", "### Series", ""]
    cols = [("name", "name"), ("n", "roots"), ("window", "window, min"), ("shrink", "shrinkage"), ("days", "days"), ("first_date", "first day"),
            ("last_date", "last day"), ("matrices", "matrices"), ("finite", "finite"), ("symmetric", "symmetric"),
            ("positive_definite", "positive definite"), ("min_eigenvalue_over_max", "smallest / largest eigenvalue, min"),
            ("singular", "singular"), ("zero_variance_matrices_before_shrinkage", "matrices with a zero variance (before shrinkage)"),
            ("full_test_blocks_of_20", "full 20-day test blocks after 200 days"), ("folds", "folds of the scorer (days in the last)")]
    for base in ("half", "w70", "daily", "six35"):
        lines += [f"`*_{base}`", "", "| " + " | ".join(h for _, h in cols) + " |", "|---" * len(cols) + "|"]
        for p in ps:
            r = next((x for x in inv[p]["series"] if x["name"] == f"{p}_{base}"), None)
            if r is None:
                lines.append(f"| `{p}_{base}` | does not exist: no panel passes |" + " |" * (len(cols) - 2))
            elif not r["loads"]:
                lines.append(f"| `{r['name']}` | does not exist: {r['error']} |" + " |" * (len(cols) - 2))
            else:
                cells = []
                for key, _ in cols:
                    if key == "name":
                        cells.append(f"`{r['name']}`")
                    elif key == "min_eigenvalue_over_max":
                        cells.append(f"{r[key]:.1e}")
                    elif key == "folds":
                        cells.append(f"{r['folds']} ({r['days_in_last_fold']})")
                    else:
                        cells.append(fmt(r.get(key)))
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["### Days the vendor does not mark `available` (condition.json of the bar jobs; the rules do not read the marks)", "",
              "| period | date | weekday | mark | in the panel |", "|---" * 5 + "|"]
    for p in ps:
        for r in inv[p].get("vendor_conditions", []):
            lines.append(f"| `{p}` | {r['date']} | {r['weekday']} | {r['condition']} | {'kept' if r['kept'] else 'no'} |")
    (RES / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    if sys.argv[1:2] == ["builder-empty"]:
        return builder_empty(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["panel", "check", "inventory", "tables", "emptycheck"])
    ap.add_argument("--period", default=None)
    ap.add_argument("--periods", nargs="+", default=["g1", "g2", "g3", "f1", "f2"], help="tables: the periods, in column order")
    args = ap.parse_args()
    if args.command == "panel":
        if args.period not in PERIODS:
            raise SystemExit(f"--period must be one of {sorted(PERIODS)}")
        cmd_panel(args.period)
    elif args.command == "inventory":
        if args.period not in PERIODS and args.period not in F_PERIODS:
            raise SystemExit(f"--period must be one of {sorted(PERIODS) + sorted(F_PERIODS)}")
        cmd_inventory(args.period)
    elif args.command == "check":
        cmd_check()
    elif args.command == "emptycheck":
        cmd_emptycheck()
    else:
        cmd_tables(args.periods)


if __name__ == "__main__":
    main()
