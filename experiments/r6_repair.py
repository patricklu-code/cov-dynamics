"""r6_repair: amendment A19, repair (a). The faulty prints of the currency futures are taken out of the vendor's bars
by their records, not by their price, and the frozen builder rebuilds the three periods as h1, h2, h3.

The fault (results/r5_data/FAULT.md): until 2015-11 the legs of a calendar-spread trade are printed in the trade
stream of the two outright contracts at a reference price (the settlement of the day before), not at the market.
The vendor's one-minute bars are made of all the prints, so a bar's close is the reference price whenever a leg
print is the last print of its minute.

The rule (no price is read to decide anything):

    A trade record of an outright currency contract is a leg print, and is excluded, if a trade record of a spread
    instrument of the same product that has this contract as a leg carries an exchange time stamp (`ts_event`)
    that is the same or up to one millisecond earlier.

    (First version, 2026-11-30 01:50 UTC: "the same time stamp". The panels built with it are kept in
    data/panel/r6_same_stamp/. Until 2015-11 the stamps are whole milliseconds, and about 2 leg prints in 1,000
    carry the stamp one millisecond after their spread trade, with the next sequence numbers; the first version
    left them in, 29 A19 bounces in the currency roots of h2 and h3 showed them. Widened once, 03:10 UTC, from the
    time stamps and sequence numbers of the records; see results/r5_data/FAULT.md.)

    Roots: 6E 6J 6B 6A 6C. Days: every day of the three periods (no boundary date is chosen). Instruments: every
    instrument of the parent symbols 6E.FUT .. 6C.FUT; an outright has a symbol like 6BU4, every other symbol is a
    spread and its legs are the outright symbols in its name (6BZ4-6BU4).

What the builder then reads (step `copies`): for each currency root and rank, the table the frozen loader
(pipeline.panel.load_root) reads from the vendor's bar files, with, in the minutes that hold an excluded print:
close = the last print that is not excluded, volume = the size of the prints that are not excluded, and no bar at
all if every print of the minute is excluded. Bars without an excluded print are the vendor's, untouched. These
tables are written to data/raw_r6/filtered/ohlcv-1m/<period>/<root>.v.<rank>.parquet; the vendor's files are not
changed. Only the minutes the builder uses are treated (08:30 to 13:15 Chicago, weekdays).
Check written with the copies: in every minute the bar made here from ALL the prints (last price, summed size) is
compared with the vendor's bar (close, volume), so that "the vendor's bar without the excluded prints" means what
it says.

The panels (step `panel`): the frozen pipeline.panel.main(), same arguments as for g1, g2, g3 (session 08:35 13:15,
flat window 70, report, the batch jobs and dates of the g period), with one difference in this process only: for
the five currency roots its loader returns the filtered table; for the other roots it is the frozen loader (with
the table without bars for a root without files, as experiments.r5_data_build.builder_empty). Root rule as before:
17 roots; below 380 kept days the root with the most failing days is removed (ties: later in the list); stop at 8.
Check `identity`: the same path with unfiltered copies gives the g panel, array for array.

    py -m experiments.r6_repair minutes --root 6B [--test]   # per-minute tables of all / kept prints from the trade records
    py -m experiments.r6_repair copies h1 [--identity]        # the filtered tables of the builder's input
    py -m experiments.r6_repair identity h1                   # unfiltered copies through the same path == g panel (in /tmp)
    py -m experiments.r6_repair panel h1                      # root rule with the frozen builder
    py -m experiments.r6_repair check                         # the nine h names through spdcov.data.standard_series
    py -m experiments.r6_repair inventory                     # results/r5_data/INVENTORY_H.md

No forecast, fit, loss or score anywhere.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

from experiments import r5_data_build as b5
from experiments import r5_periods, r6_bounce, r6_periods

ROOT = b5.ROOT
RES = b5.RES
G = r6_periods.SAME_DATES_AS
FX = ("6E", "6J", "6B", "6A", "6C")
RAW6 = ROOT / "data" / "raw_r6"
FILTERED = RAW6 / "filtered"
TZ = "America/Chicago"
NS_MIN = 60_000_000_000
AFTER_NS = 1_000_000                  # a leg print is stamped at its spread trade or up to one millisecond after it
OUTRIGHT = re.compile(r"^6[EJBAC][FGHJKMNQUVXZ]\d{1,2}$")
LEG = re.compile(r"6[EJBAC][FGHJKMNQUVXZ]\d{1,2}")
OWN_OUT = re.compile(r"^data/panel/bars_1m_h[123](_n\d+)?\.npz$")
FULL_KEY = "trades|2010-11-01|2016-11-01|6E.FUT,6J.FUT,6B.FUT,6A.FUT,6C.FUT"


# ------------------------------------------------------------------ the trade records


def trade_dir(root: str, test: bool) -> Path:
    if test:
        reg, key = "batch_jobs_parent.json", f"trades|2014-09-05|2014-09-10|{root}.FUT"
    else:
        reg, key = "batch_jobs_full.json", FULL_KEY
    job = json.loads((RAW6 / reg).read_text())[key]
    if not job.get("downloaded"):
        raise SystemExit(f"{key}: not downloaded yet")
    return RAW6 / "GLBX.MDP3" / "trades" / job["id"]


def session(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For exchange time stamps (ns): whether the record is in a minute the builder uses (08:30 to 13:15 Chicago,
    Monday to Friday), and the minute (minutes since 1970, UTC)."""
    minute = (ts // NS_MIN).astype(np.int64)
    u, inv = np.unique(minute, return_inverse=True)
    loc = pd.DatetimeIndex(u * NS_MIN, tz="UTC").tz_convert(TZ)
    mod = loc.hour * 60 + loc.minute
    ok = (mod >= 8 * 60 + 30) & (mod < 13 * 60 + 15) & (loc.dayofweek < 5)
    return np.asarray(ok)[inv], minute


def cmd_minutes(root: str, test: bool) -> None:
    """Per instrument and minute: last price, size and number of all prints and of the prints that are not excluded."""
    base = trade_dir(root, test)
    out_dir = Path("/tmp/r6_test") if test else FILTERED
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{root}_minutes.parquet"
    if out.exists():
        raise SystemExit(f"{out} exists: nothing is overwritten")
    files = defaultdict(dict)                       # span of the file -> symbol -> file
    for f in sorted(base.glob("*.trades.*.dbn.zst")):
        span, sym = f.name.split(".trades.")[0], f.name.split(".trades.")[1][:-len(".dbn.zst")]
        if sym.startswith(root):
            files[span][sym] = f
    parts, stats, odd = [], defaultdict(lambda: defaultdict(int)), defaultdict(int)
    t0 = time.time()
    for span in sorted(files):
        keys = defaultdict(list)                    # outright symbol -> exchange time stamps of the spread trades it is a leg of
        for sym, f in files[span].items():
            if OUTRIGHT.match(sym):
                continue
            legs = sorted(set(LEG.findall(sym)))
            if len(legs) < 2:
                odd[f"symbol that is neither an outright nor a spread of outrights: {sym}"] += 1
                continue
            a = db.DBNStore.from_file(f).to_ndarray()
            if not len(a):
                continue
            ok, _ = session(a["ts_event"])
            year = span.split("-")[2][:4]
            stats[year]["spread_records"] += int(ok.sum())
            stats[year]["spread_size"] += int(a["size"][ok].sum())
            for leg in legs:
                keys[leg].append(a["ts_event"].astype(np.int64))
        for sym, f in files[span].items():
            if not OUTRIGHT.match(sym):
                continue
            a = db.DBNStore.from_file(f).to_ndarray()
            if not len(a):
                continue
            ok, minute = session(a["ts_event"])
            a, minute = a[ok], minute[ok]
            if not len(a):
                continue
            order = np.argsort(a["ts_event"], kind="stable")          # exchange time, then the order of the file
            a, minute = a[order], minute[order]
            excl = same = np.zeros(len(a), bool)
            if sym in keys:
                k, x = np.unique(np.concatenate(keys[sym])), a["ts_event"].astype(np.int64)
                i = np.searchsorted(k, x, side="right")                     # spread trades stamped at or before the print
                excl = (i > 0) & (x - k[np.maximum(i - 1, 0)] <= AFTER_NS)
                same = np.isin(x, k)
            d = pd.DataFrame({"instrument_id": a["instrument_id"].astype(np.int64), "minute": minute, "price": a["price"].astype(np.int64),
                              "size": a["size"].astype(np.int64), "excl": excl})
            g = d.groupby(["instrument_id", "minute"], sort=True)
            t = g.agg(close_all=("price", "last"), vol_all=("size", "sum"), n_all=("size", "size"), n_excl=("excl", "sum"))
            k = d[~excl].groupby(["instrument_id", "minute"], sort=True).agg(close_kept=("price", "last"), vol_kept=("size", "sum"))
            t = t.join(k)
            t["vol_kept"] = t["vol_kept"].fillna(0).astype(np.int64)
            t["close_kept"] = t["close_kept"].fillna(-1).astype(np.int64)
            t["symbol"] = sym
            parts.append(t.reset_index())
            year = pd.Timestamp(int(a["ts_event"][0]), unit="ns").year
            s = stats[str(year)]
            s["outright_records"] += len(a)
            s["outright_size"] += int(a["size"].sum())
            s["excluded_records"] += int(excl.sum())
            s["excluded_size"] += int(a["size"][excl].sum())
            s["excluded_records_same_stamp"] += int(same.sum())
            s["excluded_records_stamped_later"] += int((excl & ~same).sum())
            s["minutes"] += len(t)
            s["minutes_with_an_excluded_print"] += int((t.n_excl > 0).sum())
            s["minutes_with_every_print_excluded"] += int((t.n_excl == t.n_all).sum())
        print(f"{root} {span}: {len(files[span])} files, {time.time() - t0:.0f} s", flush=True)
    table = pd.concat(parts, ignore_index=True)
    dup = int(table.duplicated(["instrument_id", "minute"]).sum())
    if dup:                                         # one instrument and minute in two files (a month boundary): add them up in time order
        raise SystemExit(f"{root}: {dup} (instrument, minute) pairs appear in two files")
    table.to_parquet(out, index=False)
    res = {"root": root, "trade_files": str(base.relative_to(ROOT)), "files": int(sum(len(v) for v in files.values())),
           "rows": int(len(table)), "by_year": {y: dict(v) for y, v in sorted(stats.items())}, "odd": dict(odd), "seconds": round(time.time() - t0)}
    (out_dir / f"{root}_minutes.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["by_year"]), flush=True)
    print(f"{root}: {len(table)} rows -> {out}; odd {dict(odd)}", flush=True)


# ------------------------------------------------------------------ the builder's input, filtered


def copy_dir(period: str, identity: bool = False) -> Path:
    return (Path("/tmp/r6_identity") if identity else FILTERED) / "ohlcv-1m" / period


def cmd_copies(period: str, identity: bool, minutes_dir: Path | None = None, roots=FX, out_dir: Path | None = None) -> None:
    from pipeline import panel as pp
    g = G[period]
    jobs = b5.job_ids(g)
    out_dir = out_dir or copy_dir(period, identity)
    out_dir.mkdir(parents=True, exist_ok=True)
    first, last = r5_periods.PERIODS[g]["days"]
    res = {}
    for root in roots:
        agg = None
        if not identity:
            agg = pd.read_parquet((minutes_dir or FILTERED) / f"{root}_minutes.parquet").set_index(["instrument_id", "minute"])
        for rank in (0, 1):
            out = out_dir / f"{root}.v.{rank}.parquet"
            if out.exists():
                raise SystemExit(f"{out} exists: nothing is overwritten")
            tbl = pp.load_root(root, rank, jobs)                    # the frozen loader: what the builder reads today
            if identity:
                tbl.to_parquet(out)
                continue
            ts = tbl.index.as_unit("ns").asi8
            ok, minute = session(ts)
            day = tbl.index.strftime("%Y-%m-%d").to_numpy()
            ok &= (day >= first) & (day <= last)
            a = agg.reindex(pd.MultiIndex.from_arrays([tbl["instrument_id"].to_numpy().astype(np.int64), minute]))
            have = a["n_all"].notna().to_numpy() & ok
            n_all, n_excl = a["n_all"].fillna(0).to_numpy(), a["n_excl"].fillna(0).to_numpy()
            close_i = np.rint(tbl["close"].to_numpy() * 1e9).astype(np.int64)
            same_close = have & (close_i == a["close_all"].fillna(-1).to_numpy().astype(np.int64))
            same_vol = have & (tbl["volume"].to_numpy().astype(np.int64) == a["vol_all"].fillna(-1).to_numpy().astype(np.int64))
            touched = have & (n_excl > 0)
            drop = touched & (n_excl == n_all)
            change = touched & ~drop
            new = tbl.copy()
            new_close = new["close"].to_numpy().copy()
            new_vol = new["volume"].to_numpy().copy()
            new_close[change] = a["close_kept"].to_numpy()[change] / 1e9
            new_vol[change] = a["vol_kept"].to_numpy()[change].astype(new_vol.dtype)
            close_moved = change & (np.rint(new_close * 1e9).astype(np.int64) != close_i)
            new["close"], new["volume"] = new_close, new_vol
            new = new[~drop]
            assert list(new.columns) == list(tbl.columns) and all(new.dtypes == tbl.dtypes)
            new.to_parquet(out)
            res[f"{root}.v.{rank}"] = {
                "bars_in_the_file": int(len(tbl)), "bars_in_the_builder_minutes": int(ok.sum()),
                "of_which_with_prints_in_the_trade_records": int(have.sum()),
                "vendor_close_equals_last_print": int(same_close.sum()), "vendor_volume_equals_summed_size": int(same_vol.sum()),
                "bars_with_an_excluded_print": int(touched.sum()), "of_which_close_changed": int(close_moved.sum()),
                "of_which_bar_removed": int(drop.sum()), "volume_removed": int((tbl["volume"].to_numpy()[touched].astype(np.int64)).sum()
                                                                            - new_vol[change].astype(np.int64).sum()),
                "volume_in_the_builder_minutes": int(tbl["volume"].to_numpy()[ok].astype(np.int64).sum()),
                "days_with_an_excluded_print": int(len(set(day[touched]))), "days_with_a_changed_close": int(len(set(day[close_moved]))),
                "days_with_a_removed_bar": int(len(set(day[drop]))), "days": int(len(set(day[ok]))),
                "by_year": {y: {"bars": int((ok & (np.char.startswith(day.astype(str), y))).sum()),
                                "with_an_excluded_print": int((touched & np.char.startswith(day.astype(str), y)).sum()),
                                "close_changed": int((close_moved & np.char.startswith(day.astype(str), y)).sum()),
                                "removed": int((drop & np.char.startswith(day.astype(str), y)).sum())}
                            for y in sorted({d[:4] for d in day[ok]})}}
            r = res[f"{root}.v.{rank}"]
            print(f"{period} {root}.v.{rank}: {r['bars_in_the_builder_minutes']} bars in the builder's minutes, {r['of_which_with_prints_in_the_trade_records']} "
                  f"found in the trade records, vendor close = last print in {r['vendor_close_equals_last_print']}, volume = summed size in "
                  f"{r['vendor_volume_equals_summed_size']}; with an excluded print {r['bars_with_an_excluded_print']} "
                  f"(close changed {r['of_which_close_changed']}, bar removed {r['of_which_bar_removed']}) on {r['days_with_an_excluded_print']} of {r['days']} days",
                  flush=True)
    if not identity:
        (out_dir / "copies.json").write_text(json.dumps(res, indent=1))


def builder(period: str, argv: list[str], identity: bool = False, source: Path | None = None) -> None:
    """The frozen pipeline.panel.main() with `argv`; the five currency roots are read from the filtered tables."""
    from pipeline import panel as pp
    frozen = pp.load_root
    src = source or copy_dir(period, identity)

    def load_root(root: str, rank: int = 0, jobs: list[str] | None = None) -> pd.DataFrame:
        if root in FX:
            print(f"r6 filtered table: {root}.v.{rank}", flush=True)
            return pd.read_parquet(src / f"{root}.v.{rank}.parquet")
        try:
            return frozen(root, rank, jobs)
        except FileNotFoundError as exc:           # as experiments.r5_data_build.builder_empty
            if not str(exc).startswith("no ohlcv-1m files for"):
                raise
            print(f"r5 empty table: {root}.v.{rank}", flush=True)
            return pd.DataFrame({"instrument_id": np.zeros(0, np.uint32), "close": np.zeros(0, float), "volume": np.zeros(0, np.uint64)},
                                index=pd.DatetimeIndex([], tz=pp.TZ, name="ts_event"))

    pp.load_root = load_root
    sys.argv = ["pipeline.panel", *argv]
    pp.main()


def run_panel(period: str, roots: list[str], out: str, identity: bool = False, source: str | None = None, resume: bool = False) -> dict:
    """One call of the frozen builder. Nothing is overwritten. `resume`: a step panel that an earlier call of this
    function wrote (its log is there) is read instead of being built again. As for g1, g2, g3, the builder ends with
    an error after writing a panel without days (its report needs a first day): the exit code is recorded, the
    panel and its two tables of dropped days are complete."""
    if not (OWN_OUT.match(out) or out.startswith("/tmp/")):
        raise SystemExit(f"{out}: not an output of r6_repair")
    if identity and not out.startswith("/tmp/"):
        raise SystemExit("identity builds go to /tmp")
    path = ROOT / out
    log = ROOT / "logs" / f"r6_repair_panel_{path.stem}{'_identity' if identity else ''}.log"
    earlier = path.exists()
    if earlier and not (resume and log.exists()):
        raise SystemExit(f"{path} exists: nothing is overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    g = G[period]
    days, jobs = r5_periods.PERIODS[g]["days"], b5.job_ids(g)
    args = [*b5.PANEL_ARGS, "--batch-jobs", *jobs, "--roots", *roots, "--start", days[0], "--end", days[1], "--out", out]
    cmd = [sys.executable, "-W", "ignore", "-m", "experiments.r6_repair", "builder", period, *(["--identity"] if identity else []),
           *(["--source", source] if source else []), "--", *args]
    code = "built by an earlier call of this function (see the log)"
    if not earlier:
        with open(log, "w") as fh:
            code = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    if not path.exists():
        raise SystemExit(f"{out}: the builder wrote no panel (exit {code}); see {log}")
    text = log.read_text().splitlines()
    return {"out": out, "roots": list(roots), "n_roots": len(roots),
            "built_by": "frozen pipeline.panel.main(); filtered tables for the currency roots, table without bars for the roots without files",
            "filtered": [x.split(": ")[1] for x in text if x.startswith("r6 filtered table: ")],
            "no_file": [x.split(": ")[1] for x in text if x.startswith("r5 empty table: ")], "exit_code": code,
            **b5.read_step(path, roots), "command": " ".join(cmd[1:]), "log": str(log.relative_to(ROOT))}


def same_arrays(a: Path, b: Path) -> bool:
    x, y = np.load(a), np.load(b)
    return bool(set(x.files) == set(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files))


def cmd_identity(period: str) -> None:
    """Unfiltered copies through the same path must give the g panel."""
    cmd_copies(period, identity=True)
    g = G[period]
    roots = [str(r) for r in np.load(r5_periods.panel_path(g))["roots"]]
    out = f"/tmp/r6_identity/bars_1m_{period}_identity.npz"
    step = run_panel(period, roots, out, identity=True)
    same = same_arrays(Path(out), r5_periods.panel_path(g))
    res = {"period": period, "roots": roots, "kept": step["kept"], "equal_to_the_g_panel": same,
           "dropped_days_file_equal": Path(out).with_name(Path(out).stem + "_dropped_reasons.csv").read_bytes()
           == r5_periods.panel_path(g).with_name(f"bars_1m_{g}_dropped_reasons.csv").read_bytes()}
    (RES / period).mkdir(parents=True, exist_ok=True)
    (RES / period / "identity.json").write_text(json.dumps(res, indent=1))
    print(res, flush=True)


def cmd_test() -> None:
    """The whole path on the five comparison days of 6B (2014-09-05 .. 09, the test job), everything in /tmp."""
    t = Path("/tmp/r6_test")
    cmd_minutes("6B", test=True)
    src = t / "ohlcv-1m" / "h2"
    cmd_copies("h2", False, minutes_dir=t, roots=("6B",), out_dir=src)
    from pipeline import panel as pp
    for root in FX:
        if root != "6B":
            for rank in (0, 1):
                pp.load_root(root, rank, b5.job_ids("g2")).to_parquet(src / f"{root}.v.{rank}.parquet")
    gp = r5_periods.panel_path("g2")
    zg = np.load(gp)
    roots = [str(r) for r in zg["roots"]]
    out = t / "bars_1m_h2_test.npz"
    step = run_panel("h2", roots, str(out), source=str(src))
    z = np.load(out)
    d, dg = [str(x) for x in z["dates"]], [str(x) for x in zg["dates"]]
    j = roots.index("6B")
    print(f"test panel: {step['kept']} days (g2 {len(dg)}); days only in g2 {sorted(set(dg) - set(d))}, only in the test {sorted(set(d) - set(dg))}")
    bm, bg = r6_bounce.bounce_mask(z["ret"]), r6_bounce.bounce_mask(zg["ret"])
    for day in ("2014-09-04", "2014-09-05", "2014-09-08", "2014-09-09", "2014-09-10"):
        a = f"{int(bm[d.index(day), :, j].sum())} bounces, largest |return| {1e4 * np.abs(z['ret'][d.index(day), :, j]).max():.1f} bp, contract {int(z['contract'][d.index(day), j])}" if day in d else "not kept"
        b = f"{int(bg[dg.index(day), :, j].sum())} bounces, largest |return| {1e4 * np.abs(zg['ret'][dg.index(day), :, j]).max():.1f} bp, contract {int(zg['contract'][dg.index(day), j])}" if day in dg else "not kept"
        print(f"  6B {day}: test {a} | g2 {b}")
    common = sorted(set(d) & set(dg))
    ih, ig = [d.index(x) for x in common], [dg.index(x) for x in common]
    diff = (z["ret"][ih] != zg["ret"][ig]).any(axis=1)
    print("  days with changed returns by root:", {r: int(diff[:, k].sum()) for k, r in enumerate(roots) if diff[:, k].any()},
          "; dates:", [common[i] for i in np.flatnonzero(diff.any(axis=1))])


def cmd_panel(period: str) -> None:
    out_dir = RES / period
    out_dir.mkdir(parents=True, exist_ok=True)
    roots, trail, removed = list(b5.ROOTS17), [], []
    while True:
        step = run_panel(period, roots, f"data/panel/bars_1m_{period}_n{len(roots)}.npz", resume=True)
        trail.append(step)
        print(f"{period} n={len(roots)}: {step['kept']} of {step['weekdays_with_data']} weekdays kept "
              f"({step['first_kept']} .. {step['last_kept']}); failing days {step['failing_days_by_root']}", flush=True)
        if step["kept"] >= b5.MIN_DAYS or len(roots) <= b5.MIN_ROOTS:
            break
        fails = step["failing_days_by_root"]
        worst = max(roots, key=lambda r: (fails[r], roots.index(r)))
        step["removed_next"] = worst
        step["tied_with"] = [r for r in roots if fails[r] == fails[worst] and r != worst]
        print(f"  below {b5.MIN_DAYS} days: removing {worst} ({fails[worst]} failing days; tied with {step['tied_with'] or 'none'})", flush=True)
        roots.remove(worst)
        removed.append(worst)
    passes = trail[-1]["kept"] >= b5.MIN_DAYS
    final, same = None, None
    if passes:
        final = run_panel(period, roots, f"data/panel/bars_1m_{period}.npz")
        same = same_arrays(ROOT / trail[-1]["out"], r6_periods.panel_path(period))
    counts = {r: sorted({s["failing_days_by_root"][r] for s in trail if r in s["roots"]}) for r in b5.ROOTS17}
    summary = {"period": period, "same_dates_and_vendor_bars_as": G[period], "days": r5_periods.PERIODS[G[period]]["days"], "jobs": b5.job_ids(G[period]),
               "rule": f"17 roots; below {b5.MIN_DAYS} kept days the root with the most failing days is removed (ties: later in the list); "
                       f"stop at {b5.MIN_ROOTS} roots", "repair": "A19 (a): leg prints of calendar spreads excluded by record (experiments/r6_repair.py)",
               "min_days": b5.MIN_DAYS, "min_roots": b5.MIN_ROOTS, "steps": trail, "final": final, "final_equals_last_step": same,
               "roots_kept": roots, "roots_removed_in_order": removed, "passes": bool(passes),
               "failing_days_by_root_over_the_steps": counts, "failing_days_same_in_every_step": bool(all(len(v) == 1 for v in counts.values()))}
    (out_dir / "panel_rule.json").write_text(json.dumps(summary, indent=1))
    for suffix in ("_dropped_days.csv", "_dropped_reasons.csv", "_report.json"):
        for step in trail + ([final] if final else []):
            src = (ROOT / step["out"]).with_name(Path(step["out"]).stem + suffix)
            if src.exists():
                (out_dir / src.name).write_bytes(src.read_bytes())
    src = copy_dir(period) / "copies.json"
    (out_dir / "copies.json").write_bytes(src.read_bytes())
    print(f"{period}: passes {passes}; {len(roots)} roots, {trail[-1]['kept']} days, removed in order {removed}; "
          f"final equal to the last step: {same}; failing days the same in every step: {summary['failing_days_same_in_every_step']}", flush=True)


# ------------------------------------------------------------------ the names, the inventory


def cmd_check() -> None:
    r6_periods.register()
    r6_periods.register()                      # idempotent
    from spdcov import data as sd
    rows = [b5.describe(name) for name in r6_periods.NAMES]
    ok = {r["name"]: bool(r["loads"] and r["finite"] and r["symmetric"] and r["positive_definite"] and r["layout_ok"] and r["dates_equal_panel"])
          for r in rows}
    for r in rows:
        print({k: r.get(k) for k in ("name", "loads", "n", "days", "first_date", "last_date", "matrices", "finite", "symmetric", "positive_definite",
                                     "min_eigenvalue_over_max", "singular", "zero_variance_matrices_before_shrinkage", "folds",
                                     "full_test_blocks_of_20", "days_in_last_fold", "error")}, flush=True)
    others = [f"{p}_{b}" for p in ("g1", "g2", "g3", "f1", "f2") for b in r6_periods.BASES]
    other_rows = {}
    for n in others:
        try:
            other_rows[n] = list(sd.standard_series(n).cov.shape)
        except Exception as exc:
            other_rows[n] = f"{type(exc).__name__}: {exc}"[:120]
    # the loader of the frozen scorer, with the periods added to its table in this process only (the file is not edited)
    from experiments import r4_final
    r4_final.PREFIX.update({p: (p + "_",) for p in r6_periods.PERIODS})
    scorer = {}
    for name in r6_periods.NAMES:
        if ok[name]:
            a, b = r4_final.load(name[:2], name), sd.standard_series(name)
            scorer[name] = bool(np.array_equal(a.cov, b.cov) and a.roots == b.roots and a.label == name)
    # a process started fresh: register() in the task
    code = ("from experiments import r6_periods; r6_periods.register(); from spdcov.data import standard_series; "
            "print([list(standard_series(n).cov.shape) for n in r6_periods.NAMES])")
    fresh = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=ROOT, capture_output=True, text=True)
    res = {"names": rows, "passes_by_name": ok, "all_nine_pass": bool(all(ok.values()) and len(ok) == 9), "g_and_f_names_still_load": other_rows,
           "frozen_scorer_loader_returns_the_same_series": scorer,
           "fresh_process_after_register": fresh.stdout.strip()[-400:] if fresh.returncode == 0 else fresh.stderr.strip()[-300:],
           "split_name": {n: list(sd.split_name(n)) for n in ("h1_half", "h3_w70", "g1_half", "f1_half", "f2_tick_w70", "pre17_daily", "v2_w70", "w70")}}
    (RES / "check_h.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "names"}, flush=True)


def cmd_inventory() -> None:
    r6_periods.register()
    lines = ["# Inventory of h1, h2, h3 (amendment A19: the bars of g1, g2, g3 with the leg prints of currency spreads excluded)", "",
             "Counts only: no forecast, fit, loss or score. Written by `py -m experiments.r6_repair inventory`. "
             "The fault, the rule and its checks: `FAULT.md`.", ""]
    inv = {}
    for period in r6_periods.PERIODS:
        g = G[period]
        rule = json.loads((RES / period / "panel_rule.json").read_text())
        grule = json.loads((RES / g / "panel_rule.json").read_text())
        copies = json.loads((RES / period / "copies.json").read_text())
        path, gpath = r6_periods.panel_path(period), r5_periods.panel_path(g)
        entry = {"rule": rule, "panel": None, "series": []}
        last = rule["steps"][-1]
        lines += [f"## {period} (dates and vendor bars of {g}, {rule['days'][0]} to {rule['days'][1]})", "",
                  "| step | roots | weekdays with data | days kept | removed next (failing days) | same step of " + g + ": days kept |", "|---|---|---|---|---|---|"]
        gsteps = {s["n_roots"]: s for s in grule["steps"]}
        for s in rule["steps"]:
            nxt = s.get("removed_next")
            why = f"{nxt} ({s['failing_days_by_root'][nxt]})" if nxt else ""
            lines.append(f"| n{s['n_roots']} | {s['n_roots']} | {s['weekdays_with_data']} | {s['kept']} | {why} | {gsteps[s['n_roots']]['kept'] if s['n_roots'] in gsteps else ''} |")
        lines.append("")
        if not path.exists():
            lines += [f"No final panel: the rule stopped at {last['n_roots']} roots with {last['kept']} days (below {b5.MIN_DAYS}).", ""]
            inv[period] = entry
            continue
        z, zg = np.load(path), np.load(gpath)
        dates, roots = [str(d) for d in z["dates"]], [str(r) for r in z["roots"]]
        gdates, groots = [str(d) for d in zg["dates"]], [str(r) for r in zg["roots"]]
        left, before = r6_bounce.summary(path), r6_bounce.summary(gpath)
        rep = json.loads(path.with_name(path.stem + "_report.json").read_text())
        grep_ = json.loads(gpath.with_name(gpath.stem + "_report.json").read_text())
        only_g, only_h = sorted(set(gdates) - set(dates)), sorted(set(dates) - set(gdates))
        common = sorted(set(dates) & set(gdates))
        ih, ig = [dates.index(d) for d in common], [gdates.index(d) for d in common]
        per_root = {}
        for r in roots:
            j = roots.index(r)
            row = {"failing_days": rep["dropped_days_by_root"][r], "bounce_days_left": left["bounce_days_by_root"][r], "bounces_left": left["bounces_by_root"][r]}
            if r in groots:
                k = groots.index(r)
                same_day = (z["ret"][ih][:, :, j] == zg["ret"][ig][:, :, k]).all(axis=1)
                row.update({"failing_days_g": grep_["dropped_days_by_root"][r], "bounce_days_g": before["bounce_days_by_root"][r],
                            "bounces_g": before["bounces_by_root"][r], "common_days_with_changed_returns": int((~same_day).sum()),
                            "common_days_on_another_contract": int((z["contract"][ih][:, j] != zg["contract"][ig][:, k]).sum())})
            if r in FX:
                c = [copies[f"{r}.v.{q}"] for q in (0, 1)]
                row.update({"bars_with_an_excluded_print": sum(x["bars_with_an_excluded_print"] for x in c),
                            "bars_close_changed": sum(x["of_which_close_changed"] for x in c), "bars_removed": sum(x["of_which_bar_removed"] for x in c),
                            "days_with_an_excluded_print_first_rank": c[0]["days_with_an_excluded_print"]})
            per_root[r] = row
        entry["panel"] = {"file": str(path.relative_to(ROOT)), "roots": roots, "n_roots": len(roots), "days": len(dates), "first": dates[0], "last": dates[-1],
                          "weekdays_with_data": rep["weekdays_with_data"], "dropped": rep["dropped"], "dropped_days_by_rule": rep["dropped_days_by_rule"],
                          "days_of_g_not_in_h": only_g, "days_of_h_not_in_g": only_h, "per_root": per_root,
                          "bounces_left": left["bounces"], "bounce_days_left": left["bounce_days"], "bounce_dates_left": left.get("bounce_dates"),
                          "bounces_in_g": before["bounces"], "bounce_days_in_g": before["bounce_days"],
                          "jumps_that_do_not_come_back_left": left["candidates_not_bounce"], "jumps_that_do_not_come_back_in_g": before["candidates_not_bounce"],
                          "finite": bool(np.isfinite(z["ret"]).all()),
                          "days_by_year": {str(y): int(n) for y, n in pd.Series(dates).str[:4].value_counts().sort_index().items()}}
        entry["series"] = [b5.describe(f"{period}_{b}") for b in ("daily", "half", "w70")]
        s0 = entry["series"][1]
        fx_left = sum(left["bounce_days_by_root"][r] for r in roots if r in FX)
        lines += [f"- Panel `{entry['panel']['file']}`: **{len(roots)} roots** ({' '.join(roots)}); removed by the root rule, in order: "
                  f"{' '.join(rule['roots_removed_in_order']) or 'none'} ({g}: {' '.join(grule['roots_removed_in_order']) or 'none'}).",
                  f"- **{len(dates)} days**, {dates[0]} to {dates[-1]} (by year {entry['panel']['days_by_year']}); {g} has {len(gdates)}. "
                  f"Days of {g} that {period} does not keep: {len(only_g)} ({', '.join(only_g[:12])}{' ...' if len(only_g) > 12 else ''}); "
                  f"days {period} keeps and {g} does not: {len(only_h)} ({', '.join(only_h[:12])}{' ...' if len(only_h) > 12 else ''}).",
                  f"- Days dropped by the builder, by rule: {rep['dropped_days_by_rule']} ({g}: {grep_['dropped_days_by_rule']}).",
                  f"- Folds: {s0.get('folds')} ({s0.get('full_test_blocks_of_20')} full blocks of 20 test days after 200 training days; "
                  f"{s0.get('days_in_last_fold')} days in the last fold).",
                  f"- Bounces under the A19 rule: **{left['bounces']} on {left['bounce_days']} days** ({g}: {before['bounces']} on {before['bounce_days']} days); "
                  f"in the five currency roots {sum(left['bounces_by_root'][r] for r in roots if r in FX)} bounces, {fx_left} root-days. "
                  f"Jumps above the two thresholds that do not come back: {left['candidates_not_bounce']} ({g}: {before['candidates_not_bounce']}).", "",
                  f"| root | failing days ({g}) | bounce days left ({g}) | bounces left ({g}) | common days with changed returns | on another contract | "
                  "bars with an excluded print | close changed | bar removed |", "|---|---|---|---|---|---|---|---|---|"]
        for r in roots:
            w = per_root[r]
            lines.append(f"| {r} | {w['failing_days']} ({w.get('failing_days_g', '')}) | {w['bounce_days_left']} ({w.get('bounce_days_g', '')}) | "
                         f"{w['bounces_left']} ({w.get('bounces_g', '')}) | {w.get('common_days_with_changed_returns', '')} | {w.get('common_days_on_another_contract', '')} | "
                         f"{w.get('bars_with_an_excluded_print', '')} | {w.get('bars_close_changed', '')} | {w.get('bars_removed', '')} |")
        lines += ["", "| name | n | days | matrices | finite | symmetric | positive definite | smallest / largest eigenvalue, minimum | singular | zero variance before shrinkage | folds |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in entry["series"]:
            if not s.get("loads"):
                lines.append(f"| {s['name']} | does not load: {s.get('error')} |||||||||| ")
                continue
            lines.append(f"| {s['name']} | {s['n']} | {s['days']} | {s['matrices']} | {s['finite']} | {s['symmetric']} | {s['positive_definite']} | "
                         f"{s['min_eigenvalue_over_max']:.2e} | {s['singular']} | {s['zero_variance_matrices_before_shrinkage']} | {s['folds']} |")
        lines.append("")
        inv[period] = entry
    (RES / "inventory_h.json").write_text(json.dumps(inv, indent=1, default=str))
    (RES / "INVENTORY_H.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] == "builder":           # builder <period> [--identity] [--source dir] -- <arguments of pipeline.panel>
        k = argv.index("--")
        head = argv[1:k]
        builder(head[0], argv[k + 1:], identity="--identity" in head, source=Path(head[head.index("--source") + 1]) if "--source" in head else None)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["minutes", "copies", "identity", "panel", "check", "inventory", "test"])
    ap.add_argument("periods", nargs="*")
    ap.add_argument("--root", default=None)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.command == "minutes":
        for root in ([args.root] if args.root else FX):
            cmd_minutes(root, args.test)
    elif args.command in ("copies", "identity", "panel"):
        for p in args.periods:
            if p not in G:
                raise SystemExit(f"{p}: h1, h2 or h3")
            {"copies": lambda q: cmd_copies(q, False), "identity": cmd_identity, "panel": cmd_panel}[args.command](p)
    elif args.command == "check":
        cmd_check()
    elif args.command == "test":
        cmd_test()
    else:
        cmd_inventory()


if __name__ == "__main__":
    main()
