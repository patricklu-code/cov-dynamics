"""The index-against-sectors trade on one period: amendment A22 of results/CONFIRMATION_PLAN_2.md, Part 2, from the
forecast file, the sector side files and the tidy option tables to the tables of results.

    .venv/bin/python -m experiments.d_trade --series s4_tick_w70                  the development period (2024-26)
    .venv/bin/python -m experiments.d_trade --series s2_tick_w70 --quotes-only    quotes alone, any period, nothing priced
    .venv/bin/python -m experiments.d_trade --series s4_tick_w70 --check          forecast file and side files only
    .venv/bin/python -m experiments.d_trade --series s4_tick_w70 --identity       s4 only, no forecast: payoff against realised variance
    .venv/bin/python -m experiments.d_trade --series s4_tick_w70 --debug-history 5   s4 only, not a result (trade/debug/)
    .venv/bin/python -m experiments.d_trade --hash                                the hash of the code
    .venv/bin/python -m experiments.d_trade --freeze                              writes results/d_dispersion/FREEZE.md, once
    .venv/bin/python -m experiments.d_trade --series s1_tick_w70 --frozen <hash>  one period, once
    .venv/bin/python -m experiments.d_trade --pool --frozen <hash>                s1, s2, s3 together, the verdicts

Inputs (read only): data/forecasts_opt/s<k>_tick_w70.npz (results/s_final/FORECASTS.md); the side files of experiments/s_build.py
data/eq_grid/side/s<k>_minute_quotes.npz (each fund's quote by minute: the hedge) and s<k>_cov12_w70.npz (the index's
realised variance; results/s_sectors/DATA.md section 5); the option quotes data/sopt_quotes/s<k>/<fund>_bounds.parquet
(the quote standing at each window boundary; layout assumed to be that of the futures boundary tables of
results/o_options/DATA.md; every assumption is checked by load_options and listed in results/d_dispersion/MECHANICS.md).
Outputs: results/d_dispersion/trade/<period>/ (REPORT.md and csv tables), trade/quotes/<period>/ for --quotes-only,
trade/pooled/ for --pool; the per-trade, per-window and per-leg tables stay on the instance in data/sopt_trade/<period>/.

The freeze: every series other than s4_tick_w70 is refused unless --frozen gives the sha256 of the bytes of
spdcov/optvar.py, spdcov/optdisp.py, experiments/o_trade.py and this file, in that order, as they are when the run
starts; the code and the period's input files (forecast file, side files, option boundary tables) must be those of
FREEZE.md; a period that has been run frozen is not run again.
--quotes-only needs no hash on any period: it reads the stamps and the weights of the forecast file (no forecast, no
realised matrix), chooses the options, reads their quotes, computes the implied volatility and the dollar gamma of each
straddle at the start (for b_I, B and the option cost of a round trip in units of b_I) and returns before any function
that values an option at the end of a window, hedges it, or computes a payoff, a signal or a profit.

The rules are those of the A22 note: signal (f - B) / b_I, profit and costs in units of b_I, the signal's leg and the
two-thirds rule on the sectors quoted at the start, the payoff on those of them that can be closed (constants UNIT,
SIGNAL, SIGNAL_LEG, inside the hash). The mechanics are in spdcov/optdisp.py (on spdcov/optvar.py); this file only
loads, calls and writes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import o_trade as ot
from spdcov import optdisp as od
from spdcov import optvar as ov

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "data" / "forecasts_opt"
QUOTES = ROOT / "data" / "sopt_quotes"
SIDE = ROOT / "data" / "eq_grid" / "side"
OUT = ROOT / "results" / "d_dispersion" / "trade"
KEEP = ROOT / "data" / "sopt_trade"                      # per-trade tables: on the instance only
FREEZE = ROOT / "results" / "d_dispersion" / "FREEZE.md"
CODE = [ROOT / "spdcov" / "optvar.py", ROOT / "spdcov" / "optdisp.py", ROOT / "experiments" / "o_trade.py", ROOT / "experiments" / "d_trade.py"]
OTHER = [ROOT / "experiments" / "d_synth.py", ROOT / "tests" / "test_optdisp.py"]             # listed in FREEZE.md, not in the hash
SERIES = re.compile(r"^(s[1-4])_tick_w70$")
DEV, POOLED = "s4", ["s1", "s2", "s3"]
SECTORS, INDEX, TZ = od.SECTORS, od.INDEX, od.TZ
FUNDS = SECTORS + [INDEX]
OPEN_MINUTE = 9 * 60 + 35                                # 09:35 New York, the start of slot 0
MODELS = ["har_matrix", "har_geocorr", "fin_riem_ar_xs", "r3_rob_slot", "r3_avg"]
VAR_ONLY = ["r3_rob_slot", "har_matrix"]                 # the models with a `var-only` signal (A22)
UNIT, SIGNAL, SIGNAL_LEG = "bI", "diff", "start"         # the A22 note, (a) to (c); A22 as first written was "B", "log", "both" (spdcov/optdisp.py)
STAMP_KEYS = ["roots", "models", "date", "slot", "test", "start_utc", "end_utc", "all_date", "all_slot", "window_minutes", "windows_per_day",
              "series", "w"]                             # what --quotes-only reads of a forecast file: stamps and weights
O_COLS = {"day": "day", "ts": "ts_utc", "expiry": "expiry", "strike": "strike", "cp": "cp", "bid": "bid", "ask": "ask"}   # the boundary table's columns
O_AGE = "age_min"                                        # optional: minutes between the boundary and the record of the quote
O_RANK = "sector_rank"                                   # optional: 1 on the rows of the expiry the option build calls the sectors' nearest (a check only)


# ------------------------------------------------------------------ the freeze

def code_hash(files=None) -> str:
    return ot.code_hash(CODE if files is None else files)


def period_of(series: str) -> str:
    m = SERIES.match(series)
    if not m:
        raise ValueError(f"not a series of the sector test: {series!r}")
    return m.group(1)


def guard(series: str, frozen: str | None, files=None) -> str:
    """Refuses (SystemExit) what may not be run: any series other than s4_tick_w70 without the hash of the code as it
    is now, and a hash that does not match, on any series. Returns the hash."""
    try:
        period = period_of(series)
    except ValueError as e:
        raise SystemExit(f"refused: {e}") from None
    h = code_hash(files)
    if frozen is not None and frozen.strip().lower() != h:
        raise SystemExit(f"refused: --frozen does not match the code (sha256 of optvar.py + optdisp.py + o_trade.py + d_trade.py is {h})")
    if period != DEV and frozen is None:
        raise SystemExit(f"refused: {series} is not the development period; it runs only with --frozen <sha256 of the frozen code>")
    return h


def _label(path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return "/".join(Path(path).resolve().parts[-3:])          # outside the project (the tests): still one label per file


PERIODS = ["s1", "s2", "s3", "s4"]


def forecast_files(periods=None) -> list:
    """The forecast files (the weights of each window and the scorer's realised matrices are in them)."""
    return [FORECASTS / f"{p}_tick_w70.npz" for p in (PERIODS if periods is None else periods)]


def side_files(periods=None) -> list:
    """The side files of experiments/s_build.py of a period: the weights (not read here: the forecast file carries them, checked
    equal in results/s_final/FORECASTS.md), each fund's quote by minute (the hedge) and the unshrunk 12 x 12 matrices."""
    return [SIDE / f"{p}_{name}.npz" for p in (PERIODS if periods is None else periods) for name in ("weights", "minute_quotes", "cov12_w70")]


def option_files(periods=None) -> list:
    """The option boundary tables that exist (written by experiments/d_build.py; the only option files the driver reads)."""
    return [f for p in (PERIODS if periods is None else periods) for fund in FUNDS for f in [QUOTES / p / f"{fund}_bounds.parquet"] if f.exists()]


def write_freeze(log=print) -> str:
    """Writes FREEZE.md, once: the hash of the frozen code, the sha256 of each code file, of each forecast file, of the
    weights and the other side files, and of the option boundary tables."""
    if FREEZE.exists():
        raise SystemExit(f"refused: {FREEZE} exists; the freeze is written once")
    missing = [f for f in forecast_files() + side_files() if not f.exists()]
    if missing:
        raise SystemExit(f"refused: no file {missing[0]}")
    h = code_hash()
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S UTC")
    line = lambda f: f"{ot.file_hash(f)}  {_label(f)}"
    L = ["# The freeze of the index-against-sectors trade (A22, Part 2)", "",
         f"Written {now} by `experiments/d_trade.py --freeze`, after the run of the development period (`s4`), its identity check and its "
         "debugging run (A22 note 2), and before a payoff was computed on any other period. From here on the code and its inputs are fixed: `s1`, "
         "`s2`, `s3` are run once each with `--frozen` and the hash below; the driver refuses a run when a file below has changed, and a second "
         "run of a period.", "",
         "The hash given to `--frozen`: sha256 of the bytes of `spdcov/optvar.py`, `spdcov/optdisp.py`, `experiments/o_trade.py` and "
         "`experiments/d_trade.py`, in that order.", "", "```", f"{h}  FROZEN", "```", "",
         f"Unit and signal: unit `{UNIT}`, signal `{SIGNAL}`, signal leg `{SIGNAL_LEG}` (constants of the driver, inside the hash).", "",
         "sha256 of each file (`sha256sum` format). The frozen code:", "", "```", *[line(f) for f in CODE], "```", "",
         "The forecast files (the weights of each window and the scorer's realised matrices included; written before any option record was seen):", "",
         "```", *[line(f) for f in forecast_files()], "```", "",
         "The weights files and the other side files of the sector data (the weights of the forecast files are those of the weights files; the "
         "driver reads the minute quotes and the unshrunk matrices):", "", "```", *[line(f) for f in side_files()], "```", "",
         "The option boundary tables as they are at the freeze (written by experiments/d_build.py):", "", "```", *[line(f) for f in option_files()], "```", "",
         "Other files of the mechanics, for the record (not in the hash):", "", "```", *[line(f) for f in OTHER if Path(f).exists()], "```", ""]
    FREEZE.write_text("\n".join(L))
    log(f"frozen: {h}\nwritten: {FREEZE}")
    return h


def check_freeze(sha: str, series: str | None = None) -> None:
    """Refuses (SystemExit) a frozen run when FREEZE.md is missing, holds another hash, or when a code file or one of
    the series' input files (forecast file, side files, option boundary tables) is not the file whose sha256 it holds."""
    if not FREEZE.exists():
        raise SystemExit(f"refused: no {FREEZE.name}; the freeze is written (--freeze) before any period other than {DEV} is run")
    text = FREEZE.read_text()
    m = re.search(r"^([0-9a-f]{64})  FROZEN$", text, re.M)
    if not m:
        raise SystemExit(f"refused: {FREEZE} holds no frozen hash")
    files = {name: h for h, name in re.findall(r"^([0-9a-f]{64})  (\S+)$", text, re.M) if name != "FROZEN"}
    if m.group(1) != sha:
        raise SystemExit(f"refused: the code is not the code of {FREEZE.name} (frozen {m.group(1)}, now {sha})")
    p = [period_of(series)] if series else []
    for f in [*CODE] + (forecast_files(p) + side_files(p) + option_files(p) if series else []):
        if not Path(f).exists() or files.get(_label(f)) != ot.file_hash(f):
            raise SystemExit(f"refused: {_label(f)} is not the file of {FREEZE.name}")


# ------------------------------------------------------------------ forecast file -> windows, panel

def load_forecasts(series: str, keys=None) -> dict:
    """The arrays of the forecast file; with `keys`, only those (the others are not read from the file)."""
    with np.load(FORECASTS / f"{series}.npz", allow_pickle=False) as z:
        fc = {k: z[k] for k in z.files if keys is None or k in keys}
    if str(fc["series"]) != series:
        raise ValueError(f"the file of {series} says it is {fc['series']}")
    return fc


def build_windows(fc: dict) -> tuple[pd.DataFrame, dict]:
    """One row per test window: day (YYYY-MM-DD, New York session date), slot, start, end, session_end, and `row`, the
    window's row in the series. Slot k of a day starts 09:35 New York + k L minutes and lasts L minutes; the session
    ends with the last slot. Checked against the file's text stamps (start_utc, end_utc) and its list of funds."""
    roots = [str(r) for r in fc["roots"]]
    if roots != SECTORS:
        raise ValueError(f"the forecast file's funds are {roots}, not the eleven sectors in the order of spdcov.optdisp.SECTORS")
    L, K = int(fc["window_minutes"]), int(fc["windows_per_day"])
    date, slot, test = np.array([str(d)[:10] for d in fc["date"]]), fc["slot"].astype(int), fc["test"].astype(int)
    all_date, all_slot = np.array([str(d)[:10] for d in fc["all_date"]]), fc["all_slot"].astype(int)
    if not (np.array_equal(all_date[test], date) and np.array_equal(all_slot[test], slot)):
        raise ValueError("the test rows do not point at their own date and slot in the series")
    if not (np.diff(test) > 0).all() or slot.min() < 0 or slot.max() >= K:
        raise ValueError("windows out of order or a slot outside the session")
    open_ = (pd.to_datetime(pd.Series(date)) + pd.Timedelta(minutes=OPEN_MINUTE)).dt.tz_localize(TZ).dt.tz_convert("UTC")
    start = open_ + pd.to_timedelta(slot * L, unit="min")
    end = start + pd.Timedelta(minutes=L)
    text0, text1 = pd.to_datetime(pd.Series(fc["start_utc"].astype(str)), utc=True), pd.to_datetime(pd.Series(fc["end_utc"].astype(str)), utc=True)
    bad = int((ov._ns(start) != ov._ns(text0)).sum() + (ov._ns(end) != ov._ns(text1)).sum())
    if bad:
        raise ValueError(f"{bad} window stamps differ from the forecast file's start_utc / end_utc")
    w = pd.DataFrame({"day": date, "slot": slot, "start": start, "end": end, "session_end": open_ + pd.Timedelta(minutes=K * L), "row": test})
    info = {"models": [str(m) for m in fc["models"]], "L": L, "K": K, "windows": int(len(all_date)), "test_windows": int(len(test)),
            "test_days": int(len(np.unique(date))), "first_test_day": str(date[0]), "last_test_day": str(date[-1])}
    return w, info


def build_panel(fc: dict) -> dict:
    """The panel of spdcov.optdisp.trade_table from the forecast file: the weights of each test window, each model's
    forecast matrices, the realised matrices (the oracle: the scorer's, covariances shrunk 0.05), and the mean realised
    matrix of the 60 earlier days of the slot, from every window of the series (training days included)."""
    models = [str(m) for m in fc["models"]]
    if [m for m in MODELS if m not in models]:
        raise ValueError(f"models missing from the forecast file: {sorted(set(MODELS) - set(models))}")
    test = fc["test"].astype(int)
    C_all = fc["all_C"].astype(float)
    if not np.array_equal(C_all[test], fc["C"].astype(float)):
        raise ValueError("all_C[test] is not C")
    Cbar = od.earlier_mean_matrix(C_all, fc["all_slot"].astype(int))[test]
    return {"w": fc["w"].astype(float), "F": {m: fc["F"][models.index(m)].astype(float) for m in MODELS}, "C": fc["C"].astype(float), "Cbar": Cbar,
            "var_only": list(VAR_ONLY)}


# ------------------------------------------------------------------ the sector side files

def _side(period: str, name: str) -> dict:
    with np.load(SIDE / f"{period}_{name}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _fund_order(z: dict, what: str) -> np.ndarray:
    """Positions of FUNDS (the eleven sectors, then the index) in a side file's `funds`."""
    funds = [str(f) for f in z["funds"]]
    if sorted(funds) != sorted(FUNDS):
        raise ValueError(f"{what}: funds {funds}")
    return np.array([funds.index(f) for f in FUNDS])


def load_fund_quotes(period: str, windows: pd.DataFrame) -> pd.DataFrame:
    """Each fund's quote by minute on the test days, from s<k>_minute_quotes.npz: root, ts, bid, ask, mid. Stamp m of a
    day is 09:35 New York + m minutes; a cell holds the last kept quote at or before the stamp (a standing quote), so
    the rows enter optvar as the fund's records. A cell without a quote gives a row without a mid."""
    z = _side(period, "minute_quotes")
    col = _fund_order(z, "minute quotes")
    dates = np.array([str(d)[:10] for d in z["dates"]])
    days = pd.unique(windows["day"])
    di = pd.Index(dates).get_indexer(days)
    if (di < 0).any():
        raise ValueError(f"minute quotes: {int((di < 0).sum())} test days are not in the side file (first {days[di < 0][0]})")
    minutes = z["minutes"].astype(int)
    open_ns = ov._ns((pd.to_datetime(pd.Series(days)) + pd.Timedelta(minutes=OPEN_MINUTE)).dt.tz_localize(TZ))
    ts = ov._stamp((open_ns[:, None] + minutes[None] * ov.NS_MINUTE).ravel())
    parts = []
    for f, c in zip(FUNDS, col):
        parts.append(pd.DataFrame({"root": f, "ts": ts, "bid": z["bid"][di][:, :, c].astype(float).ravel(), "ask": z["ask"][di][:, :, c].astype(float).ravel(),
                                   "mid": z["mid"][di][:, :, c].astype(float).ravel()}))
    return pd.concat(parts, ignore_index=True)


def load_realised_matrices(period: str, windows: pd.DataFrame) -> np.ndarray:
    """Per test window, from s<k>_cov12_w70.npz (unshrunk, the index as a twelfth fund; same rows as the series): the
    realised matrix (N, 12, 12) in the order of FUNDS (the eleven sectors, then the index)."""
    z = _side(period, "cov12_w70")
    col = _fund_order(z, "cov12")
    rows = windows["row"].to_numpy(int)
    dates = np.array([str(d)[:10] for d in z["dates"]])
    if not (np.array_equal(dates[z["day"].astype(int)[rows]], windows["day"].to_numpy()) and np.array_equal(z["slot"].astype(int)[rows], windows["slot"].to_numpy())):
        raise ValueError("cov12: its rows are not the rows of the series")
    return z["cov"][rows][:, col][:, :, col].astype(float)


def load_realised(period: str, windows: pd.DataFrame, w: np.ndarray) -> pd.DataFrame:
    """Per test window, from the unshrunk matrices of load_realised_matrices: rv_index, the index's realised variance,
    and wCw, the weighted sectors' (w' C w)."""
    C = load_realised_matrices(period, windows)
    n = len(SECTORS)
    return pd.DataFrame({"rv_index": C[:, n, n], "wCw": np.einsum("ti,tij,tj->t", w, C[:, :n, :n], w)})


# ------------------------------------------------------------------ the option tables

def load_options(period: str, windows: pd.DataFrame, log=print):
    """The option quotes standing at the window boundaries, for every fund that has a table in the period:
    (quotes, missing funds). quotes: root, day, ts, expiry, strike, cp, bid, ask, age - the input of optvar.

    Assumed of data/sopt_quotes/<period>/<fund>_bounds.parquet (the layout of the futures boundary tables), and checked:
    columns O_COLS (day = New York session date; ts_utc = the boundary instant; expiry = the expiry instant, a stamp
    between 09:30 and 17:00 New York of the expiry day; strike in dollars of the fund's price that day; cp = C / P; bid,
    ask in dollars per share, empty when that side has no order) and optionally `age_min`; one row per option, day and
    boundary at which a quote stands; no option twice at one boundary. Only the rows of the test days at the stamps at
    which a window starts or ends are kept."""
    import pyarrow.parquet as pq

    bounds = np.unique(np.r_[ov._ns(windows["start"]), ov._ns(windows["end"])])
    days = set(windows["day"])
    Q, missing = [], []
    for fund in FUNDS:
        path = QUOTES / period / f"{fund}_bounds.parquet"
        if not path.exists():
            missing.append(fund)
            continue
        t0 = time.time()
        have = pq.read_schema(path).names
        need = [c for c in O_COLS.values() if c not in have]
        if need:
            raise SystemExit(f"{path}: columns {need} are missing (has {have})")
        b = pq.read_table(path, columns=list(O_COLS.values()) + [c for c in (O_AGE, O_RANK) if c in have]).to_pandas().rename(columns={v: k for k, v in O_COLS.items()})
        b["day"] = ot._days(b["day"])
        absent = sorted(days - set(pd.unique(b["day"])))
        if absent:                                    # not refused: a fund can have a day without a quoted option; it is out of the leg that day
            log(f"  {fund}: {len(absent)} test days of the series have no row (first {absent[0]})")
        b = b[b["day"].isin(days)]
        ts = ov._ns(b["ts"])
        b = b[np.isin(ts, bounds)].reset_index(drop=True)
        if not len(b):
            raise SystemExit(f"{path}: no row on a test day at a window boundary (`day` is not the New York session date of the forecast file, or "
                             "`ts_utc` is not the boundary instant)")
        if not set(pd.unique(b["cp"])) <= {"C", "P"}:
            raise SystemExit(f"{path}: `cp` must be C or P (has {sorted(map(str, pd.unique(b['cp'])))[:5]})")
        if len(b):
            local = pd.to_datetime(b["expiry"], utc=True).dt.tz_convert(TZ)
            minute = (local.dt.hour * 60 + local.dt.minute).to_numpy()
            odd = (minute < 9 * 60 + 30) | (minute > 17 * 60)
            if odd.any():
                raise SystemExit(f"{path}: `expiry` is not the expiry instant (a stamp outside 09:30 to 17:00 New York: {local[odd].iloc[0]}; a date "
                                 "alone reads as the evening before)")
            if b.duplicated(["day", "ts", "expiry", "strike", "cp"]).any():
                bad = b[b.duplicated(["day", "ts", "expiry", "strike", "cp"], keep=False)].iloc[0]
                raise SystemExit(f"{path}: more than one row for an option at a boundary ({bad['day']}, expiry {bad['expiry']}, strike {bad['strike']} {bad['cp']})")
        b = b.rename(columns={O_AGE: "age"})
        if "age" not in b.columns:
            b["age"] = 0.0
        b.insert(0, "root", fund)
        Q.append(b)
        log(f"  {fund}: {len(b):,} standing quotes at the boundaries, {time.time() - t0:.0f} s")
    if not Q:
        raise SystemExit(f"no option table in {QUOTES / period}")
    return pd.concat(Q, ignore_index=True), missing


# ------------------------------------------------------------------ tables shared by the two modes

def expiry_tables(win: pd.DataFrame, chosen: pd.DataFrame, quotes: pd.DataFrame | None = None) -> dict:
    """The common expiry: per day what the rule did; windows by expiry class and weekday. With the option quotes and
    their column `sector_rank`: on how many days the rule's date is the one the tables mark as the sectors' nearest for
    SPY (`sector_rank` 1), and on how many SPY has an option of the rule's date at all."""
    c = chosen.copy()
    has = c["expiry_day"].to_numpy(np.int64) != ov.NAT
    later = has & (c["first_day"].to_numpy(np.int64) != c["expiry_day"].to_numpy(np.int64))
    rule = pd.DataFrame([{"days": len(c), "with_common_expiry": int(has.sum()), "none": int((~has).sum()), "earliest_sector_expiry_not_taken": int(later.sum()),
                          "share_min": float(c.loc[has, "share"].min()) if has.any() else np.nan, "share_median": float(c.loc[has, "share"].median()) if has.any() else np.nan,
                          "sectors_min": int(c.loc[has, "sectors"].min()) if has.any() else 0}])
    if quotes is not None:
        s = quotes.loc[(quotes["root"] == INDEX).to_numpy(), ["day", "expiry"] + ([O_RANK] if O_RANK in quotes.columns else [])].drop_duplicates()
        s = s.assign(e=ov._local_day(ov._ns(s["expiry"]), TZ) if len(s) else np.zeros(0, np.int64))
        pair = lambda d: set(zip(d["day"], d["e"]))
        mine = list(zip(c["day"], c["expiry_day"].to_numpy(np.int64)))
        rule["index_has_the_date"] = int(sum(has[i] and mine[i] in pair(s) for i in range(len(c))))
        if O_RANK in s.columns:
            rule["date_is_sector_rank_1"] = int(sum(has[i] and mine[i] in pair(s[s[O_RANK] == 1]) for i in range(len(c))))
    t = win[win["cls"].notna().to_numpy()].copy()
    t["weekday"] = pd.to_datetime(t["day"]).dt.day_name().str.slice(0, 3)
    t["expiry_time"] = pd.to_datetime(t["expiry"]).dt.tz_convert(TZ).dt.strftime("%a %H:%M")
    by = t.groupby(["cls", "weekday", "expiry_time", "primary"], sort=True).agg(windows=("slot", "size"), days=("day", "nunique"), ok=("status", lambda s: int((s == "ok").sum())),
                                                                              leg_share=("leg_share", "mean"), leg_n=("leg_n", "mean"))
    return {"expiry_rule": rule, "windows_by_class": by}


def status_tables(win: pd.DataFrame, arr: dict) -> dict:
    by_slot = win.groupby(["slot", "status"], sort=True).size().unstack("status", fill_value=0)
    prim = win[win["primary"].to_numpy(bool)]
    return {"windows_by_slot_status": by_slot, "primary_windows_by_slot_status": prim.groupby(["slot", "status"], sort=True).size().unstack("status", fill_value=0),
            "legs_by_fund_status": od.leg_counts(arr, SECTORS, INDEX)}


def _qt(v, p) -> float:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, p)) if len(v) else float("nan")


def _samples(win: pd.DataFrame) -> list:
    """(label, mask) of the windows with an expiry: each expiry class, then the primary sample, the rest and all."""
    cls, prim = win["cls"].to_numpy(float), win["primary"].to_numpy(bool)
    has = np.isfinite(cls)
    out = [(f"class {int(c)}", has & (cls == c)) for c in sorted(np.unique(cls[has]))]
    return out + [("primary", has & prim), ("rest", has & ~prim), ("all", has)]


def leg_tables(win: pd.DataFrame, arr: dict, legs: pd.DataFrame, min_days: int = ov.MIN_DAYS, min_weight: float = od.MIN_WEIGHT) -> dict:
    """What the quotes say about the trade, with no payoff: the leg, the spreads, the option cost of a round trip in
    units of b_I, B / b_I and the windows left after the history of the class rule. By expiry class (calendar days to
    the expiry, 4 = four or more), for the primary sample (classes 0 and 1 and Friday to Monday), the rest and all.
    Needs the terms of the start (spdcov.optdisp.start_terms or priced legs)."""
    n = len(SECTORS)
    start = SIGNAL_LEG == "start"
    leg_s, share_s = (arr["leg0"], win["leg0_share"].to_numpy(float)) if start else (arr["leg"], win["leg_share"].to_numpy(float))
    with np.errstate(invalid="ignore"):
        enough = share_s >= min_weight - od.EPS
    ok = (win["status"] == "ok").to_numpy()
    start_ok = arr["index0"] & enough & np.isfinite(win["cls"].to_numpy(float)) & ~win["status"].isin(["no_weights"]).to_numpy()
    bI, Bs = win["bI"].to_numpy(float), win["B_signal"].to_numpy(float)
    usable = np.isfinite(Bs) & enough
    ready = ok & usable & od.history_ready(win, usable, min_days=min_days)
    with np.errstate(invalid="ignore", divide="ignore"):
        r, c = Bs / bI, win["cost_opt"].to_numpy(float) / bI
    ln, nc, closed_share = leg_s.sum(1), win["not_closed"].to_numpy(int), win["leg_share"].to_numpy(float)
    rows, sizes = [], []
    for name, m in _samples(win):
        a, b = m & start_ok, m & ok
        rows.append({"sample": name, "windows": int(m.sum()), "index_and_two_thirds_at_start": int(a.sum()), "index_closed_too": int(b.sum()),
                     "with_history": int((m & ready).sum()),
                     "leg_n_mean": float(ln[a].mean()) if a.any() else np.nan, "leg_n_min": int(ln[a].min()) if a.any() else 0, "leg_n_q25": _qt(ln[a], 0.25),
                     "leg_n_median": _qt(ln[a], 0.5), "leg_n_q75": _qt(ln[a], 0.75), "leg_n_max": int(ln[a].max()) if a.any() else 0,
                     "leg_share_median": _qt(share_s[a], 0.5),
                     "windows_with_a_sector_not_closed": int((nc[b] > 0).sum()), "sectors_not_closed": int(nc[b].sum()),
                     "closed_leg_below_two_thirds": int((closed_share[b] < min_weight - od.EPS).sum()),
                     "option_cost_over_bI_median": _qt(c[b], 0.5), "option_cost_over_bI_q25": _qt(c[b], 0.25), "option_cost_over_bI_q75": _qt(c[b], 0.75),
                     "option_cost_over_bI_mean": float(np.nanmean(c[b])) if b.any() else np.nan,
                     "B_over_bI_mean": float(np.nanmean(r[a])) if a.any() else np.nan, "B_over_bI_sd": float(np.nanstd(r[a])) if a.any() else np.nan,
                     "B_over_bI_q05": _qt(r[a], 0.05), "B_over_bI_q50": _qt(r[a], 0.5), "B_over_bI_q95": _qt(r[a], 0.95),
                     "B_not_positive": float((r[a][np.isfinite(r[a])] <= 0).mean()) if np.isfinite(r[a]).any() else np.nan})
        cnt = np.bincount(ln[a], minlength=n + 1)
        sizes.append({"sample": name, **{f"{k}": int(cnt[k]) for k in range(n + 1)}})
    # per fund
    key = pd.MultiIndex.from_arrays([win["day"].to_numpy(), win["slot"].to_numpy()])
    pos = key.get_indexer(pd.MultiIndex.from_arrays([legs["day"].to_numpy(), legs["slot"].to_numpy()]))
    col = pd.Index(FUNDS).get_indexer(legs["root"])
    in0, closed = np.zeros((len(win), n + 1), bool), arr["status"] == "ok"
    in0[:, :n], in0[:, n] = arr["leg0"], arr["index0"]

    def grid(cname):
        g = np.full((len(win), n + 1), np.nan)
        g[pos, col] = legs[cname].to_numpy(float)
        return g

    mid0, spr0, mid1, spr1, age0 = grid("mid0"), grid("spread0"), grid("mid1"), grid("spread1"), grid("stale0")
    listed = arr["status"] != "no_expiry"
    S0, K = grid("S0"), grid("strike")
    funds, lost = [], []
    for name, m in _samples(win):
        t = m & start_ok                                                       # the windows the trade would enter
        for i, f in enumerate(FUNDS):
            with np.errstate(invalid="ignore", divide="ignore"):
                r0, r1 = spr0[m, i] / mid0[m, i], spr1[m & in0[:, i], i] / mid1[m & in0[:, i], i]
                off = np.abs(np.log(S0[m, i] / K[m, i]))
            funds.append({"sample": name, "fund": f, "windows": int(m.sum()), "expiry_in_table": float(listed[m, i].mean()) if m.any() else np.nan,
                          "two_sided_start": float(np.isfinite(mid0[m, i]).mean()) if m.any() else np.nan,
                          "in_leg_start": float(in0[m, i].mean()) if m.any() else np.nan,
                          "spread_over_mid_start_median": _qt(r0, 0.5), "spread_over_mid_start_q75": _qt(r0, 0.75),
                          "spread_over_mid_end_median": _qt(r1, 0.5),
                          "quote_age_start_q95_min": _qt(age0[m, i], 0.95), "strike_from_mid_median_bp": 1e4 * _qt(off, 0.5),
                          "in_leg_of_entered_windows": float(in0[t, i].mean()) if t.any() else np.nan,
                          "not_closed_of_entered": int((in0[t, i] & ~closed[t, i]).sum())})
        t = m & ok
        if t.any():
            st = pd.DataFrame({"fund": np.tile(np.array(SECTORS, object), int(t.sum())), "why": arr["status"][t][:, :n].ravel(),
                               "lost": (arr["leg0"][t] & ~arr["leg"][t]).ravel()})
            st = st[st["lost"]]
            if len(st):
                lost.append(st.groupby(["fund", "why"]).size().rename("windows").reset_index().assign(sample=name))
    out = {"leg_by_class": pd.DataFrame(rows).set_index("sample"), "leg_size_by_class": pd.DataFrame(sizes).set_index("sample"),
           "funds_by_class": pd.DataFrame(funds).set_index(["sample", "fund"]),
           "not_closed_by_fund": (pd.concat(lost, ignore_index=True).set_index(["sample", "fund", "why"]) if lost
                                  else pd.DataFrame({"windows": []}, index=pd.MultiIndex.from_arrays([[], [], []], names=["sample", "fund", "why"])))}
    return out


def _inputs(series: str, log, values: bool):
    period = period_of(series)
    fc = load_forecasts(series, None if values else STAMP_KEYS)
    windows, info = build_windows(fc)
    log(f"{series}: {info['L']}-minute windows, {info['test_windows']} test windows on {info['test_days']} days ({info['first_test_day']} to "
        f"{info['last_test_day']}); stamps agree with the file's text stamps")
    return period, fc, windows, info


# ------------------------------------------------------------------ quotes only

def quotes_only(series: str, log=print) -> None:
    """Any period, no hash: the common expiry, the choice of each fund's straddle and its quotes, the short leg and the
    status of every window, from quotes alone (spdcov.optdisp.quote_stage). Reads the stamps and the weights of the
    forecast file, the funds' minute quotes and the option boundary tables. No implied volatility, no break-even
    variance, no B, no payoff, no profit, no signal; no forecast and no realised matrix is read."""
    try:
        period_of(series)
    except ValueError as e:
        raise SystemExit(f"refused: {e}") from None
    t0 = time.time()
    period, fc, windows, info = _inputs(series, log, values=False)
    fut = load_fund_quotes(period, windows)
    quotes, missing = load_options(period, windows, log)
    log(f"  loaded in {time.time() - t0:.0f} s: {len(quotes):,} standing option quotes, {len(fut):,} fund quote rows")
    win, legs, arr, chosen = od.quote_stage(windows, quotes, fut, fc["w"].astype(float), SECTORS, INDEX, signal_leg=SIGNAL_LEG)
    prim = legs[legs["primary"].to_numpy(bool)]
    tables = {**leg_tables(win, arr, legs), **status_tables(win, arr), **expiry_tables(win, chosen, quotes),
              "liquidity_by_fund_primary": ov.liquidity_rule(prim, roots=FUNDS).reindex(FUNDS), "quotes_by_fund_primary": ot.quote_diagnostics(legs)}
    out = OUT / "quotes" / period
    ot.write_tables(out, tables)
    meta = {"mode": "quotes-only", "series": series, "period": period, "code_sha256": code_hash(), "signal_leg": SIGNAL_LEG, "funds_without_table": missing,
            "forecast": info, "standing_quotes": int(len(quotes)), "fund_quote_rows": int(len(fut)), "seconds": round(time.time() - t0),
            "written_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    L = [f"# Quotes only: {series}", "",
         f"Written {meta['written_utc']} by `experiments/d_trade.py --quotes-only`; code sha256 `{meta['code_sha256']}` (not frozen). No payoff, no "
         "profit, no signal, no forecast, no realised matrix: the common expiry, the choice of each straddle, its quotes, the implied volatility and "
         "dollar gamma at the start (for B, b_I and the cost in units of b_I), the legs, and counts.",
         f"{info['test_windows']} test windows on {info['test_days']} days, {info['first_test_day']} to {info['last_test_day']}. Funds without an option "
         "table: " + (", ".join(missing) or "none") + ".", "",
         *leg_report(tables),
         "## The common expiry", "", ot.md(tables["expiry_rule"]), "", "Windows by expiry class, weekday and expiry time (New York):", "", ot.md(tables["windows_by_class"]), "",
         "## Windows by slot and status (quotes alone)", "", ot.md(tables["windows_by_slot_status"]), "", "Primary sample:", "",
         ot.md(tables["primary_windows_by_slot_status"]), "",
         "## Funds by the status of their straddle", "", ot.md(tables["legs_by_fund_status"]), "",
         "## Quotes by fund, primary sample", "", "Share of the windows with a two-sided straddle at both ends, median spread over mid (the liquidity "
         "figures of A20; A22 has no liquidity rule, the leg rule stands in its place):", "", ot.md(tables["liquidity_by_fund_primary"]), "",
         ot.md(tables["quotes_by_fund_primary"]), ""]
    (out / "QUOTES.md").write_text("\n".join(L) + "\n")
    log(f"  written: {out}, {time.time() - t0:.0f} s")


LEG_FMT = {"leg_n_mean": "{:.1f}", "leg_n_q25": "{:.0f}", "leg_n_median": "{:.0f}", "leg_n_q75": "{:.0f}", "quote_age_start_q95_min": "{:.0f}",
           "strike_from_mid_median_bp": "{:.0f}"}


def leg_report(t: dict) -> list[str]:
    """The tables of leg_tables as text (shared by the two modes)."""
    a = t["leg_by_class"]
    f = t["funds_by_class"]
    pick = lambda s: f.xs(s, level="sample")
    return ["## The leg, the cost and B by expiry class (no payoff)", "",
            "`class k`: k calendar days from the trade day to the expiry (4: four or more); `primary`: the expiry is on the trade day or the next "
            "weekday. `index_and_two_thirds_at_start`: SPY's straddle and sectors holding two thirds of the weight are quoted two-sided at the start "
            "with a spread of at most 25% of mid; `index_closed_too`: SPY can also be closed at the end (the windows that trade); `with_history`: of "
            "those, the windows with at least 20 earlier windows of their slot and class that hold a signal (the class rule).", "",
            ot.md(a[["windows", "index_and_two_thirds_at_start", "index_closed_too", "with_history"]]), "",
            "Sectors in the leg at the start (windows of `index_and_two_thirds_at_start`), and sectors of the leg that cannot be closed at the end "
            "(windows of `index_closed_too`; `closed_leg_below_two_thirds`: windows whose closed sectors hold less than two thirds of the weight):", "",
            ot.md(a[["leg_n_mean", "leg_n_min", "leg_n_q25", "leg_n_median", "leg_n_q75", "leg_n_max", "leg_share_median", "windows_with_a_sector_not_closed",
                     "sectors_not_closed", "closed_leg_below_two_thirds"]], LEG_FMT), "",
            "Windows by the number of sectors in the leg at the start:", "", ot.md(t["leg_size_by_class"]), "",
            "The option cost of one round trip of the whole trade in units of b_I: half the quoted straddle spread at the start and at the end of SPY "
            "and of each closed sector, each over its dollar gamma, the sectors weighted by w_i^2 (the hedges' cost is not in it). B / b_I: B on the "
            "leg of the start; `B_not_positive`: share of the windows.", "",
            ot.md(a[["option_cost_over_bI_median", "option_cost_over_bI_q25", "option_cost_over_bI_q75", "option_cost_over_bI_mean", "B_over_bI_mean",
                     "B_over_bI_sd", "B_over_bI_q05", "B_over_bI_q50", "B_over_bI_q95", "B_not_positive"]]), "",
            "## The straddles by fund", "",
            "`expiry_in_table`: share of the windows in which the fund has an option of the common expiry in its table; `two_sided_start`, "
            "`in_leg_start`: share of the windows; the spreads are the straddle's quoted spread over its mid (start: over the two-sided quotes; end: "
            "of the straddles in the leg at the start); `in_leg_of_entered_windows`: share of the windows that pass the start rules; "
            "`not_closed_of_entered`: windows.", "", "Primary sample:", "", ot.md(pick("primary"), LEG_FMT), "", "All windows:", "", ot.md(pick("all"), LEG_FMT), "",
            "Sectors of the leg that could not be closed, by fund and reason (windows that trade; all classes):", "",
            ot.md(t["not_closed_by_fund"].xs("all", level="sample")) if len(t["not_closed_by_fund"]) and "all" in t["not_closed_by_fund"].index.get_level_values("sample")
            else "none", ""]


# ------------------------------------------------------------------ the run

def pairs_of(models) -> list:
    """The paired differences that are reported: each signal and the oracle less the reference, each model less HAR
    matrix, each model with a `var-only` signal less that signal, and each one's own value with its interval."""
    vo = [m + od.VARONLY for m in VAR_ONLY]
    names = list(models) + vo + [ov.REF, ov.ORACLE]
    return ([(m, ov.REF) for m in list(models) + vo + [ov.ORACLE]] + [(m, "har_matrix") for m in models if m != "har_matrix"]
            + [(m, m + od.VARONLY) for m in VAR_ONLY] + [(m, None) for m in names])


def diagnostics(win: pd.DataFrame) -> pd.DataFrame:
    """Per sample (each expiry class, the primary sample, the rest, all), on the windows that trade: what the trade
    looks like. Costs and payoffs in units of b_I. `cost`: the whole round trip (options and hedges); `long`: the payoff
    of the long trade before costs; `rvx_less_B`: the realised cross term on the hedge grid less B, both on the closed
    leg (what the payoff would be if B were what the market charges for the window); `corr_payoff_rvx`: correlation of
    the two; `x_oracle_median`: the oracle's signal."""
    rows = []
    trade = (win["skip"] == "").to_numpy() & np.isfinite(win["payoff"].to_numpy(float)) & np.isfinite(win["cost"].to_numpy(float))
    for name, m in _samples(win):
        g = win[m & trade]
        q = lambda c, p: _qt(g[c].to_numpy(float), p)
        bI = g["bI"].to_numpy(float)
        pay, tgt = g["payoff"].to_numpy(float) / bI, (g["rvx_hedge"].to_numpy(float) - g["B"].to_numpy(float)) / bI
        mean = lambda v: float(np.mean(v)) if len(v) else np.nan
        rows.append({"sample": name, "windows": len(g), "closed_leg_n_mean": float(g["leg_n"].mean()) if len(g) else np.nan,
                     "hours_to_expiry_median": q("T0", 0.5) * 365.0 * 24.0, "iv0_index_median": q("iv0_index", 0.5),
                     "cost_median": _qt(g["cost"].to_numpy(float) / bI, 0.5), "option_cost_median": _qt(g["cost_opt"].to_numpy(float) / bI, 0.5),
                     "long_mean": mean(pay), "long_sd": float(np.std(pay)) if len(g) else np.nan, "rvx_less_B_mean": mean(tgt),
                     "corr_payoff_rvx": float(np.corrcoef(pay, tgt)[0, 1]) if len(g) > 2 else np.nan,
                     "x_oracle_median": q("x_" + ov.ORACLE, 0.5)})
    return pd.DataFrame(rows).set_index("sample")


def paired(trades: pd.DataFrame, pairs, n_boot: int, sample=None) -> pd.DataFrame:
    """optvar.paired_table, or an empty table when the sample has no day on which every signal has a trade (the
    bootstrap of optvar cannot draw from no day; `s4` has no trade in its primary sample)."""
    if not len(ov.day_grid(ov.in_sample(trades, sample), True)):
        return pd.DataFrame(columns=["model", "ref", "stat", "diff", "lo", "hi"])
    return ov.paired_table(trades, pairs, n_boot=n_boot, sample=sample)


def _pmd(p: pd.DataFrame, **kw) -> str:
    return ot.paired_md(p, **kw) if len(p) else "none: the sample has no day on which every signal has a trade"


def identity(series: str, log=print) -> None:
    """The development period only, no forecast in it (A22 note 2, (i)): the payoff of each hedged straddle against its
    realised variance less its break-even, and the payoff of the trade against the realised cross term less B, by
    expiry class, on every window in which the legs can be opened and closed (spdcov.optdisp.identity_check). Reads
    the stamps and the weights of the forecast file, the funds' minute quotes, the option tables and the unshrunk
    12 x 12 realised matrices of the side file. No forecast, no signal, no position, no profit of a signal."""
    try:
        period = period_of(series)
    except ValueError as e:
        raise SystemExit(f"refused: {e}") from None
    if period != DEV:
        raise SystemExit(f"refused: the identity check prices straddles; it is run on the development period ({DEV}) only")
    t0 = time.time()
    period, fc, windows, info = _inputs(series, log, values=False)
    w = fc["w"].astype(float)
    fut = load_fund_quotes(period, windows)
    R = load_realised_matrices(period, windows)
    quotes, missing = load_options(period, windows, log)
    windows_s, w_s, order = od._sorted(windows, w)
    legs, _ = od.leg_stage(windows_s, quotes, fut, w_s, SECTORS, INDEX)
    tab, by_fund = od.identity_check(legs, windows_s, w_s, R[order], SECTORS, INDEX)
    out = OUT / "identity" / period
    ot.write_tables(out, {"identity_by_class": tab, "identity_by_fund": by_fund})
    meta = {"mode": "identity", "series": series, "period": period, "code_sha256": code_hash(), "funds_without_table": missing, "forecast": info,
            "seconds": round(time.time() - t0), "written_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    cols = ["n", "corr", "rank_corr", "slope", "intercept", "mean_y", "mean_x", "sd_y", "sd_x"]
    part = lambda rows: ot.md(tab.loc[[i for i in tab.index if i[1] in rows], cols])
    spy = tab.xs("index leg", level="what")
    L = [f"# The payoff identity on real quotes: {series}", "",
         f"Written {meta['written_utc']} by `experiments/d_trade.py --identity`; code sha256 `{meta['code_sha256']}` (not frozen). No forecast, no signal, "
         "no position. Every hedged straddle as the trade builds it (strike nearest the fund's mid at the start, common expiry, hedged every five "
         "minutes); a leg counts when it can be opened and closed by the leg rules (two-sided, spread at most 25% of mid at the start and 50% at the "
         "end); the two-thirds rule and the history are not applied. Realised variances and the cross term: the unshrunk 12 x 12 matrices of the side "
         "file with the day's weights. `corr`, `slope`, `intercept`: of y on x; `rank_corr`: Spearman.", "",
         "## The trade", "", "y = payoff / b_I; x = (realised cross term on the closed leg less B) / b_I, with w' R w (`trade`), with SPY's own "
         "realised variance in its place (`trade, index's own variance`), and with the returns between hedge times (`trade, hedge grid`). Windows in "
         "which SPY and at least one sector can be opened and closed.", "", part(od.IDENTITY_ROWS[:3]), "",
         "## The legs", "", "y = payoff of the leg / its b; x = (its realised variance less b) / b. `index leg`: SPY, every window in which it can be "
         "opened and closed; `sector legs`: every sector and window in which it can, together.", "", part(od.IDENTITY_ROWS[3:]), "",
         "## By fund, all classes", "", ot.md(by_fund.xs("all", level="sample")), "",
         "## The condition of the freeze (A22 note 2)", "",
         "The SPY leg tracks its realised variance less b in classes 0 and 1 (correlation above 0.5): "
         + "; ".join(f"class {k}: {spy.loc[f'class {k}', 'corr']:.3f} on {int(spy.loc[f'class {k}', 'n'])} windows" for k in (0, 1) if f"class {k}" in spy.index) + ".", ""]
    (out / "IDENTITY.md").write_text("\n".join(L) + "\n")
    log(f"  written: {out}, {time.time() - t0:.0f} s")


def run(series: str, n_boot: int, check: bool = False, sha: str = "", frozen: bool = False, log=print, debug: dict | None = None) -> None:
    """One period. debug (the development period only, never frozen; A22 note 2, (ii)): {"min_days": the history
    minimum of the class rule, "leg_weight": the share of the weight the leg must hold}, a run that is not a result,
    written apart (trade/debug/), to pass windows of every class through the code."""
    t0 = time.time()
    period, fc, windows, info = _inputs(series, log, values=True)
    panel = build_panel(fc)
    fut = load_fund_quotes(period, windows)
    real = load_realised(period, windows, panel["w"])
    if check:
        have = sorted(p.name for p in (QUOTES / period).glob("*_bounds.parquet")) if (QUOTES / period).exists() else []
        mid = fut["mid"].to_numpy(float)
        log(f"  models {info['models']}; weights: sum {panel['w'].sum(1).min():.3f} to {panel['w'].sum(1).max():.3f}, smallest {panel['w'].min():+.4f}; "
            f"fund quote rows {len(fut):,}, without a mid {int((~np.isfinite(mid)).sum())}; windows without a mean realised matrix {int(np.isnan(panel['Cbar'][:, 0, 0]).sum())}")
        x, tot = od.cross_term(panel["C"], panel["w"]), np.einsum("ti,tij,tj->t", panel["w"], panel["C"], panel["w"])
        log(f"  realised cross term over w' C w (the scorer's matrices): median {np.median(x / tot):.3f}, 5% point {np.quantile(x / tot, 0.05):.3f}, smallest "
            f"{(x / tot).min():.3f}; not positive in {int((x <= 0).sum())} windows")
        un = 1.0 - real["wCw"] / real["rv_index"]
        log(f"  share of SPY's realised variance that w' C w does not account for: {1.0 - real['wCw'].sum() / real['rv_index'].sum():.4f} "
            f"(by window: median {un.median():.4f}, 5% and 95% points {un.quantile(0.05):.4f}, {un.quantile(0.95):.4f})")
        log(f"  option boundary tables in {QUOTES / period}: {len(have)} files (not opened); funds without one: "
            + (", ".join(f for f in FUNDS if f"{f}_bounds.parquet" not in have) or "none"))
        return
    out, keep = OUT / period, KEEP / period
    min_days, leg_weight, tag = ov.MIN_DAYS, od.MIN_WEIGHT, ""
    if debug:
        if frozen or period != DEV:
            raise SystemExit(f"refused: a debugging run is on the development period ({DEV}) only and never frozen")
        min_days, leg_weight = int(debug.get("min_days", ov.MIN_DAYS)), float(debug.get("leg_weight", od.MIN_WEIGHT))
        tag = f"{period}_history{min_days}" + (f"_leg{leg_weight:.2f}" if leg_weight != od.MIN_WEIGHT else "")
        out, keep = OUT / "debug" / tag, KEEP / "debug" / tag
    if frozen and period != DEV and (out / "run.json").exists():
        raise SystemExit(f"refused: {period} has been run with the frozen code ({out / 'run.json'}); a period other than {DEV} is run once")
    quotes, missing = load_options(period, windows, log)
    log(f"  loaded in {time.time() - t0:.0f} s: {len(quotes):,} standing option quotes, {len(fut):,} fund quote rows")
    wtab = pd.concat([windows, real], axis=1)
    trades, counts, win, legs, arr, chosen = od.trade_table(wtab, quotes, fut, panel, SECTORS, INDEX, min_days=min_days, unit=UNIT, signal=SIGNAL,
                                                            signal_leg=SIGNAL_LEG, details=True, leg_weight=leg_weight)
    log(f"  trades built in {time.time() - t0:.0f} s")
    models = list(MODELS)
    names = models + [m + od.VARONLY for m in VAR_ONLY] + [ov.REF, ov.ORACLE]
    meas, rest = ov.measures(trades), ov.measures(trades, sample="rest")
    by_cls = ov.measures_by(trades, "cls", common=False)
    pair, pair_rest = paired(trades, pairs_of(models), n_boot), paired(trades, pairs_of(models), n_boot, sample="rest")
    log(f"  measured in {time.time() - t0:.0f} s")
    prim = trades[trades["primary"].to_numpy(bool)]
    tables = {"a22_measures_primary": meas.loc[names], "a22_measures_rest": rest.loc[names] if len(rest) else rest, "a22_measures_by_class": by_cls,
              "a22_paired_primary": pair, "a22_paired_rest": pair_rest,
              "counts_by_signal_reason": counts.groupby(level="model", sort=False).sum().loc[names],
              "counts_by_signal_reason_primary": ov.skip_counts(prim).groupby(level="model", sort=False).sum().loc[names],
              "period_stats": od.period_stats(win), "diagnostics": diagnostics(win), **leg_tables(win, arr, legs, min_days, leg_weight),
              **status_tables(win, arr),
              **expiry_tables(win, chosen, quotes), "quotes_by_fund_primary": ot.quote_diagnostics(legs)}
    ot.write_tables(out, tables)
    keep.mkdir(parents=True, exist_ok=True)
    safe = lambda d: d.assign(**{c: d[c].astype("string") for c in d.columns if d[c].dtype == object})
    safe(trades).to_parquet(keep / "trades.parquet", index=False)
    safe(win.drop(columns=[c for c in win.columns if c.startswith("why_")])).to_parquet(keep / "windows.parquet", index=False)
    safe(legs).to_parquet(keep / "legs.parquet", index=False)
    meta = {"series": series, "period": period, "code_sha256": sha, "frozen": frozen, "unit": UNIT, "signal": SIGNAL, "signal_leg": SIGNAL_LEG,
            "debug": {"min_days": min_days, "leg_weight": leg_weight, "tag": tag} if debug else None,
            "forecast_sha256": ot.file_hash(FORECASTS / f"{series}.npz"), "n_boot": n_boot, "funds_without_table": missing, "forecast": info,
            "standing_quotes": int(len(quotes)), "fund_quote_rows": int(len(fut)), "seconds": round(time.time() - t0),
            "written_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}}
    (out / "REPORT.md").write_text("\n".join(report(meta, info, tables, missing)) + "\n")
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")          # last: its presence says the run is complete
    log(f"  written: {out} (tables) and {keep} (per-trade tables), {time.time() - t0:.0f} s")


def report(meta: dict, info: dict, t: dict, missing) -> list[str]:
    unit = "B (the implied cross term)" if meta["unit"] == "B" else "b_I (the index straddle's implied variance over the window)"
    by_cls = t["a22_measures_by_class"]
    dbg = meta.get("debug")
    head = ([f"# NOT A RESULT: debugging run of {meta['series']}", "",
             f"**Not a result.** The history minimum of the class rule is {dbg['min_days']} windows in place of {ov.MIN_DAYS}"
             + (f" and the leg must hold {dbg['leg_weight']:.2f} of the weight in place of two thirds" if dbg["leg_weight"] != od.MIN_WEIGHT else "")
             + ", only to pass windows of every expiry class through the code (A22 note 2). No figure below is to be read.", ""] if dbg
            else [f"# Index against sectors: {meta['series']}", ""])
    return [*head,
            f"Written {meta['written_utc']} by `experiments/d_trade.py`; code sha256 `{meta['code_sha256']}`"
            + (" (frozen: given with `--frozen` and matched; this period is run once)." if meta["frozen"] else " (development run, not frozen)."),
            f"{info['test_windows']} test windows of {info['L']} minutes on {info['test_days']} days, {info['first_test_day']} to {info['last_test_day']}. "
            f"Bootstrap: days, 20-day blocks, {meta['n_boot']:,} resamples, seed 0, 95% percentile intervals. Funds without an option table: "
            + (", ".join(missing) or "none") + ".",
            f"The trade: long the SPY straddle (one unit of dollar gamma), short w_i^2 units of each sector straddle of the leg, one expiry, every leg "
            f"hedged with its own fund every five minutes; profit per trade in units of {unit}; signal `{meta['signal']}` on the leg `{meta['signal_leg']}`; "
            "Sharpe ratios of the daily sum over windows, annualised with 252 days, a day without a trade counting as zero; rank correlation of z with "
            "the payoff of the long trade before costs.", "",
            "## Primary sample (the options expire on the trade day or the next weekday)", "", ot.md(t["a22_measures_primary"][ot.COLS], ot.MF), "",
            "Paired differences (model less ref; an empty ref: the model's own value):", "", _pmd(t["a22_paired_primary"]), "",
            "## The rest (a later expiry)", "", ot.md(t["a22_measures_rest"][ot.COLS], ot.MF) if len(t["a22_measures_rest"]) else "none", "",
            "Paired differences, the rest:", "", _pmd(t["a22_paired_rest"]), "",
            "## By expiry class", "", ot.md(by_cls[ot.COLS], ot.MF) if len(by_cls) else "none", "",
            "## B, b_I and the residual", "", "`unexplained`: the share of SPY's realised variance that w' C w does not account for.", "", ot.md(t["period_stats"]), "",
            "The windows that trade, in units of b_I (`rvx_less_B`: realised cross term on the hedge grid less B):", "",
            ot.md(t["diagnostics"], {"hours_to_expiry_median": "{:.1f}", "closed_leg_n_mean": "{:.1f}"}), "",
            *leg_report(t),
            "## Windows", "", "By signal and reason (traded, or the first reason for which there is no trade), all windows:", "", ot.md(t["counts_by_signal_reason"]), "",
            "Primary sample:", "", ot.md(t["counts_by_signal_reason_primary"]), "",
            "By slot and status:", "", ot.md(t["windows_by_slot_status"]), "", "The common expiry:", "", ot.md(t["expiry_rule"]), "", ot.md(t["windows_by_class"]), "",
            "## Funds", "", "By the status of their straddle:", "", ot.md(t["legs_by_fund_status"]), "",
            "Quotes of the chosen straddles, primary sample:", "", ot.md(t["quotes_by_fund_primary"]), ""]


# ------------------------------------------------------------------ the periods other than s4 together

PREDICTIONS = {4: "Part 2, primary sample, periods other than `s4`: the oracle's Sharpe ratio before costs is above 3.",
               5: "Every model's rank correlation with the payoff is between 0.00 and 0.10.",
               6: "After costs every model loses.",
               7: "`r3_rob_slot` against HAR `matrix`, and each model against its `var-only` signal: the interval of the difference in Sharpe ratio "
                  "before costs includes zero."}


def verdicts(meas: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    """Predictions 4 to 7 of A22 as written, against the pooled measures and the pooled paired table. "Every model" is
    the five models; "each model against its var-only signal" is the two models that have one. 7 is met when every one
    of its intervals includes zero."""
    rc, sg, mn, sn = meas["rank_corr"], meas["sharpe_gross"], meas["mean_net"], meas["sharpe_net"]
    p = paired.set_index(["model", "ref", "stat"])
    rows = []
    add = lambda k, figure, met: rows.append({"prediction": k, "statement": PREDICTIONS[k], "figure": figure, "verdict": "met" if bool(met) else "not met"})
    add(4, f"oracle, Sharpe before costs {sg[ov.ORACLE]:.2f}", sg[ov.ORACLE] > 3)
    band = {m: bool(0.0 <= rc[m] <= 0.10) for m in MODELS}
    add(5, "rank correlation: " + "; ".join(f"{m} {rc[m]:+.3f}" for m in MODELS) + f". In 0.00..0.10: {sum(band.values())} of {len(MODELS)}", all(band.values()))
    loses = {m: bool(mn[m] < 0) for m in MODELS}
    add(6, "mean profit per trade after costs / Sharpe after costs: " + "; ".join(f"{m} {mn[m]:+.3f} / {sn[m]:+.2f}" for m in MODELS)
        + f". Losing: {sum(loses.values())} of {len(MODELS)}", all(loses.values()))
    parts, inside, also = [], [], []
    for a, b in [("r3_rob_slot", "har_matrix")] + [(m, m + od.VARONLY) for m in VAR_ONLY]:
        s = p.loc[(a, b, "sharpe_gross")]
        inside.append(bool(s["lo"] <= 0.0 <= s["hi"]))
        parts.append(f"{a} less {b} {s['diff']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] (zero {'inside' if inside[-1] else 'outside'})")
        if (a, b, "rank_corr") in p.index:                                         # A22 note: reported next to it; the verdict stays on the Sharpe ratio
            r = p.loc[(a, b, "rank_corr")]
            also.append(f"{a} less {b} {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
    add(7, "difference in Sharpe before costs: " + "; ".join(parts) + (". Difference in rank correlation (not part of the verdict): " + "; ".join(also) if also else ""),
        all(inside))
    return pd.DataFrame(rows).set_index("prediction")


def pool(sha: str, n_boot: int, log=print) -> None:
    """`s1`, `s2`, `s3` together, from the per-trade tables of their frozen runs: the measures per signal on the primary
    sample, pooled and by period; paired differences (blocks drawn inside each period); the verdicts of predictions 4
    to 7. Refused unless every period was run with the frozen code `sha`."""
    t0 = time.time()
    parts, stats, runs = [], [], []
    for p in POOLED:
        rj = OUT / p / "run.json"
        if not rj.exists():
            raise SystemExit(f"refused: {p} has not been run ({rj} is missing)")
        meta = json.loads(rj.read_text())
        if not meta.get("frozen") or meta.get("code_sha256") != sha:
            raise SystemExit(f"refused: {p} was not run with the frozen code {sha}")
        t = pd.read_parquet(KEEP / p / "trades.parquet")
        t.insert(0, "period", p)
        parts.append(t)
        stats.append(pd.read_csv(OUT / p / "period_stats.csv").assign(period=p))
        runs.append({"period": p, "series": meta["series"], "written_utc": meta["written_utc"], "test_days": meta["forecast"]["test_days"],
                     "test_windows": meta["forecast"]["test_windows"], "funds_without_table": " ".join(meta["funds_without_table"]), "forecast_sha256": meta["forecast_sha256"]})
    trades = pd.concat(parts, ignore_index=True)
    for c in ("model", "root", "day", "reason"):
        trades[c] = trades[c].astype(object)
    pairs = pairs_of(MODELS)
    of = lambda p: trades[(trades["period"] == p).to_numpy()]
    meas = ov.measures(trades)
    by_period = pd.concat({p: ov.measures(of(p)) for p in POOLED}, names=["period", "model"])
    pair = ov.paired_table(trades, pairs, n_boot=n_boot)
    paired_period = pd.concat([paired(of(p), pairs, n_boot).assign(period=p) for p in POOLED], ignore_index=True)   # a period without a trade: no rows
    v = verdicts(meas, pair)
    names = MODELS + [m + od.VARONLY for m in VAR_ONLY] + [ov.REF, ov.ORACLE]
    by_class = ov.measures_by(trades, "cls", common=False)
    rest, rest_period = ov.measures(trades, sample="rest"), pd.concat({p: ov.measures(of(p), sample="rest") for p in POOLED}, names=["period", "model"])
    pair_rest = paired(trades, pairs, n_boot, sample="rest")

    def reasons(t):
        return ov.skip_counts(t).groupby(level="model", sort=False).sum().reindex(names)

    prim = trades[trades["primary"].to_numpy(bool)]
    skips = pd.concat({**{p: reasons(of(p)) for p in POOLED}, "pooled": reasons(trades)}, names=["period", "model"]).fillna(0).astype(int)
    skips_prim = pd.concat({**{p: reasons(prim[(prim["period"] == p).to_numpy()]) for p in POOLED}, "pooled": reasons(prim)}, names=["period", "model"]).fillna(0).astype(int)
    legs_p = {name: pd.concat({p: pd.read_csv(OUT / p / f"{name}.csv", index_col=0) for p in POOLED}, names=["period", "sample"])
              for name in ("leg_by_class", "leg_size_by_class")}
    tables = {"a22_measures_pooled": meas, "a22_measures_by_period": by_period, "a22_paired_pooled": pair, "a22_paired_by_period": paired_period,
              "a22_measures_by_class_pooled": by_class, "a22_measures_rest_pooled": rest, "a22_measures_rest_by_period": rest_period,
              "a22_paired_rest_pooled": pair_rest, "counts_by_signal_reason": skips, "counts_by_signal_reason_primary": skips_prim,
              "leg_by_class": legs_p["leg_by_class"], "leg_size_by_class": legs_p["leg_size_by_class"],
              "period_stats": pd.concat(stats, ignore_index=True).set_index(["period", "sample"]),
              "a22_verdicts": v, "runs": pd.DataFrame(runs).set_index("period")}
    out = OUT / "pooled"
    ot.write_tables(out, tables)
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    lb = legs_p["leg_by_class"]
    L = ["# Index against sectors: s1, s2, s3 together", "",
         f"Written {now} by `experiments/d_trade.py --pool` from the per-trade tables of the frozen runs (code sha256 `{sha}`). Primary sample unless "
         f"said; unit `{UNIT}`, signal `{SIGNAL}`, signal leg `{SIGNAL_LEG}`. Intervals: block bootstrap over days, 20-day blocks drawn inside each "
         f"period, {n_boot:,} resamples, seed 0, 95%.", "", "## Predictions 4 to 7 of A22", ""]
    for k, row in v.iterrows():
        L += [f"{k}. {row['statement']} **{row['verdict'].upper()}.** {row['figure']}.", ""]
    L += ["## Pooled, primary sample", "", ot.md(meas[ot.COLS], ot.MF), "", ot.paired_md(pair), "", "## By period, primary sample", "",
          ot.md(by_period[ot.COLS], ot.MF), "", ot.paired_md(paired_period[paired_period["ref"] != ""], by=("period",)) if len(paired_period) else "none", "",
          "## By expiry class, pooled (classes 0 and 1 are the primary sample)", "", ot.md(by_class[ot.COLS], ot.MF) if len(by_class) else "none", "",
          "## The rest (a later expiry)", "", "Pooled:", "", ot.md(rest[ot.COLS], ot.MF), "", _pmd(pair_rest), "", "By period:", "",
          ot.md(rest_period[ot.COLS], ot.MF), "",
          "## Windows by signal and reason", "", "Primary sample:", "", ot.md(skips_prim), "", "All windows:", "", ot.md(skips), "",
          "## B, b_I and the residual by period", "", "`unexplained`: the share of SPY's realised variance that w' C w does not account for.", "",
          ot.md(tables["period_stats"]), "",
          "## The leg by period and class", "",
          ot.md(lb[["windows", "index_and_two_thirds_at_start", "index_closed_too", "with_history", "leg_n_mean", "leg_n_min", "leg_n_median", "leg_n_max",
                    "leg_share_median", "sectors_not_closed", "closed_leg_below_two_thirds", "option_cost_over_bI_median", "B_over_bI_mean"]], LEG_FMT), "",
          "Windows by the number of sectors in the leg at the start:", "", ot.md(legs_p["leg_size_by_class"]), "",
          "## The runs", "", ot.md(tables["runs"]), ""]
    (out / "REPORT.md").write_text("\n".join(L) + "\n")
    log(f"  written: {out}, {time.time() - t0:.0f} s")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", default="s4_tick_w70")
    ap.add_argument("--frozen", default=None, help="sha256 of optvar.py + optdisp.py + o_trade.py + d_trade.py; needed for every series but s4_tick_w70")
    ap.add_argument("--hash", action="store_true", help="print that hash and stop")
    ap.add_argument("--freeze", action="store_true", help="write FREEZE.md (once) and stop")
    ap.add_argument("--quotes-only", action="store_true", help="any period, no hash: options chosen and quotes read, nothing priced")
    ap.add_argument("--pool", action="store_true", help="s1, s2, s3 together, from their frozen runs")
    ap.add_argument("--n-boot", type=int, default=ov.N_BOOT)
    ap.add_argument("--check", action="store_true", help="forecast file and side files only; no option table is opened")
    ap.add_argument("--identity", action="store_true", help="s4 only, no forecast: each leg's payoff against its realised variance less b, by class")
    ap.add_argument("--debug-history", type=int, default=None, help="s4 only, not a result: the history minimum of the class rule")
    ap.add_argument("--debug-leg-share", type=float, default=None, help="s4 only, not a result: the share of the weight the leg must hold")
    a = ap.parse_args(argv)
    if a.hash:
        print(code_hash())
        return
    if a.freeze:
        write_freeze()
        return
    if a.quotes_only:
        quotes_only(a.series)
        return                                               # nothing below is reached: no forecast is read, no straddle is priced
    if a.identity:
        if a.frozen is not None:
            raise SystemExit("refused: the identity check is not a frozen run")
        identity(a.series)
        return
    debug = {k: v for k, v in (("min_days", a.debug_history), ("leg_weight", a.debug_leg_share)) if v is not None}
    if debug and (a.frozen is not None or a.pool or a.check or a.series != f"{DEV}_tick_w70"):
        raise SystemExit(f"refused: a debugging run is on the development period ({DEV}) only, never frozen, and nothing else")
    if a.pool:
        if a.frozen is None or a.frozen.strip().lower() != code_hash():
            raise SystemExit("refused: --pool needs --frozen <sha256 of the frozen code>, and the code as it was frozen")
        check_freeze(code_hash())
        pool(code_hash(), a.n_boot)
        return
    sha = guard(a.series, a.frozen)
    if a.frozen is not None and not a.check:
        check_freeze(sha, a.series)
    run(a.series, a.n_boot, a.check, sha, a.frozen is not None, debug=debug or None)


if __name__ == "__main__":
    main()
