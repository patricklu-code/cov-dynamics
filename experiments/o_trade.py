"""The options variance trade on one period: amendment A20 of results/CONFIRMATION_PLAN_2.md with its notes ("A20
note", "A20/A21 note 2"), from the forecast file and the tidy quote tables to the tables of results.

    .venv/bin/python -m experiments.o_trade --series tick_w70                 the development period (2024-26)
    .venv/bin/python -m experiments.o_trade --series f2_tick_w70 --quotes-only   quotes alone, any period, no payoff
    .venv/bin/python -m experiments.o_trade --hash                            the hash of the frozen code
    .venv/bin/python -m experiments.o_trade --freeze                          writes results/o_options/FREEZE.md, once
    .venv/bin/python -m experiments.o_trade --series hold_tick_w70 --frozen <hash>   one period, once
    .venv/bin/python -m experiments.o_trade --pool w70 --frozen <hash>        the four periods other than 2024-26 together
    .venv/bin/python -m experiments.o_trade --series tick_w70 --check         inputs and stamps only, no table read

Inputs (read only): data/forecasts_opt/<series>.npz (results/o_options/forecasts/README.md) and the tables of
data/opt_quotes/<period>/ (results/o_options/DATA.md): the option records for the options listed, the boundary tables
for the option quotes, the futures records for the future. Outputs: results/o_options/trade/<name>/ (REPORT.md and
csv tables; <name> is the period, with _w35 or _half for the side runs), trade/quotes/<name>/ for --quotes-only,
trade/pooled/ for --pool; the per-trade and per-window tables stay on the instance in data/opt_trade/<name>/.

The freeze: every series other than tick_* (2024-26) is refused unless --frozen gives the sha256 of the bytes of
spdcov/optvar.py, spdcov/optbook.py and this file, in that order, as they are when the run starts; the code, the
family list and the forecast file must be those of FREEZE.md; a period that has been run frozen is not run again.
--quotes-only (A20/A21 note 2, j) needs no hash on any period: it chooses the options and reads their quotes and
returns before any function that prices a straddle or reads a forecast is reached.

The mechanics are in spdcov/optvar.py; this file only loads, calls and writes. Amendment A21 (spdcov/optbook.py) was
withdrawn in full by note 2: nothing of it is run here. What this file assumes about the inputs is listed in
results/o_options/MECHANICS.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spdcov import optvar as ov

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "data" / "forecasts_opt"
QUOTES = ROOT / "data" / "opt_quotes"
OUT = ROOT / "results" / "o_options" / "trade"
KEEP = ROOT / "data" / "opt_trade"                       # per-trade tables: on the instance only
FAMILIES = ROOT / "results" / "o_options" / "families_a20.csv"
FREEZE = ROOT / "results" / "o_options" / "FREEZE.md"
CODE = [ROOT / "spdcov" / "optvar.py", ROOT / "spdcov" / "optbook.py", ROOT / "experiments" / "o_trade.py"]
OTHER = [ROOT / "experiments" / "o_families.py", ROOT / "experiments" / "o_synth.py", ROOT / "tests" / "test_optvar.py",
         ROOT / "tests" / "test_optbook.py", ROOT / "tests" / "test_o_trade.py"]             # listed in FREEZE.md, not in the hash
SERIES = re.compile(r"^(hold_|pre17_|f1_|f2_)?tick_(w70|half|w35)$")
PERIOD = {"": "dev", "hold_": "hold", "pre17_": "pre17", "f1_": "f1", "f2_": "f2"}
POOLED = ["hold", "pre17", "f1", "f2"]                   # the periods other than 2024-26, in the order of the pooled table
KIND_MINUTES = {"w70": 70, "half": 140, "w35": 35}
OPEN_MINUTE = 8 * 60 + 35                                # 08:35 Chicago, the start of slot 0
MODELS = ["har_matrix", "har_geocorr", "fin_riem_ar_xs", "r3_rob_slot", "r3_avg"]
STAMP_KEYS = ["roots", "models", "date", "slot", "test", "start_utc", "end_utc", "start_utc_ns", "all_date", "all_slot", "window_minutes",
              "windows_per_day", "series"]               # what --quotes-only reads of a forecast file: no variance, no forecast
D_COLS = ["day", "minute", "expiry", "expiry_rank", "family", "strike", "cp", "underlying", "underlying_is_panel", "panel_symbol"]
B_COLS = ["day", "stamp_minute", "ts_utc", "expiry", "family", "strike", "cp", "bid", "ask", "underlying", "age_min"]
F_COLS = ["day", "ts_utc", "symbol", "bid", "ask", "mid", "is_panel"]
FB_COLS = ["day", "ts_utc", "symbol", "bid", "ask", "age_min"]
MONTHS = "FGHJKMNQUVXZ"
ABSENT_RANK = 1_000_000                                  # a family that is not on the list ranks after every listed one


# ------------------------------------------------------------------ the freeze

def code_hash(files=None) -> str:
    """sha256 of the bytes of the code files, one after the other."""
    h = hashlib.sha256()
    for f in (CODE if files is None else files):
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def period_of(series: str) -> tuple[str, str, str]:
    """(period, kind, name of the output folder) of a series name; ValueError for anything else."""
    m = SERIES.match(series)
    if not m:
        raise ValueError(f"not a series of the option test: {series!r}")
    period, kind = PERIOD[m.group(1) or ""], m.group(2)
    return period, kind, period if kind == "w70" else f"{period}_{kind}"


def guard(series: str, frozen: str | None, files=None) -> str:
    """Refuses (SystemExit) what may not be run: any series other than tick_* (2024-26) without the hash of the code
    as it is now, and a hash that does not match, on any series. Returns the hash."""
    try:
        period, _, _ = period_of(series)
    except ValueError as e:
        raise SystemExit(f"refused: {e}") from None
    h = code_hash(files)
    if frozen is not None and frozen.strip().lower() != h:
        raise SystemExit(f"refused: --frozen does not match the code (sha256 of optvar.py + optbook.py + o_trade.py is {h})")
    if period != "dev" and frozen is None:
        raise SystemExit(f"refused: {series} is not the development period; it runs only with --frozen <sha256 of the frozen code>")
    return h


def _label(path) -> str:
    """How a file is named in FREEZE.md: its path below the project folder, else its name."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


def write_freeze(log=print) -> str:
    """Writes FREEZE.md, once: the hash of the frozen code, the sha256 of each code file, of the family list and of
    each forecast file, and the time. Refused when the file exists or the family list does not."""
    if FREEZE.exists():
        raise SystemExit(f"refused: {FREEZE} exists; the freeze is written once")
    if not FAMILIES.exists():
        raise SystemExit(f"refused: no family list at {FAMILIES}")
    forecasts = sorted(FORECASTS.glob("*.npz"))
    if not forecasts:
        raise SystemExit(f"refused: no forecast file in {FORECASTS}")
    h = code_hash()
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S UTC")
    line = lambda f: f"{file_hash(f)}  {_label(f)}"
    L = ["# The freeze of the options variance trade (A20)", "",
         f"Written {now} by `experiments/o_trade.py --freeze`, after the second run of the development period (2024-26) and before any "
         "other period was run. From here on the code, the family list and the forecasts are fixed: every period other than 2024-26 is run "
         "once with `--frozen` and the hash below; the driver refuses a run when a file below has changed, and a second run of a period.", "",
         "The hash given to `--frozen`: sha256 of the bytes of `spdcov/optvar.py`, `spdcov/optbook.py` and `experiments/o_trade.py`, in that order.", "",
         "```", f"{h}  FROZEN", "```", "",
         "sha256 of each file (`sha256sum` format). The frozen code:", "", "```", *[line(f) for f in CODE], "```", "",
         "The family list (written from the first version of the development tables, counts only; never rewritten):", "", "```", line(FAMILIES), "```", "",
         "The forecast files (written before any option record was seen; none is refitted):", "", "```", *[line(f) for f in forecasts], "```", "",
         "Other files of the mechanics, for the record (not in the hash: the script that wrote the family list, the synthetic check, the tests):", "",
         "```", *[line(f) for f in OTHER if Path(f).exists()], "```", ""]
    FREEZE.write_text("\n".join(L))
    log(f"frozen: {h}\nwritten: {FREEZE}")
    return h


def read_freeze() -> tuple[str, dict]:
    """(the frozen hash, {file label: sha256}) of FREEZE.md."""
    text = FREEZE.read_text()
    m = re.search(r"^([0-9a-f]{64})  FROZEN$", text, re.M)
    if not m:
        raise SystemExit(f"refused: {FREEZE} holds no frozen hash")
    return m.group(1), {name: sha for sha, name in re.findall(r"^([0-9a-f]{64})  (\S+)$", text, re.M) if name != "FROZEN"}


def check_freeze(sha: str, series: str | None = None) -> None:
    """Refuses (SystemExit) a frozen run when FREEZE.md is missing, holds another hash, or when a code file, the family
    list or the series' forecast file is not the file whose sha256 it holds."""
    if not FREEZE.exists():
        raise SystemExit(f"refused: no {FREEZE.name}; the freeze is written (--freeze) before any period other than 2024-26 is run")
    h, files = read_freeze()
    if h != sha:
        raise SystemExit(f"refused: the code is not the code of {FREEZE.name} (frozen {h}, now {sha})")
    for f in [*CODE, FAMILIES] + ([FORECASTS / f"{series}.npz"] if series else []):
        if not Path(f).exists() or files.get(_label(f)) != file_hash(f):
            raise SystemExit(f"refused: {_label(f)} is not the file of {FREEZE.name}")


# ------------------------------------------------------------------ forecasts -> windows

def load_forecasts(series: str, keys=None) -> dict:
    """The arrays of the forecast file; with `keys`, only those (the others are not read from the file)."""
    with np.load(FORECASTS / f"{series}.npz", allow_pickle=False) as z:
        fc = {k: z[k] for k in z.files if keys is None or k in keys}
    if str(fc["series"]) != series:
        raise ValueError(f"the file of {series} says it is {fc['series']}")
    return fc


def build_windows(fc: dict, values: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The window table of ov.trade_table for every window of the series (long: one row per window and root) and the
    index of the test windows (day, slot; the order of the forecast arrays).

    Stamps: slot k of a day starts 08:35 Chicago + k L minutes and lasts L minutes; the session ends with the last
    slot. They are checked against the file's text stamps of the test windows. Training windows carry the realised
    variance only (for the 60-day mean of the reference) and the flag no_history.
    values=False (for ov.quote_table): the test windows only, with their stamps and nothing else - no realised
    variance and no forecast; `fc` then needs only the keys STAMP_KEYS."""
    roots = [str(r) for r in fc["roots"]]
    models = [str(m) for m in fc["models"]]
    L, K = int(fc["window_minutes"]), int(fc["windows_per_day"])
    date, slot = np.array([str(d)[:10] for d in fc["all_date"]]), fc["all_slot"].astype(int)
    T, n = len(date), len(roots)
    test = fc["test"].astype(int)
    if not (np.array_equal(date[test], np.array([str(d)[:10] for d in fc["date"]])) and np.array_equal(slot[test], fc["slot"].astype(int))):
        raise ValueError("the test rows do not point at their own date and slot in the series")
    if not (np.diff(test) > 0).all() or slot.min() < 0 or slot.max() >= K:
        raise ValueError("windows out of order or a slot outside the session")
    open_ = (pd.to_datetime(pd.Series(date)) + pd.Timedelta(minutes=OPEN_MINUTE)).dt.tz_localize(ov.TZ).dt.tz_convert("UTC")
    start = open_ + pd.to_timedelta(slot * L, unit="min")
    end = start + pd.Timedelta(minutes=L)
    sess = open_ + pd.Timedelta(minutes=K * L)
    text0, text1 = pd.to_datetime(pd.Series(fc["start_utc"].astype(str)), utc=True), pd.to_datetime(pd.Series(fc["end_utc"].astype(str)), utc=True)
    bad = int((ov._ns(start.iloc[test]) != ov._ns(text0)).sum() + (ov._ns(end.iloc[test]) != ov._ns(text1)).sum())
    if bad:
        raise ValueError(f"{bad} window stamps differ from the forecast file's start_utc / end_utc")
    unit = float(np.median(ov._ns(text0) / np.maximum(fc["start_utc_ns"].astype(np.int64), 1))) if "start_utc_ns" in fc else float("nan")
    is_test = np.zeros(T, bool)
    is_test[test] = True
    rep = lambda v: np.repeat(np.asarray(v), n)
    rep_t = lambda s: pd.DatetimeIndex(s).repeat(n)                  # stamps keep their zone
    w = pd.DataFrame({"root": np.tile(roots, T), "day": rep(date), "slot": rep(slot), "start": rep_t(start), "end": rep_t(end), "session_end": rep_t(sess)})
    index = pd.DataFrame({"day": date[test], "slot": slot[test]})
    info = {"roots": roots, "models": models, "L": L, "K": K, "windows": T, "test_windows": len(test), "test_days": int(len(np.unique(date[test]))),
            "first_test_day": str(date[test][0]), "last_test_day": str(date[test][-1]), "start_utc_ns_unit": unit}
    if not values:
        return w[rep(is_test)].reset_index(drop=True), index, info
    w["rv"], w["at_floor"], w["no_history"] = fc["all_rvar"].astype(float).ravel(), fc["all_rvar_at_floor"].astype(bool).ravel(), rep(~is_test)
    for k, m in enumerate(models):
        f = np.full((T, n), np.nan)
        f[test] = fc["fvar"][k]
        w["f_" + m] = f.ravel()
    info.update({"at_floor_test": int(fc["rvar_at_floor"].sum()), "rv_not_positive_test": int((fc["rvar"] <= 0).sum())})
    return w, index, info


def boundary_minutes(L: int, K: int) -> np.ndarray:
    """Minutes of the Chicago day at which a window starts or ends: the stamps of the boundary tables that are read."""
    return OPEN_MINUTE + L * np.arange(K + 1)


# ------------------------------------------------------------------ the families (A20 note, c)

def load_family_list(path: Path) -> pd.DataFrame:
    """The fixed list: csv with root, family (the exchange's code; # stands for one digit, e.g. E#C), rank (1 = taken
    first where two families of the root expire at the same stamp) and optionally use (0: a family left out).
    A family of a root that is not on the list is left out."""
    d = pd.read_csv(path, dtype={"root": str, "family": str})
    if not {"root", "family", "rank"} <= set(d.columns):
        raise ValueError(f"{path}: columns root, family, rank expected")
    if "use" not in d.columns:
        d["use"] = 1
    d["regex"] = [re.compile("^" + re.escape(f).replace(r"\#", r"\d") + "$") for f in d["family"]]
    return d


def family_ranks(codes, rules: pd.DataFrame | None) -> dict:
    """{family code: rank} for the codes on the root's list: the best rank among the patterns that match with use = 1,
    0 when every pattern that matches has use = 0 (left out). A code on no pattern is absent from the result."""
    out = {}
    if rules is None:
        return out
    for c in codes:
        hit = [(int(k), bool(use)) for rx, k, use in zip(rules["regex"], rules["rank"], rules["use"]) if rx.match(str(c))]
        if hit:
            out[c] = min([k for k, use in hit if use], default=0)
    return out


def contract_month(symbol, year: int):
    """Delivery month of a futures symbol as 12 * year + month index (ESZ5, NGV26), None when the symbol does not end
    in a month letter and one or two digits. A one-digit year is the first such year from `year` - 1 on."""
    m = re.search(r"([FGHJKMNQUVXZ])(\d{1,2})$", str(symbol))
    if not m:
        return None
    y = int(m.group(2))
    y = 2000 + y if len(m.group(2)) == 2 else year - 1 + (y - (year - 1)) % 10
    return 12 * y + MONTHS.index(m.group(1))


def is_front(underlying, panel, nxt, year: int) -> bool:
    """The future of an option is the panel's contract or the other front contract (A20/A21 note 2, i): an earlier
    delivery month than the panel's contract (the one the panel has left; a contract that still trades and delivers
    sooner is nearer), or the contract the panel moves to next (`nxt`; None where the period's tables do not show it)."""
    if str(underlying) == str(panel) or (nxt is not None and str(underlying) == str(nxt)):
        return True
    a, b = contract_month(underlying, year), contract_month(panel, year)
    return a is not None and b is not None and a < b


def choose_families(opts: pd.DataFrame, rules: pd.DataFrame | None, nxt: dict | None = None) -> np.ndarray:
    """For each row of one root's options (columns day, expiry, family, underlying, underlying_is_panel and
    panel_symbol): "kept", "kept_absent", or why the row's family is not used for its day and expiry.

    A family of the list with use = 0 is left out ("not_used"). A family that is not on the list (an earlier period
    may have one) is used only if every option of it on that day and stamp is written on the panel's contract or on
    the other front contract (is_front; else "absent_far"), and ranks after the listed ones, by name. Among the
    families left at a stamp the best rank is kept ("second" for the others). nxt: {panel symbol: the next one}.
    Two families of equal rank at one stamp are an error of the list."""
    codes = pd.unique(opts["family"])
    rank = family_ranks(codes, rules)
    absent = sorted(str(c) for c in codes if c not in rank)
    late = {c: ABSENT_RANK + k for k, c in enumerate(absent)}
    fam = opts["family"].astype(str)
    r = fam.map({**{str(c): v for c, v in rank.items()}, **late}).to_numpy(float)
    out = np.full(len(opts), "kept", object)
    out[r == 0] = "not_used"
    is_abs = r >= ABSENT_RANK
    if is_abs.any():
        nxt = nxt or {}
        front = opts["underlying_is_panel"].to_numpy(bool) | np.array(
            [is_front(u, p, nxt.get(str(p)), int(str(d)[:4])) for u, p, d in zip(opts["underlying"], opts["panel_symbol"], opts["day"])], bool)
        every = pd.Series(front).groupby([opts["day"].to_numpy(), opts["expiry"].to_numpy(), fam.to_numpy()]).transform("all").to_numpy()
        out[is_abs & every] = "kept_absent"
        out[is_abs & ~every] = "absent_far"
    live = np.isin(out, ["kept", "kept_absent"])
    best = pd.Series(np.where(live, r, np.inf)).groupby([opts["day"].to_numpy(), opts["expiry"].to_numpy()]).transform("min").to_numpy()
    out[live & (r > best)] = "second"
    top = opts.loc[np.isin(out, ["kept", "kept_absent"]), ["day", "expiry", "family"]].drop_duplicates()
    if top.duplicated(["day", "expiry"]).any():
        bad = top[top.duplicated(["day", "expiry"], keep=False)].iloc[:2]
        raise ValueError(f"the family list does not order {list(bad['family'])} (same expiry stamp {bad['expiry'].iloc[0]} on {bad['day'].iloc[0]})")
    return out


def next_panel(days, symbols) -> dict:
    """{panel symbol: the symbol the panel holds next}, from the panel's symbol by day in day order."""
    seq = list(pd.Series(np.asarray(symbols, object), index=np.asarray(days, object)).sort_index(kind="stable").drop_duplicates())
    return {str(a): str(b) for a, b in zip(seq[:-1], seq[1:])}


# ------------------------------------------------------------------ the tidy tables

def _days(col) -> np.ndarray:
    return pd.Series(col).astype(str).str.slice(0, 10).to_numpy()


def load_root(period: str, root: str, minutes: np.ndarray, rules: pd.DataFrame | None, days: set):
    """One root's tables for ov.quote_table / ov.trade_table, or None when the root has no option table in the period.

    defs:   the options listed on a day: those of the kept families with at least one record on the day, from
            <root>.parquet (read one row group, a day, at a time; no quote is taken from this file);
    quotes: the quote standing at each window boundary for those options, from <root>_bounds.parquet (A20/A21 note 2,
            g: the last record at or before the boundary, from the evening before on, whatever its age), with `age`;
    fut:    every record of every future of <root>_fut.parquet on the test days, the pre-session rows included (the
            mechanics read the last record at or before each time);
    fam:    per day, expiry and family: options listed, records, whether the family is on the list, what the family
            step did."""
    import pyarrow.parquet as pq

    path, bpath, fpath = (QUOTES / period / f"{root}{s}.parquet" for s in ("", "_bounds", "_fut"))
    if not path.exists():
        return None
    if not bpath.exists():
        raise SystemExit(f"{bpath} is missing: the option quotes are read from the boundary tables of the data build")
    nxt = {}
    if fpath.exists():
        f = pq.read_table(fpath, columns=F_COLS).to_pandas()
        f["day"] = _days(f["day"])
        p = f[f["is_panel"].to_numpy(bool)].drop_duplicates(["day", "symbol"])
        nxt = next_panel(p["day"].to_numpy(), p["symbol"].to_numpy())
        # Every future of the file is kept and the option finds its own by `underlying` = `symbol`. The flag
        # `is_underlying` is not used: on the days with two futures the first development tables set it on one of them
        # only, and a filter on it left the option without its future.
        f = f[f["day"].isin(days)]
        fut = f[["day", "ts_utc", "symbol", "bid", "ask", "mid"]].rename(columns={"ts_utc": "ts"})
    else:
        fut = pd.DataFrame(columns=["day", "ts", "symbol", "bid", "ask", "mid"])
    pf = pq.ParquetFile(path)
    D, FAM = [], []
    keys = ["day", "expiry", "family", "strike", "cp", "underlying", "underlying_is_panel", "panel_symbol", "expiry_rank"]
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=D_COLS)
        if not t.num_rows:
            continue
        d = t.group_by(keys).aggregate([("minute", "count")]).to_pandas().rename(columns={"minute_count": "rows"})
        d["day"] = _days(d["day"])
        d = d[d["day"].isin(days)].reset_index(drop=True)
        if not len(d):
            continue
        d["what"] = choose_families(d, rules, nxt)
        listed = family_ranks(pd.unique(d["family"]), rules)
        d["listed"] = d["family"].isin(list(listed)).to_numpy()
        FAM.append(d.groupby(["day", "expiry", "family", "what", "listed"], sort=False).agg(
            options=("strike", "size"), rows=("rows", "sum"), underlying=("underlying", "first"), rank=("expiry_rank", "min")).reset_index())
        kept = d[d["what"].isin(["kept", "kept_absent"])]
        D.append(kept[["day", "expiry", "strike", "cp", "underlying", "underlying_is_panel", "family"]])
    cat = lambda parts, cols: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    defs = cat(D, ["day", "expiry", "strike", "cp", "underlying", "underlying_is_panel", "family"]).rename(columns={"underlying_is_panel": "on_panel"})
    fam = cat(FAM, ["day", "expiry", "family", "what", "listed", "options", "rows", "underlying", "rank"])
    b = pq.read_table(bpath, columns=B_COLS).to_pandas()
    b["day"] = _days(b["day"])
    b = b[b["day"].isin(days) & b["stamp_minute"].isin(np.asarray(minutes).tolist())]
    if len(b) and len(defs):
        ok = pd.MultiIndex.from_frame(b[["day", "expiry", "family"]]).isin(pd.MultiIndex.from_frame(defs[["day", "expiry", "family"]].drop_duplicates()))
        b = b[ok]
    else:
        b = b.iloc[:0]
    quotes = b[["day", "ts_utc", "expiry", "strike", "cp", "bid", "ask", "underlying", "age_min"]].rename(columns={"ts_utc": "ts", "age_min": "age"})
    quotes = quotes.reset_index(drop=True)
    for t in (quotes, defs, fam, fut):
        t.insert(0, "root", root)
    return quotes, defs, fut, fam


def load_tables(period: str, roots, minutes, rules, days: set, log=print):
    """The tables of every root that has an option table in the period; the roots that have none are returned by name
    (their windows then have no option: status no_expiry, and the root fails the liquidity rule with 0 windows)."""
    Q, D, F, FAM, missing = [], [], [], [], []
    for root in roots:
        t0 = time.time()
        got = load_root(period, root, minutes, rules[rules["root"] == root], days)
        if got is None:
            missing.append(root)
            continue
        for part, x in zip((Q, D, F, FAM), got):
            part.append(x)
        log(f"  {root}: {len(got[0]):,} standing quotes at the boundaries, {len(got[1]):,} option-days, {len(got[2]):,} futures records, {time.time() - t0:.0f} s")
    if not Q:
        raise SystemExit(f"no option table in {QUOTES / period}")
    return (*(pd.concat(p, ignore_index=True) for p in (Q, D, F, FAM)), missing)


def futures_check(period: str, roots, fut: pd.DataFrame, days: set) -> pd.DataFrame:
    """The data build's <root>_fut_bounds.parquet against the futures records, per root: at every boundary row the last
    record of that symbol and day at or before the boundary (pandas merge_asof, not the mechanics) must carry the
    same bid and ask and the age the table states. Columns: boundary_rows, no_record, differ, age_differs."""
    import pyarrow.parquet as pq

    rows = []
    same = lambda a, b: ((a == b) | (a.isna() & b.isna())).to_numpy()
    for root in roots:
        path = QUOTES / period / f"{root}_fut_bounds.parquet"
        if not path.exists():
            rows.append({"root": root, "boundary_rows": 0, "no_record": 0, "differ": 0, "age_differs": 0, "table": False})
            continue
        b = pq.read_table(path, columns=FB_COLS).to_pandas()
        b["day"] = _days(b["day"])
        b = b[b["day"].isin(days)].sort_values("ts_utc", kind="stable")
        f = fut.loc[fut["root"] == root, ["day", "symbol", "ts", "bid", "ask"]].rename(columns={"ts": "rec", "bid": "bid_r", "ask": "ask_r"})
        f = f.sort_values("rec", kind="stable")
        if not len(b) or not len(f):
            rows.append({"root": root, "boundary_rows": len(b), "no_record": len(b), "differ": 0, "age_differs": 0, "table": True})
            continue
        b, f = b.copy(), f.copy()
        for t, c in ((b, "ts_utc"), (f, "rec")):
            t["symbol"], t["day"], t[c] = t["symbol"].astype(str), t["day"].astype(str), pd.to_datetime(t[c], utc=True).dt.as_unit("ns")
        m = pd.merge_asof(b.sort_values("ts_utc", kind="stable"), f.sort_values("rec", kind="stable"), left_on="ts_utc", right_on="rec", by=["day", "symbol"])
        has = m["rec"].notna().to_numpy()
        age = ((m["ts_utc"] - m["rec"]).dt.total_seconds() / 60.0).to_numpy()
        rows.append({"root": root, "boundary_rows": len(m), "no_record": int((~has).sum()),
                     "differ": int((has & ~(same(m["bid"], m["bid_r"]) & same(m["ask"], m["ask_r"]))).sum()),
                     "age_differs": int((has & (age != m["age_min"].to_numpy(float))).sum()), "table": True})
    return pd.DataFrame(rows).set_index("root")


# ------------------------------------------------------------------ tables of results

def md(df: pd.DataFrame, fmt: dict | None = None, default: str = "{:.3f}") -> str:
    """A markdown table of a frame (its index included)."""
    fmt = fmt or {}
    d = df.reset_index() if df.index.names != [None] or not isinstance(df.index, pd.RangeIndex) else df
    def cell(c, v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}" if abs(v) >= 10_000 else str(v)
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else fmt.get(c, default).format(v)
        return "" if v is None else str(v)
    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(cell(c, v) for c, v in zip(d.columns, row)) + " |" for row in d.itertuples(index=False, name=None)]
    return "\n".join(lines)


def with_ci(t: pd.DataFrame, val: str = "diff", fmt: str = "{:+.3f}") -> pd.Series:
    return pd.Series([f"{fmt.format(v)} [{fmt.format(lo)}, {fmt.format(hi)}]" for v, lo, hi in zip(t[val], t["lo"], t["hi"])], index=t.index)


def _test_rows(win: pd.DataFrame) -> pd.DataFrame:
    return win[~win["no_history"].to_numpy(bool)] if "no_history" in win.columns else win


def quote_diagnostics(win: pd.DataFrame) -> pd.DataFrame:
    """Per root, on the test windows of the primary sample, from quotes alone (the columns of ov.quote_table).

    windows; two_sided_start / two_sided_end / two_sided_both: share with a two-sided straddle; spread_start,
    spread_end: median quoted spread over mid of the two-sided straddles; wide_start, wide_end: share of the two-sided
    straddles above 25% of the mid at the start, 50% at the end (A20/A21 note 2, h); age_start_median, age_start_p95,
    age_max: minutes of age of the older leg's quote; older_2min_start, older_2min_end: share of the quotes found that
    are more than two minutes old (what the rule of the first run did not read); fut_age_max: oldest futures record
    used at a start or an end, minutes; fut_no_mid: windows whose futures record at the start or at the end has no
    mid; money_bp: |log(S0 / strike)| in basis points (a strike in the wrong units shows here); parity: the call mid
    less the put mid less (S0 - strike), in units of half the straddle's quoted spread (near zero when the future,
    the strike and the two quotes belong together)."""
    t = _test_rows(win)
    t = t[t["primary"].to_numpy(bool)].copy()
    cm, pm = 0.5 * (t["c_bid0"] + t["c_ask0"]), 0.5 * (t["p_bid0"] + t["p_ask0"])
    t["r0"], t["r1"] = t["spread0"] / t["mid0"], t["spread1"] / t["mid1"]
    t["money"] = 1e4 * np.abs(np.log(t["S0"] / t["strike"]))
    t["parity"] = np.where(np.isfinite(t["mid0"]), (cm - pm - (t["S0"] - t["strike"])) / (0.5 * t["spread0"]).where(t["spread0"] > 0), np.nan)
    rows = []
    q = lambda v, p: float(np.nanquantile(v, p)) if np.isfinite(v).any() else float("nan")
    for root, g in t.groupby("root", sort=True):
        a = {c: g[c].to_numpy(float) for c in ("r0", "r1", "stale0", "stale1", "fut_stale0", "fut_stale1", "money", "parity", "S0", "S1")}
        two0, two1 = np.isfinite(a["r0"]), np.isfinite(a["r1"])
        share = lambda mask, of: float(mask[of].mean()) if of.any() else float("nan")
        f0, f1 = np.isfinite(a["stale0"]), np.isfinite(a["stale1"])
        rows.append({"root": root, "windows": len(g), "two_sided_start": float(two0.mean()), "two_sided_end": float(two1.mean()),
                     "two_sided_both": float((two0 & two1).mean()), "spread_start": q(a["r0"], 0.5), "spread_end": q(a["r1"], 0.5),
                     "wide_start": share(a["r0"] > ov.WIDE_START, two0), "wide_end": share(a["r1"] > ov.WIDE_END, two1),
                     "age_start_median": q(a["stale0"], 0.5), "age_start_p95": q(a["stale0"], 0.95), "age_max": q(np.r_[a["stale0"], a["stale1"]], 1.0),
                     "older_2min_start": share(a["stale0"] > 2, f0), "older_2min_end": share(a["stale1"] > 2, f1),
                     "fut_age_max": q(np.r_[a["fut_stale0"], a["fut_stale1"]], 1.0),
                     "fut_no_mid": int(((np.isfinite(a["fut_stale0"]) & ~np.isfinite(a["S0"])) | (np.isfinite(a["fut_stale1"]) & ~np.isfinite(a["S1"]))).sum()),
                     "money_bp_median": q(a["money"], 0.5), "money_bp_max": q(a["money"], 1.0), "parity_median": q(a["parity"], 0.5),
                     "parity_abs_p95": q(np.abs(a["parity"]), 0.95)})
    return pd.DataFrame(rows).set_index("root") if rows else pd.DataFrame()


def diagnostics(win: pd.DataFrame) -> pd.DataFrame:
    """Per root, on the test windows of the primary sample with a break-even variance: what the trade's inputs look
    like. iv0: annualised implied volatility; hours: time from the start to the expiry; cost_b: cost of one straddle
    in units of b; x_oracle: median of log(realised variance / b)."""
    t = win[~win["no_history"] & win["primary"] & np.isfinite(win["b"])].copy()
    t["hours"] = t["T0"] * 365.0 * 24.0
    t["xo"] = ov.log_ratio(t["rv"], t["b"])
    rows = []
    for root, g in t.groupby("root", sort=True):
        q = lambda c, p: float(np.nanquantile(g[c].to_numpy(float), p)) if g[c].notna().any() else np.nan
        rows.append({"root": root, "with_b": len(g), "iv0_median": q("iv0", 0.5), "iv0_min": q("iv0", 0.0), "iv0_max": q("iv0", 1.0),
                     "hours_median": q("hours", 0.5), "cost_b_median": q("cost_b", 0.5), "x_oracle_median": q("xo", 0.5)})
    return pd.DataFrame(rows).set_index("root") if rows else pd.DataFrame()


def add_family(win: pd.DataFrame, defs: pd.DataFrame) -> pd.Series:
    """The family of the option chosen for each window (from the definitions kept for its root, day and expiry)."""
    chosen = defs[["root", "day", "expiry", "family"]].drop_duplicates(["root", "day", "expiry"])
    key = lambda d: pd.MultiIndex.from_arrays([d["root"].to_numpy(), d["day"].to_numpy(), ov._ns(d["expiry"])])
    return pd.Series(chosen["family"].to_numpy(), index=key(chosen)).reindex(key(win)).to_numpy()


def expiry_table(win: pd.DataFrame) -> pd.DataFrame:
    """Per root: test windows by family and expiry time of day (Chicago) of the chosen option, by sample."""
    t = _test_rows(win)
    t = t[t["cls"].notna().to_numpy()].copy()
    if not len(t):
        return pd.DataFrame()
    t["expiry_time"] = pd.to_datetime(t["expiry"]).dt.tz_convert(ov.TZ).dt.strftime("%H:%M")
    t["sample"] = np.where(t["primary"], "primary", "rest")
    t["family"] = t["family"].fillna("?").astype(str).str.replace(r"\d", "#", regex=True) if "family" in t.columns else "?"
    if "on_panel" not in t.columns:
        t["on_panel"] = np.nan
    out = t.groupby(["root", "family", "expiry_time", "sample"], sort=True).agg(windows=("slot", "size"), days=("day", "nunique"),
                                                                                 off_panel=("on_panel", lambda v: float((v == False).mean()))).reset_index()   # noqa: E712
    return out.set_index(["root", "family", "expiry_time", "sample"])


def family_table(fam: pd.DataFrame) -> pd.DataFrame:
    """Per root and family pattern (# a digit): whether it is on the list, what the family step did, on how many days."""
    if not len(fam):
        return pd.DataFrame()
    f = fam.assign(family=fam["family"].astype(str).str.replace(r"\d", "#", regex=True), listed=fam["listed"].astype(bool))
    return f.groupby(["root", "family", "listed", "what"], sort=True).agg(
        days=("day", "nunique"), first_day=("day", "min"), last_day=("day", "max"), expiries=("expiry", "nunique"), nearest_expiry_days=("rank", lambda v: int((v == 1).sum())),
        option_days=("options", "sum"), records=("rows", "sum"), futures=("underlying", lambda v: " ".join(sorted(set(map(str, v)))[:4])))


def write_tables(out: Path, tables: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, t in tables.items():
        t.to_csv(out / f"{k}.csv", index=list(t.index.names) != [None] or not isinstance(t.index, pd.RangeIndex))   # an index with a name is a column


def _inputs(series: str, roots_only, log, values: bool):
    """What both modes do first: the windows of the series, the family list, the names of the tables."""
    period, kind, name = period_of(series)
    fc = load_forecasts(series, None if values else STAMP_KEYS)
    windows, index, info = build_windows(fc, values)
    models = [m for m in MODELS if m in info["models"]]
    if models != MODELS:
        raise ValueError(f"models missing from the forecast file: {sorted(set(MODELS) - set(models))}")
    roots = [r for r in info["roots"] if roots_only is None or r in roots_only]
    windows = windows[windows["root"].isin(roots)].reset_index(drop=True)
    log(f"{series}: period {period}, {info['L']}-minute windows, {info['test_windows']} test windows on {info['test_days']} days "
        f"({info['first_test_day']} to {info['last_test_day']}), {len(roots)} roots; stamps agree with the file's text stamps")
    if not np.isclose(info["start_utc_ns_unit"], 1.0):
        log(f"  note: start_utc_ns of the forecast file is not in nanoseconds (text stamp / value = {info['start_utc_ns_unit']:.0f}); the text stamps are used")
    if not FAMILIES.exists():
        raise SystemExit(f"refused: no family list at {FAMILIES}; it is written by experiments/o_families.py from the development tables "
                         "before the first trade is computed (A20 note c, A21 note)")
    rules = load_family_list(FAMILIES)
    list_sha = file_hash(FAMILIES)
    have = sorted(p.name for p in (QUOTES / period).glob("*.parquet")) if (QUOTES / period).exists() else []
    log(f"  quote tables in {QUOTES / period}: {len(have)} files; family list {FAMILIES.name}, sha256 {list_sha[:12]}")
    return fc, windows, index, info, models, roots, rules, list_sha, have


# ------------------------------------------------------------------ quotes only (A20/A21 note 2, j)

def quotes_only(series: str, roots_only=None, log=print) -> None:
    """Any period, no hash: the choice of the option and its quotes, and nothing that needs a payoff. Reads the stamps
    of the forecast file (not its variances or forecasts), the family list and the quote tables; calls ov.quote_table
    and ov.liquidity_rule; writes, per root: the liquidity rule, the windows by status (skip reasons from quotes
    alone), the expiry classes and samples, spreads and ages of the quotes, the chosen families and expiry times, the
    families of the tables and what the family step did (those not on the list among them), and the check of the
    futures boundary table. No implied volatility, no break-even variance, no payoff, no profit, no signal."""
    try:
        period, kind, name = period_of(series)
    except ValueError as e:
        raise SystemExit(f"refused: {e}") from None
    t0 = time.time()
    fc, windows, index, info, models, roots, rules, list_sha, have = _inputs(series, roots_only, log, values=False)
    days = set(index["day"])
    quotes, defs, fut, fam, missing = load_tables(period, roots, boundary_minutes(info["L"], info["K"]), rules, days, log)
    log(f"  loaded in {time.time() - t0:.0f} s: {len(quotes):,} standing quotes, {len(defs):,} option-days, {len(fut):,} futures records")
    qt = ov.quote_table(windows, quotes, fut, defs=defs)
    liq = ov.liquidity_rule(qt[qt["primary"].to_numpy(bool)], roots=sorted(pd.unique(qt["root"])))
    qt["family"] = add_family(qt, defs)
    fam_t = family_table(fam)
    tables = {"liquidity": liq, "windows_by_root_status": qt.groupby(["root", "status"], sort=True).size().unstack("status", fill_value=0),
              "samples_by_root": ov.sample_counts(qt), "quotes_by_root": quote_diagnostics(qt), "expiries_by_root": expiry_table(qt), "families": fam_t,
              "families_not_on_list": fam_t[~fam_t.index.get_level_values("listed").to_numpy(bool)] if len(fam_t) else fam_t,
              "futures_check": futures_check(period, [r for r in roots if r not in missing], fut, days)}
    out = OUT / "quotes" / name
    write_tables(out, tables)
    meta = {"mode": "quotes-only", "series": series, "period": period, "name": name, "code_sha256": code_hash(), "families_sha256": list_sha,
            "roots": roots, "roots_without_table": missing, "forecast": info, "standing_quotes": int(len(quotes)), "option_days": int(len(defs)),
            "futures_records": int(len(fut)), "seconds": round(time.time() - t0), "written_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    (out / "QUOTES.md").write_text("\n".join(quotes_report(meta, info, tables, missing)) + "\n")
    log(f"  written: {out}, {time.time() - t0:.0f} s; passes the liquidity rule: " + (", ".join(liq.index[liq["passes"]]) or "none"))


def quotes_report(meta: dict, info: dict, t: dict, missing) -> list[str]:
    liq = t["liquidity"]
    absent = t["families_not_on_list"]
    return [f"# Quotes only: {meta['series']} ({meta['period']})", "",
            f"Written {meta['written_utc']} by `experiments/o_trade.py --quotes-only` (A20/A21 note 2, j); code sha256 `{meta['code_sha256']}` (not frozen). "
            "No payoff, no profit, no implied volatility, no signal: the choice of the option, its quotes, and counts.",
            f"Windows of {info['L']} minutes; {info['test_windows']} test windows on {info['test_days']} days, {info['first_test_day']} to "
            f"{info['last_test_day']}; {len(meta['roots'])} roots. Roots without an option table: " + (", ".join(missing) or "none") + ".", "",
            "## Liquidity rule", "",
            "Denominator: the windows with an option of the primary sample. share: two-sided straddle at both ends (at least 0.90); spread: median "
            "spread over mid (below 0.10). Passes: " + (", ".join(liq.index[liq["passes"]]) or "none") + ".", "", md(liq), "",
            "## Windows by status (quotes alone)", "", md(t["windows_by_root_status"]), "",
            "## Samples and expiry classes", "", md(t["samples_by_root"]), "",
            "## Quotes of the chosen straddle, primary sample", "", md(t["quotes_by_root"]), "",
            "## Chosen option: family (# a digit), expiry time (Chicago), sample", "", md(t["expiries_by_root"]), "",
            "## Families met that are not on the list", "", md(absent) if len(absent) else "none", "",
            "## Every family and what the family step did", "", md(t["families"]), "",
            "## The futures boundary table against the futures records", "", md(t["futures_check"]), ""]


# ------------------------------------------------------------------ the run

def run(series: str, n_boot: int, roots_only=None, check: bool = False, sha: str = "", frozen: bool = False, log=print) -> None:
    period, kind, name = period_of(series)
    t0 = time.time()
    fc, windows, index, info, models, roots, rules, list_sha, have = _inputs(series, roots_only, log, values=True)
    if check:
        log("  roots without an option table: " + (", ".join(r for r in roots if f"{r}.parquet" not in have) or "none"))
        return
    out, keep = OUT / name, KEEP / name
    if frozen and period != "dev":
        if roots_only is not None:
            raise SystemExit("refused: a frozen run takes every root of the series")
        if (out / "run.json").exists():
            raise SystemExit(f"refused: {name} has been run with the frozen code ({out / 'run.json'}); a period other than 2024-26 is run once")
    days = set(index["day"])
    quotes, defs, fut, fam, missing = load_tables(period, roots, boundary_minutes(info["L"], info["K"]), rules, days, log)
    log(f"  loaded in {time.time() - t0:.0f} s: {len(quotes):,} standing quotes, {len(defs):,} option-days, {len(fut):,} futures records")
    trades, counts, win, liq = ov.trade_table(windows, quotes, fut, {m: "f_" + m for m in models}, defs=defs, details=True)
    log(f"  trades built in {time.time() - t0:.0f} s")
    win["family"] = add_family(win, defs)
    test = trades["reason"].to_numpy(dtype=object) != "no_history"          # the training windows carry this flag, and only they
    trades_t = trades[test].reset_index(drop=True)
    win_t = win[~win["no_history"]].reset_index(drop=True)
    names = models + [ov.REF, ov.ORACLE]

    counts = ov.skip_counts(trades_t)
    samples = ov.sample_counts(win_t)
    meas = ov.measures(trades_t)
    rest = ov.measures(trades_t, sample="rest")
    by_cls = ov.measures_by(trades_t, "cls", common=False)
    by_root = traded_only(ov.measures_by(trades_t, "root", sample="primary", common=False))
    paired = ov.paired_table(trades_t, pairs_of(models), n_boot=n_boot)
    log(f"  A20 measured in {time.time() - t0:.0f} s")
    by_reason = counts.groupby(level="model", sort=False).sum().loc[names]
    qd, dg = quote_diagnostics(win), diagnostics(win)
    diag = qd.join(dg, how="left") if len(qd) and len(dg) else qd
    status_root = win_t.groupby(["root", "status"], sort=True).size().unstack("status", fill_value=0)
    tables = {"a20_measures_primary": meas, "a20_measures_rest": rest, "a20_measures_by_class": by_cls, "a20_measures_by_root": by_root,
              "a20_paired_primary": paired, "counts_by_root_model_reason": counts, "counts_by_model_reason": by_reason, "windows_by_root_status": status_root,
              "samples_by_root": samples, "liquidity": liq, "diagnostics_by_root": diag, "expiries_by_root": expiry_table(win), "families": family_table(fam)}
    write_tables(out, tables)
    keep.mkdir(parents=True, exist_ok=True)
    safe = lambda d: d.assign(**{c: d[c].astype("string") for c in d.columns if d[c].dtype == object})
    safe(trades_t).to_parquet(keep / "trades.parquet", index=False)
    safe(win_t.drop(columns=[c for c in win_t.columns if c.startswith("why_")])).to_parquet(keep / "windows.parquet", index=False)
    meta = {"series": series, "period": period, "name": name, "side_run": kind != "w70", "code_sha256": sha, "frozen": frozen, "families": FAMILIES.name,
            "families_sha256": list_sha, "forecast_sha256": file_hash(FORECASTS / f"{series}.npz"), "n_boot": n_boot, "roots": roots,
            "roots_without_table": missing, "forecast": info, "standing_quotes": int(len(quotes)), "option_days": int(len(defs)), "futures_records": int(len(fut)),
            "seconds": round(time.time() - t0), "written_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}}
    (out / "REPORT.md").write_text("\n".join(report(meta, info, tables, liq, missing)) + "\n")
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")          # last: its presence says the run is complete
    log(f"  written: {out} (tables) and {keep} (per-trade tables), {time.time() - t0:.0f} s")


def traded_only(t: pd.DataFrame) -> pd.DataFrame:
    """The rows of a table of measures with at least one trade (a root that fails the liquidity rule has none)."""
    return t[(t["trades"] > 0).to_numpy()] if len(t) else t


def pairs_of(models) -> list:
    """The paired differences that are reported: each model and the oracle less the reference, each model less HAR
    matrix, and each one's own value with its interval."""
    names = list(models) + [ov.REF, ov.ORACLE]
    return [(m, ov.REF) for m in list(models) + [ov.ORACLE]] + [(m, "har_matrix") for m in models if m != "har_matrix"] + [(m, None) for m in names]


MF = {"mean_abs_z": "{:.2f}", "sharpe_gross": "{:.2f}", "sharpe_net": "{:.2f}"}
COLS = ["trades", "days", "mean_abs_z", "mean_long", "mean_gross", "mean_net", "sharpe_gross", "sharpe_net", "rank_corr"]


def paired_md(paired: pd.DataFrame, by=()) -> str:
    p = paired.copy()
    p["value"] = with_ci(p)
    return md(p.pivot(index=[*by, "model", "ref"], columns="stat", values="value")[ov.STATS])


def report(meta: dict, info: dict, t: dict, liq: pd.DataFrame, missing) -> list[str]:
    fails = [r for r in liq.index if not liq.loc[r, "passes"]]
    side = f"SIDE RUN ({info['L']}-minute windows; A20's predictions are on the 70-minute windows): " if meta["side_run"] else ""
    L = [f"# {side}Options variance trade: {meta['series']} ({meta['period']})", "",
         f"Written {meta['written_utc']} by `experiments/o_trade.py`; code sha256 `{meta['code_sha256']}`"
         + (" (frozen: given with `--frozen` and matched; this period is run once)." if meta["frozen"] else " (development run, not frozen)."),
         f"Windows of {info['L']} minutes; {info['test_windows']} test windows on {info['test_days']} days, {info['first_test_day']} to "
         f"{info['last_test_day']}; {len(meta['roots'])} roots. Families: the fixed list `results/o_options/families_a20.csv` "
         f"(sha256 `{meta['families_sha256']}`); the data table's `primary` flag is not read."
         f" Bootstrap: days, 20-day blocks, {meta['n_boot']:,} resamples, seed 0, 95% percentile intervals.",
         "Quotes (A20/A21 note 2): the quote at a time is the last record at or before it, from the evening before on, whatever its age (options: the "
         "boundary tables of the data build; future: its records); no trade on a start quote wider than 25% of the straddle's mid (`wide_start`) or "
         "an end quote wider than 50% (`wide_end`). Amendment A21 is withdrawn and is not run.",
         "Profits are per trade in units of b (the straddle's implied variance over the window); Sharpe ratios are of the daily sum over roots and "
         "windows, annualised with 252 days, a day without a trade counting as zero; rank correlation of z with the long straddle's profit before costs.", "",
         "## A20, primary sample (the option expires on the trade day or the next weekday)", "", md(t["a20_measures_primary"][COLS], MF), "",
         "Paired differences (model less ref; an empty ref: the model's own value):", "", paired_md(t["a20_paired_primary"]), "",
         "## A20, the rest (a later expiry)", "", md(t["a20_measures_rest"][COLS], MF) if len(t["a20_measures_rest"]) else "none", "",
         "## A20 by expiry class (calendar days to the expiry; every class a strategy of its own)", "",
         md(t["a20_measures_by_class"][COLS], MF) if len(t["a20_measures_by_class"]) else "none", "",
         "## A20 by root, primary sample", "", md(t["a20_measures_by_root"][COLS], MF) if len(t["a20_measures_by_root"]) else "none", "",
         "## Windows", "", "Test windows by model and reason, all roots (traded, or the first reason for which there is no trade):", "",
         md(t["counts_by_model_reason"]), "", "By root: status of the window before the liquidity rule and the signal:", "", md(t["windows_by_root_status"]), "",
         "By root and reason for one model (`har_matrix`; `counts_by_root_model_reason.csv` has every model):", "",
         md(t["counts_by_root_model_reason"].xs("har_matrix", level="model")), "",
         "By root: windows with an option, in the primary sample and the rest, by class, with a profit; share of the windows whose option is written "
         "on another future than the panel's contract (A20 note, f):", "", md(t["samples_by_root"]), "",
         "Liquidity rule (denominator: the windows with an option of the primary sample): share of them with a two-sided straddle at both ends (at "
         "least 0.90) and median spread over mid (below 0.10):", "", md(liq), "",
         "Roots that fail: " + (", ".join(fails) or "none") + ". Roots without an option table: " + (", ".join(missing) or "none") + ".", "",
         "## Stamps, strikes, quotes (primary sample, test windows)", "", md(t["diagnostics_by_root"]), "",
         "Chosen option by root: family (# a digit), expiry time (Chicago), sample:", "", md(t["expiries_by_root"]), "",
         "Families in the tables and what the family step did (option-days and records of the whole table):", "", md(t["families"]), ""]
    if not np.isclose(info["start_utc_ns_unit"], 1.0):
        L += [f"Note: `start_utc_ns` / `end_utc_ns` of the forecast file are not nanoseconds (text stamp over value: {info['start_utc_ns_unit']:.0f}); "
              "the windows are built from the date and the slot and agree with the file's text stamps.", ""]
    return L


# ------------------------------------------------------------------ the four periods together

PREDICTIONS = {1: "The oracle's Sharpe ratio before costs is above 5.",
               2: "Every model has a positive rank correlation with the long-straddle profit, between 0.02 and 0.10, and a positive Sharpe ratio before costs.",
               3: "After costs every model loses money.",
               4: "`r3_rob_slot` against HAR `matrix`: rank correlation higher by 0.00 to 0.02; the interval of the difference in Sharpe ratio before "
                  "costs includes zero.",
               5: "The reference with no model has at least 70% of the rank correlation of `r3_rob_slot`."}


def verdicts(meas: pd.DataFrame, paired: pd.DataFrame, models=None) -> pd.DataFrame:
    """The five predictions of A20 as written in the plan, against the pooled measures (ov.measures) and the pooled
    paired table (ov.paired_table with the pair r3_rob_slot less har_matrix). Each: the figure and met / not met, from
    the unrounded values. "Every model" is the five models of A20 (not the reference, not the oracle).
    4 is met when both halves are. 5 is the inequality as written; when the rank correlation of r3_rob_slot is not
    positive, 70% of it is no bar and the figure says so (the verdict is still the inequality)."""
    models = MODELS if models is None else list(models)
    rc, sg, mn, sn = meas["rank_corr"], meas["sharpe_gross"], meas["mean_net"], meas["sharpe_net"]
    p = paired.set_index(["model", "ref", "stat"])
    rows = []
    add = lambda k, figure, met: rows.append({"prediction": k, "statement": PREDICTIONS[k], "figure": figure, "verdict": "met" if bool(met) else "not met"})
    add(1, f"oracle, Sharpe before costs {sg[ov.ORACLE]:.2f}", sg[ov.ORACLE] > 5)
    in_band = {m: bool(0.02 <= rc[m] <= 0.10) for m in models}
    pos = {m: bool(sg[m] > 0) for m in models}
    add(2, "rank correlation / Sharpe before costs: " + "; ".join(f"{m} {rc[m]:+.3f} / {sg[m]:+.2f}" for m in models)
        + f". In 0.02..0.10: {sum(in_band.values())} of {len(models)}; Sharpe positive: {sum(pos.values())} of {len(models)}",
        all(in_band.values()) and all(pos.values()))
    loses = {m: bool(mn[m] < 0) for m in models}
    add(3, "mean profit per trade after costs, units of b / Sharpe after costs: " + "; ".join(f"{m} {mn[m]:+.3f} / {sn[m]:+.2f}" for m in models)
        + f". Losing: {sum(loses.values())} of {len(models)}", all(loses.values()))
    d_rc = rc["r3_rob_slot"] - rc["har_matrix"]
    s = p.loc[("r3_rob_slot", "har_matrix", "sharpe_gross")]
    r = p.loc[("r3_rob_slot", "har_matrix", "rank_corr")]
    half_a, half_b = bool(0.0 <= d_rc <= 0.02), bool(s["lo"] <= 0.0 <= s["hi"])
    add(4, f"rank correlation {rc['r3_rob_slot']:+.3f} against {rc['har_matrix']:+.3f}: difference {d_rc:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
        f"({'inside' if half_a else 'outside'} 0.00..0.02); Sharpe before costs, difference {s['diff']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] "
        f"(zero {'inside' if half_b else 'outside'} the interval)", half_a and half_b)
    bar = 0.70 * rc["r3_rob_slot"]
    note = "" if rc["r3_rob_slot"] > 0 else "; the rank correlation of r3_rob_slot is not positive, so 70% of it is no bar: the prediction presupposed a positive one"
    add(5, f"reference {rc[ov.REF]:+.3f}, r3_rob_slot {rc['r3_rob_slot']:+.3f}, 70% of it {bar:+.3f}" + note, rc[ov.REF] >= bar)
    return pd.DataFrame(rows).set_index("prediction")


def pool(kind: str, sha: str, n_boot: int, log=print) -> None:
    """The periods other than 2024-26 together, from the per-trade tables of their frozen runs: the A20 measures per
    model on the primary sample, pooled and by period; paired differences (block bootstrap over days, blocks drawn
    inside each period); by root; the liquidity rule by root and period; for the 70-minute windows the verdicts of
    A20's five predictions. Refused unless every period was run with the frozen code `sha`."""
    t0 = time.time()
    suffix = "" if kind == "w70" else f"_{kind}"
    parts, liqs, cnts, runs = [], [], [], []
    for p in POOLED:
        name = p + suffix
        rj = OUT / name / "run.json"
        if not rj.exists():
            raise SystemExit(f"refused: {name} has not been run ({rj} is missing)")
        meta = json.loads(rj.read_text())
        if not meta.get("frozen") or meta.get("code_sha256") != sha:
            raise SystemExit(f"refused: {name} was not run with the frozen code {sha}")
        t = pd.read_parquet(KEEP / name / "trades.parquet")
        t.insert(0, "period", p)
        parts.append(t)
        liqs.append(pd.read_csv(OUT / name / "liquidity.csv").assign(period=p))
        cnts.append(pd.read_csv(OUT / name / "counts_by_model_reason.csv").assign(period=p))
        runs.append({"period": p, "series": meta["series"], "written_utc": meta["written_utc"], "test_days": meta["forecast"]["test_days"],
                     "test_windows": meta["forecast"]["test_windows"], "roots": len(meta["roots"]), "roots_without_table": " ".join(meta["roots_without_table"]),
                     "forecast_sha256": meta.get("forecast_sha256", ""), "families_sha256": meta["families_sha256"]})
    trades = pd.concat(parts, ignore_index=True)
    for c in ("model", "root", "day", "reason"):
        trades[c] = trades[c].astype(object)
    models = [m for m in MODELS if m in set(trades["model"])]
    pairs = pairs_of(models)
    of = lambda p: trades[(trades["period"] == p).to_numpy()]
    meas = ov.measures(trades)
    by_period = pd.concat({p: ov.measures(of(p)) for p in POOLED}, names=["period", "model"])
    paired = ov.paired_table(trades, pairs, n_boot=n_boot)
    log(f"  pooled measures and intervals in {time.time() - t0:.0f} s")
    paired_period = pd.concat([ov.paired_table(of(p), pairs, n_boot=n_boot).assign(period=p) for p in POOLED], ignore_index=True)
    by_root = traded_only(ov.measures_by(trades, "root", sample="primary", common=False))
    per_root = {p: traded_only(ov.measures_by(of(p), "root", sample="primary", common=False)) for p in POOLED}
    per_root = {p: t for p, t in per_root.items() if len(t)}
    by_root_period = pd.concat(per_root, names=["period", "root", "model"]) if per_root else pd.DataFrame()
    prim = ov.sample_mask(trades, "primary")
    root_pairs = [(m, r) for r in (ov.REF, "har_matrix") for m in models if m != r]
    traded_roots = sorted(pd.unique(trades.loc[trades["traded"].to_numpy(bool) & prim, "root"]))
    paired_root = pd.concat([ov.paired_table(trades, root_pairs, n_boot=n_boot, common=False, sample=prim & (trades["root"] == r).to_numpy()).assign(root=r)
                             for r in traded_roots], ignore_index=True) if traded_roots else pd.DataFrame()
    log(f"  by period and by root in {time.time() - t0:.0f} s")
    liq = pd.concat(liqs, ignore_index=True)
    passes = liq.pivot(index="root", columns="period", values="passes").reindex(columns=POOLED)
    traded = trades[trades["traded"].to_numpy(bool) & prim & (trades["model"] == "har_matrix").to_numpy()].groupby(["root", "period"]).size().unstack("period").reindex(columns=POOLED)
    cnt = pd.concat(cnts, ignore_index=True).set_index(["period", "model"]).fillna(0).astype(int)
    tables = {"a20_measures_pooled": meas, "a20_measures_by_period": by_period, "a20_paired_pooled": paired, "a20_paired_by_period": paired_period,
              "a20_measures_by_root": by_root, "a20_measures_by_root_period": by_root_period, "a20_paired_by_root": paired_root,
              "liquidity_by_root_period": liq.set_index(["period", "root"]), "passes_by_root_period": passes, "trades_by_root_period": traded,
              "counts_by_period_model_reason": cnt, "runs": pd.DataFrame(runs).set_index("period")}
    side = kind != "w70"
    v = None if side else verdicts(meas, paired, models)
    if v is not None:
        tables["a20_verdicts"] = v
    out = OUT / ("pooled" + suffix)
    write_tables(out, tables)
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    yn = lambda d: d.apply(lambda col: col.map(lambda x: "" if pd.isna(x) else ("yes" if bool(x) else "no")))
    L = [f"# {'SIDE RUN (' + str(KIND_MINUTES[kind]) + '-minute windows): ' if side else ''}Options variance trade, the four periods other than 2024-26 together", "",
         f"Written {now} by `experiments/o_trade.py --pool {kind}` from the per-trade tables of the frozen runs (code sha256 `{sha}`); "
         f"periods {', '.join(POOLED)}; windows of {KIND_MINUTES[kind]} minutes. Primary sample. Profits per trade in units of b; Sharpe ratios of the daily "
         "sum over roots and windows over the days of the four periods one after the other (in each period from the first day on which every model has a "
         f"trade), annualised with 252 days. Intervals: block bootstrap over days, 20-day blocks drawn inside each period, {n_boot:,} resamples, seed 0, 95%.", ""]
    if v is not None:
        L += ["## The five predictions of A20 (periods other than 2024-26, 70-minute windows, pooled)", ""]
        for k, row in v.iterrows():
            L += [f"{k}. {row['statement']} **{row['verdict'].upper()}.** {row['figure']}.", ""]
    else:
        L += ["A side run: A20's predictions are on the 70-minute windows and are not judged here.", ""]
    L += ["## Pooled", "", md(meas[COLS], MF), "", "Paired differences (model less ref; an empty ref: the model's own value):", "", paired_md(paired), "",
          "## By period", "", md(by_period[COLS], MF), "", paired_md(paired_period[paired_period["ref"] != ""], by=("period",)), "",
          "## By root, pooled (each root a strategy of its own)", "", md(by_root[COLS], MF) if len(by_root) else "none", "",
          "Paired differences by root (model less ref):", "", paired_md(paired_root, by=("root",)) if len(paired_root) else "none", "",
          "## By root and period", "", md(by_root_period[COLS], MF) if len(by_root_period) else "none", "",
          "## Liquidity rule by root and period", "", "Passes (a root that passes is traded in that period; empty: the root is not in the period):", "",
          md(yn(passes)), "", "Trades of one model (`har_matrix`) by root and period:", "", md(traded.fillna(0).astype(int)), "",
          "Share of the windows with a two-sided straddle at both ends, and median spread over mid:", "", md(liq.set_index(["period", "root"])), "",
          "## Windows by period, model and reason", "", md(cnt), "", "## The runs", "", md(pd.DataFrame(runs).set_index("period")), ""]
    (out / "REPORT.md").write_text("\n".join(L) + "\n")
    log(f"  written: {out}, {time.time() - t0:.0f} s")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", default="tick_w70")
    ap.add_argument("--frozen", default=None, help="sha256 of optvar.py + optbook.py + o_trade.py; needed for every series but tick_*")
    ap.add_argument("--hash", action="store_true", help="print that hash and stop")
    ap.add_argument("--freeze", action="store_true", help="write FREEZE.md (once) and stop")
    ap.add_argument("--quotes-only", action="store_true", help="any period, no hash: options chosen and quotes read, nothing priced")
    ap.add_argument("--pool", default=None, choices=sorted(KIND_MINUTES), help="the four periods other than 2024-26 together, from their frozen runs")
    ap.add_argument("--n-boot", type=int, default=ov.N_BOOT)
    ap.add_argument("--roots", default=None, help="comma-separated subset, for debugging")
    ap.add_argument("--check", action="store_true", help="inputs and stamps only")
    a = ap.parse_args(argv)
    roots = a.roots.split(",") if a.roots else None
    if a.hash:
        print(code_hash())
        return
    if a.freeze:
        write_freeze()
        return
    if a.quotes_only:
        quotes_only(a.series, roots)
        return                                               # nothing below is reached: no forecast is read, no straddle is priced
    if a.pool:
        if a.frozen is None or a.frozen.strip().lower() != code_hash():
            raise SystemExit("refused: --pool needs --frozen <sha256 of the frozen code>, and the code as it was frozen")
        check_freeze(code_hash())
        pool(a.pool, code_hash(), a.n_boot)
        return
    sha = guard(a.series, a.frozen)
    if a.frozen is not None and period_of(a.series)[0] != "dev" and not a.check:
        check_freeze(sha, a.series)
    run(a.series, a.n_boot, roots, a.check, sha, a.frozen is not None)


if __name__ == "__main__":
    main()
