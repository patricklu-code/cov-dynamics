"""d_build: the option quotes of the twelve funds of amendment A22 (SPY and the eleven sector funds) on the test days
of the four periods: free price bars, the choice of the options, the priced plan, the requests (each logged), tidy
tables, a quality inventory. Quotes only: no trade, no profit, no forecast.

    py -m experiments.d_build bars      --period s4      # ARCX.PILLAR one-minute bars of the period, only when quoted at no charge
    py -m experiments.d_build days      --period s4      # trading days, test days, session ranges, day-to-day price breaks
    py -m experiments.d_build select    --period s4      # per test day: the listed options (symbol resolution) and the choice
    py -m experiments.d_build summary   --period s4      # what was chosen, what was left out
    py -m experiments.d_build price     --period s4      # cost call of every request of the plan (nothing requested)
    py -m experiments.d_build plan                       # the plan's total; writes plan/APPROVED.json only if it is within PLAN_LIMIT
    py -m experiments.d_build buy       --period s4 --first 2025-08-11 --last 2025-08-15 [--keep-raw] [--shard 0/4]
    py -m experiments.d_build check     --period s4      # what a cbbo-1m record is (needs raw files kept with --keep-raw)
    py -m experiments.d_build assemble  --period s4      # data/sopt_quotes/<period>/<fund>[_bounds].parquet
    py -m experiments.d_build inventory --period s4
    py -m experiments.d_build report

Requests. The only billed call in this file is the one `timeseries.get_range` in `buy`, on OPRA.PILLAR, schema cbbo-1m,
for exactly the chosen symbols of one test day between 09:29 and 14:16 New York (`check_query` refuses anything
else). It is priced with the cost call for the identical request immediately before, logged
(experiments/d_ledger.py, data/raw_sopt/ledger.csv) before it is sent, and refused when the requests made so far
plus this quote pass `d_ledger.STOP_AT`. `buy` does not start without the file plan/APPROVED.json, which `plan`
writes when the quote of the whole plan is within `PLAN_LIMIT`. The other data call (`bars`, ARCX.PILLAR ohlcv-1m)
is made only when its quote is exactly 0.0. Symbol resolution and the cost calls deliver no market data and are free.

The key is read the way pipeline/download.py reads it and is never printed. Written: data/raw_sopt/,
data/sopt_quotes/, results/d_dispersion/ only. data/eq_grid/ (the one-second quotes of experiments/s_download.py) is
read, never written.

The choice for fund F and test day D (fixed before any option record of these funds was seen):
  * candidates: the options the vendor lists under the parent F.OPT on D whose symbol root is exactly F (a changed
    root, e.g. a digit suffix after a corporate action, is left out and listed) and that expire strictly after 14:15
    New York of D. An option expires at 16:00 New York of the date in its symbol (13:00 on an early-close day);
  * sector funds: the two nearest such expiry dates (`expiry_rank` 1 and 2). SPY: the sectors' modal nearest date
    (`sector_rank` 1), their modal second date (`sector_rank` 2) and SPY's own nearest date (`own_nearest`);
  * strikes: 0.97 x low <= strike <= 1.03 x high, low and high of F's own one-minute bars over 09:30 to 14:16.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

from experiments import d_ledger as L
from pipeline import download as dl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_sopt"
TIDY = ROOT / "data" / "sopt_quotes"
OUT = ROOT / "results" / "d_dispersion"
GRID = ROOT / "data" / "eq_grid"            # read only: the one-second quotes of experiments/s_download.py
OPRA, EQ = "OPRA.PILLAR", "ARCX.PILLAR"
TZ = "America/New_York"
FUNDS = ["SPY", "XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC"]
SECTORS = FUNDS[1:]
PERIODS = {"s1": ("2018-11-01", "2020-11-01"), "s2": ("2020-11-01", "2022-11-01"), "s3": ("2022-11-01", "2024-11-01"),
           "s4": ("2024-11-01", "2026-11-01")}
FIRST_TEST = 195                     # the test days start at the 195th trading day of the period
REQUEST = ("09:29", "14:16")         # span of a request, New York (end exclusive)
SESSION_END = "14:15"                # an expiry must be strictly after this time of the day
RANGE = (9 * 60 + 30, 14 * 60 + 16)  # minutes of the day whose bars give the fund's range (end exclusive)
BAND = 0.03
STAMPS = ["09:35", "10:45", "11:55", "13:05", "14:15"]      # the boundaries of the four 70-minute windows
STAMPS5 = [f"{m // 60:02d}:{m % 60:02d}" for m in range(9 * 60 + 35, 14 * 60 + 16, 5)]
# NYSE early closes (13:00) since 2018-11; checked against the bars by `days` (the closing auction of SPY)
EARLY_CLOSE = {"2018-11-23", "2018-12-24", "2019-07-03", "2019-11-29", "2019-12-24", "2020-11-27", "2020-12-24", "2021-11-26",
               "2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28",
               "2025-12-24"}
FLOOR_GIB = 44.0                     # never below this; work only with a margin above it
MARGIN_GIB = 0.15
PLAN_LIMIT = 40.00
MAX_REQUEST = 0.30                   # no single request of the plan is near this
MAX_SYMBOLS = 2000
VARIANTS = ["full", "no_spy_own", "no_spy_own_no_second"]
UNDEF = np.iinfo(np.int64).max
MAIN = ["day", "ts_utc", "ts_ny", "minute", "expiry", "expiry_date", "days_to_expiry", "expiry_rank", "sector_rank", "own_nearest",
        "primary", "family", "parent", "strike", "cp", "bid", "ask", "bid_size", "ask_size", "raw_symbol", "underlying", "instrument_id",
        "exercise", "panel_symbol", "underlying_is_panel", "pre_session"]


def client() -> db.Historical:
    return db.Historical(dl.KEY_FILE.read_text().strip())


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def free_gib() -> float:
    st = os.statvfs(RAW if RAW.exists() else ROOT / "data")
    return st.f_bavail * st.f_frsize / 2**30


def wait_disk(what: str) -> None:
    """Work only above the floor plus a margin; below it wait and poll (at most six hours), then stop."""
    t0 = time.time()
    while free_gib() < FLOOR_GIB + MARGIN_GIB:
        if time.time() - t0 > 6 * 3600:
            raise SystemExit(f"d_build: DISK: {free_gib():.2f} GiB free for six hours, stopped before {what}")
        print(f"{now()} DISK: {free_gib():.2f} GiB free, the floor is {FLOOR_GIB} GiB: waiting before {what}", flush=True)
        time.sleep(120)


def minute_of(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def utc(day: str, hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hhmm}", tz=TZ).tz_convert("UTC")


def iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def next_day(day: str) -> str:
    return str(dt.date.fromisoformat(day) + dt.timedelta(days=1))


def is_429(exc: Exception) -> bool:
    return getattr(exc, "http_status", None) == 429


def call(fn, **kw):
    """A metadata call (free): a rate limit or a gateway error is waited out, a refusal is raised."""
    for k in range(7):
        try:
            return fn(**kw)
        except db.BentoClientError as exc:
            if not is_429(exc):
                raise
            time.sleep(3 * (k + 1))
        except Exception:      # noqa: BLE001
            time.sleep(5 * (k + 1))
    raise RuntimeError("no answer after 7 tries")


# ---------------------------------------------------------------- free price bars, days

def bars(args) -> None:
    """One-minute bars of the twelve funds on their listing venue for the whole period; only at a quote of exactly 0.0."""
    a, b = PERIODS[args.period]
    out = RAW / "bars" / f"{args.period}.ohlcv-1m.dbn.zst"
    if out.exists():
        print(f"{out.name} exists: skipped")
        return
    c = client()
    q = dict(dataset=EQ, symbols=FUNDS, stype_in="raw_symbol", schema="ohlcv-1m", start=a, end=b)
    cost = float(call(c.metadata.get_cost, **q))
    if cost != 0.0:
        raise SystemExit(f"d_build bars: quote ${cost:.6f} is not $0.00: nothing requested")
    size = int(call(c.metadata.get_billable_size, **q))
    if free_gib() - size / 4 / 2**30 < FLOOR_GIB + MARGIN_GIB:
        raise SystemExit(f"d_build bars: DISK: {free_gib():.2f} GiB free")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.unlink(missing_ok=True)
    c.timeseries.get_range(**q, path=tmp)
    tmp.rename(out)
    reg = RAW / "free_requests.csv"
    new = not reg.exists()
    with reg.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "dataset", "schema", "symbols", "start", "end", "quote_usd", "uncompressed_bytes", "file", "bytes"])
        w.writerow([now(), EQ, "ohlcv-1m", " ".join(FUNDS), a, b, cost, size, out.name, out.stat().st_size])
    print(f"bars {args.period}: quote ${cost:.2f}, {size / 1e6:.0f} MB uncompressed, {out.stat().st_size / 1e6:.1f} MB on disk", flush=True)


def read_bars(period: str) -> pd.DataFrame:
    df = db.DBNStore.from_file(RAW / "bars" / f"{period}.ohlcv-1m.dbn.zst").to_df().reset_index()
    t = df["ts_event"].dt.tz_convert(TZ)
    out = pd.DataFrame({"day": t.dt.strftime("%Y-%m-%d").to_numpy(), "minute": (t.dt.hour * 60 + t.dt.minute).to_numpy().astype("int16"),
                        "fund": df["symbol"].astype(str).to_numpy(), "open": df["open"].to_numpy(float), "high": df["high"].to_numpy(float),
                        "low": df["low"].to_numpy(float), "close": df["close"].to_numpy(float), "volume": df["volume"].to_numpy("int64")})
    a, b = PERIODS[period]
    return out[(out["day"] >= a) & (out["day"] < b)].reset_index(drop=True)


def days(args) -> None:
    """Trading days of the period (SPY has bars in the morning session), the test days (from the 195th), the session
    range per fund and day, a short minute table for the inventory, and the day-to-day price breaks."""
    period = args.period
    b = read_bars(period)
    spy = b[(b["fund"] == "SPY")]
    n_am = spy[(spy["minute"] >= 570) & (spy["minute"] < 780)].groupby("day").size()
    tdays = sorted(n_am[n_am >= 150].index)
    odd = n_am[(n_am > 0) & (n_am < 150)]
    v13 = spy[spy["minute"] == 780].groupby("day")["volume"].sum()
    v16 = spy[spy["minute"] == 960].groupby("day")["volume"].sum()
    d = pd.DataFrame({"day": tdays})
    d["n"] = np.arange(1, len(d) + 1)
    d["test"] = d["n"] >= FIRST_TEST
    d["early_close"] = d["day"].isin(EARLY_CLOSE)
    d["spy_bars_am"] = d["day"].map(n_am).astype(int)
    d["spy_vol_1300"] = d["day"].map(v13).fillna(0).astype("int64")
    d["spy_vol_1600"] = d["day"].map(v16).fillna(0).astype("int64")
    d["auction_at_1300"] = d["spy_vol_1300"] > 3 * d["spy_vol_1600"]
    (RAW / "days").mkdir(parents=True, exist_ok=True)
    d.to_csv(RAW / "days" / f"{period}.csv", index=False)
    b = b[b["day"].isin(set(tdays))]
    sess = b[(b["minute"] >= RANGE[0]) & (b["minute"] < RANGE[1])]
    r = sess.groupby(["day", "fund"]).agg(low=("low", "min"), high=("high", "max"), bars=("low", "size"), open=("open", "first")).reset_index()
    reg = b[(b["minute"] >= 570) & (b["minute"] < 960)]
    cl = reg.groupby(["day", "fund"])["close"].last().rename("close").reset_index()
    r = r.merge(cl, on=["day", "fund"], how="outer").sort_values(["fund", "day"]).reset_index(drop=True)
    r["prev_close"] = r.groupby("fund")["close"].shift(1)
    r["gap"] = np.log(r["open"] / r["prev_close"])
    r.to_parquet(RAW / "days" / f"{period}_ranges.parquet", index=False)
    m = b[(b["minute"] >= 565) & (b["minute"] < 860)][["day", "fund", "minute", "open", "close"]]
    m.to_parquet(RAW / "bars" / f"{period}_minute.parquet", index=False, compression="zstd")
    brk = r[r["gap"].abs() > 0.12][["day", "fund", "prev_close", "open", "gap"]]
    OUT.mkdir(parents=True, exist_ok=True)
    brk.assign(ratio=np.exp(-brk["gap"])).to_csv(OUT / f"price_breaks_{period}.csv", index=False)
    test = d[d["test"]]
    cover = r[r["day"].isin(set(test["day"]))].groupby("fund").agg(days=("day", "size"), min_bars=("bars", "min"), no_range=("low", lambda x: int(x.isna().sum())))
    pd.set_option("display.width", 220)
    print(f"{period}: {len(d)} trading days {tdays[0]}..{tdays[-1]}; test days {len(test)}: {test['day'].iloc[0]}..{test['day'].iloc[-1]}; "
          f"days with few SPY bars (not counted): {odd.to_dict()}")
    e = d[d["early_close"] | d["auction_at_1300"]]
    print("early closes (list / auction seen at 13:00):")
    print(e[["day", "n", "test", "early_close", "auction_at_1300", "spy_vol_1300", "spy_vol_1600"]].to_string(index=False))
    print("test-day coverage by fund:")
    print(cover.T.to_string())
    print(f"day-to-day breaks above 12% (open against the previous close): {len(brk)}")
    if len(brk):
        print(brk.assign(ratio=np.exp(-brk["gap"])).to_string(index=False))
    big = r.reindex(r["gap"].abs().sort_values(ascending=False).index).head(5)
    print("largest overnight moves:")
    print(big[["day", "fund", "prev_close", "open", "gap"]].to_string(index=False), flush=True)


def test_days(period: str) -> list[str]:
    d = pd.read_csv(RAW / "days" / f"{period}.csv")
    return [str(x) for x in d.loc[d["test"], "day"]]


# ---------------------------------------------------------------- the choice

def occ(sym: str):
    """Root, expiry date, C or P, strike of a 21-character option symbol (root padded to six characters)."""
    return sym[:6].strip(), f"20{sym[6:8]}-{sym[8:10]}-{sym[10:12]}", sym[12], int(sym[13:21]) / 1000.0


def expiry_ts(date: str) -> pd.Timestamp:
    return utc(date, "13:00" if date in EARLY_CLOSE else "16:00")


def mode(values: list[str]) -> str | None:
    """The most frequent value; a tie goes to the earliest date."""
    if not values:
        return None
    return sorted(collections.Counter(values).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def select_day(c: db.Historical, period: str, day: str, rng: dict) -> str:
    sdir, ldir = RAW / "select" / period, RAW / "listing" / period
    out = sdir / f"{day}.parquet"
    if out.exists():
        return ""
    r = call(c.symbology.resolve, dataset=OPRA, symbols=[f"{f}.OPT" for f in FUNDS], stype_in="parent", stype_out="instrument_id",
             start_date=day, end_date=next_day(day))
    rows, odd = [], []
    for sym, spans in (r.get("result") or {}).items():
        span = next((x for x in spans if x["d0"] <= day < x["d1"]), None)
        if span is None:
            continue
        try:
            root, date, cp, k = occ(sym)
            ok = len(sym) == 21 and cp in "CP" and root.rstrip("0123456789") in FUNDS
            dt.date.fromisoformat(date)
        except ValueError:
            ok = False
        if not ok:
            odd.append(sym)
            continue
        rows.append((sym, int(span["s"]), root, root.rstrip("0123456789"), date, cp, k))
    a = pd.DataFrame(rows, columns=["raw_symbol", "instrument_id", "root", "fund", "expiry_date", "cp", "strike"])
    ldir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    lst = a.groupby(["fund", "root", "expiry_date"]).size().rename("n").reset_index()
    lst.insert(0, "day", day)
    if odd:
        lst = pd.concat([lst, pd.DataFrame({"day": day, "fund": "?", "root": [s[:21] for s in odd[:50]], "expiry_date": "", "n": 1})])
    lst.to_parquet(ldir / f"{day}.parquet", index=False)
    std = a[a["root"] == a["fund"]]
    cut = utc(day, SESSION_END)
    alive = {d: expiry_ts(d) > cut for d in std["expiry_date"].unique()}
    live = std[std["expiry_date"].map(alive).astype(bool)]
    dates = {f: sorted(live.loc[live["fund"] == f, "expiry_date"].unique()) for f in FUNDS}
    e1 = mode([dates[f][0] for f in SECTORS if len(dates[f]) >= 1])
    e2 = mode([dates[f][1] for f in SECTORS if len(dates[f]) >= 2 and dates[f][1] != e1])
    chosen = {f: dates[f][:2] for f in SECTORS}
    chosen["SPY"] = sorted({d for d in (e1, e2) if d in dates["SPY"]} | set(dates["SPY"][:1]))
    parts = []
    for f in FUNDS:
        g = live[(live["fund"] == f) & live["expiry_date"].isin(chosen[f])].copy()
        if not len(g):
            continue
        g["expiry_rank"] = g["expiry_date"].map({d: i + 1 for i, d in enumerate(chosen[f])}).astype("int8")
        g["sector_rank"] = g["expiry_date"].map(lambda d: 1 if d == e1 else 2 if d == e2 else 0).astype("int8")
        g["own_nearest"] = g["expiry_date"] == dates[f][0]
        lo, hi = rng.get(f, (np.nan, np.nan))
        g["low"], g["high"] = lo, hi
        g["selected"] = (g["strike"] >= (1 - BAND) * lo - 1e-9) & (g["strike"] <= (1 + BAND) * hi + 1e-9)
        parts.append(g)
    if not parts:
        raise RuntimeError(f"{day}: no option of the twelve funds listed: not a day of the plan as it stands")
    s = pd.concat(parts, ignore_index=True)
    s["expiry"] = pd.DatetimeIndex([expiry_ts(d) for d in s["expiry_date"]]).as_unit("ns")
    s.insert(0, "day", day)
    if s["instrument_id"].duplicated().any():
        raise RuntimeError(f"{day}: an instrument id names two chosen options")
    tmp = out.with_suffix(".tmp")
    s.drop(columns=["root"]).sort_values(["fund", "expiry_rank", "strike", "cp"]).to_parquet(tmp, index=False, compression="zstd")
    tmp.rename(out)
    return f"{day}: listed {len(a):,} ({len(odd)} odd), e1 {e1} e2 {e2}, SPY {chosen['SPY']}, chosen {int(s['selected'].sum())} of {len(s)}"


def select(args) -> None:
    period = args.period
    tdays = test_days(period)
    r = pd.read_parquet(RAW / "days" / f"{period}_ranges.parquet")
    rng = {d: {f: (lo, hi) for f, lo, hi in zip(g["fund"], g["low"], g["high"])} for d, g in r[r["day"].isin(set(tdays))].groupby("day")}
    c = client()
    todo = [d for d in tdays if not (RAW / "select" / period / f"{d}.parquet").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"select {period}: {len(tdays)} test days, {len(todo)} to do", flush=True)
    with ThreadPoolExecutor(args.threads) as ex:
        for i, msg in enumerate(ex.map(lambda d: select_day(c, period, d, rng.get(d, {})), todo)):
            if i % 25 == 0 or i == len(todo) - 1:
                print(now(), msg, flush=True)


def chosen(period: str, day: str, variant: str) -> pd.DataFrame:
    """The options bought for the day under the plan's variant."""
    s = pd.read_parquet(RAW / "select" / period / f"{day}.parquet")
    s = s[s["selected"]]
    spy = s["fund"] == "SPY"
    if variant != "full":
        s = s[~(spy & (s["sector_rank"] == 0))]
        spy = s["fund"] == "SPY"
    if variant == "no_spy_own_no_second":
        s = s[~((~spy & (s["expiry_rank"] == 2)) | (spy & (s["sector_rank"] == 2)))]
    if variant not in VARIANTS:
        raise ValueError(variant)
    return s.reset_index(drop=True)


def summary(args) -> None:
    """What the choice holds, per day and fund, and what was left out (changed roots, odd symbols)."""
    period = args.period
    tdays = test_days(period)
    S = pd.concat([pd.read_parquet(RAW / "select" / period / f"{d}.parquet") for d in tdays], ignore_index=True)
    Lst = pd.concat([pd.read_parquet(RAW / "listing" / period / f"{d}.parquet") for d in tdays], ignore_index=True)
    g = S.groupby(["day", "fund", "expiry_rank"]).agg(expiry_date=("expiry_date", "first"), sector_rank=("sector_rank", "first"),
                                                     own_nearest=("own_nearest", "first"), listed=("strike", "size"), symbols=("selected", "sum"),
                                                     low=("low", "first"), high=("high", "first")).reset_index()
    k = S[S["selected"]].groupby(["day", "fund", "expiry_rank"])["strike"].nunique().rename("strikes").reset_index()
    g = g.merge(k, on=["day", "fund", "expiry_rank"], how="left").fillna({"strikes": 0})
    g["dte"] = (pd.to_datetime(g["expiry_date"]) - pd.to_datetime(g["day"])).dt.days
    g.insert(0, "period", period)
    (OUT / "select").mkdir(parents=True, exist_ok=True)
    g.to_csv(OUT / "select" / f"select_{period}.csv", index=False)
    non = Lst[(Lst["root"] != Lst["fund"])]
    nz = non.groupby(["fund", "root"]).agg(days=("day", "nunique"), first_day=("day", "min"), last_day=("day", "max"), max_symbols=("n", "max"),
                                           expiries=("expiry_date", "nunique")).reset_index()
    nz.insert(0, "period", period)
    nz.to_csv(OUT / "select" / f"left_out_roots_{period}.csv", index=False)
    per_day = S[S["selected"]].groupby("day").size().reindex(tdays).fillna(0)
    by_fund = g.groupby(["fund", "expiry_rank"]).agg(days=("day", "nunique"), symbols=("symbols", "median"), strikes=("strikes", "median"),
                                                    dte=("dte", "median"), none_in_band=("symbols", lambda x: int((x == 0).sum()))).reset_index()
    pd.set_option("display.width", 220)
    print(f"{period}: {len(tdays)} test days; chosen symbols per day median {per_day.median():.0f}, min {per_day.min():.0f}, max {per_day.max():.0f}, "
          f"sum {int(per_day.sum()):,}; days with no selection: {int((per_day == 0).sum())}; days above {MAX_SYMBOLS} symbols: {int((per_day > MAX_SYMBOLS).sum())}")
    print(by_fund.to_string(index=False))
    funds_per_day = g[g["symbols"] > 0].groupby("day")["fund"].nunique().reindex(tdays).fillna(0)
    print(f"days with fewer than twelve funds chosen: {int((funds_per_day < 12).sum())}")
    miss = g[(g["symbols"] == 0)]
    if len(miss):
        print("fund-days with an expiry and no strike in the band (first 20):")
        print(miss.head(20).to_string(index=False))
    print("roots left out (changed root) and odd symbols:")
    print(nz.to_string(index=False) if len(nz) else "   none", flush=True)


# ---------------------------------------------------------------- the plan (cost calls only)

def variant_now() -> str:
    f = RAW / "plan" / "variant.txt"
    return f.read_text().strip() if f.exists() else "full"


def requests(period: str, day: str, variant: str):
    s = chosen(period, day, variant)
    sym = sorted(s["raw_symbol"].unique())
    for k in range(0, len(sym), MAX_SYMBOLS):
        yield k // MAX_SYMBOLS, dict(dataset=OPRA, symbols=sym[k:k + MAX_SYMBOLS], stype_in="raw_symbol", schema="cbbo-1m",
                                     start=iso(utc(day, REQUEST[0])), end=iso(utc(day, REQUEST[1])))


def sha1(symbols: list[str]) -> str:
    return hashlib.sha1("\n".join(symbols).encode()).hexdigest()


def plan_file(period: str, variant: str) -> Path:
    return RAW / "plan" / f"{period}_{variant}.csv"


def price(args) -> None:
    """The cost call, the size call and the record count of every request of the plan. Nothing is requested."""
    period, variant = args.period, args.variant or variant_now()
    path = plan_file(period, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if path.exists():
        have = {(r["day"], int(r["part"])) for r in csv.DictReader(path.open())}
    todo = [(d, part, q) for d in test_days(period) for part, q in requests(period, d, variant) if (d, part) not in have]
    print(f"price {period} ({variant}): {len(todo)} requests to quote", flush=True)
    c = client()

    def one(t):
        d, part, q = t
        return [period, d, part, len(q["symbols"]), sha1(q["symbols"]), q["start"], q["end"], float(call(c.metadata.get_cost, **q)),
                int(call(c.metadata.get_billable_size, **q)), int(call(c.metadata.get_record_count, **q)), now()]

    new = not path.exists()
    with path.open("a", newline="") as f, ThreadPoolExecutor(args.threads) as ex:
        w = csv.writer(f)
        if new:
            w.writerow(["period", "day", "part", "symbols", "symbols_sha1", "start", "end", "quote_usd", "bytes", "records", "at"])
        for i, row in enumerate(ex.map(one, todo)):
            w.writerow(row)
            f.flush()
            if i % 50 == 0:
                print(now(), row[1], f"{row[3]} symbols ${row[7]:.5f} {row[9]:,} records", flush=True)
    p = pd.read_csv(path)
    print(f"price {period} ({variant}): {len(p)} requests on {p['day'].nunique()} days, ${p['quote_usd'].sum():.4f}, {p['bytes'].sum() / 1e9:.3f} GB, "
          f"{int(p['records'].sum()):,} records, {int(p['symbols'].sum()):,} symbol-days", flush=True)


def plan(args) -> None:
    """The total of the plan under a variant; plan/APPROVED.json is written only when every test day of the four
    periods is quoted and the total is within `PLAN_LIMIT`."""
    variant = args.variant or variant_now()
    rows, complete = [], True
    for period in PERIODS:
        path, df = plan_file(period, variant), RAW / "days" / f"{period}.csv"
        if not path.exists() or not df.exists():
            complete = False
            rows.append(dict(period=period, note="not quoted"))
            continue
        p = pd.read_csv(path)
        want = {(d, part) for d in test_days(period) for part, _ in requests(period, d, variant)}
        got = {(d, int(k)) for d, k in zip(p["day"], p["part"])}
        complete &= want == got
        p = p[[(d, int(k)) in want for d, k in zip(p["day"], p["part"])]]
        td = test_days(period)
        rows.append(dict(period=period, test_days=len(td), first=td[0], last=td[-1], requests=len(p), days_quoted=p["day"].nunique(),
                         symbol_days=int(p["symbols"].sum()), records=int(p["records"].sum()), gb=p["bytes"].sum() / 1e9, usd=float(p["quote_usd"].sum()),
                         max_request_usd=float(p["quote_usd"].max()), complete=want == got))
    t = pd.DataFrame(rows)
    total = float(t["usd"].sum()) if "usd" in t else float("nan")
    pd.set_option("display.width", 220)
    print(f"plan, variant {variant}:")
    print(t.to_string(index=False))
    print(f"TOTAL ${total:.4f}; every test day quoted: {complete}; limit for going ahead ${PLAN_LIMIT:.2f}")
    ok = complete and total <= PLAN_LIMIT
    if ok and args.approve:
        (RAW / "plan" / "variant.txt").write_text(variant)
        (RAW / "plan" / "APPROVED.json").write_text(json.dumps(dict(variant=variant, total_usd=total, at=now(), by_period=rows), indent=1, default=str))
        print(f"approval written: variant {variant}, ${total:.4f}")
    elif not ok:
        print("NOT approved: the plan is incomplete or above the limit")


def approved() -> dict:
    f = RAW / "plan" / "APPROVED.json"
    if not f.exists():
        raise SystemExit("d_build buy: no approval file: price the whole plan first (`plan --approve`)")
    a = json.loads(f.read_text())
    if not (a["total_usd"] <= PLAN_LIMIT) or a["variant"] != variant_now():
        raise SystemExit("d_build buy: the approval does not match the plan")
    return a


# ---------------------------------------------------------------- buying

def check_query(q: dict, period: str, day: str, sel: pd.DataFrame) -> None:
    """The only request that is ever sent to OPRA: cbbo-1m of chosen symbols of a test day, 09:29 to 14:16 New York."""
    ok = (q["dataset"] == OPRA and q["schema"] == "cbbo-1m" and q["stype_in"] == "raw_symbol" and set(q) == {"dataset", "symbols", "stype_in", "schema", "start", "end"}
          and day in test_days(period) and PERIODS[period][0] <= day < PERIODS[period][1]
          and q["start"] == iso(utc(day, REQUEST[0])) and q["end"] == iso(utc(day, REQUEST[1]))
          and 0 < len(q["symbols"]) <= MAX_SYMBOLS and set(q["symbols"]) <= set(sel["raw_symbol"])
          and all(len(s) == 21 and occ(s)[0] in FUNDS for s in q["symbols"]))
    if not ok:
        raise SystemExit(f"d_build buy: {period} {day}: the request is not one of the plan: nothing sent")


def raw_file(period: str, day: str, part: int) -> Path:
    return RAW / "cbbo" / period / f"{day}.p{part}.cbbo-1m.dbn.zst"


def tidied(period: str) -> dict:
    f = RAW / "daystats" / f"{period}.csv"
    if not f.exists():
        return {}
    return {r["day"]: r for r in csv.DictReader(f.open()) if r["ok"] == "True"}


def buy(args) -> None:
    a = approved()
    variant, period = a["variant"], args.period
    pl = pd.read_csv(plan_file(period, variant))
    planned = {(d, int(k)): float(v) for d, k, v in zip(pl["day"], pl["part"], pl["quote_usd"])}
    i, n = (int(x) for x in args.shard.split("/"))
    tdays = [d for d in test_days(period) if (not args.first or d >= args.first) and (not args.last or d <= args.last)]
    tdays = [d for d in tdays if dt.date.fromisoformat(d).toordinal() % n == i]
    c = client()
    fails = bought = 0
    spent = 0.0
    for day in tdays:
        if day in tidied(period):
            continue
        sel = chosen(period, day, variant)
        if not len(sel):
            print(f"{period} {day}: nothing chosen", flush=True)
            continue
        reqs = list(requests(period, day, variant))
        whole = True
        for part, q in reqs:
            raw = raw_file(period, day, part)
            if (period, day, part) in L.state()["done"]:
                if not raw.exists():
                    print(f"{period} {day} part {part}: BOUGHT (ledger) but no raw file and no table: not asked again by itself", flush=True)
                    whole = False
                continue
            if args.limit and bought >= args.limit:
                whole = False
                break
            check_query(q, period, day, sel)
            wait_disk(f"{period} {day}")
            quote = float(call(c.metadata.get_cost, **q))
            n_q = int(call(c.metadata.get_record_count, **q))
            ref = planned.get((day, part))
            if quote > MAX_REQUEST or ref is None or quote > 1.25 * ref + 0.002:
                raise SystemExit(f"d_build buy: {period} {day}: quote ${quote:.5f} against the plan's {ref}: stopped, nothing sent")
            ok, rid, total = L.ask(period, day, part, len(q["symbols"]), sha1(q["symbols"]), q["start"], q["end"], quote, n_q)
            if not ok:
                raise SystemExit(f"d_build buy: LIMIT: requests made ${total:.4f} plus ${quote:.5f} would pass ${L.STOP_AT:.2f}: {rid} refused, stopped")
            raw.parent.mkdir(parents=True, exist_ok=True)
            tmp = raw.with_suffix(".part")
            tmp.unlink(missing_ok=True)
            t0 = time.time()
            try:
                c.timeseries.get_range(**q, path=tmp)
                n_rec = len(db.DBNStore.from_file(tmp).to_ndarray())
                tmp.rename(raw)
            except Exception as exc:      # noqa: BLE001  (a failed request is assumed billed; it is not retried in this run)
                L.close(rid, "failed", note=f"{type(exc).__name__}: {str(exc)[:160]}".replace("\n", " "))
                tmp.unlink(missing_ok=True)
                fails += 1
                whole = False
                print(f"{now()} {period} {day} part {part}: FAILED ({type(exc).__name__} {str(exc)[:120]}); booked as billed", flush=True)
                if fails >= 3:
                    raise SystemExit("d_build buy: three failed requests in this run: stopped")
                continue
            total = L.close(rid, "done", records=n_rec)
            bought += 1
            spent += quote
            if bought % 20 == 1:
                print(f"{now()} {period} {day}: {len(q['symbols'])} symbols, quote ${quote:.5f}, {n_rec:,} records ({n_q:,} quoted), "
                      f"{raw.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f} s; requests made ${total:.4f}; {free_gib():.2f} GiB free", flush=True)
        if whole and all(raw_file(period, day, part).exists() for part, _ in reqs):
            st = tidy_day(period, day, variant, keep_raw=args.keep_raw)
            if not st["ok"]:
                print(f"{period} {day}: TABLE CHECK FAILED, raw kept: {st}", flush=True)
    print(f"buy {period} shard {args.shard}: {bought} requests, ${spent:.4f} in this run, {fails} failed; ledger: requests made ${L.state()['made_usd']:.4f}", flush=True)


# ---------------------------------------------------------------- tables

DELTA = ["ts_utc", "ts_ny", "minute"]      # in the minute tables these run in steps of one minute inside an option


def encoding(columns: list[str], minute_table: bool) -> dict:
    """Parquet settings: the stamp columns of a minute table are delta-coded (they cost a tenth of the file otherwise)."""
    if not minute_table:
        return {}
    return dict(use_dictionary=[c for c in columns if c not in DELTA], column_encoding={c: "DELTA_BINARY_PACKED" for c in DELTA if c in columns})


def standing(o: pd.DataFrame, day: str, stamps: list[str]) -> pd.DataFrame:
    """The quote standing at each stamp: per option the last record at or before it (`o` in time order)."""
    out = []
    for hhmm in stamps:
        m = minute_of(hhmm)
        w = o[o["minute"] <= m].drop_duplicates("instrument_id", keep="last")
        if not len(w):
            continue
        t = utc(day, hhmm).as_unit("ns")
        out.append(w.assign(stamp=hhmm, stamp_minute=np.int16(m), age_min=(m - w["minute"]).astype("int16"), quote_ts_utc=w["ts_utc"], ts_utc=t,
                            ts_ny=t.tz_convert(TZ)))
    b = pd.concat(out, ignore_index=True)
    b["days_to_expiry"] = (b["expiry"] - b["ts_utc"]).dt.total_seconds() / 86400.0
    return b


def tidy_day(period: str, day: str, variant: str, keep_raw: bool = False) -> dict:
    """The day's records joined with the choice: per fund one part of minute rows and one of standing quotes at the
    window boundaries. The raw file is removed once every record is counted into the parts (unless kept)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    sel = chosen(period, day, variant)
    files = sorted((RAW / "cbbo" / period).glob(f"{day}.p*.cbbo-1m.dbn.zst"))
    a = np.concatenate([db.DBNStore.from_file(f).to_ndarray() for f in files])
    n = len(a)
    ts = a["ts_recv"].astype("int64")
    t0 = pd.Timestamp(day, tz=TZ).tz_convert("UTC").value
    q = pd.DataFrame({"ts_utc": pd.to_datetime(ts, utc=True), "instrument_id": a["instrument_id"].astype("int64"),
                      "bid": np.where(a["bid_px_00"] == UNDEF, np.nan, a["bid_px_00"] / 1e9),
                      "ask": np.where(a["ask_px_00"] == UNDEF, np.nan, a["ask_px_00"] / 1e9),
                      "bid_size": a["bid_sz_00"].astype("int32"), "ask_size": a["ask_sz_00"].astype("int32"),
                      "minute": ((ts - t0) // 60_000_000_000).astype("int16")})
    off = int(((ts - t0) % 60_000_000_000 != 0).sum())
    q = q.sort_values("ts_utc", kind="stable")
    cols = ["instrument_id", "fund", "raw_symbol", "expiry", "expiry_date", "expiry_rank", "sector_rank", "own_nearest", "strike", "cp"]
    o = q.merge(sel[cols], on="instrument_id", how="inner")
    o["day"] = day
    o["ts_ny"] = o["ts_utc"].dt.tz_convert(TZ)
    o["days_to_expiry"] = (o["expiry"] - o["ts_utc"]).dt.total_seconds() / 86400.0
    o["family"] = o["fund"]
    o["underlying"] = o["fund"]
    o["panel_symbol"] = o["fund"]
    o["parent"] = o["fund"] + ".OPT"
    o["primary"], o["underlying_is_panel"], o["pre_session"], o["exercise"] = True, True, False, "A"
    two = np.isfinite(o["bid"]) & np.isfinite(o["ask"]) & (o["bid"] > 0) & (o["ask"] >= o["bid"])
    per = o.groupby("instrument_id").size()
    stat = dict(period=period, day=day, at=now(), files=len(files), raw_bytes=sum(f.stat().st_size for f in files), records=n, unmatched=n - len(o),
                off_minute=off, symbols_asked=len(sel), symbols_with_records=int(o["instrument_id"].nunique()), stamps=int(o["minute"].nunique()),
                first_minute=int(o["minute"].min()) if len(o) else -1, last_minute=int(o["minute"].max()) if len(o) else -1,
                symbols_every_stamp=int((per == o["minute"].nunique()).sum()) if len(o) else 0, two_sided=float(two.mean()) if len(o) else float("nan"))
    b = standing(o, day, STAMPS)
    bcols = ["day", "stamp", "stamp_minute"] + [c for c in MAIN if c not in ("day", "minute")] + ["age_min", "quote_ts_utc"]
    rows = brows = 0
    by_fund = {}
    for name, frame, columns, order in (("", o, MAIN, ["expiry_rank", "strike", "cp", "ts_utc"]),
                                        ("_bounds", b, bcols, ["stamp_minute", "expiry_rank", "strike", "cp"])):
        for fund, g in frame.groupby("fund"):
            p = TIDY / period / "_parts" / (fund + name)
            p.mkdir(parents=True, exist_ok=True)
            tmp = p / f"{day}.tmp"
            t = pa.Table.from_pandas(g[columns].sort_values(order, kind="stable"), preserve_index=False).replace_schema_metadata(None)
            pq.write_table(t, tmp, compression="zstd", compression_level=3, **encoding(columns, not name))
            k = pq.read_metadata(tmp).num_rows
            tmp.rename(p / f"{day}.parquet")
            if name:
                brows += k
            else:
                rows += k
                by_fund[fund] = k
    stat.update(option_rows=rows, bound_rows=brows, rows_by_fund=json.dumps(by_fund, sort_keys=True))
    stat["ok"] = bool(n > 0 and rows == len(o) and brows == len(b) and stat["unmatched"] == 0 and off == 0)
    with L.locked():
        f = RAW / "daystats" / f"{period}.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        new = not f.exists()
        with f.open("a", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(stat))
            if new:
                w.writeheader()
            w.writerow(stat)
    if stat["ok"] and not keep_raw:
        for f in files:
            f.unlink()            # own raw file, counted into the day parts
    return stat


def retidy(args) -> None:
    """Build the day parts again from raw files that were kept (after a change of the table code)."""
    variant = approved()["variant"]
    for f in sorted((RAW / "cbbo" / args.period).glob("*.p0.cbbo-1m.dbn.zst")):
        day = f.name[:10]
        print(tidy_day(args.period, day, variant, keep_raw=True), flush=True)


def assemble_one(period: str, name: str) -> tuple[int, int, float]:
    """The day parts of one table appended to it in day order (one row group per day); a day already in the table
    is replaced by its new part. Returns (days, rows, MB)."""
    import pyarrow.parquet as pq
    base = TIDY / period
    pdir, target = base / "_parts" / name, base / f"{name}.parquet"
    files = {f.name[:10]: f for f in sorted(pdir.glob("*.parquet"))} if pdir.exists() else {}
    old = pq.ParquetFile(target) if target.exists() else None
    groups = {}
    if old is not None:
        for g in range(old.num_row_groups):
            groups[str(old.read_row_group(g, columns=["day"]).column("day")[0].as_py())] = g
    if not files:
        return len(groups), (old.metadata.num_rows if old is not None else 0), (target.stat().st_size / 1e6 if old is not None else 0.0)
    schema = (pq.read_schema(next(iter(files.values()))) if old is None else old.schema_arrow).remove_metadata()
    tmp = base / f"{name}.parquet.tmp"
    rows = 0
    with pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=19, **encoding(schema.names, not name.endswith("_bounds"))) as w:
        for day in sorted(set(files) | set(groups)):
            t = pq.read_table(files[day]) if day in files else old.read_row_group(groups[day])
            t = t.replace_schema_metadata(None).cast(schema)
            w.write_table(t, row_group_size=max(t.num_rows, 1))
            rows += t.num_rows
    if pq.read_metadata(tmp).num_rows != rows:
        raise RuntimeError(f"{name}: row count of the new table differs")
    tmp.replace(target)
    for f in files.values():
        f.unlink()
    return len(set(files) | set(groups)), rows, target.stat().st_size / 1e6


def assemble(args) -> None:
    period = args.period
    st = pd.DataFrame(list(tidied(period).values()))
    if not len(st):
        raise SystemExit(f"assemble {period}: no tidied day")
    st = st.drop_duplicates("day", keep="last")
    res = []
    for fund in FUNDS:
        d1, r1, m1 = assemble_one(period, fund)
        d2, r2, m2 = assemble_one(period, fund + "_bounds")
        res.append(dict(period=period, fund=fund, days=d1, rows=r1, mb=m1, bound_days=d2, bound_rows=r2, bound_mb=m2))
    r = pd.DataFrame(res)
    (OUT / "inventory").mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "inventory" / f"tables_{period}.csv", index=False)
    print(r.to_string(index=False))
    want, bwant = int(st["option_rows"].astype(int).sum()), int(st["bound_rows"].astype(int).sum())
    whole = int(r["rows"].sum()) == want and int(r["bound_rows"].sum()) == bwant and int(st["records"].astype(int).sum()) == want
    if whole:
        parts = TIDY / period / "_parts"
        if parts.exists() and not any(parts.rglob("*.parquet")):
            shutil.rmtree(parts)
        print(f"{period}: TABLES COMPLETE: {len(st)} days, {want:,} records delivered = {int(r['rows'].sum()):,} rows in the tables; "
              f"{bwant:,} boundary rows; {r['mb'].sum() + r['bound_mb'].sum():,.0f} MB in {TIDY / period}", flush=True)
    else:
        print(f"{period}: ROW COUNT MISMATCH: tables {int(r['rows'].sum()):,} / {int(r['bound_rows'].sum()):,}, day statistics {want:,} / {bwant:,}", flush=True)


# ---------------------------------------------------------------- what a record is (first week, raw kept)

def grid_mid(day: str) -> dict | None:
    """Per fund the mid of the one-second quotes of data/eq_grid: (seconds from 09:29:00, mid) of the records with both sides."""
    path = GRID / day[:4] / f"{day}.npz"
    if not path.exists():
        return None
    # the layout of results/s_sectors/DATA.md section 3, read as experiments/s_download.load_grid reads it (that
    # module is not imported)
    with np.load(path) as z:
        g = {k: z[k] for k in z.files}
    n, n_sec = len(g["symbols"]), int(g["n_sec"])
    bits = lambda k: np.unpackbits(g[k], count=n * n_sec).astype(bool).reshape(n, n_sec)      # noqa: E731
    present, bu, au = bits("present"), bits("bid_undef"), bits("ask_undef")
    bf = np.cumsum(g["dbid"].astype(np.int64), axis=1)
    af = bf + g["spr"].astype(np.int64)
    bids, asks = np.where(present & ~bu, bf, -1), np.where(present & ~au, af, -1)
    unit = int(g["unit"]) * 1e-9
    out = {}
    for i, f in enumerate(str(s) for s in g["symbols"]):
        bid, ask = bids[i], asks[i]
        ok = (bid > 0) & (ask >= bid)
        sec = np.nonzero(ok)[0]
        out[f] = (sec, 0.5 * (bid[sec] + ask[sec]) * unit)
    return out


def mid_at(gm: dict | None, fund: str, sec: np.ndarray) -> np.ndarray:
    """The last two-sided quote at or before each second (NaN before the first)."""
    out = np.full(len(sec), np.nan)
    if gm is None or fund not in gm or not len(gm[fund][0]):
        return out
    s, m = gm[fund]
    j = np.searchsorted(s, sec, side="right") - 1
    out[j >= 0] = m[j[j >= 0]]
    return out


def check(args) -> None:
    """The first week: counts against the cost call, the stamps, and which instant a record describes."""
    period = args.period
    variant = approved()["variant"]
    led = {(r["day"], int(r["part"])): r for r in L.rows() if r["status"] == "done" and r["period"] == period}
    files = sorted((RAW / "cbbo" / period).glob("*.cbbo-1m.dbn.zst"))
    print(f"check {period}: {len(files)} raw files kept")
    allp = []
    for f in files:
        day, part = f.name[:10], int(f.name.split(".")[1][1:])
        a = db.DBNStore.from_file(f).to_ndarray()
        if f == files[0]:
            print("record fields:", a.dtype.names, "record bytes:", a.dtype.itemsize)
        sel = chosen(period, day, variant)
        ts, te = a["ts_recv"].astype("int64"), a["ts_event"].astype("int64")
        t0 = utc(day, "00:00").value
        minute = (ts - t0) // 60_000_000_000
        r = led.get((day, part), {})
        per = pd.Series(a["instrument_id"]).value_counts()
        stamps = np.unique(minute)
        print(f"\n{day}: {len(a):,} records; quoted {r.get('records_quoted')}; quote ${float(r.get('quote_usd', 'nan')):.5f} = "
              f"{float(r.get('quote_usd', 'nan')) / 2 * 2**30 / max(len(a), 1):.1f} bytes a record at $2 per GiB; symbols asked {len(sel)}, with records {len(per)}")
        print(f"   stamps: {len(stamps)} distinct, {stamps.min() // 60:02d}:{stamps.min() % 60:02d} to {stamps.max() // 60:02d}:{stamps.max() % 60:02d}; "
              f"off the whole minute: {int(((ts - t0) % 60_000_000_000 != 0).sum())}; records per symbol: min {per.min()}, median {per.median():.0f}, max {per.max()}; "
              f"symbols with a record at every stamp: {int((per == len(stamps)).sum())} of {len(per)}")
        cnt = pd.Series(minute).value_counts().sort_index()
        print(f"   records per stamp: first five {cnt.head(5).to_dict()}, min {cnt.min()}, max {cnt.max()}")
        bid = np.where(a["bid_px_00"] == UNDEF, np.nan, a["bid_px_00"] / 1e9)
        ask = np.where(a["ask_px_00"] == UNDEF, np.nan, a["ask_px_00"] / 1e9)
        two = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)
        by_min = pd.Series(two).groupby(minute).mean()
        print("   two-sided share at the first stamps:", {f"{m // 60:02d}:{m % 60:02d}": round(float(v), 3) for m, v in by_min.head(4).items()},
              f"overall {two.mean():.4f}; one side empty {np.mean(np.isnan(bid) | np.isnan(ask)):.4f}; crossed {np.mean(ask < bid):.5f}")
        d = pd.DataFrame({"id": a["instrument_id"], "ts": ts, "bid": a["bid_px_00"], "ask": a["ask_px_00"], "bs": a["bid_sz_00"], "as": a["ask_sz_00"]}).sort_values(["id", "ts"])
        same = (d[["id", "bid", "ask", "bs", "as"]] == d[["id", "bid", "ask", "bs", "as"]].shift(1)).all(axis=1)
        samep = (d[["id", "bid", "ask"]] == d[["id", "bid", "ask"]].shift(1)).all(axis=1)
        print(f"   records equal to the symbol's previous record: prices and sizes {same.mean():.3f}, prices {samep.mean():.3f} "
              f"(a record is written whether or not the quote changed, if this is above zero)")
        has = te < UNDEF
        lag = (ts[has] - te[has]) / 1e9
        if has.any():
            print(f"   ts_event defined on {has.mean():.3f} of records; stamp minus ts_event, seconds: min {lag.min():.3f}, 1% {np.quantile(lag, 0.01):.3f}, "
                  f"median {np.median(lag):.1f}, 99% {np.quantile(lag, 0.99):.0f}; negative {np.mean(lag < 0):.5f}; within the minute before the stamp {np.mean((lag >= 0) & (lag < 60)):.3f}")
        # which instant: implied forward of near-the-money pairs against the fund's one-second mid at stamp + lag
        gm = grid_mid(day)
        if gm is None:
            print("   no one-second quotes of the funds for this day: no timing check")
            continue
        o = pd.DataFrame({"instrument_id": a["instrument_id"].astype("int64"), "minute": minute, "mid": np.where(two, 0.5 * (bid + ask), np.nan)})
        o = o.merge(sel[["instrument_id", "fund", "expiry_rank", "strike", "cp"]], on="instrument_id")
        o = o[np.isfinite(o["mid"]) & (o["minute"] >= 9 * 60 + 33) & (o["minute"] <= 14 * 60 + 13)]
        pv = o.pivot_table(index=["fund", "expiry_rank", "strike", "minute"], columns="cp", values="mid").dropna().reset_index()
        pv["fwd"] = pv["strike"] + pv["C"] - pv["P"]
        lags = list(range(-120, 121, 10))
        res = []
        for fund, g in pv.groupby("fund"):
            sec = (g["minute"].to_numpy() - (9 * 60 + 29)) * 60
            s0 = mid_at(gm, fund, sec)
            g = g[np.abs(g["strike"].to_numpy() / s0 - 1) < 0.01]
            sec = (g["minute"].to_numpy() - (9 * 60 + 29)) * 60
            key = g["expiry_rank"].astype(str) + "_" + g["strike"].astype(str)
            row = dict(fund=fund, pairs=len(g))
            for lag_s in lags:
                e = pd.Series(g["fwd"].to_numpy() - mid_at(gm, fund, sec + lag_s))
                e = e - e.groupby(key.to_numpy()).transform("median")
                row[lag_s] = float(np.sqrt(np.nanmean(e ** 2)) / np.nanmedian(s0) * 1e4)
            res.append(row)
        t = pd.DataFrame(res).set_index("fund")
        best = t[lags].idxmin(axis=1)
        allp.append(t.assign(day=day))
        print("   implied forward (strike + call mid - put mid, strikes within 1% of the fund) against the fund's mid at stamp + lag seconds, "
              "root mean square in basis points after removing each pair's median:")
        print(t[["pairs"] + [x for x in lags if x % 30 == 0]].round(2).to_string())
        print("   lag with the smallest error per fund:", best.to_dict())
    if allp:
        t = pd.concat(allp)
        lags = [c for c in t.columns if isinstance(c, int)]
        print("\nall days, mean over days of the error by lag (basis points):")
        print(t.groupby(level=0)[lags].mean()[[x for x in lags if x % 20 == 0]].round(2).to_string())
        print("lag with the smallest mean error:", t.groupby(level=0)[lags].mean().idxmin(axis=1).to_dict(), flush=True)


def counts(args) -> None:
    """Where the vendor's record count for a request differs from the records delivered: the count call (free, no
    data) on pieces of the window against the kept raw file of the day."""
    period = args.period
    variant = approved()["variant"]
    c = client()
    cuts = ["09:29", "09:30", "09:31", "09:32", "10:00", "12:00", "14:14", "14:15", "14:16"]
    for f in sorted((RAW / "cbbo" / period).glob("*.p0.cbbo-1m.dbn.zst"))[: args.limit or 1]:
        day = f.name[:10]
        a = db.DBNStore.from_file(f).to_ndarray()
        ts = a["ts_recv"].astype("int64")
        _, q = next(iter(requests(period, day, variant)))
        print(f"{day}: delivered {len(a):,}; vendor's count for the request {int(call(c.metadata.get_record_count, **q)):,}")
        for h0, h1 in zip(cuts[:-1], cuts[1:]):
            t0, t1 = utc(day, h0), utc(day, h1)
            n = int(call(c.metadata.get_record_count, **{**q, "start": iso(t0), "end": iso(t1)}))
            got = int(((ts >= t0.value) & (ts < t1.value)).sum())
            print(f"   {h0} to {h1}: vendor's count {n:,}, delivered {got:,}, difference {n - got:,}")
        sel = chosen(period, day, variant)
        per = pd.Series(a["instrument_id"].astype("int64")).value_counts()
        for sym, iid in list(zip(sel["raw_symbol"], sel["instrument_id"]))[:: max(len(sel) // 6, 1)][:6]:
            n = int(call(c.metadata.get_record_count, **{**q, "symbols": [sym]}))
            print(f"   {sym}: vendor's count {n}, delivered {int(per.get(iid, 0))}")


# ---------------------------------------------------------------- inventory (quotes only)

def two_sided(bid, ask):
    """As spdcov.optvar.two_sided: bid and ask present, bid > 0, ask >= bid."""
    return np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)


def fund_prices(period: str, tdays: list[str]) -> pd.DataFrame:
    """The fund's price at the five boundaries: the mid of the one-second quotes of data/eq_grid (last two-sided quote
    at or before the stamp) where its grid of the day exists, else the close of the last one-minute bar before the stamp."""
    mb = pd.read_parquet(RAW / "bars" / f"{period}_minute.parquet")
    mb = mb[mb["day"].isin(set(tdays))].sort_values(["day", "fund", "minute"])
    rows = []
    stamps = [minute_of(s) for s in STAMPS]
    bar = {k: (g["minute"].to_numpy(), g["close"].to_numpy()) for k, g in mb.groupby(["day", "fund"])}
    for day in tdays:
        gm = grid_mid(day)
        sec = np.array([(m - (9 * 60 + 29)) * 60 for m in stamps])
        for f in FUNDS:
            s = mid_at(gm, f, sec)
            mm, cc = bar.get((day, f), (np.array([], int), np.array([])))
            j = np.searchsorted(mm, np.array(stamps), side="left") - 1          # the last bar that ends at or before the stamp
            bclose = np.where(j >= 0, cc[np.clip(j, 0, max(len(cc) - 1, 0))] if len(cc) else np.nan, np.nan)
            for m, sv, bv in zip(stamps, s, bclose):
                rows.append((day, f, m, sv if np.isfinite(sv) else bv, "quote" if np.isfinite(sv) else "bar", bv))
    return pd.DataFrame(rows, columns=["day", "fund", "stamp_minute", "S", "source", "bar_close"])


def inventory(args) -> None:
    period = args.period
    tdays = test_days(period)
    S = pd.concat([pd.read_parquet(RAW / "select" / period / f"{d}.parquet") for d in tdays], ignore_index=True)
    # targets: per fund and day the expiry of the trade (sector: own nearest; SPY: the sectors' modal nearest date),
    # the second (sector: own second; SPY: the sectors' modal second date) and SPY's own nearest
    e = S.drop_duplicates(["day", "fund", "expiry_date"])[["day", "fund", "expiry_date", "expiry_rank", "sector_rank", "own_nearest"]]
    spy = e["fund"] == "SPY"
    T = pd.concat([e[(~spy & (e["expiry_rank"] == 1)) | (spy & (e["sector_rank"] == 1))].assign(which="trade"),
                   e[(~spy & (e["expiry_rank"] == 2)) | (spy & (e["sector_rank"] == 2))].assign(which="second"),
                   e[spy & e["own_nearest"]].assign(which="spy_own")], ignore_index=True)
    T["dte"] = (pd.to_datetime(T["expiry_date"]) - pd.to_datetime(T["day"])).dt.days
    px = fund_prices(period, tdays)
    T = T.merge(px, on=["day", "fund"], how="left")
    # the listed strike nearest the fund's price (a tie goes to the lower strike)
    ks = {k: np.sort(g["strike"].unique()) for k, g in S.groupby(["day", "fund", "expiry_date"])}
    K, step = [], []
    for d, f, x, s in zip(T["day"], T["fund"], T["expiry_date"], T["S"]):
        k = ks[(d, f, x)]
        if not np.isfinite(s):
            K.append(np.nan), step.append(np.nan)
            continue
        pos = np.searchsorted(k, s)
        lo, hi = np.clip(pos - 1, 0, len(k) - 1), np.clip(pos, 0, len(k) - 1)
        K.append(k[lo] if s - k[lo] <= k[hi] - s else k[hi])
        step.append((k[hi] - k[lo]) / s if hi != lo else np.nan)
    T["K"], T["step"] = K, step
    B = []
    for f in FUNDS:
        p = TIDY / period / f"{f}_bounds.parquet"
        if p.exists():
            B.append(pd.read_parquet(p, columns=["day", "stamp_minute", "family", "expiry_date", "strike", "cp", "bid", "ask", "age_min"]))
    B = pd.concat(B, ignore_index=True).rename(columns={"family": "fund", "strike": "K"})
    B["day"], B["fund"], B["expiry_date"], B["cp"] = B["day"].astype(str), B["fund"].astype(str), B["expiry_date"].astype(str), B["cp"].astype(str)
    B["stamp_minute"] = B["stamp_minute"].astype(int)
    have = set(B["day"].unique())         # the days in the tables
    for cp in "CP":
        leg = B[B["cp"] == cp].drop(columns="cp").rename(columns={"bid": f"{cp}b", "ask": f"{cp}a", "age_min": f"{cp}age"})
        T = T.merge(leg, on=["day", "fund", "expiry_date", "stamp_minute", "K"], how="left")
    T["bought"] = T["day"].isin(have)
    ok = two_sided(T["Cb"].to_numpy(float), T["Ca"].to_numpy(float)) & two_sided(T["Pb"].to_numpy(float), T["Pa"].to_numpy(float))
    T["ok"] = ok
    T["fresh"] = ok & (T["Cage"] == 0) & (T["Page"] == 0)
    T["mid"] = np.where(ok, 0.5 * (T["Cb"] + T["Ca"] + T["Pb"] + T["Pa"]), np.nan)
    T["spr"] = np.where(ok, (T["Ca"] - T["Cb"]) + (T["Pa"] - T["Pb"]), np.nan) / T["mid"]
    T["gap_bp"] = np.where(ok, np.abs(0.5 * (T["Cb"] + T["Ca"]) - 0.5 * (T["Pb"] + T["Pa"]) - (T["S"] - T["K"])) / T["S"] * 1e4, np.nan)
    T["ok25"] = ok & (T["spr"] <= 0.25)
    T.insert(0, "period", period)
    (OUT / "inventory").mkdir(parents=True, exist_ok=True)
    T.to_parquet(OUT / "inventory" / f"stamps_{period}.parquet", index=False)
    T = T[T["bought"]]
    T["bucket"] = np.where(T["dte"] >= 4, "4+", T["dte"].astype(str))
    g = T.groupby(["which", "fund", "bucket"]).agg(days=("day", "nunique"), boundaries=("ok", "size"), two_sided=("ok", "mean"), fresh=("fresh", "mean"),
                                                 spread=("spr", "median"), within_25=("ok25", "mean"), gap_bp=("gap_bp", "median"),
                                                 price_from_bars=("source", lambda x: float((x == "bar").mean()))).reset_index()
    allb = T.groupby(["which", "fund"]).agg(days=("day", "nunique"), boundaries=("ok", "size"), two_sided=("ok", "mean"), fresh=("fresh", "mean"),
                                           spread=("spr", "median"), within_25=("ok25", "mean"), gap_bp=("gap_bp", "median"),
                                           price_from_bars=("source", lambda x: float((x == "bar").mean()))).reset_index().assign(bucket="all")
    g = pd.concat([g, allb], ignore_index=True)
    g.insert(0, "period", period)
    g.to_csv(OUT / "inventory" / f"{period}.csv", index=False)
    # windows: quoted at both ends with a start spread of at most 25% (the A22 rule for a leg), same strike as at the start
    W = T[T["which"] == "trade"][["day", "fund", "expiry_date", "stamp_minute", "K", "ok", "ok25", "dte"]]
    nxt = dict(zip([minute_of(s) for s in STAMPS[:-1]], [minute_of(s) for s in STAMPS[1:]]))
    W = W[W["stamp_minute"].isin(nxt)].assign(end_minute=lambda x: x["stamp_minute"].map(nxt))
    E = B.rename(columns={"stamp_minute": "end_minute"})
    for cp in "CP":
        leg = E[E["cp"] == cp][["day", "fund", "expiry_date", "end_minute", "K", "bid", "ask"]].rename(columns={"bid": f"{cp}b", "ask": f"{cp}a"})
        W = W.merge(leg, on=["day", "fund", "expiry_date", "end_minute", "K"], how="left")
    W["end_ok"] = two_sided(W["Cb"].to_numpy(float), W["Ca"].to_numpy(float)) & two_sided(W["Pb"].to_numpy(float), W["Pa"].to_numpy(float))
    W["leg_ok"] = W["ok25"] & W["end_ok"]
    # the primary sample of A22: the expiry is the trade day or the next weekday
    W["primary"] = np.busday_count(W["day"].to_numpy().astype("datetime64[D]"), W["expiry_date"].to_numpy().astype("datetime64[D]")) <= 1
    w = W.groupby("fund").agg(windows=("leg_ok", "size"), leg_ok=("leg_ok", "mean")).reset_index()
    wp = W[W["primary"]].groupby("fund").agg(windows_dte01=("leg_ok", "size"), leg_ok_dte01=("leg_ok", "mean")).reset_index()
    w = w.merge(wp, on="fund", how="left")
    w.insert(0, "period", period)
    w.to_csv(OUT / "inventory" / f"windows_{period}.csv", index=False)
    W.assign(period=period).to_parquet(OUT / "inventory" / f"window_legs_{period}.parquet", index=False)
    # expiry structure per day
    own = e[e["own_nearest"]].set_index(["day", "fund"])["expiry_date"].unstack("fund").reindex(tdays)
    dte = (own.apply(pd.to_datetime) .sub(pd.to_datetime(pd.Series(own.index, index=own.index)), axis=0)).apply(lambda c: c.dt.days)
    spy_has = e[(e["fund"] == "SPY") & (e["sector_rank"] == 1)]["day"].nunique()
    st = dict(period=period, test_days=len(tdays), days_bought=len(have & set(tdays)),
              days_all_twelve_share_nearest=int((own[FUNDS].nunique(axis=1, dropna=False) == 1).sum()),
              days_eleven_sectors_share_nearest=int((own[SECTORS].nunique(axis=1, dropna=False) == 1).sum()),
              days_eleven_without_xlre_share_nearest=int((own[[f for f in FUNDS if f != "XLRE"]].nunique(axis=1, dropna=False) == 1).sum()),
              days_ten_sectors_without_xlre_share_nearest=int((own[[f for f in SECTORS if f != "XLRE"]].nunique(axis=1, dropna=False) == 1).sum()),
              days_sector_date_is_the_day=int((pd.Series(own[SECTORS].mode(axis=1)[0].to_numpy(), index=own.index) == pd.Series(own.index, index=own.index)).sum()),
              days_spy_lists_sector_date=int(spy_has))
    per_fund = pd.DataFrame({"period": period, "fund": FUNDS,
                             "days_no_expiry_within_6_days": [int((dte[f] > 6).sum() + dte[f].isna().sum()) for f in FUNDS],
                             "days_nearest_differs_from_sector_mode": [int((own[f] != own[SECTORS].mode(axis=1)[0]).sum()) for f in FUNDS],
                             "median_dte_nearest": [float(dte[f].median()) for f in FUNDS],
                             "share_dte0": [float((dte[f] == 0).mean()) for f in FUNDS]})
    sel = S[S["selected"]]
    kk = sel.merge(T[T["which"] == "trade"].drop_duplicates(["day", "fund"])[["day", "fund", "expiry_date"]], on=["day", "fund", "expiry_date"])
    nk = kk.groupby(["day", "fund"])["strike"].nunique().groupby("fund").median()
    stp = T[(T["which"] == "trade") & (T["stamp_minute"] == minute_of(STAMPS[0]))].groupby("fund")["step"].median()
    per_fund["strikes_in_band"] = per_fund["fund"].map(nk)
    per_fund["strike_step_over_price"] = per_fund["fund"].map(stp)
    per_fund.to_csv(OUT / "inventory" / f"funds_{period}.csv", index=False)
    (OUT / "inventory" / f"days_{period}.json").write_text(json.dumps(st, indent=1))
    pd.set_option("display.width", 250, "display.max_rows", 400)
    print(json.dumps(st))
    print(per_fund.round(4).to_string(index=False))
    print(w.round(3).to_string(index=False))
    print(g[g["which"] == "trade"].round(4).to_string(index=False), flush=True)


def report(args) -> None:
    """INVENTORY_tables.md from the per-period files."""
    pc = lambda x: "" if pd.isna(x) else f"{100 * x:.0f}%"        # noqa: E731
    p1 = lambda x: "" if pd.isna(x) else f"{100 * x:.1f}%"        # noqa: E731
    lines = []
    buckets = ["0", "1", "2", "3", "4+", "all"]
    titles = {"trade": "the expiry of the trade (sector fund: its nearest expiry after the session; SPY: the sectors' nearest date)",
              "second": "the second expiry (sector fund: its second; SPY: the sectors' second date)", "spy_own": "SPY's own nearest expiry"}
    # the four periods pooled, from the per-boundary files
    P = [pd.read_parquet(OUT / "inventory" / f"stamps_{p}.parquet") for p in PERIODS if (OUT / "inventory" / f"stamps_{p}.parquet").exists()]
    if P:
        T = pd.concat(P, ignore_index=True)
        T = T[T["bought"]].copy()
        T["bucket"] = np.where(T["dte"] >= 4, "4+", T["dte"].astype(str))
        agg = dict(days=("day", "nunique"), boundaries=("ok", "size"), two_sided=("ok", "mean"), spread=("spr", "median"), within_25=("ok25", "mean"))
        g = pd.concat([T.groupby(["which", "fund", "bucket"]).agg(**agg).reset_index(), T.groupby(["which", "fund"]).agg(**agg).reset_index().assign(bucket="all")])
        g.to_csv(OUT / "inventory" / "pooled.csv", index=False)
        lines += [f"## The four periods pooled ({T['day'].nunique()} days in the tables, 5 boundaries a day)", ""]
        for which in ("trade", "second", "spy_own"):
            t = g[g["which"] == which]
            lines += [f"### Pooled, {titles[which]}", "",
                      "Cells: share of boundaries with a two-sided straddle at the strike nearest the fund's price; median quoted spread over mid; "
                      "share two-sided and no wider than 25% of the mid; (boundaries).", "",
                      "| fund | " + " | ".join(f"{b} days" if b != "all" else "all" for b in buckets) + " |", "|---|" + "---|" * len(buckets)]
            for fund in FUNDS:
                cells = []
                for b in buckets:
                    r = t[(t["fund"] == fund) & (t["bucket"] == b)]
                    cells.append("" if not len(r) else f"{p1(r['two_sided'].iloc[0])}; {p1(r['spread'].iloc[0])}; {p1(r['within_25'].iloc[0])} ({int(r['boundaries'].iloc[0])})")
                if any(cells):
                    lines.append(f"| {fund} | " + " | ".join(cells) + " |")
            lines.append("")
        have = [p for p in PERIODS if (OUT / "inventory" / f"funds_{p}.csv").exists()]
        pf = {p: pd.read_csv(OUT / "inventory" / f"funds_{p}.csv").set_index("fund") for p in have}
        dj = {p: json.loads((OUT / "inventory" / f"days_{p}.json").read_text()) for p in have}
        lines += ["### Expiries and strikes, by period (" + " / ".join(have) + ")", "",
                  "| what | " + " | ".join(have) + " |", "|---|" + "---|" * len(have),
                  "| test days (in the tables) | " + " | ".join(f"{dj[p]['test_days']} ({dj[p]['days_bought']})" for p in have) + " |",
                  "| days all twelve funds share the nearest expiry date | " + " | ".join(str(dj[p]["days_all_twelve_share_nearest"]) for p in have) + " |",
                  "| days the eleven sector funds share it | " + " | ".join(str(dj[p]["days_eleven_sectors_share_nearest"]) for p in have) + " |",
                  "| days SPY and the ten sector funds without XLRE share it | " + " | ".join(str(dj[p]["days_eleven_without_xlre_share_nearest"]) for p in have) + " |",
                  "| days the ten sector funds without XLRE share it | " + " | ".join(str(dj[p]["days_ten_sectors_without_xlre_share_nearest"]) for p in have) + " |",
                  "| days the sectors' most frequent nearest date is the day itself | " + " | ".join(str(dj[p]["days_sector_date_is_the_day"]) for p in have) + " |",
                  "| days SPY lists the sectors' nearest date | " + " | ".join(str(dj[p]["days_spy_lists_sector_date"]) for p in have) + " |", "",
                  "| fund | strikes within 3% (median a day, nearest expiry) | days with no expiry within 6 days | median days to the nearest expiry |",
                  "|---|---|---|---|"]
        for fund in FUNDS:
            lines.append(f"| {fund} | " + " / ".join(f"{pf[p].loc[fund, 'strikes_in_band']:.0f}" for p in have) + " | "
                         + " / ".join(str(int(pf[p].loc[fund, 'days_no_expiry_within_6_days'])) for p in have) + " | "
                         + " / ".join(f"{pf[p].loc[fund, 'median_dte_nearest']:.0f}" for p in have) + " |")
        lines.append("")
        # the expiry of the trade by period: the straddle in dollars, and the share of windows whose leg passes the A22 rule
        tt = T[(T["which"] == "trade") & T["ok"]].assign(width=lambda x: (x["Ca"] - x["Cb"]) + (x["Pa"] - x["Pb"]))
        med = tt.groupby(["fund", "period"]).agg(width=("width", "median"), mid=("mid", "median"), spr=("spr", "median"))
        w = {p: pd.read_csv(OUT / "inventory" / f"windows_{p}.csv").set_index("fund") for p in have}
        lines += ["### The expiry of the trade, by period (" + " / ".join(have) + ")", "",
                  "Straddle at the strike nearest the fund's price, all boundaries with a two-sided quote: median quoted width in dollars "
                  "(call ask - bid plus put ask - bid), median mid in dollars, median width over mid. Windows: share of the four windows a day "
                  "in which the straddle is two-sided at both ends and no wider than 25% of its mid at the start (the leg rule of A22); "
                  "the same on days whose expiry is the day itself or the next weekday (the primary sample of A22).", "",
                  "| fund | width, $ | mid, $ | width over mid | windows passing | windows passing, primary sample | windows in the primary sample |",
                  "|---|---|---|---|---|---|---|"]
        for fund in FUNDS:
            cell = lambda col, fmt: " / ".join(fmt(med.loc[(fund, p), col]) if (fund, p) in med.index else "" for p in have)      # noqa: E731
            lines.append(f"| {fund} | " + cell("width", lambda x: f"{x:.2f}") + " | " + cell("mid", lambda x: f"{x:.2f}") + " | " + cell("spr", p1) + " | "
                         + " / ".join(pc(w[p].loc[fund, "leg_ok"]) for p in have) + " | "
                         + " / ".join(pc(w[p].loc[fund, "leg_ok_dte01"]) for p in have) + " | "
                         + " / ".join("" if pd.isna(w[p].loc[fund, "windows_dte01"]) else str(int(w[p].loc[fund, "windows_dte01"])) for p in have) + " |")
        lines.append("")
    for period in PERIODS:
        f = OUT / "inventory" / f"{period}.csv"
        if not f.exists():
            lines += [f"## {period}: not built", ""]
            continue
        g = pd.read_csv(f, dtype={"bucket": str})
        st = json.loads((OUT / "inventory" / f"days_{period}.json").read_text())
        pf = pd.read_csv(OUT / "inventory" / f"funds_{period}.csv")
        w = pd.read_csv(OUT / "inventory" / f"windows_{period}.csv").set_index("fund")
        td = test_days(period)
        lines += [f"## {period}: test days {td[0]} to {td[-1]} ({st['test_days']} days, {st['days_bought']} bought, 5 boundaries a day)", "",
                  f"Days on which all twelve funds have the same nearest expiry date: **{st['days_all_twelve_share_nearest']}** of {st['test_days']}; "
                  f"the eleven sector funds among themselves: {st['days_eleven_sectors_share_nearest']}; SPY lists the sectors' nearest date: "
                  f"{st['days_spy_lists_sector_date']}.", ""]
        for which in ("trade", "second", "spy_own"):
            t = g[g["which"] == which]
            if not len(t):
                continue
            lines += [f"### {period}, {titles[which]}", "",
                      "Cells: share of boundaries with a two-sided straddle at the strike nearest the fund's price; median quoted spread over mid; "
                      "share two-sided and no wider than 25% of the mid; (boundaries).", "",
                      "| fund | " + " | ".join(f"{b} days" if b != "all" else "all" for b in buckets) + " |", "|---|" + "---|" * len(buckets)]
            for fund in FUNDS:
                cells = []
                for b in buckets:
                    r = t[(t["fund"] == fund) & (t["bucket"] == b)]
                    cells.append("" if not len(r) else f"{p1(r['two_sided'].iloc[0])}; {p1(r['spread'].iloc[0])}; {p1(r['within_25'].iloc[0])} ({int(r['boundaries'].iloc[0])})")
                if any(cells):
                    lines.append(f"| {fund} | " + " | ".join(cells) + " |")
            lines.append("")
        lines += [f"### {period}, per fund", "",
                  "| fund | strikes in the band (median) | strike step / price | days with no expiry within 6 days | days its nearest date differs from the sectors' | "
                  "nearest expiry on the day itself | windows with the leg quoted (A22 rule) | the same, expiry on the day or the next weekday |", "|---|---|---|---|---|---|---|---|"]
        for r in pf.itertuples():
            lines.append(f"| {r.fund} | {r.strikes_in_band:.0f} | {100 * r.strike_step_over_price:.2f}% | {r.days_no_expiry_within_6_days} | "
                         f"{r.days_nearest_differs_from_sector_mode} | {pc(r.share_dte0)} | {p1(w.loc[r.fund, 'leg_ok'])} | {p1(w.loc[r.fund, 'leg_ok_dte01'])} |")
        lines.append("")
    (OUT / "INVENTORY_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def status(args) -> None:
    s = L.state()
    print(f"ledger: requests made ${s['made_usd']:.6f} of ${L.STOP_AT:.2f}; lines {s['lines']}; failed ${s['failed_usd']:.6f}; asked and not closed {s['open']}")
    for period in PERIODS:
        f = RAW / "days" / f"{period}.csv"
        if not f.exists():
            continue
        td, t = test_days(period), tidied(period)
        rec = sum(int(r["records"]) for r in t.values())
        raw = list((RAW / "cbbo" / period).glob("*.dbn.zst")) if (RAW / "cbbo" / period).exists() else []
        print(f"{period}: {len(td)} test days, {len(set(t) & set(td))} in the tables, {rec:,} records; raw files on disk {len(raw)}")
    du = lambda p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20 if p.exists() else 0.0      # noqa: E731
    print(f"own footprint: data/raw_sopt {du(RAW):,.0f} MiB, data/sopt_quotes {du(TIDY):,.0f} MiB; {free_gib():.2f} GiB free on the disk")


COMMANDS = {"bars": bars, "days": days, "select": select, "summary": summary, "price": price, "plan": plan, "buy": buy, "retidy": retidy,
            "assemble": assemble, "check": check, "counts": counts, "inventory": inventory, "report": report, "status": status}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--period", choices=list(PERIODS))
    ap.add_argument("--variant", choices=VARIANTS, default=None)
    ap.add_argument("--approve", action="store_true", help="plan: write the approval file when the total allows it")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="select: days; buy: requests of this run")
    ap.add_argument("--first", default="")
    ap.add_argument("--last", default="")
    ap.add_argument("--shard", default="0/1", help="buy: i/n, this process takes the days whose ordinal is i modulo n")
    ap.add_argument("--keep-raw", action="store_true", help="buy: keep the raw files of the days bought in this run")
    args = ap.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
