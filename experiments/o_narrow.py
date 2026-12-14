"""o_narrow: the narrowed option request of amendment A20 (near-the-money calls and puts of the nearest two expiries,
session hours only): selection from definitions and the futures one-minute bars, its quote, and its download when
the quote is exactly $0.00.

What the vendor's API can narrow: the symbols (here raw symbols, at most 2,000 per request) and the time span of a
request (start and end to the nanosecond). There is no time-of-day filter over many days, so "session only" means
one request per root and day. This file does exactly that.

Selection for root R and day D (session 08:30 to 13:20 Chicago):
  * options = calls and puts (class C / P) whose underlying is an outright future of R, known by D's session start
    (first definition record at or before it), expiring strictly after 13:20 Chicago of D;
  * the price range of an option's underlying over the session comes from the one-minute bars already on the instance
    (`R.v.0` and `R.v.1`, matched by the underlying's instrument id). If the underlying is neither of the two, the
    range of `R.v.0` is used with the band tripled, and the row is flagged (`own_price` False);
  * expiries: the two earliest expiry times among those options;
  * strikes: (1 - band) * session low <= strike <= (1 + band) * session high, band 3% (6% for NG, BTC, ETH).
The daily-option families (product codes of a letter and the day of the month such as C12, L16, U11, and ICD, KDB)
are left out before the expiries are ranked: on the 2019 sample day the two nearest crude oil expiries were such
dailies and had no quote record at all. Every other family that expires at one of the two times is kept; the table records the family, the exercise
style code (cfi) and the underlying, so that the trade rule can choose later.

    py -m experiments.o_narrow defs     --roots ES CL GC --start 2025-06-01 --end 2025-07-01     # stream definitions (free only)
    py -m experiments.o_narrow select   --root ES --start 2025-06-01 --end 2025-07-01 --defs <definition folders or files>
    py -m experiments.o_narrow quote    --root ES --start 2025-06-01 --end 2025-07-01
    py -m experiments.o_narrow download --root ES --start 2025-06-01 --end 2025-07-01

`quote` asks cost, size and records of each daily request (free metadata) -> results/o_options/narrow_quotes.csv.
`download` prices each daily request again and requests it only if the answer is exactly 0.0 (and 30 GB of disk stay
free): data/raw_opt/narrow/<root>/<day>.bbo-1m.dbn.zst, registry data/raw_opt/narrow/<root>/downloads.csv.
The key is read as pipeline/download.py reads it and never printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

from pipeline import download as dl

DATASET = dl.DATASET
ROOT = Path(__file__).resolve().parents[1]
OWN = ROOT / "data" / "raw_opt"
OUT = ROOT / "results" / "o_options"
BARS = ROOT / "data" / "raw" / DATASET / "ohlcv-1m"          # read only
TZ = "America/Chicago"
SESSION = ("08:30", "13:20")
REQUEST = ("08:29", "13:21")                                    # one minute of margin on each side
BAND = {"NG": 0.06, "BTC": 0.06, "ETH": 0.06}
KEEP_FREE_GB = 30.0
MONTHS = "FGHJKMNQUVXZ"
DAILY = re.compile(r"^([A-Z]\d\d|ICD|KDB)$")
COLS = ["raw_symbol", "instrument_id", "instrument_class", "asset", "cfi", "underlying", "underlying_id", "expiration",
        "strike_price"]


def client() -> db.Historical:
    return db.Historical(dl.KEY_FILE.read_text().strip())


def parents(root: str) -> list[str]:
    cand = json.loads((OUT / "parents_candidates.json").read_text())[root]["candidates"]
    return [f"{a}.OPT" for a in cand]


def utc(day: str, hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hhmm}", tz=TZ).tz_convert("UTC")


def stamp(t: pd.Timestamp) -> str:
    return t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------- definitions

def defs(args) -> None:
    """Stream the definitions of all candidate parents of the roots for the span (only if quoted $0.00)."""
    c = client()
    for root in args.roots:
        out = OWN / "def_stream" / f"{root}_{args.start}_{args.end}.dbn.zst"
        if out.exists():
            print(f"{out.name} exists")
            continue
        q = dict(dataset=DATASET, symbols=parents(root), stype_in="parent", schema="definition", start=args.start, end=args.end)
        cost = float(c.metadata.get_cost(**q))
        if cost != 0.0:
            raise SystemExit(f"o_narrow defs: {root} quote ${cost:.2f} is not $0.00: nothing requested")
        size = int(c.metadata.get_billable_size(**q))
        if (os.statvfs(OWN).f_bavail * os.statvfs(OWN).f_frsize - size / 8) / 1e9 < KEEP_FREE_GB:
            raise SystemExit("o_narrow defs: disk")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part")
        tmp.unlink(missing_ok=True)
        t0 = time.time()
        c.timeseries.get_range(**q, path=tmp)
        tmp.rename(out)
        print(f"{out.name}: quote ${cost:.2f}, {size / 1e9:.2f} GB uncompressed, {out.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f} s", flush=True)


ROOTS = ["BTC", "ETH", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]
FUT_ALL = re.compile(r"^(" + "|".join(ROOTS) + rf")[{MONTHS}]\d{{1,2}}$")
KEY = ["raw_symbol", "instrument_id", "expiration"]


def read_definitions(f: Path) -> pd.DataFrame:
    """The calls and puts on outright futures of the 18 roots in one definition file: one row per instrument."""
    a = db.DBNStore.from_file(f).to_ndarray()
    a = a[np.isin(a["instrument_class"], [b"C", b"P"])]
    if not len(a):
        return pd.DataFrame()
    uu, inv = np.unique(a["underlying"], return_inverse=True)
    root_of = np.array([m.group(1) if (m := FUT_ALL.match(u.decode())) else "" for u in uu])
    root = root_of[inv]
    a, root = a[root != ""], root[root != ""]
    df = pd.DataFrame({
        "raw_symbol": a["raw_symbol"].astype(str), "instrument_id": a["instrument_id"], "expiration": a["expiration"],
        "root": root, "instrument_class": a["instrument_class"].astype(str), "asset": a["asset"].astype(str),
        "cfi": a["cfi"].astype(str), "underlying": a["underlying"].astype(str), "underlying_id": a["underlying_id"],
        "strike_price": a["strike_price"] / 1e9, "unit_of_measure_qty": a["unit_of_measure_qty"] / 1e9,
        "min_price_increment": a["min_price_increment"] / 1e9, "seen": a["ts_recv"], "last_seen": a["ts_recv"]})
    return df.groupby(KEY, as_index=False).agg({**{k: "first" for k in df.columns if k not in KEY + ["seen", "last_seen"]},
                                                "seen": "min", "last_seen": "max"})


def instruments(folders: list[str]) -> pd.DataFrame:
    """All option instruments of the 18 roots in the definition folders (or files), cached as
    data/raw_opt/instruments/<folder name>.parquet: fields, first and last time a definition was received."""
    from joblib import Parallel, delayed
    out = []
    for p in map(Path, folders):
        cache = OWN / "instruments" / f"{p.name.replace('.dbn.zst', '')}.parquet"
        if not cache.exists():
            files = sorted(p.rglob("*.dbn.zst")) if p.is_dir() else [p]
            parts = Parallel(n_jobs=3)(delayed(read_definitions)(f) for f in files)
            o = pd.concat([x for x in parts if len(x)])
            o = o.groupby(KEY, as_index=False).agg({**{k: "first" for k in o.columns if k not in KEY + ["seen", "last_seen"]},
                                                    "seen": "min", "last_seen": "max"})
            for k in ("expiration", "seen", "last_seen"):
                o[k] = pd.to_datetime(o[k].astype("int64"), utc=True)
            cache.parent.mkdir(parents=True, exist_ok=True)
            o.to_parquet(cache)
            print(f"instruments {cache.name}: {len(files)} files, {len(o):,} option instruments", flush=True)
        out.append(pd.read_parquet(cache))
    return pd.concat(out)


def options(root: str, folders: list[str]) -> pd.DataFrame:
    o = instruments(folders)
    o = o[(o["root"] == root) & ~o["asset"].str.match(DAILY)]
    return o.groupby(KEY, as_index=False).agg({**{k: "first" for k in o.columns if k not in KEY + ["seen", "last_seen"]},
                                               "seen": "min", "last_seen": "max"})


# ---------------------------------------------------------------- futures bars

def bars(root: str, start: str, end: str) -> pd.DataFrame:
    """Session range of the two most traded contracts by day: day, rank, instrument_id, low, high, last."""
    t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    out = []
    for rank in (0, 1):
        single = BARS / (f"{root}.dbn.zst" if rank == 0 else f"{root}.v{rank}.dbn.zst")
        files = [single] if single.exists() else []
        files += sorted(BARS.glob(f"GLBX-*/glbx-mdp3-*.ohlcv-1m.{root}.v.{rank}.dbn.zst"))
        for f in files:
            m = re.match(r"glbx-mdp3-(\d{8})-(\d{8})\.", f.name)
            if m and (pd.Timestamp(m.group(2), tz="UTC") < t0 - pd.Timedelta(days=1) or pd.Timestamp(m.group(1), tz="UTC") > t1):
                continue
            df = db.DBNStore.from_file(f).to_df()
            df = df[(df.index >= t0) & (df.index < t1)]
            if not len(df):
                continue
            loc = df.index.tz_convert(TZ)
            hm = loc.strftime("%H:%M")
            df = df[(hm >= SESSION[0]) & (hm < SESSION[1])].assign(day=loc[(hm >= SESSION[0]) & (hm < SESSION[1])].strftime("%Y-%m-%d"))
            g = df.groupby(["day", "instrument_id"]).agg(low=("low", "min"), high=("high", "max"), last=("close", "last"),
                                                         volume=("volume", "sum")).reset_index()
            g["rank"] = rank
            out.append(g)
    b = pd.concat(out).drop_duplicates(["day", "instrument_id", "rank"])
    # a day's contract of a rank: the instrument with the larger session volume (the continuous symbol may switch inside a day)
    b = b.sort_values("volume", ascending=False).drop_duplicates(["day", "rank"]).sort_values(["day", "rank"])
    return b[(b["day"] >= start) & (b["day"] < end)]


# ---------------------------------------------------------------- selection

def select(args) -> pd.DataFrame:
    root = args.root
    band = BAND.get(root, 0.03)
    o = options(root, args.defs)
    b = bars(root, args.start, args.end)
    rows, report = [], []
    for day, g in b.groupby("day"):
        s0, s1 = utc(day, SESSION[0]), utc(day, SESSION[1])
        live = o[(o["seen"] <= s0) & (o["expiration"] > s1)]
        if not len(live):
            report.append(dict(day=day, symbols=0))
            continue
        px = g.set_index("instrument_id")
        front = g[g["rank"] == 0].iloc[0] if (g["rank"] == 0).any() else g.iloc[0]
        own = live["underlying_id"].isin(px.index)
        lo = live["underlying_id"].map(px["low"]).where(own, front["low"]) * (1 - band * (1 + 2 * ~own))
        hi = live["underlying_id"].map(px["high"]).where(own, front["high"]) * (1 + band * (1 + 2 * ~own))
        near = live[(live["strike_price"] >= lo) & (live["strike_price"] <= hi)].assign(own_price=own, fut_low=lo, fut_high=hi)
        exp = sorted(near["expiration"].unique())[:2]
        sel = near[near["expiration"].isin(exp)].copy()
        sel["expiry_rank"] = sel["expiration"].map({e: k + 1 for k, e in enumerate(exp)})
        sel["day"] = day
        rows.append(sel)
        e_loc = [pd.Timestamp(e).tz_convert(TZ).strftime("%m-%d %H:%M") for e in exp]
        report.append(dict(day=day, symbols=len(sel), expiry1=e_loc[0] if exp else "", expiry2=e_loc[1] if len(exp) > 1 else "",
                           families=" ".join(sorted(sel["asset"].unique())), underlyings=" ".join(sorted(sel["underlying"].unique())),
                           own_price=bool(sel["own_price"].all()), front_last=float(front["last"]),
                           strikes=sel["strike_price"].nunique()))
    t = pd.concat(rows)
    d = OWN / "narrow" / root
    d.mkdir(parents=True, exist_ok=True)
    t.to_parquet(d / f"select_{args.start}_{args.end}.parquet")
    r = pd.DataFrame(report)
    (OUT / "narrow").mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "narrow" / f"select_{root}_{args.start}_{args.end}.csv", index=False)
    print(f"{root} {args.start}..{args.end}: {len(r)} days, {int((r['symbols'] > 0).sum())} with options; symbols per day "
          f"median {r['symbols'].median():.0f}, max {r['symbols'].max()}; own price on {r.get('own_price', pd.Series(dtype=bool)).mean():.0%} of days")
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(r.head(args.show).to_string(index=False))
    return t


def selection(args) -> pd.DataFrame:
    p = OWN / "narrow" / args.root / f"select_{args.start}_{args.end}.parquet"
    return pd.read_parquet(p) if p.exists() else select(args)


def requests(args):
    t = selection(args)
    for day, g in t.groupby("day"):
        sym = sorted(g["raw_symbol"].unique())
        for k in range(0, len(sym), 2000):
            yield day, k // 2000, dict(dataset=DATASET, symbols=sym[k:k + 2000], stype_in="raw_symbol", schema=args.schema,
                                       start=stamp(utc(day, REQUEST[0])), end=stamp(utc(day, REQUEST[1])))


def quote(args) -> None:
    c = client()
    path = OUT / "narrow_quotes.csv"
    new = not path.exists()
    tot = dict(cost=0.0, size=0, records=0, days=0)
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["root", "day", "part", "schema", "symbols", "start", "end", "cost_usd", "bytes", "records", "asked"])
        for day, part, q in requests(args):
            cost = float(c.metadata.get_cost(**q))
            size = int(c.metadata.get_billable_size(**q))
            n = int(c.metadata.get_record_count(**q))
            w.writerow([args.root, day, part, args.schema, len(q["symbols"]), q["start"], q["end"], cost, size, n,
                        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
            f.flush()
            tot["cost"] += cost
            tot["size"] += size
            tot["records"] += n
            tot["days"] += 1
    print(f"narrow quote {args.root} {args.schema} {args.start}..{args.end}: {tot['days']} daily requests, ${tot['cost']:.2f}, "
          f"{tot['size'] / 1e9:.3f} GB uncompressed, {tot['records']:,} records", flush=True)


def download(args) -> None:
    c = client()
    d = OWN / "narrow" / args.root
    reg = d / "downloads.csv"
    new = not reg.exists()
    n_done = n_skip = 0
    total = 0
    with reg.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["root", "day", "part", "schema", "symbols", "start", "end", "quote_usd", "file", "bytes", "seconds", "at"])
        for day, part, q in requests(args):
            out = d / (f"{day}.{args.schema}.dbn.zst" if part == 0 else f"{day}.{args.schema}.part{part}.dbn.zst")
            if out.exists():
                n_skip += 1
                continue
            for k in range(4):
                try:
                    cost = float(c.metadata.get_cost(**q))
                    if cost != 0.0:
                        raise SystemExit(f"o_narrow download: {args.root} {day}: quote ${cost:.2f} is not $0.00: stopped, nothing requested")
                    if os.statvfs(OWN).f_bavail * os.statvfs(OWN).f_frsize / 1e9 < KEEP_FREE_GB + 1:
                        raise SystemExit("o_narrow download: less than 31 GB free: stopped")
                    t0 = time.time()
                    tmp = out.with_suffix(".part")
                    tmp.unlink(missing_ok=True)
                    c.timeseries.get_range(**q, path=tmp)
                    tmp.rename(out)
                    break
                except (db.BentoServerError, db.BentoClientError, OSError) as exc:
                    if isinstance(exc, db.BentoClientError) and "429" not in str(exc)[:4]:
                        raise
                    print(f"{args.root} {day}: {type(exc).__name__} {str(exc)[:80]}; retry", flush=True)
                    time.sleep(10 * (k + 1))
            else:
                print(f"{args.root} {day}: given up", flush=True)
                continue
            size = out.stat().st_size
            total += size
            n_done += 1
            w.writerow([args.root, day, part, args.schema, len(q["symbols"]), q["start"], q["end"], cost, out.name, size,
                        round(time.time() - t0, 1), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
            f.flush()
            if n_done % 20 == 1:
                print(f"{args.root} {day}: {len(q['symbols'])} symbols, quote ${cost:.2f}, {size / 1e6:.2f} MB ({n_done} done)", flush=True)
    print(f"narrow download {args.root} {args.start}..{args.end}: {n_done} files, {total / 1e9:.3f} GB; {n_skip} already there", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["defs", "select", "quote", "download"])
    ap.add_argument("--roots", nargs="+", default=[])
    ap.add_argument("--root")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--defs", nargs="+", default=None, help="definition folders (daily files of a batch job) or single files")
    ap.add_argument("--schema", default="bbo-1m")
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()
    {"defs": defs, "select": select, "quote": quote, "download": download}[args.command](args)


if __name__ == "__main__":
    main()
