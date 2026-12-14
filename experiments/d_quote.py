"""d_quote: metadata and cost quotes for a sector dispersion test (SPY against the eleven sector SPDR funds).

No data is requested by this file. Only the vendor's metadata and symbology endpoints are called (dataset list, dataset
range, schema list, unit prices, cost, uncompressed size, record count, symbol resolution): all free, none delivers
market data. There is no timeseries or batch call in this module. The key is read the way pipeline/download.py reads
it (`KEY_FILE.read_text().strip()` straight into the client) and is never printed or stored.

    py -m experiments.d_quote datasets                      # every dataset the key sees: range, schemas
    py -m experiments.d_quote prices --datasets OPRA.PILLAR XNAS.ITCH
    py -m experiments.d_quote cost --dataset OPRA.PILLAR --symbols SPY.OPT --stype parent --schemas definition \
        --start 2025-06-02 --end 2025-06-03 --tag spy_day
    py -m experiments.d_quote grid --spec results/d_dispersion/grid_x.json [--threads 2]
    py -m experiments.d_quote resolve --dataset OPRA.PILLAR --symbols SPY.OPT --stype parent --start 2025-06-02 \
        --end 2025-06-03 --tag spy
    py -m experiments.d_quote cme                           # read-only look at the CME definition sample days

`cost` and `grid` append one JSON line per quote to results/d_dispersion/quotes.jsonl (tag, request, cost in dollars,
uncompressed bytes, records, or the server's refusal). `grid` skips the tags that are already there. `resolve` writes
the mapping to data/raw_disp/sym/<tag>.json and prints counts only. `cme` reads the
definition files in data/raw_opt/def_samples/ and writes only under results/d_dispersion/.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import databento as db

from pipeline import download as dl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "d_dispersion"
OWN = ROOT / "data" / "raw_disp"
QUOTES = OUT / "quotes.jsonl"
FUNDS = ["SPY", "XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC"]
MAX_THREADS = 2     # two cores at most; the calls are waits on the network


def client() -> db.Historical:
    return db.Historical(dl.KEY_FILE.read_text().strip())


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def is_429(exc: Exception) -> bool:
    return getattr(exc, "http_status", None) == 429 or str(exc)[:4].strip().startswith("429")


def quote(c: db.Historical, dataset: str, symbols, stype: str, schema: str, start: str, end: str, tag: str = "",
          tries: int = 4, size: bool = True) -> dict:
    """Cost, uncompressed size and record count of one request. Nothing is requested."""
    q = dict(dataset=dataset, symbols=symbols, stype_in=stype, schema=schema, start=start, end=end)
    n = len(symbols) if not isinstance(symbols, str) else 1
    row = dict(tag=tag, dataset=dataset, schema=schema, stype=stype, start=start, end=end, n_symbols=n,
               symbols=(list(symbols)[:12] if not isinstance(symbols, str) else symbols), asked=now())
    for k in range(tries):
        try:
            if "cost_usd" not in row:
                row["cost_usd"] = float(c.metadata.get_cost(**q))
            if size and "bytes" not in row:
                row["bytes"] = int(c.metadata.get_billable_size(**q))
            if size and "records" not in row:
                row["records"] = int(c.metadata.get_record_count(**q))
            row.pop("error", None)
            break
        except db.BentoClientError as exc:      # a refusal (4xx): not retried, except a rate limit
            row["error"] = str(exc)[:400]
            if is_429(exc):
                time.sleep(3 * (k + 1))
                continue
            break
        except Exception as exc:                # gateway timeout and the like
            row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(5 * (k + 1))
    return row


def text(row: dict) -> str:
    head = f"{row['tag']:38s} {row['dataset']:12s} {row['schema']:10s} {row['start']}..{row['end']} {row['n_symbols']:5d} sym"
    if "cost_usd" not in row:
        return f"{head}  REFUSED {row.get('error', '')[:200]}"
    tail = f"  {row['bytes'] / 1e9:.3f} GB  {row['records']:,} records" if "records" in row else f"  (size: {row.get('error', 'not asked')[:120]})"
    return f"{head}  ${row['cost_usd']:.2f}{tail}"


def save(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with QUOTES.open("a") as f:
        f.write(json.dumps(row) + "\n")


def datasets(args) -> None:
    """Every dataset the key can list, with its range (per schema where the vendor gives it) and schema list."""
    c = client()
    names = sorted(c.metadata.list_datasets())
    print(f"{len(names)} datasets:", " ".join(names), flush=True)
    out = {}
    for d in names:
        row = {}
        for k in range(3):
            try:
                row["schemas"] = sorted(c.metadata.list_schemas(d))
                row["range"] = c.metadata.get_dataset_range(d)
                row.pop("error", None)
                break
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                time.sleep(2 * (k + 1))
        out[d] = row
        r = row.get("range") or {}
        print(f"\n{d}: {r.get('start')} .. {r.get('end')}  {row.get('error', '')}")
        per = r.get("schema") or {}
        for s in row.get("schemas", []):
            v = per.get(s) or {}
            print(f"    {s:12s} {str(v.get('start'))[:10]} .. {str(v.get('end'))[:16]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "datasets.json").write_text(json.dumps(dict(asked=now(), datasets=out), indent=1, default=str))


def prices(args) -> None:
    """The vendor's list prices per GB by schema (what a quote is computed from when the plan does not cover it)."""
    c = client()
    out = {}
    for d in args.datasets:
        try:
            p = c.metadata.list_unit_prices(d)
            out[d] = p
            for m in p:
                print(d, json.dumps(m, default=str))
        except Exception as exc:
            print(d, "unit prices not available:", str(exc)[:200])
    (OUT / "unit_prices.json").write_text(json.dumps(dict(asked=now(), prices=out), indent=1, default=str))


def cost(args) -> None:
    c = client()
    for schema in args.schemas:
        row = quote(c, args.dataset, args.symbols, args.stype, schema, args.start, args.end, args.tag)
        save(row)
        print(text(row), flush=True)


def done_keys() -> set:
    done = set()
    if QUOTES.exists():
        for line in QUOTES.read_text().splitlines():
            r = json.loads(line)
            e = r.get("error", "")
            if ("cost_usd" in r and "error" not in r) or (e and "Timeout" not in e and not e.startswith("5") and not e.startswith("429")
                                                          and "Error:" not in e[:40]):
                done.add((r["tag"], r["dataset"], r["schema"], r["start"], r["end"]))
    return done


def grid(args) -> None:
    spec = json.loads(Path(args.spec).read_text())
    done = done_keys()
    todo = [s for s in spec if (s["tag"], s["dataset"], s["schema"], s["start"], s["end"]) not in done]
    print(f"grid: {len(spec)} requests, {len(todo)} to ask", flush=True)
    c = client()

    def one(s):
        return quote(c, s["dataset"], s["symbols"], s["stype"], s["schema"], s["start"], s["end"], s["tag"])

    with ThreadPoolExecutor(min(args.threads, MAX_THREADS)) as ex:
        for row in ex.map(one, todo):
            save(row)
            print(text(row), flush=True)


def resolve(args) -> None:
    c = client()
    r = c.symbology.resolve(dataset=args.dataset, symbols=args.symbols, stype_in=args.stype, stype_out=args.stype_out,
                            start_date=args.start, end_date=args.end)
    (OWN / "sym").mkdir(parents=True, exist_ok=True)
    (OWN / "sym" / f"{args.tag}.json").write_text(json.dumps(r))
    res = r.get("result", {})
    print(f"resolve {args.tag}: {len(res)} symbols resolved, partial {len(r.get('partial', []))}, not found {r.get('not_found', [])[:20]}, "
          f"message {str(r.get('message'))[:80]}")
    for k in list(res)[: args.show]:
        print("  ", k, res[k][:2])


PERIODS = {"p1": ("2024-11-01", "2026-11-01"), "p2": ("2022-11-01", "2024-11-01"), "p0": ("2000-01-01", "2022-11-01")}
OPT_PERIODS = {"2024-26": ("2024-11-01", "2026-11-01"), "2022-24": ("2022-11-01", "2024-11-01"), "2020-22": ("2020-11-01", "2022-11-01"),
               "2018-20": ("2018-11-01", "2020-11-01"), "2016-18": ("2016-11-01", "2018-11-01"), "2013-16": ("2013-04-01", "2016-11-01")}
EQUITY = {"ARCX.PILLAR": ["bbo-1s", "bbo-1m", "trades", "ohlcv-1m", "ohlcv-1s", "tbbo"],
          "XNAS.ITCH": ["bbo-1s", "bbo-1m", "trades", "ohlcv-1m", "ohlcv-1s", "tbbo"],
          "XNAS.BASIC": ["cbbo-1s", "cbbo-1m", "trades", "ohlcv-1m", "ohlcv-1s", "tcbbo"],
          "DBEQ.BASIC": ["mbp-1", "tbbo", "trades", "ohlcv-1m", "ohlcv-1s"],
          "EQUS.MINI": ["bbo-1s", "bbo-1m", "trades", "ohlcv-1m", "ohlcv-1s", "tbbo"],
          "BATS.PITCH": ["bbo-1s", "bbo-1m", "trades", "ohlcv-1m"]}
SAMPLE = ["SPY", "XLK", "XLE", "XLU"]
MONTH = ("2025-06-01", "2025-07-01")


def mkgrid(args) -> None:
    """The quote requests of the task as spec files (results/d_dispersion/grid_*.json). Period starts are clipped to
    the first date of the dataset (and of the schema where the vendor gives one) from datasets.json."""
    facts = json.loads((OUT / "datasets.json").read_text())["datasets"]

    def first(dataset: str, schema: str) -> str:
        r = facts[dataset]["range"]
        return str(((r.get("schema") or {}).get(schema) or {}).get("start") or r["start"])[:10]

    eq = []
    for dataset, schemas in EQUITY.items():
        for schema in schemas:
            for p, (a, b) in PERIODS.items():
                a = max(a, first(dataset, schema))
                if a < b:
                    eq.append(dict(tag=f"eq|{p}", dataset=dataset, symbols=FUNDS, stype="raw_symbol", schema=schema, start=a, end=b))
    (OUT / "grid_eq.json").write_text(json.dumps(eq))
    defs = []
    for p, (a, b) in PERIODS.items():
        a = max(a, first("OPRA.PILLAR", "definition"))
        for f in FUNDS:
            defs.append(dict(tag=f"def|{f}|{p}", dataset="OPRA.PILLAR", symbols=[f"{f}.OPT"], stype="parent", schema="definition", start=a, end=b))
    (OUT / "grid_def.json").write_text(json.dumps(defs))
    month = []
    for schema in ("cbbo-1m", "tcbbo", "trades", "ohlcv-1m", "statistics", "cbbo-1s", "cmbp-1", "ohlcv-1h", "definition"):
        for f in SAMPLE:
            month.append(dict(tag=f"month|{f}", dataset="OPRA.PILLAR", symbols=[f"{f}.OPT"], stype="parent", schema=schema,
                              start=MONTH[0], end=MONTH[1]))
    (OUT / "grid_month.json").write_text(json.dumps(month))
    per = []
    for p, (a, b) in OPT_PERIODS.items():
        for f in FUNDS:
            per.append(dict(tag=f"parent|{f}|{p}", dataset="OPRA.PILLAR", symbols=[f"{f}.OPT"], stype="parent", schema="cbbo-1m", start=a, end=b))
    (OUT / "grid_parent_periods.json").write_text(json.dumps(per))
    # the months of 2016-18 in which the equity datasets with history (first day 2018-05-01) also exist
    extra = [dict(tag=f"parent|{f}|2018-05..10", dataset="OPRA.PILLAR", symbols=[f"{f}.OPT"], stype="parent", schema="cbbo-1m",
                  start="2018-05-01", end="2018-11-01") for f in FUNDS]
    (OUT / "grid_extra.json").write_text(json.dumps(extra))
    print(f"grid_eq {len(eq)}, grid_def {len(defs)}, grid_month {len(month)}, grid_parent_periods {len(per)} requests")


OPRA = "OPRA.PILLAR"
NARROW_SCHEMAS = ["cbbo-1m", "tcbbo", "trades", "ohlcv-1m", "cbbo-1s"]
BAND = 0.03


def call(fn, **kw):
    """One metadata call; a rate limit or a gateway error is waited out, a refusal is raised."""
    for k in range(6):
        try:
            return fn(**kw)
        except db.BentoClientError as exc:
            if not is_429(exc):
                raise
            time.sleep(2 * (k + 1))
        except Exception:
            time.sleep(5 * (k + 1))
    raise RuntimeError("no answer after 6 tries")


def occ(sym: str):
    """Root, expiry date, C or P, strike of a 21-character option symbol (root padded to six characters)."""
    return sym[:6].strip(), f"20{sym[6:8]}-{sym[8:10]}-{sym[10:12]}", sym[12], int(sym[13:21]) / 1000.0


def next_day(day: str) -> str:
    import datetime as dt
    return str(dt.date.fromisoformat(day) + dt.timedelta(days=1))


def session_utc(day: str) -> tuple[str, str]:
    """08:30 to 13:20 Chicago of the day (the project's session with five minutes on each side) as UTC stamps."""
    import datetime as dt
    from zoneinfo import ZoneInfo
    d = dt.date.fromisoformat(day)
    out = []
    for h, m in ((8, 30), (13, 20)):
        t = dt.datetime(d.year, d.month, d.day, h, m, tzinfo=ZoneInfo("America/Chicago")).astimezone(dt.timezone.utc)
        out.append(t.strftime("%Y-%m-%dT%H:%M:%S"))
    return out[0], out[1]


def listing(c: db.Historical, fund: str, day: str) -> list[str]:
    """The option symbols of the fund listed on the day (symbol resolution of the parent; no market data)."""
    path = OWN / "listing" / f"{fund}_{day}.txt"
    if path.exists():
        return [s for s in path.read_text().split("\n") if s]
    try:
        r = call(c.symbology.resolve, dataset=OPRA, symbols=[f"{fund}.OPT"], stype_in="parent", stype_out="instrument_id",
                 start_date=day, end_date=next_day(day))
        syms = sorted(k for k, v in r.get("result", {}).items() if v)
    except db.BentoClientError:
        syms = []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(syms))
    return syms


def median_strike(c: db.Historical, by_strike: dict, day: str) -> tuple:
    """The strike below which half of the day's trade records of the given options lie, by bisection on record
    counts (a count is a metadata call: no trade is delivered). Returns (strike, trade records, calls made)."""
    ks = sorted(by_strike)
    calls = [0]

    def n(j: int) -> int:
        calls[0] += 1
        return int(call(c.metadata.get_record_count, dataset=OPRA, symbols=[s for k in ks[: j + 1] for s in by_strike[k]],
                        stype_in="raw_symbol", schema="trades", start=day, end=next_day(day)))

    total = n(len(ks) - 1)
    if total == 0:
        return None, 0, calls[0]
    lo, hi = 0, len(ks) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if 2 * n(mid) >= total:
            hi = mid
        else:
            lo = mid + 1
    return ks[lo], total, calls[0]


def narrow_one(c: db.Historical, fund: str, day: str, done: set, schemas: list) -> dict | None:
    """One fund and day: the listed options, a proxy of the fund's price, the selection (nearest two expiries, strikes
    within 3% of the proxy) and its quotes. The proxy is the midpoint between the median strike of the day's call
    trades and that of the put trades in the nearest two expiries: no price is read anywhere in this file."""
    syms = [s for s in listing(c, fund, day) if len(s) == 21 and occ(s)[0] == fund]
    if not syms:
        return None
    exps = sorted({occ(s)[1] for s in syms if occ(s)[1] >= day})[:2]
    near = [s for s in syms if occ(s)[1] in exps]
    spot_file = OWN / "spot" / f"{fund}_{day}.json"
    if spot_file.exists():
        med = json.loads(spot_file.read_text())
    else:
        med = {}
        for cp in "CP":
            by = {}
            for s in near:
                if occ(s)[2] == cp:
                    by.setdefault(occ(s)[3], []).append(s)
            med[cp] = list(median_strike(c, by, day))
        spot_file.parent.mkdir(parents=True, exist_ok=True)
        spot_file.write_text(json.dumps(med))
    row = dict(fund=fund, day=day, listed=len(syms), expiry_1=exps[0], expiry_2=exps[1] if len(exps) > 1 else "",
               median_call=med["C"][0], median_put=med["P"][0], call_trades=med["C"][1], put_trades=med["P"][1])
    if med["C"][0] is None or med["P"][0] is None:
        return dict(row, proxy=None, strikes=0, selected=0)
    proxy = (med["C"][0] + med["P"][0]) / 2
    sel = sorted(s for s in near if abs(occ(s)[3] / proxy - 1) <= BAND)
    row.update(proxy=proxy, strikes=len({occ(s)[3] for s in sel}), selected=len(sel))
    (OWN / "select").mkdir(parents=True, exist_ok=True)
    (OWN / "select" / f"{fund}_{day}.txt").write_text("\n".join(sel))
    a, b = session_utc(day)
    asks = [(f"narrow|{fund}|{day}", sel, "raw_symbol", s, day, next_day(day)) for s in schemas]
    asks += [(f"narrow_sess|{fund}|{day}", sel, "raw_symbol", "cbbo-1m", a, b),
             (f"parent_sess|{fund}|{day}", [f"{fund}.OPT"], "parent", "cbbo-1m", a, b)]
    for tag, symbols, stype, schema, start, end in asks:
        if sel and (tag, OPRA, schema, start, end) not in done:
            q = quote(c, OPRA, symbols, stype, schema, start, end, tag)
            save(q)
            if schema == "cbbo-1m" and stype == "raw_symbol":
                row[("cost_day" if start == day else "cost_session")] = q.get("cost_usd")
    return row


def narrow(args) -> None:
    """Sample month, fund by fund and day by day (weekdays; a day with nothing listed or no trade is skipped)."""
    import csv
    import datetime as dt
    d, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    days = []
    while d < end:
        if d.weekday() < 5:
            days.append(str(d))
        d += dt.timedelta(days=1)
    c = client()
    done = done_keys()
    todo = [(f, day) for f in args.symbols for day in days]
    print(f"narrow: {len(todo)} fund-days", flush=True)
    rows = []
    with ThreadPoolExecutor(min(args.threads, MAX_THREADS)) as ex:
        for row in ex.map(lambda t: narrow_one(c, t[0], t[1], done, args.schemas if args.schemas != ["definition"] else NARROW_SCHEMAS), todo):
            if row is None:
                continue
            rows.append(row)
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    path = OUT / f"narrow_select_{args.tag or args.start[:7]}.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("fund", "day"), k))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("narrow: done,", len(rows), "rows ->", path.name, flush=True)


def cme(args) -> None:
    """Read-only look at the CME definition sample days of the option task (data/raw_opt/def_samples/, one day a year):
    every option family (exchange, product code) with the future it is written on. Two subsets are written apart:
    options on currency futures with neither side the dollar (cross rates), and options with a negative strike
    (options on a price difference: calendar spreads and inter-commodity spreads). No vendor call; writes only
    under results/d_dispersion/."""
    import pandas as pd
    src = ROOT / "data" / "raw_opt" / "def_samples"
    text_cols = ["instrument_class", "asset", "exchange", "group", "cfi", "currency", "unit_of_measure", "raw_symbol", "underlying"]
    rows = []
    for path in sorted(src.glob("*.dbn.zst")):
        day = path.name[:10]
        df = db.DBNStore.from_file(path).to_df().drop_duplicates("raw_symbol", keep="last")
        for col in text_cols:
            df[col] = df[col].astype(str)
        fut = df[df["instrument_class"] == "F"].set_index("instrument_id")
        opt = df[df["instrument_class"].isin(["C", "P"])].copy()
        for k in ("asset", "currency", "cfi", "unit_of_measure", "group"):
            opt["u_" + k] = opt["underlying_id"].map(fut[k])
        opt["exp_day"] = opt["expiration"].dt.strftime("%Y-%m-%d")
        g = opt.groupby(["exchange", "asset"]).agg(
            instruments=("raw_symbol", "size"), strikes=("strike_price", "nunique"), expiries=("exp_day", "nunique"),
            first_expiry=("exp_day", "min"), last_expiry=("exp_day", "max"), strike_min=("strike_price", "min"),
            strike_max=("strike_price", "max"), u_asset=("u_asset", "first"), u_unit=("u_unit_of_measure", "first"),
            u_currency=("u_currency", "first"), u_cfi=("u_cfi", "first"), group=("group", "first"), u_group=("u_group", "first"),
            underlyings=("underlying", lambda s: " ".join(sorted(set(s))[:4])), sample=("raw_symbol", "first")).reset_index()
        # strikes of the expiry with the most strikes: the count seen when one expiry is used
        per = opt.groupby(["exchange", "asset", "exp_day"])["strike_price"].nunique().groupby(level=[0, 1]).max()
        g["strikes_one_expiry"] = [int(per.get((e, a), 0)) for e, a in zip(g["exchange"], g["asset"])]
        g.insert(0, "day", day)
        rows.append(g)
        print(day, f"{len(opt):,} calls and puts, {len(g)} families", flush=True)
    t = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "cme_families.csv", index=False)

    def summary(x: pd.DataFrame) -> pd.DataFrame:
        return x.groupby(["exchange", "asset", "u_asset", "u_unit", "u_currency"]).agg(
            days=("day", lambda s: " ".join(d[2:4] for d in s)), n_days=("day", "size"), instruments_max=("instruments", "max"),
            strikes_max=("strikes", "max"), strikes_one_expiry_max=("strikes_one_expiry", "max"), expiries_max=("expiries", "max"),
            sample=("sample", "last")).reset_index()

    cross = summary(t[t["u_cfi"].fillna("").str.startswith("FFC") & (t["u_currency"] != "USD") & (t["u_unit"] != "USD")])
    cross.to_csv(OUT / "cme_cross.csv", index=False)
    neg = summary(t[t["strike_min"] < 0])
    neg.to_csv(OUT / "cme_negative_strike.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 2000, "display.max_colwidth", 60)
    print("\n== options on currency futures with neither side the dollar")
    print(cross.to_string(index=False))
    print(f"\n== {len(neg)} families with a negative strike -> cme_negative_strike.csv")


CME_GROUPS = {"EUR/JPY (6E x 6J)": ["RY", "1H", "2H", "3H", "4H", "5H"], "EUR/GBP (6E x 6B)": ["RP", "1E", "2E", "3E", "4E", "5E"],
              "AUD/JPY (6A x 6J)": ["AJY"], "EUR/AUD (6E x 6A)": ["EAD"], "EUR/CAD (6E x 6C)": ["ECD"],
              "wheat minus corn (ZW x ZC)": ["ZCW"], "soybean crush (ZS, meal, oil)": ["BCE"],
              "reference: EUR/USD monthly": ["EUU"], "reference: corn monthly": ["OZC"]}


def cmecount(args) -> None:
    """Is a CME family quoted in the session? Record counts of one day (metadata calls on GLBX.MDP3; nothing is
    delivered): top-of-book updates, trades and one-minute quote records between 08:30 and 13:20 Chicago, and the
    statistics records of the whole day. The families of a day are taken from cme_families.csv."""
    import csv
    import pandas as pd
    fam = pd.read_csv(OUT / "cme_families.csv")
    c = client()
    done = {}
    if QUOTES.exists():
        for line in QUOTES.read_text().splitlines():
            r = json.loads(line)
            if r["tag"].startswith("cme|") and "records" in r:
                done[(r["tag"], r["schema"], r["start"], r["end"])] = r
    rows = []
    for day in args.days:
        a, b = session_utc(day)
        for group, assets in CME_GROUPS.items():
            f = fam[(fam["day"] == day) & fam["asset"].isin(assets)]
            row = dict(day=day, group=group, families=" ".join(f["asset"]), instruments=int(f["instruments"].sum()),
                       expiries=int(f["expiries"].sum()), strikes_one_expiry=int(f["strikes_one_expiry"].max()) if len(f) else 0)
            if len(f):
                symbols = [f"{x}.OPT" for x in f["asset"]]
                for name, schema, start, end in (("updates_session", "mbp-1", a, b), ("trades_session", "trades", a, b),
                                                 ("minute_quotes_session", "bbo-1m", a, b), ("statistics_day", "statistics", day, next_day(day)),
                                                 ("trades_day", "trades", day, next_day(day))):
                    tag = f"cme|{group}|{day}"
                    q = done.get((tag, schema, start, end))
                    if q is None:
                        q = quote(c, "GLBX.MDP3", symbols, "parent", schema, start, end, tag)
                        save(q)
                    row[name] = q.get("records")
                    row["cost_usd"] = row.get("cost_usd", 0.0) + (q.get("cost_usd") or 0.0)
            rows.append(row)
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("day", "group"), k))
    with (OUT / "cme_counts.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cmemonths(args) -> None:
    """When were the CME families found by `cme` quoted or traded? Record counts only (GLBX.MDP3, by parent):
    trades by calendar year since 2010, trades and one-minute quote records by month since 2024-11. A parent that
    does not resolve in a span counts 0. Writes results/d_dispersion/cme_months.csv; rows already there are kept."""
    import csv
    spans = [(str(y), "trades", f"{y}-01-01" if y > 2010 else "2010-06-06", f"{y + 1}-01-01" if y < 2026 else "2026-11-01") for y in range(2010, 2027)]
    y, m = 2024, 11
    while (y, m) < (2026, 11):
        y2, m2 = (y, m + 1) if m < 12 else (y + 1, 1)
        for schema in ("trades", "bbo-1m"):
            spans.append((f"{y}-{m:02d}", schema, f"{y}-{m:02d}-01", f"{y2}-{m2:02d}-01"))
        y, m = y2, m2
    path = OUT / "cme_months.csv"
    have = set()
    if path.exists():
        with path.open() as f:
            have = {(r["group"], r["span"], r["schema"]) for r in csv.DictReader(f)}
    c = client()
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "span", "schema", "start", "end", "records"])
        if new:
            w.writeheader()
        for group, assets in CME_GROUPS.items():
            if group.startswith("reference"):
                continue
            for span, schema, start, end in spans:
                if (group, span, schema) in have:
                    continue
                try:
                    n = int(call(c.metadata.get_record_count, dataset="GLBX.MDP3", symbols=[f"{a}.OPT" for a in assets], stype_in="parent",
                                 schema=schema, start=start, end=end))
                except db.BentoClientError as exc:
                    n = 0 if "could be resolved" in str(exc) else -1
                w.writerow(dict(group=group, span=span, schema=schema, start=start, end=end, records=n))
                f.flush()
                print(group, span, schema, n, flush=True)


def tables(args) -> None:
    """The quotes of results/d_dispersion/quotes.jsonl as markdown tables (quotes_tables.md). No vendor call."""
    import pandas as pd
    rows = [json.loads(x) for x in QUOTES.read_text().splitlines()]
    q = pd.DataFrame(rows)
    q = q.drop_duplicates(["tag", "dataset", "schema", "start", "end"], keep="last")
    q["gb"] = q["bytes"] / 1e9
    L = []

    def cell(x) -> str:
        x = x[x["cost_usd"].notna()]
        if not len(x):
            return "refused"
        return f"${x['cost_usd'].sum():,.2f}; {x['gb'].sum():,.2f} GB; {x['records'].sum() / 1e6:,.1f} M"

    e = q[q["tag"].str.startswith("eq|")].copy()
    e["p"] = e["tag"].str[3:]
    L += ["### Equities, the twelve tickers in one request (dollars; GB uncompressed; million records)\n",
          "| dataset | schema | 2024-11..2026-10 | 2022-11..2024-10 (or from the dataset's first day) | first day..2022-10 |", "|---|---|---|---|---|"]
    for (d, s), g in e.groupby(["dataset", "schema"], sort=False):
        cells = []
        for p in ("p1", "p2", "p0"):
            x = g[g["p"] == p]
            cells.append("not there" if not len(x) else cell(x) + ("" if x["start"].iloc[0] in ("2024-11-01", "2022-11-01") else f" (from {x['start'].iloc[0]})"))
        L.append(f"| {d} | {s} | " + " | ".join(cells) + " |")
    L.append(f"\nLargest equity quote: ${e['cost_usd'].max():.6f}; quotes above zero: {int((e['cost_usd'] > 0).sum())} of {len(e)}.\n")

    d = q[q["tag"].str.startswith("def|")].copy()
    d[["k", "fund", "p"]] = d["tag"].str.split("|", expand=True)
    L += ["### Options `definition` by parent (OPRA.PILLAR)\n", "| fund | 2024-11..2026-10 | 2022-11..2024-10 | 2013-04..2022-10 |", "|---|---|---|---|"]
    for f in FUNDS + ["all twelve"]:
        L.append(f"| {f} | " + " | ".join(cell(d[(d["p"] == p) & ((d["fund"] == f) | (f == "all twelve"))]) for p in ("p1", "p2", "p0")) + " |")

    m = q[q["tag"].str.startswith("month|")].copy()
    m["fund"] = m["tag"].str[6:]
    L += ["\n### Options by parent, the sample month 2025-06 (all strikes, all expiries, all hours)\n",
          "| schema | " + " | ".join(SAMPLE) + " |", "|---|" + "---|" * len(SAMPLE)]
    for s, g in m.groupby("schema", sort=False):
        L.append(f"| {s} | " + " | ".join(cell(g[g["fund"] == f]) for f in SAMPLE) + " |")

    p = q[q["tag"].str.startswith("parent|")].copy()
    p[["k", "fund", "p"]] = p["tag"].str.split("|", expand=True)
    cols = [c for c in list(OPT_PERIODS) + ["2018-05..10"] if c in set(p["p"])]
    L += ["\n### Options `cbbo-1m` by parent, by period (direct quotes, nothing scaled)\n", "| fund | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for f in FUNDS + ["all twelve"]:
        L.append(f"| {f} | " + " | ".join(cell(p[(p["p"] == c) & ((p["fund"] == f) | (f == "all twelve"))]) for c in cols) + " |")

    n = q[q["tag"].str.match(r"^(narrow|narrow_sess|parent_sess)\|")].copy()
    if len(n):
        n[["k", "fund", "day"]] = n["tag"].str.split("|", expand=True)
        n["month"] = n["day"].str[:7]
        n["what"] = n["k"] + " " + n["schema"]
        for month, nm in n.groupby("month"):
            funds = [f for f in FUNDS if f in set(nm["fund"])]
            L += [f"\n### Narrowed requests, {month}: sum over the days of the month (one request per fund and day)\n",
                  "| request | " + " | ".join(funds) + " |", "|---|" + "---|" * len(funds)]
            L.append("| days quoted; symbols per day (mean) | " + " | ".join(
                f"{nm[(nm['fund'] == f) & (nm['what'] == 'narrow cbbo-1m')]['day'].nunique()}; "
                f"{nm[(nm['fund'] == f) & (nm['what'] == 'narrow cbbo-1m')]['n_symbols'].mean():.0f}" for f in funds) + " |")
            for what in ["parent_sess cbbo-1m", "narrow cbbo-1m", "narrow_sess cbbo-1m", "narrow tcbbo", "narrow trades", "narrow ohlcv-1m", "narrow cbbo-1s"]:
                g = nm[nm["what"] == what]
                if len(g):
                    L.append(f"| {what} | " + " | ".join(cell(g[g["fund"] == f]) for f in funds) + " |")
            g = nm[nm["what"] == "narrow_sess cbbo-1m"]
            L.append("| narrow_sess cbbo-1m, dollars per day | " + " | ".join(f"${g[g['fund'] == f]['cost_usd'].mean():.5f}" for f in funds) + " |")
            L.append("| narrow_sess cbbo-1m, records per symbol and day | " + " | ".join(
                f"{(g[g['fund'] == f]['records'] / g[g['fund'] == f]['n_symbols']).mean():.0f}" for f in funds) + " |")
    (OUT / "quotes_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    bad = q[q["cost_usd"].isna()]
    print(f"\n{len(q)} quotes, asked {q['asked'].min()} to {q['asked'].max()}; refused or failed: {len(bad)}")
    for _, r in bad.iterrows():
        print("   ", r["tag"], r["dataset"], r["schema"], r["start"], r["end"], str(r.get("error"))[:120].replace("\n", " "))


FIRST_OPTION_DAY = {"XLRE": "2015-10-22", "XLC": "2018-06-22"}   # first day with listed options (symbol resolution)
SPANS = {"I: 2024-11..2026-10": ("2024-11-01", "2026-11-01"),
         "II-a: 2013-04..2026-10 (all the option data)": ("2013-04-01", "2026-11-01"),
         "II-b: 2018-05..2026-10 (option and equity data both exist)": ("2018-05-01", "2026-11-01")}


def totals(args) -> None:
    """Totals of the routes for the spans of the task (totals.md). The narrowed route is scaled: dollars and bytes
    per fund and day of the sample month 2025-06 (SPY, XLK, XLE, XLU as quoted; the other eight sector funds at the
    mean of XLK, XLE, XLU) times 252 trading days a year over the days on which the fund has listed options.
    The by-parent route and the definitions are sums of direct quotes. No vendor call."""
    import datetime as dt
    import pandas as pd
    q = pd.DataFrame([json.loads(x) for x in QUOTES.read_text().splitlines()])
    q = q.drop_duplicates(["tag", "dataset", "schema", "start", "end"], keep="last")
    q = q[q["cost_usd"].notna()].copy()
    parts = q["tag"].str.split("|", expand=True)
    q["k"], q["fund"], q["third"] = parts[0], parts[1], parts[2]
    L = []
    n = q[q["k"].isin(["narrow", "narrow_sess"]) & (q["schema"] == "cbbo-1m")].copy()
    n["month"] = n["third"].str[:7]
    per = n.groupby(["month", "k", "fund"]).agg(days=("third", "nunique"), usd=("cost_usd", "mean"), gb=("bytes", lambda s: s.mean() / 1e9),
                                                symbols=("n_symbols", "mean"), records=("records", "mean")).reset_index()
    L += ["### Narrowed `cbbo-1m`, mean per fund and day (nearest two expiries, strikes within 3% of the price proxy)\n",
          "| sample | window | fund | days | symbols | dollars per day | MB per day | records per day |", "|---|---|---|---|---|---|---|---|"]
    for _, r in per.iterrows():
        L.append(f"| {r['month']} | {'08:30-13:20 Chicago' if r['k'] == 'narrow_sess' else 'whole day'} | {r['fund']} | {r['days']} | {r['symbols']:.0f} | "
                 f"${r['usd']:.5f} | {r['gb'] * 1e3:.2f} | {r['records']:,.0f} |")
    base = per[per["month"] == "2025-06"].set_index(["k", "fund"])

    def years(a: str, b: str) -> float:
        return max((dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days, 0) / 365.25

    L += ["\n### Totals by span (dollars; GB uncompressed)\n",
          "| span | equities, any schema | options narrowed, session window | options narrowed, whole day | options by parent `cbbo-1m` (upper bound) | options `definition` by parent |",
          "|---|---|---|---|---|---|"]
    p = q[q["k"] == "parent"]
    d = q[q["k"] == "def"]
    for name, (a, b) in SPANS.items():
        cells = []
        for k in ("narrow_sess", "narrow"):
            usd = gb = fund_days = 0.0
            sect = base.loc[k].loc[["XLK", "XLE", "XLU"], ["usd", "gb"]]
            for f in FUNDS:
                days = 252 * years(max(a, FIRST_OPTION_DAY.get(f, a)), b)
                r = base.loc[(k, f)] if (k, f) in base.index else sect.mean()
                usd, gb, fund_days = usd + days * r["usd"], gb + days * r["gb"], fund_days + days
            cells.append(f"${usd:,.2f}; {gb:,.1f} GB ({fund_days:,.0f} fund-days)")
        if name.startswith("I:"):
            pp, dd = p[p["third"] == "2024-26"], d[d["third"] == "p1"]
        elif name.startswith("II-a"):
            pp, dd = p[p["third"].isin(list(OPT_PERIODS))], d
        else:
            pp, dd = p[p["third"].isin(["2024-26", "2022-24", "2020-22", "2018-20", "2018-05..10"])], None
        cells.append(f"${pp['cost_usd'].sum():,.2f}; {pp['bytes'].sum() / 1e9:,.0f} GB")
        cells.append(f"${dd['cost_usd'].sum():,.2f}; {dd['bytes'].sum() / 1e9:,.1f} GB" if dd is not None else "not quoted for this span")
        L.append(f"| {name} | $0.00 | " + " | ".join(cells) + " |")
    (OUT / "totals.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--dataset", default="OPRA.PILLAR")
    ap.add_argument("--datasets", nargs="+", default=["OPRA.PILLAR"])
    ap.add_argument("--symbols", nargs="+")
    ap.add_argument("--stype", default="parent")
    ap.add_argument("--stype-out", default="instrument_id")
    ap.add_argument("--schemas", nargs="+", default=["definition"])
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--tag", default="")
    ap.add_argument("--spec")
    ap.add_argument("--threads", type=int, default=MAX_THREADS)
    ap.add_argument("--show", type=int, default=5)
    ap.add_argument("--days", nargs="+", default=["2025-06-11"])
    args = ap.parse_args()
    COMMANDS[args.command](args)


COMMANDS = {"datasets": datasets, "prices": prices, "cost": cost, "grid": grid, "resolve": resolve, "mkgrid": mkgrid, "narrow": narrow, "cme": cme, "cmecount": cmecount, "cmemonths": cmemonths, "tables": tables, "totals": totals}

if __name__ == "__main__":
    main()
