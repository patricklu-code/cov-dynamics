"""o_quote: metadata and cost quotes for the option data of amendment A20. No data is requested by this file.

Only the vendor's metadata and symbology endpoints are called (dataset facts, cost, uncompressed size, record count,
symbol resolution): all free, none delivers market data. There is no timeseries or batch call in this module.
The key is read the way pipeline/download.py reads it (`KEY_FILE.read_text().strip()` straight into the client) and
is never printed or stored.

    py -m experiments.o_quote info
    py -m experiments.o_quote cost --symbols ES.OPT EW.OPT --stype parent --schemas definition bbo-1m \
        --start 2025-06-02 --end 2025-06-03 --tag es_day
    py -m experiments.o_quote grid --spec results/o_options/grid_x.json [--threads 3]
    py -m experiments.o_quote resolve --symbols ES.OPT --stype parent --start 2025-06-02 --end 2025-06-03 --tag es

`cost` and `grid` append one JSON line per quote to results/o_options/quotes.jsonl (tag, request, cost in dollars,
uncompressed bytes, records, or the server's refusal). `grid` skips the tags that are already there. `resolve` writes
the mapping to data/raw_opt/sym/<tag>.json and prints counts only.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import databento as db

from pipeline import download as dl

DATASET = dl.DATASET
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "o_options"
OWN = ROOT / "data" / "raw_opt"
QUOTES = OUT / "quotes.jsonl"


def client() -> db.Historical:
    return db.Historical(dl.KEY_FILE.read_text().strip())


def quote(c: db.Historical, symbols, stype: str, schema: str, start: str, end: str, tag: str = "", tries: int = 3) -> dict:
    """Cost, uncompressed size and record count of one request. Nothing is requested."""
    q = dict(dataset=DATASET, symbols=symbols, stype_in=stype, schema=schema, start=start, end=end)
    row = dict(tag=tag, schema=schema, stype=stype, start=start, end=end, n_symbols=len(symbols) if not isinstance(symbols, str) else 1,
               symbols=(list(symbols)[:40] if not isinstance(symbols, str) else symbols), asked=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    for k in range(tries):
        try:
            row["cost_usd"] = float(c.metadata.get_cost(**q))
            row["bytes"] = int(c.metadata.get_billable_size(**q))
            row["records"] = int(c.metadata.get_record_count(**q))
            row.pop("error", None)
            break
        except db.BentoClientError as exc:      # a refusal (4xx): not retried
            row["error"] = str(exc)[:300]
            break
        except Exception as exc:                # gateway timeout and the like
            row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(5 * (k + 1))
    return row


def text(row: dict) -> str:
    head = f"{row['tag']:34s} {row['schema']:10s} {row['start']}..{row['end']} {row['n_symbols']:4d} sym"
    if "error" in row and "cost_usd" not in row:
        return f"{head}  REFUSED {row['error'][:160]}"
    return f"{head}  ${row['cost_usd']:.2f}  {row['bytes'] / 1e9:.3f} GB  {row['records']:,} records"


def save(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with QUOTES.open("a") as f:
        f.write(json.dumps(row) + "\n")


def info(args) -> None:
    c = client()
    print("schemas:", " ".join(sorted(c.metadata.list_schemas(DATASET))))
    r = c.metadata.get_dataset_range(DATASET)
    print("range:", r.get("start"), "..", r.get("end"))
    for k, v in sorted((r.get("schema") or {}).items()):
        print(f"  {k:12s} {v.get('start')} .. {v.get('end')}")
    try:
        for p in c.metadata.list_unit_prices(DATASET):
            print("unit prices:", json.dumps(p))
    except Exception as exc:
        print("unit prices: not available:", str(exc)[:120])


def cost(args) -> None:
    c = client()
    for schema in args.schemas:
        row = quote(c, args.symbols, args.stype, schema, args.start, args.end, args.tag)
        save(row)
        print(text(row), flush=True)


def grid(args) -> None:
    spec = json.loads(Path(args.spec).read_text())
    done = set()
    if QUOTES.exists():
        for line in QUOTES.read_text().splitlines():
            r = json.loads(line)
            if "cost_usd" in r or ("error" in r and "Timeout" not in r["error"] and "5" != r["error"][:1]):
                done.add((r["tag"], r["schema"], r["start"], r["end"]))
    todo = [s for s in spec if (s["tag"], s["schema"], s["start"], s["end"]) not in done]
    print(f"grid: {len(spec)} requests, {len(todo)} to ask", flush=True)
    c = client()

    def one(s):
        row = quote(c, s["symbols"], s["stype"], s["schema"], s["start"], s["end"], s["tag"])
        return row

    with ThreadPoolExecutor(min(args.threads, 3)) as ex:
        for row in ex.map(one, todo):
            save(row)
            print(text(row), flush=True)


def resolve(args) -> None:
    c = client()
    r = c.symbology.resolve(dataset=DATASET, symbols=args.symbols, stype_in=args.stype, stype_out=args.stype_out,
                            start_date=args.start, end_date=args.end)
    (OWN / "sym").mkdir(parents=True, exist_ok=True)
    (OWN / "sym" / f"{args.tag}.json").write_text(json.dumps(r))
    res = r.get("result", {})
    print(f"resolve {args.tag}: {len(res)} symbols resolved, partial {len(r.get('partial', []))}, not found {r.get('not_found', [])[:20]}")
    for k in list(res)[: args.show]:
        print("  ", k, res[k][:2])


SPANS = {"p1": ("2024-11-01", "2026-11-01"), "p2": ("2022-11-01", "2024-11-01"), "p3": ("2020-11-01", "2022-11-01"),
         "p4": ("2018-11-01", "2020-11-01"), "p5": ("2016-11-01", "2018-11-01"), "p6": ("2014-11-01", "2016-11-01"),
         "p7": ("2012-11-01", "2014-11-01"), "p8": ("2010-06-06", "2012-11-01")}


def count(args) -> None:
    """Definition records of every candidate parent in every span (record count only; an unknown parent is refused
    by the server and counted 0). Writes results/o_options/family_spans.csv; rows already there are kept."""
    import csv
    cand = json.loads((OUT / "parents_candidates.json").read_text())
    path = OUT / "family_spans.csv"
    have = {}
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                have[(r["root"], r["asset"], r["span"])] = r
    todo = [(root, a, s) for root, v in cand.items() for a in v["candidates"] for s in SPANS if (root, a, s) not in have]
    print(f"count: {len(todo)} calls to make", flush=True)
    c = client()

    def one(t):
        root, a, s = t
        for k in range(4):
            try:
                n = int(c.metadata.get_record_count(dataset=DATASET, symbols=[f"{a}.OPT"], stype_in="parent", schema="definition",
                                                    start=SPANS[s][0], end=SPANS[s][1]))
                return dict(root=root, asset=a, span=s, records=n)
            except db.BentoClientError as exc:
                if "429" in str(exc)[:4]:
                    time.sleep(2 * (k + 1))
                    continue
                return dict(root=root, asset=a, span=s, records=0 if "could be resolved" in str(exc) else -1)
            except Exception:
                time.sleep(3 * (k + 1))
        return dict(root=root, asset=a, span=s, records=-1)

    new = not path.exists()
    with path.open("a", newline="") as f, ThreadPoolExecutor(min(args.threads, 3)) as ex:
        w = csv.DictWriter(f, fieldnames=["root", "asset", "span", "records"])
        if new:
            w.writeheader()
        for k, row in enumerate(ex.map(one, todo)):
            w.writerow(row)
            if k % 200 == 0:
                f.flush()
                print(k, row, flush=True)
    print("count: done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["info", "cost", "grid", "resolve", "count"])
    ap.add_argument("--symbols", nargs="+")
    ap.add_argument("--stype", default="parent")
    ap.add_argument("--stype-out", default="instrument_id")
    ap.add_argument("--schemas", nargs="+", default=["definition"])
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--tag", default="")
    ap.add_argument("--spec")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--show", type=int, default=5)
    args = ap.parse_args()
    {"info": info, "cost": cost, "grid": grid, "resolve": resolve, "count": count}[args.command](args)


if __name__ == "__main__":
    main()
