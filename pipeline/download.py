"""Download CME Globex futures data from Databento.

Front-month contracts are taken by volume roll (`ROOT.v.0`).

    python -m pipeline.download bars                       # ohlcv-1m, one streaming request per root
    python -m pipeline.download batch --schemas trades bbo-1s   # tick data through batch jobs

Bars go to data/raw/GLBX.MDP3/ohlcv-1m/<root>.dbn.zst. Batch jobs are split by symbol and month,
recorded in data/raw/batch_jobs.json and downloaded to data/raw/GLBX.MDP3/<schema>/<job id>/.
Both commands skip what is already there, so they can be re-run.

    python -m pipeline.download cost --size --schemas ohlcv-1m trades bbo-1s --start 2020-11-01 --end 2022-11-01
    python -m pipeline.download jobs --since 2026-11-29         # the account's batch jobs with their requests
    python -m pipeline.download batch ... --max-cost 0          # refuse anything quoted above $0.00

`cost` prints the quote of each schema (with --size also the uncompressed size and the record count); nothing is
requested. A submission can time out at the gateway although the server accepted the job: look with `jobs`, then
register the job with `batch --schemas <one> ... --adopt <job id> --no-wait` instead of submitting it twice.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import databento as db

DATASET = "GLBX.MDP3"
ROOTS = {
    "crypto": ["BTC", "ETH"],
    "fx": ["6E", "6J", "6B", "6A", "6C"],
    "energy": ["CL", "NG"],
    "metals": ["GC", "SI", "HG"],
    "grains": ["ZC", "ZS", "ZW"],
    "equity": ["ES", "NQ", "RTY"],
}
ALL_ROOTS = [r for group in ROOTS.values() for r in group]
KEY_FILE = Path(os.environ.get("DATABENTO_KEY_FILE", "~/secrets/databento.pem")).expanduser()
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
MAX_COST_USD = 1.0  # the subscription covers this dataset; refuse anything that would be billed


def symbols(roots: list[str], rank: int = 0) -> list[str]:
    """Continuous symbols ranked by the previous day's volume: rank 0 is the most traded contract."""
    return [f"{r}.v.{rank}" for r in roots]


def jobs_file(rank: int) -> Path:
    return RAW / ("batch_jobs.json" if rank == 0 else f"batch_jobs_v{rank}.json")


def bars(client: db.Historical, args) -> None:
    out_dir = RAW / DATASET / "ohlcv-1m"
    out_dir.mkdir(parents=True, exist_ok=True)
    for root in args.roots:
        out = out_dir / (f"{root}.dbn.zst" if args.rank == 0 else f"{root}.v{args.rank}.dbn.zst")
        if out.exists():
            continue
        tmp = out.with_suffix(".part")
        tmp.unlink(missing_ok=True)
        t0 = time.time()
        client.timeseries.get_range(
            dataset=DATASET, symbols=symbols([root], args.rank), stype_in="continuous", schema="ohlcv-1m",
            start=args.start, end=args.end, path=tmp,
        )
        tmp.rename(out)
        print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f} s", flush=True)


def batch(client: db.Historical, args) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    JOBS_FILE = jobs_file(args.rank)
    jobs = json.loads(JOBS_FILE.read_text()) if JOBS_FILE.exists() else {}
    for schema in args.schemas:
        key = f"{schema}|{args.start}|{args.end}|{','.join(args.roots)}"
        if key in jobs:
            continue
        query = dict(dataset=DATASET, symbols=symbols(args.roots, args.rank), stype_in="continuous", schema=schema,
                     start=args.start, end=args.end)
        cost = client.metadata.get_cost(**query)
        if cost > args.max_cost:
            raise SystemExit(f"{schema}: would cost ${cost:.2f}, not submitting")
        if args.adopt:
            # a job that the server accepted although the submission call failed (gateway timeout): register it
            # instead of submitting the same request twice. The job must match the request.
            j = job_details(client, args.adopt)
            sym = j.get("symbols") or []
            sym = sym.split(",") if isinstance(sym, str) else list(sym)
            same = (j.get("dataset") == DATASET and j.get("schema") == schema and sorted(sym) == sorted(query["symbols"])
                    and str(j.get("start"))[:10] == args.start and str(j.get("end"))[:10] == args.end
                    and j.get("stype_in") == "continuous" and j.get("split_duration") == "month" and j.get("split_symbols") is True
                    and j.get("encoding") == "dbn" and j.get("compression") == "zstd" and j.get("state") in ("queued", "processing", "done"))
            if not same:
                raise SystemExit(f"job {args.adopt} does not match the request for {schema}: {job_text(j)}")
            jobs[key] = {"id": j["id"], "schema": schema}
            JOBS_FILE.write_text(json.dumps(jobs, indent=1))
            print(f"adopted {schema}: job {j['id']} (cost ${cost:.2f}; job cost ${float(j.get('cost_usd') or 0):.2f})", flush=True)
            continue
        job = client.batch.submit_job(**query, encoding="dbn", compression="zstd", split_symbols=True,
                                      split_duration="month", delivery="download")
        jobs[key] = {"id": job["id"], "schema": schema}
        JOBS_FILE.write_text(json.dumps(jobs, indent=1))
        print(f"submitted {schema}: job {job['id']} (cost ${cost:.2f})", flush=True)

    if args.no_wait:
        return
    pending = {v["id"]: v["schema"] for v in jobs.values() if v["schema"] in args.schemas and not v.get("downloaded")}
    while pending:
        try:
            states = {j["id"]: j for j in client.batch.list_jobs(states="queued,processing,done,expired")}
        except db.BentoServerError as exc:   # a gateway timeout of the listing: ask again
            print(f"listing failed ({str(exc)[:60]}), retrying", flush=True)
            time.sleep(60)
            continue
        for job_id, schema in list(pending.items()):
            info = states.get(job_id)
            state = info["state"] if info else "unknown"
            if state == "done":
                t0 = time.time()
                try:
                    files = client.batch.download(job_id, output_dir=RAW / DATASET / schema)
                except db.BentoServerError as exc:   # the files already written are kept; the next round continues
                    print(f"{schema}: download of {job_id} interrupted ({str(exc)[:60]}), retrying", flush=True)
                    continue
                size = sum(f.stat().st_size for f in files) / 1e9
                for v in jobs.values():
                    if v["id"] == job_id:
                        v["downloaded"] = True
                JOBS_FILE.write_text(json.dumps(jobs, indent=1))
                print(f"downloaded {schema}: {len(files)} files, {size:.1f} GB in {time.time() - t0:.0f} s", flush=True)
                del pending[job_id]
            elif state in ("expired", "unknown"):
                raise SystemExit(f"job {job_id} ({schema}) is {state}")
            else:
                print(f"{schema}: job {job_id} is {state}", flush=True)
        if pending:
            time.sleep(60)


def cost(client: db.Historical, args) -> None:
    """Print what each schema would be billed for the date range; nothing is requested."""
    for schema in args.schemas:
        c = client.metadata.get_cost(dataset=DATASET, symbols=symbols(args.roots, args.rank), stype_in="continuous", schema=schema,
                                     start=args.start, end=args.end)
        print(f"{schema} {args.start}..{args.end} rank {args.rank}: ${c:.2f}", flush=True)
        if args.size:  # uncompressed size and number of records of the same query (metadata only, nothing is requested)
            q = dict(dataset=DATASET, symbols=symbols(args.roots, args.rank), stype_in="continuous", schema=schema,
                     start=args.start, end=args.end)
            print(f"    {client.metadata.get_billable_size(**q) / 1e9:.2f} GB uncompressed, "
                  f"{client.metadata.get_record_count(**q):,} records", flush=True)


def job_details(client: db.Historical, job_id: str) -> dict:
    """The full record of a batch job (the listing gives only id, state and time), with the request fields at the top level."""
    j = client.batch.get_job_details(job_id)
    return {**j, **j["query"]} if isinstance(j.get("query"), dict) else j


def job_text(j: dict) -> str:
    sym = j.get("symbols") or []
    sym = sym.split(",") if isinstance(sym, str) else list(sym)
    return (f"{j.get('id')} {str(j.get('state')):10s} {str(j.get('schema')):9s} {str(j.get('start'))[:10]}..{str(j.get('end'))[:10]} "
            f"{len(sym):3d} symbols {' '.join(sym[:2])} .. {sym[-1] if sym else ''}  {j.get('stype_in')} {j.get('encoding')} {j.get('compression')} "
            f"split {j.get('split_duration')}/{j.get('split_symbols')}  received {str(j.get('ts_received'))[:19]}  "
            f"cost ${float(j.get('cost_usd') or 0):.2f}  {(j.get('package_size') or 0) / 1e9:.2f} GB packaged, "
            f"{(j.get('billed_size') or 0) / 1e9:.2f} GB uncompressed, {j.get('record_count')} records")


def list_jobs(client: db.Historical, args) -> None:
    """Print the batch jobs of the account submitted since --since (nothing is requested or changed)."""
    jobs = client.batch.list_jobs(states="queued,processing,done,expired", since=args.since)
    for k, job in enumerate(jobs):
        j = job_details(client, job["id"])
        if args.keys and k == 0:
            print("fields:", " ".join(sorted(j)), flush=True)
        print(job_text(j), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["bars", "batch", "cost", "jobs"])
    ap.add_argument("--schemas", nargs="+", default=["trades", "bbo-1s"])
    ap.add_argument("--roots", nargs="+", default=ALL_ROOTS)
    ap.add_argument("--start", default="2024-11-01")
    ap.add_argument("--end", default="2026-11-01")
    ap.add_argument("--rank", type=int, default=0, help="volume rank of the contract (0 = most traded the day before)")
    ap.add_argument("--max-cost", type=float, default=MAX_COST_USD, help="batch: refuse a schema quoted above this many dollars")
    ap.add_argument("--size", action="store_true", help="cost: also print the uncompressed size and the record count")
    ap.add_argument("--since", default=None, help="jobs: only jobs received since this date (YYYY-MM-DD)")
    ap.add_argument("--no-wait", action="store_true", help="batch: submit (or adopt) and return without waiting for the files")
    ap.add_argument("--keys", action="store_true", help="jobs: also print the field names of a job record")
    ap.add_argument("--adopt", default=None, help="batch, one schema: register this existing job id instead of submitting")
    args = ap.parse_args()
    if args.adopt and (args.command != "batch" or len(args.schemas) != 1):
        raise SystemExit("--adopt needs the batch command with exactly one schema")
    client = db.Historical(KEY_FILE.read_text().strip())
    {"bars": bars, "batch": batch, "cost": cost, "jobs": list_jobs}[args.command](client, args)


if __name__ == "__main__":
    main()
