"""Download CME Globex futures data from Databento: the copy used for the wide universe (idea 3).

A copy of pipeline/download.py in which only the output root (data/raw_wide/) and the job registry
(data/raw_wide/batch_jobs_wide.json, batch_jobs_wide_v<rank>.json) differ, so that it never writes into data/raw
or its registry, which another download uses at the same time.

Front-month contracts are taken by volume roll (`ROOT.v.0`).

    python -m pipeline.download_wide bars                       # ohlcv-1m, one streaming request per root
    python -m pipeline.download_wide batch --schemas trades bbo-1s   # tick data through batch jobs

Bars go to data/raw_wide/GLBX.MDP3/ohlcv-1m/<root>.dbn.zst. Batch jobs are split by symbol and month,
recorded in data/raw_wide/batch_jobs_wide.json and downloaded to data/raw_wide/GLBX.MDP3/<schema>/<job id>/.
Both commands skip what is already there, so they can be re-run.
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
RAW = Path(__file__).resolve().parents[1] / "data" / "raw_wide"  # the wide universe (idea 3); never data/raw
MAX_COST_USD = 1.0  # the subscription covers this dataset; refuse anything that would be billed


def symbols(roots: list[str], rank: int = 0) -> list[str]:
    """Continuous symbols ranked by the previous day's volume: rank 0 is the most traded contract."""
    return [f"{r}.v.{rank}" for r in roots]


def jobs_file(rank: int) -> Path:
    return RAW / ("batch_jobs_wide.json" if rank == 0 else f"batch_jobs_wide_v{rank}.json")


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
        if cost > MAX_COST_USD:
            raise SystemExit(f"{schema}: would cost ${cost:.2f}, not submitting")
        job = client.batch.submit_job(**query, encoding="dbn", compression="zstd", split_symbols=True,
                                      split_duration="month", delivery="download")
        jobs[key] = {"id": job["id"], "schema": schema}
        JOBS_FILE.write_text(json.dumps(jobs, indent=1))
        print(f"submitted {schema}: job {job['id']} (cost ${cost:.2f})", flush=True)

    pending = {v["id"]: v["schema"] for v in jobs.values() if v["schema"] in args.schemas and not v.get("downloaded")}
    while pending:
        states = {j["id"]: j for j in client.batch.list_jobs(states="queued,processing,done,expired")}
        for job_id, schema in list(pending.items()):
            info = states.get(job_id)
            state = info["state"] if info else "unknown"
            if state == "done":
                t0 = time.time()
                files = client.batch.download(job_id, output_dir=RAW / DATASET / schema)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["bars", "batch", "cost"])
    ap.add_argument("--schemas", nargs="+", default=["trades", "bbo-1s"])
    ap.add_argument("--roots", nargs="+", default=ALL_ROOTS)
    ap.add_argument("--start", default="2024-11-01")
    ap.add_argument("--end", default="2026-11-01")
    ap.add_argument("--rank", type=int, default=0, help="volume rank of the contract (0 = most traded the day before)")
    args = ap.parse_args()
    client = db.Historical(KEY_FILE.read_text().strip())
    {"bars": bars, "batch": batch, "cost": cost}[args.command](client, args)


if __name__ == "__main__":
    main()
