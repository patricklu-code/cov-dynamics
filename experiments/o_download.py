"""o_download: downloads for the option study (A20), only when the identical request is quoted at no charge.

Folder and registry: everything is written under data/raw_opt/ (registry data/raw_opt/jobs.json); the other
registries and raw folders are never opened. The frozen pipeline/download.py is not edited; it is imported only for
its dataset name and key path. The key is read as that file reads it (`KEY_FILE.read_text().strip()` straight into
the vendor client) and never printed.

The guard (the equivalent of `--max-cost 0`, not optional): before a streaming request or a batch submission the
same query is priced with `metadata.get_cost`; unless the answer is 0.0 the process stops with the amount and
nothing is requested. A second guard, on disk: the space available (what `df` shows) minus the expected
size on disk must stay above 30 GB. For a request the expected size is the uncompressed size / 8 (measured: the
definition files compress 15 to 18 times, the one-minute quotes about 4 times; streams of quotes are small); for the
download of a finished batch job it is the job's actual package size, and `fetch --floor <GB>` raises the 30 GB.

    py -m experiments.o_download stream --symbols ALL_SYMBOLS --stype raw_symbol --schema definition \
        --start 2025-06-11 --end 2025-06-12 --out def_samples/2025-06-11.dbn.zst
    py -m experiments.o_download batch --symbols ES.OPT EW.OPT --stype parent --schema definition \
        --start 2024-11-01 --end 2026-11-01 --tag def_ES_p1 [--split month] [--split-symbols]
    py -m experiments.o_download batch --symbols-file data/raw_opt/narrow/ES_2025-06.txt --stype raw_symbol ...
    py -m experiments.o_download fetch [--wait]      # download the finished jobs of the own registry
    py -m experiments.o_download jobs                # the own registry with the server's state
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import databento as db

from pipeline import download as dl

DATASET = dl.DATASET
OWN = Path(__file__).resolve().parents[1] / "data" / "raw_opt"
REG = OWN / "jobs.json"
KEEP_FREE_GB = 30.0


def client() -> db.Historical:
    return db.Historical(dl.KEY_FILE.read_text().strip())


def registry() -> dict:
    return json.loads(REG.read_text()) if REG.exists() else {}


def write_registry(reg: dict) -> None:
    OWN.mkdir(parents=True, exist_ok=True)
    tmp = REG.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=1))
    tmp.rename(REG)


def guard(c: db.Historical, q: dict) -> tuple[float, int]:
    """Price the identical query; stop unless the quote is exactly zero and the disk allows it."""
    cost = float(c.metadata.get_cost(**q))
    if cost != 0.0:
        raise SystemExit(f"o_download: quote ${cost:.2f} is not $0.00: nothing requested ({q['schema']} {q['start']}..{q['end']})")
    size = int(c.metadata.get_billable_size(**q))
    free = available()
    if (free - size / 8) / 1e9 < KEEP_FREE_GB:
        raise SystemExit(f"o_download: {size / 1e9:.1f} GB uncompressed would leave less than {KEEP_FREE_GB:.0f} GB free ({free / 1e9:.0f} GB now)")
    return cost, size


def available() -> int:
    """Bytes available on the data disk (the `Avail` column of df)."""
    st = os.statvfs(OWN if OWN.exists() else OWN.parent)
    return st.f_bavail * st.f_frsize


def symbols_of(args) -> list[str]:
    if args.symbols_file:
        return [s for s in Path(args.symbols_file).read_text().split() if s]
    return list(args.symbols)


def stream(args) -> None:
    out = OWN / args.out
    if out.exists():
        print(f"{out} exists: skipped")
        return
    c = client()
    sym = symbols_of(args)
    q = dict(dataset=DATASET, symbols=sym, stype_in=args.stype, schema=args.schema, start=args.start, end=args.end)
    cost, size = guard(c, q)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.unlink(missing_ok=True)
    t0 = time.time()
    c.timeseries.get_range(**q, path=tmp)
    tmp.rename(out)
    reg = registry()
    reg[f"stream|{args.out}"] = dict(kind="stream", file=str(out.relative_to(OWN)), schema=args.schema, stype=args.stype, start=args.start,
                                     end=args.end, n_symbols=len(sym), symbols=sym[:20], quote_usd=cost, uncompressed=size,
                                     bytes=out.stat().st_size, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_registry(reg)
    print(f"{args.out}: quote ${cost:.2f}, {size / 1e9:.3f} GB uncompressed, {out.stat().st_size / 1e6:.1f} MB on disk in {time.time() - t0:.0f} s", flush=True)


def batch(args) -> None:
    reg = registry()
    key = f"batch|{args.tag}"
    if key in reg:
        print(f"{args.tag}: already submitted as {reg[key]['id']}")
        return
    c = client()
    sym = symbols_of(args)
    q = dict(dataset=DATASET, symbols=sym, stype_in=args.stype, schema=args.schema, start=args.start, end=args.end)
    cost, size = guard(c, q)
    job = c.batch.submit_job(**q, encoding="dbn", compression="zstd", split_symbols=args.split_symbols,
                             split_duration=args.split, delivery="download")
    reg[key] = dict(kind="batch", id=job["id"], tag=args.tag, schema=args.schema, stype=args.stype, start=args.start, end=args.end,
                    n_symbols=len(sym), symbols=sym[:20], quote_usd=cost, uncompressed=size,
                    at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_registry(reg)
    print(f"submitted {args.tag}: job {job['id']} (quote ${cost:.2f}, {size / 1e9:.2f} GB uncompressed)", flush=True)


def fetch(args) -> None:
    c = client()
    while True:
        reg = registry()
        pending = {k: v for k, v in reg.items() if v["kind"] == "batch" and not v.get("downloaded")}
        if not pending:
            print("fetch: nothing pending")
            return
        try:
            states = {j["id"]: j for j in c.batch.list_jobs(states="queued,processing,done,expired")}
        except db.BentoServerError as exc:
            print(f"listing failed ({str(exc)[:60]})", flush=True)
            states = None
        if states is not None:
            for k, v in pending.items():
                st = (states.get(v["id"]) or {}).get("state", "unknown")
                if st == "done":
                    pack = int(c.batch.get_job_details(v["id"]).get("package_size") or 0)
                    if (available() - pack) / 1e9 < args.floor:
                        print(f"{v['tag']} ({v['id']}): done, {pack / 1e9:.1f} GB, NOT downloaded: it would leave less than "
                              f"{args.floor:.0f} GB ({available() / 1e9:.0f} GB available)", flush=True)
                        continue
                    t0 = time.time()
                    try:
                        files = c.batch.download(v["id"], output_dir=OWN / DATASET / v["schema"])
                    except db.BentoServerError as exc:
                        print(f"{v['tag']}: download interrupted ({str(exc)[:60]})", flush=True)
                        continue
                    reg = registry()
                    reg[k]["downloaded"] = True
                    reg[k]["bytes"] = sum(f.stat().st_size for f in files)
                    reg[k]["files"] = len(files)
                    write_registry(reg)
                    print(f"downloaded {v['tag']} ({v['id']}): {len(files)} files, {reg[k]['bytes'] / 1e9:.3f} GB in {time.time() - t0:.0f} s", flush=True)
                else:
                    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {v['tag']} ({v['id']}): {st}", flush=True)
        if not args.wait:
            return
        time.sleep(60)


def jobs(args) -> None:
    c = client()
    states = {j["id"]: j for j in c.batch.list_jobs(states="queued,processing,done,expired", since=args.since)}
    for k, v in registry().items():
        if v["kind"] == "batch":
            s = states.get(v["id"]) or {}
            print(f"{v['tag']:30s} {v['id']} {s.get('state', '?'):10s} {v['schema']:10s} {v['start']}..{v['end']} quote ${v['quote_usd']:.2f} "
                  f"{v['uncompressed'] / 1e9:.2f} GB  downloaded {bool(v.get('downloaded'))}")
        else:
            print(f"{k:30s} {v['schema']:10s} {v['start']}..{v['end']} quote ${v['quote_usd']:.2f} {v['bytes'] / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["stream", "batch", "fetch", "jobs"])
    ap.add_argument("--symbols", nargs="+", default=[])
    ap.add_argument("--symbols-file")
    ap.add_argument("--stype", default="parent")
    ap.add_argument("--schema", default="definition")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--out")
    ap.add_argument("--tag")
    ap.add_argument("--split", default="month", choices=["day", "week", "month", "none"])
    ap.add_argument("--split-symbols", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--since", default=None)
    ap.add_argument("--floor", type=float, default=KEEP_FREE_GB, help="fetch: GB that must stay available after a download")
    args = ap.parse_args()
    {"stream": stream, "batch": batch, "fetch": fetch, "jobs": jobs}[args.command](args)


if __name__ == "__main__":
    main()
