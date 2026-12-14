"""r6_download: the frozen downloader (pipeline/download.py) for the few comparison days of amendment A19, step 1.

Like experiments/r5_download.py (own job registry, the frozen `main()` reads the key itself), with two differences:

  * everything goes under data/raw_r6/ (registry data/raw_r6/batch_jobs*.json and the files
    data/raw_r6/GLBX.MDP3/<schema>/<job id>/): `pipeline.download.RAW` is pointed there for this process, so neither
    the shared registries nor any existing raw folder is written;
  * `--stype parent|raw_symbol` (taken off the command line here): the request is made with that symbology in
    place of the continuous one, and `--roots` are then the symbols themselves (e.g. `6B.FUT`, `6BU4`). The frozen
    code builds the query with stype_in="continuous" and `ROOT.v.rank`; this driver replaces `pipeline.download.symbols`
    and rewrites the `stype_in` argument in the vendor library's metadata and batch calls of this process. The key
    never passes through this file.

    py -m experiments.r6_download cost --size --schemas trades --roots 6B --start 2014-09-08 --end 2014-09-09 --rank 0
    py -m experiments.r6_download batch --schemas trades --roots 6B --start 2014-09-08 --end 2014-09-09 --rank 0 --max-cost 0
    py -m experiments.r6_download cost --size --schemas ohlcv-1m --roots 6B.FUT --stype parent --start 2014-09-08 --end 2014-09-09
    py -m experiments.r6_download batch --schemas ohlcv-1m --roots 6B.FUT --stype parent --start 2014-09-08 --end 2014-09-09 --max-cost 0

Refused: `bars`, a `batch` without `--max-cost 0`, a request longer than 10 days (comparison days only), a schema
other than ohlcv-1m or trades.

Added 01:45 UTC, once the cause was known (results/r5_data/FAULT.md): `--full` (taken off the command line here) lifts
the 10 days for one kind of request only, the one the repair needs: `--stype parent`, roots among 6E.FUT 6J.FUT 6B.FUT
6A.FUT 6C.FUT, dates within 2010-11-01 .. 2016-11-01. Its registry is data/raw_r6/batch_jobs_full.json.
"""
from __future__ import annotations

import hashlib
import sys
from datetime import date
from pathlib import Path

from pipeline import download as dl

SHARED = tuple(dl.RAW / n for n in ("batch_jobs.json", "batch_jobs_v1.json", "r5_batch_jobs.json", "r5_batch_jobs_v1.json"))
OWN = dl.RAW.parent / "raw_r6"
MAX_DAYS = 10
FULL_ROOTS = {"6E.FUT", "6J.FUT", "6B.FUT", "6A.FUT", "6C.FUT"}
FULL_SPAN = ("2010-11-01", "2016-11-01")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "absent"


def values(argv: list[str], flag: str) -> list[str]:
    if flag not in argv:
        return []
    out = []
    for a in argv[argv.index(flag) + 1:]:
        if a.startswith("--"):
            break
        out.append(a)
    return out


def use_stype(stype: str) -> None:
    """Requests of this process use `stype` and the symbols as given (no `.v.rank`)."""
    from databento.historical.api.batch import BatchHttpAPI
    from databento.historical.api.metadata import MetadataHttpAPI

    def rewrite(cls, name: str) -> None:
        frozen = getattr(cls, name)

        def call(self, *args, **kwargs):
            if kwargs.get("stype_in") == "continuous":
                kwargs["stype_in"] = stype
            return frozen(self, *args, **kwargs)

        setattr(cls, name, call)

    for name in ("get_cost", "get_billable_size", "get_record_count"):
        rewrite(MetadataHttpAPI, name)
    rewrite(BatchHttpAPI, "submit_job")
    dl.symbols = lambda roots, rank=0: list(roots)


def main() -> None:
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("batch", "cost", "jobs"):
        raise SystemExit("r6_download: commands batch, cost, jobs only")
    stype = values(argv, "--stype")
    if stype:
        if stype not in (["parent"], ["raw_symbol"]):
            raise SystemExit("r6_download: --stype parent|raw_symbol")
        k = argv.index("--stype")
        argv = argv[:k] + argv[k + 2:]
    full = "--full" in argv
    argv = [x for x in argv if x != "--full"]
    if argv[0] in ("batch", "cost"):
        if not set(values(argv, "--schemas")) <= {"ohlcv-1m", "trades"} or not values(argv, "--schemas"):
            raise SystemExit("r6_download: --schemas ohlcv-1m and / or trades")
        start, end = values(argv, "--start"), values(argv, "--end")
        if len(start) != 1 or len(end) != 1:
            raise SystemExit("r6_download: one --start and one --end")
        if full:
            if stype != ["parent"] or not set(values(argv, "--roots")) <= FULL_ROOTS or not values(argv, "--roots") \
                    or not FULL_SPAN[0] <= start[0] < end[0] <= FULL_SPAN[1]:
                raise SystemExit(f"r6_download: --full only with --stype parent, roots among {sorted(FULL_ROOTS)}, dates within {FULL_SPAN}")
        elif not 0 < (date.fromisoformat(end[0]) - date.fromisoformat(start[0])).days <= MAX_DAYS:
            raise SystemExit(f"r6_download: --start and --end at most {MAX_DAYS} days apart")
    if argv[0] == "batch":
        cost = values(argv, "--max-cost")
        if len(cost) != 1 or float(cost[0]) != 0.0:
            raise SystemExit("r6_download: batch only with --max-cost 0")
    before = [digest(p) for p in SHARED]
    dl.RAW = OWN                                   # registry and files of this process: data/raw_r6/
    tag = "_full" if full else f"_{stype[0]}" if stype else ""
    dl.jobs_file = lambda rank: OWN / (f"batch_jobs{tag}.json" if rank == 0 else f"batch_jobs{tag}_v{rank}.json")
    if stype:
        use_stype(stype[0])
    sys.argv = ["pipeline.download", *argv]
    try:
        dl.main()
    finally:
        after = [digest(p) for p in SHARED]
        print(f"r6_download: the four existing registries unchanged during this call: {before == after}", flush=True)


if __name__ == "__main__":
    main()
