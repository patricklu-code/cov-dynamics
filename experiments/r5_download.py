"""r5_data: the frozen downloader (pipeline/download.py) with its own job registry.

pipeline/download.py has no option for the registry: `jobs_file(rank)` returns data/raw/batch_jobs.json (rank 0) or
data/raw/batch_jobs_v1.json (rank 1), and `batch` rewrites the whole file. The other downloaders use
those two files. This driver replaces `jobs_file` at run time, so that the frozen `batch` reads and writes

    data/raw/r5_batch_jobs.json       (rank 0)
    data/raw/r5_batch_jobs_v1.json    (rank 1)

and then calls the frozen `pipeline.download.main()` with the command line given to it. Nothing of the frozen file
is edited; the key is read by the frozen code only. Same arguments as pipeline.download:

    py -m experiments.r5_download batch --schemas ohlcv-1m --roots <17> --start 2014-11-01 --end 2016-11-01 --rank 0 --max-cost 0 [--no-wait]
    py -m experiments.r5_download jobs --since 2026-11-30
    py -m experiments.r5_download chain --rank 0        # the three requests of results/r5_data/PLAN.md for one rank

Refused here: `bars` (it writes single files next to those of the first period), a `batch` without `--max-cost 0`,
a `batch` with a schema other than ohlcv-1m. The two shared registries are hashed before and after the call and
the comparison is printed (this driver never opens them for writing; a change would be another process's).
The raw files go where the frozen builder reads them, data/raw/GLBX.MDP3/ohlcv-1m/<job id>/ (one folder per job
id, unique at the vendor), so no file of another job is written.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from pipeline import download as dl

SHARED = (dl.RAW / "batch_jobs.json", dl.RAW / "batch_jobs_v1.json")


def jobs_file(rank: int) -> Path:
    return dl.RAW / ("r5_batch_jobs.json" if rank == 0 else f"r5_batch_jobs_v{rank}.json")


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


ROOTS17 = ["BTC", "6E", "6J", "6B", "6A", "6C", "CL", "NG", "GC", "SI", "HG", "ZC", "ZS", "ZW", "ES", "NQ", "RTY"]


def chain(rank: int) -> None:
    """The three requests of results/r5_data/PLAN.md for one rank: g1 and g2 are submitted without waiting, g3 is
    submitted and the frozen `batch` then waits for and downloads every job of this registry. A request that is
    already in the registry is not submitted again (the frozen code skips it)."""
    from experiments.r5_periods import PERIODS
    names = list(PERIODS)
    for k, p in enumerate(names):
        start, end = PERIODS[p]["request"]
        sys.argv = ["r5_download", "batch", "--schemas", "ohlcv-1m", "--roots", *ROOTS17, "--start", start, "--end", end,
                    "--rank", str(rank), "--max-cost", "0"] + (["--no-wait"] if k < len(names) - 1 else [])
        print(f"r5_download chain: {p} rank {rank}: {' '.join(sys.argv[1:])}", flush=True)
        main()


def main() -> None:
    argv = sys.argv[1:]
    if argv[:1] == ["chain"]:
        if len(argv) != 3 or argv[1] != "--rank" or argv[2] not in ("0", "1"):
            raise SystemExit("r5_download: chain --rank 0|1")
        return chain(int(argv[2]))
    if not argv or argv[0] not in ("batch", "cost", "jobs"):
        raise SystemExit("r5_download: commands batch, cost, jobs, chain only")
    if argv[0] == "batch":
        cost = values(argv, "--max-cost")
        if len(cost) != 1 or float(cost[0]) != 0.0:
            raise SystemExit("r5_download: batch only with --max-cost 0")
        if values(argv, "--schemas") != ["ohlcv-1m"]:
            raise SystemExit("r5_download: batch only with --schemas ohlcv-1m")
    before = [digest(p) for p in SHARED]
    dl.jobs_file = jobs_file                      # the frozen batch() looks the function up when it runs
    assert dl.jobs_file(0).name == "r5_batch_jobs.json" and dl.jobs_file(1).name == "r5_batch_jobs_v1.json"
    sys.argv = ["pipeline.download", *argv]
    try:
        dl.main()
    finally:
        after = [digest(p) for p in SHARED]
        same = before == after
        print(f"r5_download: shared registries unchanged during this call: {same} "
              f"({', '.join(f'{p.name} {a[:12]}' for p, a in zip(SHARED, after))})", flush=True)


if __name__ == "__main__":
    main()
