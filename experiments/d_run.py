"""d_run: buys the rest of the priced plan (experiments/d_build.py), period by period, in chunks of test days.

Per chunk: `--shards` processes of `d_build buy` (each takes the days whose ordinal falls in its shard; every request
goes through the ledger's lock), then `d_build assemble`, so that the temporary day parts never pile up on the disk.
Stops at the first process that exits with an error (the ledger's limit, the disk floor, three failed requests, a
quote off the plan) and when more than three days of a chunk did not reach the tables. No vendor call of its own.

    py -m experiments.d_run --periods s4 s3 s2 s1 --chunk 40 --shards 4
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from experiments import d_build as B
from experiments import d_ledger as L

CMD = [sys.executable, "-W", "ignore", "-m", "experiments.d_build"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", default=["s4", "s3", "s2", "s1"])
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--shards", type=int, default=4)
    args = ap.parse_args()
    if not 1 <= args.shards <= 5:
        raise SystemExit("d_run: one to five shards")
    for period in args.periods:
        days = B.test_days(period)
        for k in range(0, len(days), args.chunk):
            part = days[k:k + args.chunk]
            have = B.tidied(period)
            if all(d in have for d in part):
                continue
            print(f"{B.now()} d_run {period} {part[0]}..{part[-1]}: {sum(d not in have for d in part)} days to buy; requests made ${L.state()['made_usd']:.4f}; "
                  f"{B.free_gib():.2f} GiB free", flush=True)
            procs = [subprocess.Popen(CMD + ["buy", "--period", period, "--first", part[0], "--last", part[-1], "--shard", f"{i}/{args.shards}"])
                     for i in range(args.shards)]
            codes = [p.wait() for p in procs]
            if any(codes):
                raise SystemExit(f"{B.now()} d_run: STOPPED: a buy process of {period} {part[0]}..{part[-1]} ended with an error {codes}")
            have = B.tidied(period)
            missing = [d for d in part if d not in have]
            if subprocess.run(CMD + ["assemble", "--period", period]).returncode:
                raise SystemExit(f"{B.now()} d_run: STOPPED: assemble {period} failed")
            if missing:
                print(f"{B.now()} d_run {period}: days not in the tables: {missing}", flush=True)
            if len(missing) > 3:
                raise SystemExit(f"{B.now()} d_run: STOPPED: {len(missing)} days of the chunk did not reach the tables")
            time.sleep(1)
        subprocess.run(CMD + ["status"])
    print(f"{B.now()} d_run: DONE; requests made ${L.state()['made_usd']:.6f}", flush=True)


if __name__ == "__main__":
    main()
