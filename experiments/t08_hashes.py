"""Checksums of the existing series and data files, to show that a change of the pipeline left them as they were.

    python -m experiments.t08_hashes --tag before
    python -m experiments.t08_hashes --tag after --compare before

Writes results/d_pre/hashes_<tag>.json:
    series   sha256 of the bytes of `standard_series(name).cov` (C order, float64), with shape, for the development
             and holdout names (bars and ticks). No name of the test period is loaded here.
    files    sha256 of the panel files, the files of data/cov that existed, and the tick tables of the first two
             periods (one-second grids, consolidated quotes, statistics).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from spdcov import data as sd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "d_pre"
BASES = ["daily", "half", "w70", "six35"]
SERIES = ([f"{p}{b}" for p in ("v2_", "hold_") for b in BASES]
          + [f"{p}{b}" for p in ("", "hold_") for b in sd.TICK_CONFIGS] + ["all_tick_daily", "all_tick_w70"])
TEST_PREFIXES = ("pre_", "pre17_")


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def series_hash(name: str) -> dict:
    s = sd.standard_series(name)
    c = np.ascontiguousarray(s.cov, dtype=np.float64)
    return {"sha256": hashlib.sha256(c.tobytes()).hexdigest(), "shape": list(c.shape), "days": int(len(s.dates)),
            "first_date": str(s.dates[0]), "last_date": str(s.dates[-1]), "shrink": float(s.shrink)}


def existing_files() -> list[Path]:
    files = [p for p in sorted((ROOT / "data" / "panel").glob("*")) if not p.name.startswith(("bars_1m_pre", "wide", "bars_1m_wide"))]
    files += [p for p in sorted((ROOT / "data" / "cov").glob("*.npz")) if not p.name.startswith(TEST_PREFIXES + ("wide_", "hold_wide_"))]
    for base in (ROOT / "data" / "ticks", ROOT / "data" / "ticks" / "hold"):
        files += [base / n for n in ("grid_quotes.npy", "grid_quotes_fresh.npy", "grid_trades.npy", "noise_stats.npz",
                                     "stats_quotes.csv", "stats_trades.csv") if (base / n).exists()]
        files += sorted((base / "quotes").glob("*.npz"))
        files += sorted((base / "est").glob("*.npz"))
    files += [ROOT / "data" / "raw" / n for n in ("batch_jobs.json", "batch_jobs_v1.json")]
    return [p for p in files if p.is_file()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--compare", default=None, help="tag of an earlier run; prints what differs")
    ap.add_argument("--no-files", action="store_true")
    args = ap.parse_args()
    assert not any(n.startswith(TEST_PREFIXES) for n in SERIES)
    out = {"series": {n: series_hash(n) for n in SERIES}, "files": {}}
    if not args.no_files:
        out["files"] = {str(p.relative_to(ROOT)): {"sha256": sha_file(p), "bytes": p.stat().st_size} for p in existing_files()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"hashes_{args.tag}.json").write_text(json.dumps(out, indent=1))
    for n, v in out["series"].items():
        print(f"{n:18s} {str(tuple(v['shape'])):18s} {v['sha256']}")
    print(f"{len(out['files'])} files hashed")
    if args.compare:
        old = json.loads((OUT / f"hashes_{args.compare}.json").read_text())
        bad = 0
        for kind in ("series", "files"):
            for k, v in old[kind].items():
                new = out[kind].get(k)
                if new is None:
                    if kind == "files" and args.no_files:
                        continue
                    print(f"MISSING {kind} {k}")
                    bad += 1
                elif new["sha256"] != v["sha256"]:
                    print(f"CHANGED {kind} {k}")
                    bad += 1
        print(f"compared with '{args.compare}': {len(old['series'])} series, {len(old['files'])} files, {bad} changed or missing")


if __name__ == "__main__":
    main()
